//! Cosine path, mass-weighted mode, and the fluctuation samples of the orbit.

use rgsafemath_core::{exact_dot_f64, exact_sum_f64};

use crate::counter::CallCounter;
use crate::error::SiError;
use crate::linalg::{self, orthonormal_span};
use crate::line::MolecularLine;
use crate::pes::{axes_along, Pes};

pub const PI: f64 = std::f64::consts::PI;

/// k_B in Hartree per kelvin (CODATA 2018), imported from `rgpot` via `units`.
pub use crate::units::KB_HARTREE as KB_DEFAULT;

/// Pre-CODATA i-PI 3.3.1 Boltzmann constant, retained solely to rescale
/// temperature for like-for-like comparison against pre-CODATA referees
/// and binary fixtures.
pub const KB_PRE_CODATA: f64 = 3.1668152e-6;

/// Temperature (K) giving the same `beta` under CODATA 2018 [`KB_DEFAULT`]
/// that `temperature_2014` gave under `KB_PRE_CODATA`.
pub fn pre_codata_kelvin(temperature_2014: f64) -> f64 {
    temperature_2014 * (KB_PRE_CODATA / KB_DEFAULT)
}

pub fn cosine_at(coeff: &[f64], k_count: usize, d: usize, theta: &[f64]) -> Vec<f64> {
    let n = theta.len();
    let mut x = vec![0.0; n * d];
    for t in 0..n {
        for k in 0..k_count {
            let c = (theta[t] * k as f64).cos();
            for a in 0..d {
                x[t * d + a] += c * coeff[k * d + a];
            }
        }
    }
    x
}

pub fn cosine_path(coeff: &[f64], k_count: usize, d: usize, beta: f64, tau: &[f64]) -> Vec<f64> {
    let omega = 2.0 * PI / beta;
    let n = tau.len();
    let mut x = vec![0.0; n * d];
    for t in 0..n {
        for k in 0..k_count {
            let c = (omega * tau[t] * k as f64).cos();
            for a in 0..d {
                x[t * d + a] += c * coeff[k * d + a];
            }
        }
    }
    x
}

fn refuse_non_finite(values: &[f64], quantity: &'static str) -> Result<(), SiError> {
    if values.iter().any(|value| !value.is_finite()) {
        Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed(quantity),
        })
    } else {
        Ok(())
    }
}

fn coefficient_shape(coeff: &[f64], k_count: usize, d: usize) -> Result<(), SiError> {
    match k_count.checked_mul(d) {
        Some(n) if n == coeff.len() => Ok(()),
        _ => Err(SiError::value(
            "cosine coefficients do not match the mode and coordinate counts",
        )),
    }
}

/// One sample time per caller, each inside the closed period `[0, β]`.
///
/// An empty list is refused. A time outside that interval is refused rather
/// than reduced. The remainder of a large finite time divided by `β` is not
/// in general the periodic image. A repeated time is refused. Duplicates are
/// not dropped.
fn imaginary_times(tau: &[f64], beta: f64) -> Result<(), SiError> {
    if tau.is_empty() {
        return Err(SiError::value("an imaginary time is missing"));
    }
    refuse_non_finite(tau, "an imaginary time")?;
    for time in tau {
        if *time < 0.0 || *time > beta {
            return Err(SiError::value("an imaginary time lies outside one period"));
        }
    }
    for (index, time) in tau.iter().enumerate() {
        if tau[..index].contains(time) {
            return Err(SiError::value("an imaginary time is repeated"));
        }
    }
    Ok(())
}

/// `d/dτ` of [`cosine_path`]: `-Σ_k k ω c_k sin(k ω τ)`.
///
/// A non-finite coefficient, period, time, or velocity is refused. A time
/// outside `[0, β]`, an empty list, and a repeated time are refused. The
/// derivative is the trigonometric term, not a difference of the path.
pub fn cosine_velocity(
    coeff: &[f64],
    k_count: usize,
    d: usize,
    beta: f64,
    tau: &[f64],
) -> Result<Vec<f64>, SiError> {
    if d == 0 {
        return Err(SiError::value("a cosine velocity needs a coordinate"));
    }
    coefficient_shape(coeff, k_count, d)?;
    if !beta.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("the imaginary-time period"),
        });
    }
    if beta <= 0.0 {
        return Err(SiError::value("the imaginary-time period is not positive"));
    }
    refuse_non_finite(coeff, "a cosine coefficient")?;
    imaginary_times(tau, beta)?;
    let omega = 2.0 * PI / beta;
    if !omega.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("the imaginary-time frequency"),
        });
    }
    let mut velocity = vec![0.0; tau.len() * d];
    for (t, time) in tau.iter().enumerate() {
        for k in 1..k_count {
            let rate = omega * k as f64;
            let weight = -rate * (rate * time).sin();
            if !weight.is_finite() {
                return Err(SiError::NonFinite {
                    quantity: std::borrow::Cow::Borrowed("a cosine velocity weight"),
                });
            }
            for a in 0..d {
                velocity[t * d + a] += weight * coeff[k * d + a];
            }
        }
    }
    refuse_non_finite(&velocity, "a cosine velocity")?;
    Ok(velocity)
}

pub fn kinetic_integrals(
    coeff: &[f64],
    k_count: usize,
    d: usize,
    beta: f64,
    masses: &[f64],
) -> (f64, f64) {
    let omega = 2.0 * PI / beta;
    let mut integ = vec![0.0; d];
    for k in 1..k_count {
        let fac = (omega * k as f64).powi(2) * (beta / 2.0);
        for a in 0..d {
            let c = coeff[k * d + a];
            integ[a] += fac * c * c;
        }
    }
    let mut b_int = 0.0;
    for a in 0..d {
        b_int += masses[a] * integ[a];
    }
    (0.5 * b_int, b_int)
}

/// Zero-mode factor in the thermal rate κ, `½ ln(2π B)`.
///
/// The Callan–Coleman Jacobian of the time shift is `½ ln(B / 2π)`.
/// The Eyring reference is `kT/h = 1/(2π β)` at `ℏ = 1`, which contributes
/// `ln(2π)`. Their sum is this factor. The `ln β` piece of `kT/h` is carried
/// by the free-ring term in the Matsubara ratio, not by this factor.
/// The sum is `½(ln(2π) + ln B)`. Forming the product `2π B` overflows for a
/// finite `B` near `f64::MAX`.
pub fn thermal_phase(b_int: f64) -> Result<f64, SiError> {
    if !(b_int.is_finite() && b_int > 0.0) {
        return Err(SiError::runtime("the orbit has no kinetic weight"));
    }
    let phase = 0.5 * ((2.0 * PI).ln() + b_int.ln());
    if !phase.is_finite() {
        return Err(SiError::runtime("the thermal phase was not finite"));
    }
    Ok(phase)
}

/// `ln(2 sinh x)` for `x > 0`.
///
/// `x + ln(1 − exp(−2x))`, with `expm1` so a large argument stays finite
/// and a small argument does not cancel.
pub fn log_two_sinh(x: f64) -> Result<f64, SiError> {
    if !(x > 0.0) {
        return Err(SiError::runtime(
            "a stable frequency did not give a positive sinh argument",
        ));
    }
    let value = rgsafemath_core::log_sinh_positive(x) + std::f64::consts::LN_2;
    if !value.is_finite() {
        return Err(SiError::runtime("ln(2 sinh) was not finite"));
    }
    Ok(value)
}

pub fn initial_coefficients(x_ts: &[f64], mode: &[f64], amplitude: f64, k_max: usize) -> Vec<f64> {
    let d = x_ts.len();
    let mut coeff = vec![0.0; k_max * d];
    coeff[..d].copy_from_slice(x_ts);
    if k_max > 1 {
        for a in 0..d {
            coeff[d + a] = amplitude * mode[a];
        }
    }
    coeff
}

fn sym(a: &[f64], n: usize) -> Vec<f64> {
    let mut s = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            s[i * n + j] = 0.5 * (a[i * n + j] + a[j * n + i]);
        }
    }
    s
}

/// Most negative mass-weighted curvature, returned as a Cartesian unit vector.
pub fn imaginary_mode(h_ts: &[f64], masses: &[f64]) -> Result<(Vec<f64>, f64), SiError> {
    let d = masses.len();
    let mut hw = vec![0.0; d * d];
    for i in 0..d {
        let ii = 1.0 / masses[i].sqrt();
        for j in 0..d {
            hw[i * d + j] = ii * h_ts[i * d + j] / masses[j].sqrt();
        }
    }
    let hw = sym(&hw, d);
    let (ev, vecs) = linalg::eigh(&hw, d)?;
    let mut cart = vec![0.0; d];
    let mut nrm = 0.0;
    for a in 0..d {
        cart[a] = vecs[a * d] / masses[a].sqrt();
        nrm += cart[a] * cart[a];
    }
    nrm = nrm.sqrt();
    for a in 0..d {
        cart[a] /= nrm;
    }
    Ok((cart, ev[0]))
}

pub(crate) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Which rigid motions are symmetries of the potential.
///
/// A coordinate count divisible by three is not one of these. A non-Cartesian
/// surface and a block anchored to a fixed environment are [`ExternalMotion::None`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExternalMotion {
    /// No translation or rotation is a symmetry.
    None,
    /// Free molecule. `linear` is true for a diatomic or a collinear frame.
    Molecule { linear: bool },
    /// Periodic cell. Three lattice translations, and no free rotation.
    Periodic,
}

/// Translational and rotational rigid motions of one frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RigidModes {
    pub translations: usize,
    pub rotations: usize,
}

impl RigidModes {
    pub const fn count(self) -> usize {
        self.translations + self.rotations
    }

    /// Phase mode of a closed orbit, plus the rigid motions.
    pub const fn with_phase(self) -> usize {
        1 + self.count()
    }
}

/// Rigid frame of one periodic cell.
///
/// `atoms` counts every atom in the cell and `mobile` counts how many of
/// them move. A fixed environment anchors the mobile block, so that block
/// has no rigid symmetry. The cell is periodic only when every atom is mobile.
pub fn cell_motion(atoms: usize, mobile: usize) -> Result<ExternalMotion, SiError> {
    if mobile > atoms {
        return Err(SiError::value(
            "a cell cannot have more mobile atoms than atoms",
        ));
    }
    if mobile == atoms && atoms > 0 {
        Ok(ExternalMotion::Periodic)
    } else {
        Ok(ExternalMotion::None)
    }
}

/// Rigid-mode count from the system.
///
/// `atoms` is the Cartesian atom count. [`ExternalMotion::None`] returns
/// zero for every atom count. A free atom has three translations. Two atoms
/// are linear. A nonlinear molecule has three translations and three
/// rotations. A periodic cell keeps the translations only.
pub const fn rigid_modes(motion: ExternalMotion, atoms: usize) -> RigidModes {
    match motion {
        ExternalMotion::None => RigidModes {
            translations: 0,
            rotations: 0,
        },
        ExternalMotion::Periodic => RigidModes {
            translations: if atoms == 0 { 0 } else { 3 },
            rotations: 0,
        },
        ExternalMotion::Molecule { linear } => {
            if atoms == 0 {
                RigidModes {
                    translations: 0,
                    rotations: 0,
                }
            } else if atoms == 1 {
                RigidModes {
                    translations: 3,
                    rotations: 0,
                }
            } else if linear || atoms == 2 {
                RigidModes {
                    translations: 3,
                    rotations: 2,
                }
            } else {
                RigidModes {
                    translations: 3,
                    rotations: 3,
                }
            }
        }
    }
}

/// `molecule` and `periodic` select the frame. Linearity is read from the
/// geometry when the caller has not already classified it.
pub const fn external_motion(molecule: bool, periodic: bool, linear: bool) -> ExternalMotion {
    if periodic {
        ExternalMotion::Periodic
    } else if molecule {
        ExternalMotion::Molecule { linear }
    } else {
        ExternalMotion::None
    }
}

/// Cartesian atom count. `None` when the coordinates are not three per atom.
pub const fn cartesian_atoms(d: usize) -> Option<usize> {
    if d > 0 && d % 3 == 0 {
        Some(d / 3)
    } else {
        None
    }
}

/// Atom count of a rigid frame.
///
/// [`ExternalMotion::None`] has no rigid motion, so a non-Cartesian
/// coordinate count is still zero atoms. A molecule or a periodic cell
/// refuses unless there are three coordinates per atom.
pub fn frame_atoms(motion: ExternalMotion, d: usize) -> Result<usize, SiError> {
    match motion {
        ExternalMotion::None => Ok(0),
        ExternalMotion::Molecule { .. } => cartesian_atoms(d)
            .ok_or_else(|| SiError::value("a molecule has three coordinates per atom")),
        ExternalMotion::Periodic => cartesian_atoms(d)
            .ok_or_else(|| SiError::value("a periodic cell has three coordinates per atom")),
    }
}

/// A principal moment counts when it exceeds the roundoff in the inertia.
///
/// The tensor is formed after the centre of mass is removed. `dsyevd` moves
/// an eigenvalue by about the matrix order times machine epsilon times the
/// Frobenius norm of the moments. A laboratory offset then leaves each
/// centered coordinate with an absolute error of epsilon times that offset,
/// and that error multiplies the same unit by `laboratory / radius`. A
/// vanished radius has no direction left to shift. Whether a molecule is linear
/// is not decided here, see [`molecule_is_linear`].
pub fn moment_floor(moments: &[f64], laboratory: f64, radius: f64) -> Result<f64, SiError> {
    if moments.iter().any(|moment| !moment.is_finite())
        || !laboratory.is_finite()
        || !radius.is_finite()
        || laboratory < 0.0
        || radius < 0.0
    {
        return Err(SiError::value("a principal moment is not finite"));
    }
    let mut square = 0.0;
    for moment in moments {
        square += moment * moment;
    }
    if !square.is_finite() {
        return Err(SiError::value("a principal moment is not finite"));
    }
    let spectral = square.sqrt() * (moments.len() as f64) * f64::EPSILON;
    let shifted = if radius > 0.0 {
        spectral * (laboratory / radius)
    } else {
        0.0
    };
    let floor = spectral + shifted;
    if !floor.is_finite() {
        return Err(SiError::value("a principal moment is not finite"));
    }
    Ok(floor)
}

pub struct PrincipalInertia {
    /// Each is the sum of the masses times their squared distances from its axis, so the small one
    /// of an almost linear molecule is as accurate as the others.
    pub moments: Vec<f64>,
    pub axes: Vec<[f64; 3]>,
    /// Moments at or below this value are roundoff. See [`moment_floor`].
    pub floor: f64,
}

/// The moments with a rotation, by their index: all three of a bent molecule. A linear one has
/// none about its line, which has the smallest moment, and coincident atoms have none at all.
pub(crate) fn present_moments(inertia: &PrincipalInertia, linear: bool) -> Vec<usize> {
    let moments = &inertia.moments;
    let line = (0..moments.len()).min_by(|a, b| moments[*a].total_cmp(&moments[*b]));
    (0..moments.len())
        .filter(|index| !linear || (Some(*index) != line && moments[*index] > inertia.floor))
        .collect()
}

/// Moments about `axes` through the centre of mass of atoms at `r`, which is close to the origin.
///
/// The eigenvalues of the tensor have the rounding error of the largest one. That hides the moment
/// of an almost linear molecule about its line, or makes it negative.
fn moments_about(r: &[f64], m_atom: &[f64], axes: &[[f64; 3]]) -> Vec<f64> {
    let total = exact_sum_f64(m_atom);
    let centre = [0, 1, 2].map(|k| {
        let along: Vec<f64> = r.iter().skip(k).step_by(3).copied().collect();
        exact_dot_f64(m_atom, &along) / total
    });
    let about = |axis: &[f64; 3]| {
        let terms: Vec<f64> = (r.chunks_exact(3).zip(m_atom))
            .map(|(atom, mass)| {
                let arm = cross(*axis, [0, 1, 2].map(|k| atom[k] - centre[k]));
                mass * arm.iter().map(|part| part * part).sum::<f64>()
            })
            .collect();
        exact_sum_f64(&terms)
    };
    axes.iter().map(about).collect()
}

/// Principal moments and axes. A non-finite moment is a refusal.
pub fn principal_inertia(x: &[f64], masses: &[f64]) -> Result<PrincipalInertia, SiError> {
    let d = x.len();
    let nat = cartesian_atoms(d)
        .ok_or_else(|| SiError::value("a molecule has three coordinates per atom"))?;
    if masses.len() != d {
        return Err(SiError::value("a molecule has three coordinates per atom"));
    }
    if x.iter().any(|value| !value.is_finite()) || masses.iter().any(|value| !value.is_finite()) {
        return Err(SiError::value("a molecular geometry is not finite"));
    }
    let mut m_atom = vec![0.0; nat];
    let mut msum = 0.0;
    for a in 0..nat {
        m_atom[a] = masses[a * 3];
        msum += m_atom[a];
    }
    if !(msum.is_finite() && msum > 0.0) {
        return Err(SiError::value("a principal moment is not finite"));
    }
    let mut com = [0.0; 3];
    for a in 0..nat {
        for c in 0..3 {
            com[c] += m_atom[a] * x[a * 3 + c];
        }
    }
    for slot in &mut com {
        *slot /= msum;
    }
    let mut r = vec![0.0; nat * 3];
    for a in 0..nat {
        for c in 0..3 {
            r[a * 3 + c] = x[a * 3 + c] - com[c];
        }
    }
    let mut inertia = vec![0.0; 9];
    for a in 0..nat {
        for i in 0..3 {
            for j in 0..3 {
                inertia[i * 3 + j] += m_atom[a] * r[a * 3 + i] * r[a * 3 + j];
            }
        }
    }
    let tr = inertia[0] + inertia[4] + inertia[8];
    for i in 0..3 {
        inertia[i * 3 + i] = tr - inertia[i * 3 + i];
        for j in 0..3 {
            if i != j {
                inertia[i * 3 + j] = -inertia[i * 3 + j];
            }
        }
    }
    let (_, ivec) = linalg::eigh(&sym(&inertia, 3), 3)?;
    let axes: Vec<[f64; 3]> = (0..3)
        .map(|k| [ivec[k], ivec[3 + k], ivec[6 + k]])
        .collect();
    let moments = moments_about(&r, &m_atom, &axes);
    if moments.iter().any(|moment| !moment.is_finite()) {
        return Err(SiError::value("a principal moment is not finite"));
    }
    let mut laboratory = 0.0;
    for value in x {
        let abs = value.abs();
        if abs > laboratory {
            laboratory = abs;
        }
    }
    let mut radius = 0.0;
    for value in &r {
        let abs = value.abs();
        if abs > radius {
            radius = abs;
        }
    }
    let floor = moment_floor(&moments, laboratory, radius)?;
    Ok(PrincipalInertia {
        moments,
        axes,
        floor,
    })
}

/// Axes of the rigid rotations.
///
/// Three rotations stay on the laboratory axes, so a nonlinear molecule
/// keeps the generator matrix the Cartesian path has always built. Two
/// rotations are the principal axes across the line of a linear molecule,
/// largest moment first.
pub fn rotation_axes(
    geometry: &[f64],
    masses: &[f64],
    rotations: usize,
) -> Result<Vec<[f64; 3]>, SiError> {
    if rotations == 0 {
        return Ok(Vec::new());
    }
    if rotations == 3 {
        return Ok(vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    }
    if rotations != 2 {
        return Err(SiError::value("a molecule has two or three rotations"));
    }
    let linear = molecule_is_linear(geometry, masses)?;
    let inertia = principal_inertia(geometry, masses)?;
    let mut kept = present_moments(&inertia, linear);
    kept.sort_by(|left, right| inertia.moments[*right].total_cmp(&inertia.moments[*left]));
    if kept.len() != 2 {
        return Err(SiError::value(
            "a linear molecule does not have two principal moments",
        ));
    }
    Ok(kept.into_iter().map(|index| inertia.axes[index]).collect())
}

/// Whether a molecule is linear: every atom is at most [`LINEAR_DISTANCE`] from
/// one line, which one or two atoms always are. Every count of rotations and of
/// vibrations in this crate follows this answer.
///
/// [`LINEAR_DISTANCE`]: crate::line::LINEAR_DISTANCE
pub fn molecule_is_linear(x: &[f64], masses: &[f64]) -> Result<bool, SiError> {
    if masses.len() != x.len() {
        return Err(SiError::value("a molecule has three coordinates per atom"));
    }
    Ok(MolecularLine::through(x)?.is_linear())
}

/// Eckart or translation basis for `motion`. [`ExternalMotion::None`] is empty
/// even when the coordinate count is a multiple of three.
pub fn projection_basis(
    x: &[f64],
    masses: &[f64],
    motion: ExternalMotion,
) -> Result<(Vec<f64>, f64, Vec<f64>), SiError> {
    match motion {
        ExternalMotion::None => Ok((Vec::new(), 0.0, Vec::new())),
        ExternalMotion::Molecule { .. } => {
            if masses.len() != x.len() || cartesian_atoms(x.len()).is_none() {
                return Err(SiError::value("a molecule has three coordinates per atom"));
            }
            eckart_basis(x, masses)
        }
        ExternalMotion::Periodic => {
            if masses.len() != x.len() || cartesian_atoms(x.len()).is_none() {
                return Err(SiError::value(
                    "a periodic cell has three coordinates per atom",
                ));
            }
            translation_basis(x, masses)
        }
    }
}

fn translation_basis(x: &[f64], masses: &[f64]) -> Result<(Vec<f64>, f64, Vec<f64>), SiError> {
    let d = x.len();
    let atoms = cartesian_atoms(d)
        .ok_or_else(|| SiError::value("a periodic cell has three coordinates per atom"))?;
    let modes = rigid_modes(ExternalMotion::Periodic, atoms);
    let mut dirs = vec![0.0; d * modes.count()];
    for axis in 0..modes.translations {
        for atom in 0..atoms {
            dirs[(atom * 3 + axis) * modes.count() + axis] = masses[atom * 3].sqrt();
        }
    }
    let (q, _) = orthonormal_span(&dirs, d, modes.count())?;
    let _ = x;
    Ok((q, 0.0, Vec::new()))
}

/// Cartesian block length of a free molecule in this crate.
///
/// Coordinates are concatenated blocks of this length, one block per atom.
/// Rigid-mode counts are not this length. [`rigid_layout`] derives them from
/// `d`, the atom count, and the numerical rank.
pub const CARTESIAN_BLOCK: usize = 3;

/// Euclidean algebra acting on one Cartesian molecule.
///
/// `spatial = d / n_atoms`. Translations are one per axis. The rotational
/// algebra is `so(spatial)`, of dimension `spatial * (spatial − 1) / 2`.
/// [`trial_generators`](RigidLayout::trial_generators) is that algebra before
/// a linear molecule drops the rotation about its axis. The kept count is
/// the numerical rank, not this trial width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RigidLayout {
    pub n_atoms: usize,
    pub spatial: usize,
    pub translations: usize,
    pub rotations_algebra: usize,
    pub trial_generators: usize,
}

/// Whether the numerical rank kept the full rotational algebra, a linear
/// rotor's active rotations, or only translations for a monatomic body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MolecularBody {
    Monatomic,
    Linear,
    Nonlinear,
}

/// Trial Euclidean layout from the coordinate length and the atom count.
pub fn rigid_layout(d: usize, n_atoms: usize) -> Result<RigidLayout, SiError> {
    if n_atoms == 0 || d == 0 || !d.is_multiple_of(n_atoms) {
        return Err(SiError::value(
            "a molecule's coordinates do not match its atom count",
        ));
    }
    let spatial = d / n_atoms;
    let translations = spatial;
    let rotations_algebra = spatial.saturating_mul(spatial.saturating_sub(1)) / 2;
    let trial_generators = translations
        .checked_add(rotations_algebra)
        .ok_or_else(|| SiError::runtime("the Euclidean generator count overflowed"))?;
    Ok(RigidLayout {
        n_atoms,
        spatial,
        translations,
        rotations_algebra,
        trial_generators,
    })
}

/// Layout of a free molecule stored as concatenated Cartesian blocks.
pub fn cartesian_molecule(d: usize) -> Result<RigidLayout, SiError> {
    if d == 0 || d % CARTESIAN_BLOCK != 0 {
        return Err(SiError::value(
            "a molecule has one Cartesian block per atom",
        ));
    }
    rigid_layout(d, d / CARTESIAN_BLOCK)
}

fn algebra_rank(layout: &RigidLayout, linear: bool) -> Result<usize, SiError> {
    if layout.n_atoms == 1 {
        if linear {
            return Err(SiError::value("a linear body needs at least two atoms"));
        }
        return Ok(layout.translations);
    }
    let full = layout
        .translations
        .checked_add(layout.rotations_algebra)
        .ok_or_else(|| SiError::runtime("the rigid-mode count overflowed"))?;
    if !linear {
        return Ok(full);
    }
    if layout.rotations_algebra == 0 {
        return Err(SiError::value("a linear body needs a rotational algebra"));
    }
    let axis_stabilizer = layout
        .spatial
        .saturating_sub(1)
        .saturating_mul(layout.spatial.saturating_sub(2))
        / 2;
    let linear_rotations = layout
        .rotations_algebra
        .checked_sub(axis_stabilizer)
        .ok_or_else(|| SiError::value("a linear body needs a rotational algebra"))?;
    layout
        .translations
        .checked_add(linear_rotations)
        .ok_or_else(|| SiError::runtime("the rigid-mode count overflowed"))
}

/// Rigid-mode count from `d`, `n_atoms`, linearity, and the generator rank.
///
/// A monatomic body keeps only translations. A nonlinear body keeps every
/// translation and every rotation in `so(spatial)`. A linear body drops the
/// stabilizer of its molecular axis. `rank` must be that count; a mismatch is
/// [`SiError::RigidRankMismatch`].
pub fn rigid_mode_count(
    d: usize,
    n_atoms: usize,
    linear: bool,
    rank: usize,
) -> Result<usize, SiError> {
    let layout = rigid_layout(d, n_atoms)?;
    let expected = algebra_rank(&layout, linear)?;
    if rank != expected {
        return Err(SiError::RigidRankMismatch {
            orbit_rank: rank,
            ts_rank: expected,
        });
    }
    Ok(rank)
}

/// Classify a generator rank as monatomic, linear, or nonlinear and return that count.
pub fn classify_rigid_rank(
    d: usize,
    n_atoms: usize,
    rank: usize,
) -> Result<(MolecularBody, usize), SiError> {
    let layout = rigid_layout(d, n_atoms)?;
    if layout.n_atoms == 1 {
        return Ok((
            MolecularBody::Monatomic,
            rigid_mode_count(d, n_atoms, false, rank)?,
        ));
    }
    let nonlinear = algebra_rank(&layout, false)?;
    if rank == nonlinear {
        return Ok((
            MolecularBody::Nonlinear,
            rigid_mode_count(d, n_atoms, false, rank)?,
        ));
    }
    if layout.rotations_algebra > 0 {
        let linear = algebra_rank(&layout, true)?;
        if linear != nonlinear && rank == linear {
            return Ok((
                MolecularBody::Linear,
                rigid_mode_count(d, n_atoms, true, rank)?,
            ));
        }
        let max_span = if layout.spatial < layout.n_atoms - 1 {
            layout.spatial
        } else {
            layout.n_atoms - 1
        };
        for span_dim in 2..=max_span {
            let rem = layout.spatial - span_dim;
            let stabilizer = rem.saturating_mul(rem.saturating_sub(1)) / 2;
            let rotations = layout.rotations_algebra.saturating_sub(stabilizer);
            let derived = layout
                .translations
                .checked_add(rotations)
                .ok_or_else(|| SiError::runtime("the rigid-mode count overflowed"))?;
            if rank == derived {
                return Ok((MolecularBody::Nonlinear, derived));
            }
        }
    }
    if rank == layout.translations {
        return Ok((MolecularBody::Monatomic, layout.translations));
    }
    Err(SiError::RigidRankMismatch {
        orbit_rank: rank,
        ts_rank: nonlinear,
    })
}

/// Per-atom masses from a Cartesian mass vector.
///
/// Every entry is finite and strictly positive. The `spatial` entries of one
/// atom are the same value. Agreement is exact (`==`): the slots are copies
/// of one atomic mass, not independent measurements, so there is no roundoff
/// bar and no scale floor.
pub(crate) fn cartesian_atomic_masses(masses: &[f64], spatial: usize) -> Result<Vec<f64>, SiError> {
    if spatial == 0 || masses.is_empty() || !masses.len().is_multiple_of(spatial) {
        return Err(SiError::value(
            "a molecule has one Cartesian block per atom",
        ));
    }
    let mut per_atom = Vec::with_capacity(masses.len() / spatial);
    for atom in 0..masses.len() / spatial {
        let first = masses[spatial * atom];
        if !first.is_finite() || first.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return Err(SiError::value("a molecular mass is not positive"));
        }
        for axis in 1..spatial {
            let component = masses[spatial * atom + axis];
            if !component.is_finite()
                || component.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
            {
                return Err(SiError::value("a molecular mass is not positive"));
            }
            if component != first {
                return Err(SiError::value(
                    "the Cartesian components of an atomic mass do not agree",
                ));
            }
        }
        per_atom.push(first);
    }
    Ok(per_atom)
}

/// Translations and infinitesimal rotations, orthonormal in Cartesians.
///
/// The column count is the generator rank, without the rotation about the line of a linear
/// molecule. A monatomic inertia is
/// the zero matrix, and a non-finite coordinate is [`SiError::NonFiniteInertia`].
/// Every Cartesian mass entry is finite and strictly positive, and the
/// entries of one atom agree exactly. [`eckart_basis`] is the production projection.
pub(crate) fn eckart_rank_basis(
    x: &[f64],
    masses: &[f64],
) -> Result<(Vec<f64>, f64, Vec<f64>), SiError> {
    let d = x.len();
    let layout = cartesian_molecule(d)?;
    if masses.len() != d || x.len() != d {
        return Err(SiError::value(
            "a molecule has one Cartesian block per atom",
        ));
    }
    let nat = layout.n_atoms;
    let spatial = layout.spatial;
    if spatial != CARTESIAN_BLOCK || layout.rotations_algebra != CARTESIAN_BLOCK {
        return Err(SiError::value(
            "Eckart generators use the cross product of the Cartesian embedding",
        ));
    }
    let m_atom = cartesian_atomic_masses(masses, spatial)?;
    let mut msum = 0.0;
    for mass in &m_atom {
        msum += *mass;
    }
    if !msum.is_finite() || msum.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return Err(SiError::value("a molecular mass is not positive"));
    }
    let mut com = [0.0; CARTESIAN_BLOCK];
    if nat == 1 {
        for (c, slot) in com.iter_mut().enumerate().take(spatial) {
            let coord = x[c];
            if !coord.is_finite() {
                return Err(SiError::NonFiniteInertia);
            }
            *slot = coord;
        }
    } else {
        for a in 0..nat {
            for (c, slot) in com.iter_mut().enumerate().take(spatial) {
                let coord = x[a * spatial + c];
                if !coord.is_finite() {
                    return Err(SiError::NonFiniteInertia);
                }
                *slot += m_atom[a] * coord;
            }
        }
        for slot in com.iter_mut().take(spatial) {
            *slot /= msum;
        }
    }
    let mut r = vec![0.0; nat * spatial];
    for a in 0..nat {
        for c in 0..spatial {
            r[a * spatial + c] = x[a * spatial + c] - com[c];
        }
    }
    let mut inertia = vec![0.0; spatial * spatial];
    for a in 0..nat {
        for i in 0..spatial {
            for j in 0..spatial {
                inertia[i * spatial + j] += m_atom[a] * r[a * spatial + i] * r[a * spatial + j];
            }
        }
    }
    let mut tr = 0.0;
    for i in 0..spatial {
        tr += inertia[i * spatial + i];
    }
    for i in 0..spatial {
        inertia[i * spatial + i] = tr - inertia[i * spatial + i];
        for j in 0..spatial {
            if i != j {
                inertia[i * spatial + j] = -inertia[i * spatial + j];
            }
        }
    }
    let inertia = sym(&inertia, spatial);
    let (ieval, ivec) = linalg::eigh(&inertia, spatial)?;
    for value in &ieval {
        if !value.is_finite() {
            return Err(SiError::NonFiniteInertia);
        }
    }
    // `eigh` puts the moment about the line first.
    let first = usize::from(nat > 1 && molecule_is_linear(x, masses)?);
    let ngen = layout.trial_generators - first;
    let mut dirs = vec![0.0; d * ngen];
    let mut root = vec![0.0; nat];
    for a in 0..nat {
        let scale = m_atom[a].sqrt();
        if !scale.is_finite() || scale.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return Err(SiError::value("a molecular mass is not positive"));
        }
        root[a] = scale;
    }
    for k in 0..layout.translations {
        for a in 0..nat {
            dirs[(a * spatial + k) * ngen + k] = root[a];
        }
    }
    for k in first..layout.rotations_algebra {
        let mut axis = [0.0; CARTESIAN_BLOCK];
        for row in 0..spatial {
            let component = ivec[row * spatial + k];
            if !component.is_finite() {
                return Err(SiError::NonFiniteInertia);
            }
            axis[row] = component;
        }
        for a in 0..nat {
            let mut rr = [0.0; CARTESIAN_BLOCK];
            for c in 0..spatial {
                rr[c] = r[a * spatial + c];
            }
            let cx = cross(axis, rr);
            for c in 0..spatial {
                dirs[(a * spatial + c) * ngen + (layout.translations + k - first)] =
                    root[a] * cx[c];
            }
        }
    }
    let (q, rank) = orthonormal_span(&dirs, d, ngen)?;
    let (_body, counted) = classify_rigid_rank(d, layout.n_atoms, rank)?;
    if counted != rank {
        return Err(SiError::RigidRankMismatch {
            orbit_rank: rank,
            ts_rank: counted,
        });
    }
    let rotations = match rank.checked_sub(layout.translations) {
        Some(rotations) => rotations,
        None => {
            return Err(SiError::RigidRankMismatch {
                orbit_rank: rank,
                ts_rank: counted,
            })
        }
    };
    let skip = match spatial.checked_sub(rotations) {
        Some(skip) => skip,
        None => {
            return Err(SiError::runtime(
                "the rotational rank exceeds the spatial dimension",
            ))
        }
    };
    let mut log_i = 0.0;
    for v in ieval.iter().skip(skip) {
        if *v > 0.0 {
            log_i += v.abs().ln();
        }
    }
    if !log_i.is_finite() {
        return Err(SiError::NonFiniteInertia);
    }
    Ok((q, log_i, ieval))
}

/// The rotation, row-major, that lays `from` on `to` best. Both are about their
/// common centres.
pub(crate) fn best_rotation(from: &[f64], to: &[f64], masses: &[f64]) -> Result<[f64; 9], SiError> {
    let mut s = [[0.0; 3]; 3];
    for ((a, b), mass) in
        (from.chunks_exact(3).zip(to.chunks_exact(3))).zip(masses.iter().step_by(3).cycle())
    {
        for (row, a) in s.iter_mut().zip(a) {
            for (sum, b) in row.iter_mut().zip(b) {
                *sum += mass * a * b;
            }
        }
    }
    let [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = s;
    #[rustfmt::skip]
    let form = [
        xx + yy + zz, yz - zy,      zx - xz,      xy - yx,
        yz - zy,      xx - yy - zz, xy + yx,      zx + xz,
        zx - xz,      xy + yx,      yy - xx - zz, yz + zy,
        xy - yx,      zx + xz,      yz + zy,      zz - xx - yy,
    ];
    let (_, vectors) = linalg::eigh(&form, 4)?;
    let [w, x, y, z] = [0, 1, 2, 3].map(|row| vectors[4 * row + 3]);
    Ok([
        w * w + x * x - y * y - z * z,
        2.0 * (x * y - w * z),
        2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),
        w * w - x * x + y * y - z * z,
        2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),
        2.0 * (y * z + w * x),
        w * w - x * x - y * y + z * z,
    ])
}

pub fn eckart_basis(x: &[f64], masses: &[f64]) -> Result<(Vec<f64>, f64, Vec<f64>), SiError> {
    let d = x.len();
    let nat = d / 3;
    let mut m_atom = vec![0.0; nat];
    let mut msum = 0.0;
    for a in 0..nat {
        m_atom[a] = masses[a * 3];
        msum += m_atom[a];
    }
    let mut com = [0.0; 3];
    for a in 0..nat {
        for c in 0..3 {
            com[c] += m_atom[a] * x[a * 3 + c];
        }
    }
    for c in 0..3 {
        com[c] /= msum;
    }
    let mut r = vec![0.0; nat * 3];
    for a in 0..nat {
        for c in 0..3 {
            r[a * 3 + c] = x[a * 3 + c] - com[c];
        }
    }
    let inertia = principal_inertia(x, masses)?;
    let kept = present_moments(&inertia, molecule_is_linear(x, masses)?);
    // Three kept moments use the historical column order: translation k
    // beside the rotation about principal axis k.
    let width = 3 + kept.len();
    let mut dirs = vec![0.0; d * width];
    let mut root = vec![0.0; nat];
    for a in 0..nat {
        root[a] = m_atom[a].sqrt();
    }
    for k in 0..3 {
        for a in 0..nat {
            dirs[(a * 3 + k) * width + k] = root[a];
        }
    }
    for (slot, k) in kept.iter().enumerate() {
        let axis = inertia.axes[*k];
        let column = 3 + if kept.len() == 3 { *k } else { slot };
        for a in 0..nat {
            let rr = [r[a * 3], r[a * 3 + 1], r[a * 3 + 2]];
            let cx = cross(axis, rr);
            for c in 0..3 {
                dirs[(a * 3 + c) * width + column] = root[a] * cx[c];
            }
        }
    }
    let (q, rank) = orthonormal_span(&dirs, d, width)?;
    // `present_moments` already left out the rotation that a linear molecule
    // does not have. A further loss is the SVD cutoff `σ_max · max(m, n) · ε`
    // eating a column, which a huge coordinate scale does to the
    // translations. That is a refusal, not a linear molecule.
    if rank != width {
        return Err(SiError::value(
            "the Eckart columns are not separated from the rounding cutoff",
        ));
    }
    let mut log_i = 0.0;
    for index in &kept {
        log_i += inertia.moments[*index].abs().ln();
    }
    Ok((q, log_i, inertia.moments))
}

pub struct TsTerms {
    pub log_det_i: f64,
    pub log_2sinh: f64,
    pub unstable: f64,
    pub n_external: usize,
}

pub fn ts_terms(
    x_ts: &[f64],
    h_ts: &[f64],
    masses: &[f64],
    beta: f64,
    motion: ExternalMotion,
) -> Result<TsTerms, SiError> {
    let d = masses.len();
    let (q, log_i, _) = projection_basis(x_ts, masses, motion)?;
    let rank = if q.is_empty() { 0 } else { q.len() / d };
    let mut hw = vec![0.0; d * d];
    for i in 0..d {
        let ii = 1.0 / masses[i].sqrt();
        for j in 0..d {
            hw[i * d + j] = ii * h_ts[i * d + j] / masses[j].sqrt();
        }
    }
    if rank > 0 {
        let mut qq = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                let mut s = 0.0;
                for t in 0..rank {
                    s += q[i * rank + t] * q[j * rank + t];
                }
                qq[i * d + j] = s;
            }
        }
        let mut p = linalg::eye(d);
        for i in 0..d * d {
            p[i] -= qq[i];
        }
        let hp = matmul(&p, &hw, d, d, d);
        hw = matmul(&hp, &p, d, d, d);
    }
    let hw = sym(&hw, d);
    let ev = linalg::eigvalsh(&hw, d)?;
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&i, &j| {
        ev[i]
            .abs()
            .partial_cmp(&ev[j].abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut vib: Vec<f64> = order.into_iter().skip(rank).map(|i| ev[i]).collect();
    vib.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let unstable = vib.first().copied().unwrap_or(0.0);
    let mut log_2sinh = 0.0;
    for w in vib.iter().skip(1) {
        let freq = w.abs().sqrt();
        log_2sinh += log_two_sinh(0.5 * beta * freq)?;
    }
    Ok(TsTerms {
        log_det_i: log_i,
        log_2sinh,
        unstable,
        n_external: rank,
    })
}

fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0; m * n];
    for i in 0..m {
        for t in 0..k {
            let aik = a[i * k + t];
            if aik == 0.0 {
                continue;
            }
            for j in 0..n {
                c[i * n + j] += aik * b[t * n + j];
            }
        }
    }
    c
}

/// Principal axes whose moments clear [`moment_floor`], largest first.
///
/// The floor is the one of [`principal_inertia`], including a laboratory offset.
pub fn principal_axes(
    frame: &[f64],
    m_atom: &[f64],
    keep: usize,
) -> Result<Vec<[f64; 3]>, SiError> {
    if keep == 0 {
        return Ok(Vec::new());
    }
    let mut masses = Vec::with_capacity(frame.len());
    for &mass in m_atom {
        masses.extend_from_slice(&[mass, mass, mass]);
    }
    let inertia = principal_inertia(frame, &masses)?;
    let mut order: Vec<usize> = (0..inertia.moments.len())
        .filter(|&mode| inertia.moments[mode] > inertia.floor)
        .collect();
    order.sort_by(|&left, &right| inertia.moments[right].total_cmp(&inertia.moments[left]));
    if order.len() < keep {
        return Err(SiError::runtime(
            "the inertia rank is below the rotation count",
        ));
    }
    let mut axes = Vec::with_capacity(keep);
    for mode in order.into_iter().take(keep) {
        let mut axis = inertia.axes[mode];
        let mut sign = 1.0;
        for component in axis {
            if component != 0.0 {
                if component < 0.0 {
                    sign = -1.0;
                }
                break;
            }
        }
        for component in &mut axis {
            *component *= sign;
        }
        axes.push(axis);
    }
    Ok(axes)
}

/// Inertia tensor of one Cartesian frame. `m_atom` has one mass per atom.
pub fn inertia_tensor(frame: &[f64], m_atom: &[f64]) -> [f64; 9] {
    let nat = m_atom.len();
    let mut msum = 0.0;
    let mut com = [0.0; 3];
    if nat == 1 {
        com.copy_from_slice(&frame[..3]);
    } else {
        for a in 0..nat {
            msum += m_atom[a];
            for c in 0..3 {
                com[c] += m_atom[a] * frame[a * 3 + c];
            }
        }
        for c in 0..3 {
            com[c] /= msum;
        }
    }
    let mut raw = [0.0; 9];
    for a in 0..nat {
        for i in 0..3 {
            let ri = frame[a * 3 + i] - com[i];
            for j in 0..3 {
                let rj = frame[a * 3 + j] - com[j];
                raw[i * 3 + j] += m_atom[a] * ri * rj;
            }
        }
    }
    let tr = raw[0] + raw[4] + raw[8];
    let mut out = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            out[i * 3 + j] = if i == j {
                tr - raw[i * 3 + j]
            } else {
                -raw[i * 3 + j]
            };
        }
    }
    out
}

/// `ln|det|` of the inertia tensor averaged over the `nq` Cartesian frames of
/// `path`. `masses` has one entry per coordinate. A linear molecule has no
/// moment about its axis, and its two others stand for the determinant.
pub(crate) fn log_mean_inertia(
    path: &[f64],
    nq: usize,
    masses: &[f64],
    linear: bool,
) -> Result<f64, SiError> {
    let d = masses.len();
    if d == 0 || nq == 0 || path.len() != nq * d {
        return Err(SiError::value("rotational path"));
    }
    let m_atom: Vec<f64> = (0..d / 3).map(|a| masses[a * 3]).collect();
    let mut mean = [0.0; 9];
    for frame in path.chunks_exact(d) {
        for (sum, entry) in mean.iter_mut().zip(inertia_tensor(frame, &m_atom)) {
            *sum += entry;
        }
    }
    for entry in &mut mean {
        *entry /= nq as f64;
    }
    if !linear {
        return log_abs_det3(&mean);
    }
    let (moments, _) = crate::linalg::eigh(&mean, 3)?;
    let log_i: f64 = moments[1..].iter().map(|moment| moment.ln()).sum();
    if log_i.is_finite() {
        Ok(log_i)
    } else {
        Err(SiError::SingularInertia)
    }
}

fn unique_fold_count(nq: usize) -> usize {
    nq / 2 + 1
}

fn scatter_fold(unique: &[f64], nq: usize, tail: usize) -> Vec<f64> {
    let half = nq / 2;
    let mut full = vec![0.0; nq * tail];
    let n_unique = half + 1;
    full[..n_unique * tail].copy_from_slice(&unique[..n_unique * tail]);
    if half > 1 {
        // full[half+1 + t] = unique[half-1 - t]
        for t in 0..(half - 1) {
            let src = half - 1 - t;
            let dst = half + 1 + t;
            full[dst * tail..(dst + 1) * tail]
                .copy_from_slice(&unique[src * tail..(src + 1) * tail]);
        }
    }
    full
}

/// Mass-weighted Hessian samples on a uniform grid, folded by the cosine symmetry.
pub fn fluctuation_samples<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    pes: &mut P,
    counter: &mut CallCounter,
    nq: usize,
) -> Result<(Vec<f64>, Vec<f64>), crate::error::SiError> {
    let _ = counter;
    let d = masses.len();
    let tau: Vec<f64> = (0..nq).map(|i| i as f64 * beta / nq as f64).collect();
    let x = cosine_path(coeff, k_count, d, beta, &tau);
    let h_u = unique_hessians(coeff, k_count, beta, d, pes, nq)?;
    Ok((mass_weighted_full(&h_u, nq, masses), x))
}

/// Mass-weighted Hessian samples at caller-chosen imaginary times.
///
/// Each column is one [`Pes::product`], as in [`fluctuation_samples`]. The
/// surface is not differenced, and the cosine symmetry is not folded: a time
/// that is not on the uniform grid is evaluated where the caller put it.
/// A non-finite coefficient, period, mass, time, product, or sample is refused.
/// A time outside `[0, β]`, an empty list, and a repeated time are refused.
/// The requested time is not replaced by its partner.
pub fn fluctuation_samples_at<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    pes: &mut P,
    counter: &mut CallCounter,
    tau: &[f64],
) -> Result<Vec<f64>, SiError> {
    let _ = counter;
    let d = masses.len();
    if d == 0 {
        return Err(SiError::value("a fluctuation sample needs a coordinate"));
    }
    coefficient_shape(coeff, k_count, d)?;
    if !beta.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("the imaginary-time period"),
        });
    }
    if beta <= 0.0 {
        return Err(SiError::value("the imaginary-time period is not positive"));
    }
    for mass in masses {
        if !mass.is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("a fluctuation mass"),
            });
        }
        if *mass <= 0.0 {
            return Err(SiError::value("a fluctuation mass is not positive"));
        }
    }
    refuse_non_finite(coeff, "a cosine coefficient")?;
    imaginary_times(tau, beta)?;
    let x = cosine_path(coeff, k_count, d, beta, tau);
    refuse_non_finite(&x, "a cosine path")?;
    let n = tau.len();
    let mut cartesian = vec![0.0; n * d * d];
    pes.expect_products(&mut axes_along(&x, d));
    for column in 0..d {
        let mut direction = vec![0.0; d];
        direction[column] = 1.0;
        for node in 0..n {
            let geometry = &x[node * d..(node + 1) * d];
            let image = pes.product(geometry, &direction)?;
            if image.len() != d {
                return Err(SiError::value(
                    "a Hessian product does not match the coordinate count",
                ));
            }
            refuse_non_finite(&image, "a Hessian product")?;
            for row in 0..d {
                cartesian[(node * d + row) * d + column] = image[row];
            }
        }
    }
    for node in 0..n {
        for row in 0..d {
            for column in (row + 1)..d {
                let above = (node * d + row) * d + column;
                let below = (node * d + column) * d + row;
                let mean = 0.5 * (cartesian[above] + cartesian[below]);
                if !mean.is_finite() {
                    return Err(SiError::NonFinite {
                        quantity: std::borrow::Cow::Borrowed("a symmetrised Hessian entry"),
                    });
                }
                cartesian[above] = mean;
                cartesian[below] = mean;
            }
        }
    }
    let mut inv = Vec::with_capacity(d);
    for mass in masses {
        let factor = 1.0 / mass.sqrt();
        if !factor.is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("a mass weight"),
            });
        }
        inv.push(factor);
    }
    let mut weighted = vec![0.0; n * d * d];
    for node in 0..n {
        for a in 0..d {
            for b in 0..d {
                let value = inv[a] * cartesian[(node * d + a) * d + b] * inv[b];
                if !value.is_finite() {
                    return Err(SiError::NonFinite {
                        quantity: std::borrow::Cow::Borrowed("a fluctuation sample"),
                    });
                }
                weighted[(node * d + a) * d + b] = value;
            }
        }
    }
    Ok(weighted)
}

/// Symmetrised Cartesian Hessians at the `n/2 + 1` distinct nodes of an
/// `n`-point uniform grid on the cosine orbit, one curvature product per
/// column. The surface is not differenced.
pub fn unique_hessians<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    d: usize,
    pes: &mut P,
    n: usize,
) -> Result<Vec<f64>, crate::error::SiError> {
    let nodes: Vec<usize> = (0..unique_fold_count(n)).collect();
    hessians_at_nodes(coeff, k_count, beta, d, pes, n, &nodes)
}

/// Symmetrised Cartesian Hessians at the listed nodes `j` (time `jβ/n`) of an
/// `n`-point uniform grid on the cosine orbit, in the order listed.
pub fn hessians_at_nodes<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    d: usize,
    pes: &mut P,
    n: usize,
    nodes: &[usize],
) -> Result<Vec<f64>, crate::error::SiError> {
    let tau: Vec<f64> = nodes.iter().map(|&i| i as f64 * beta / n as f64).collect();
    let uniq = cosine_path(coeff, k_count, d, beta, &tau);
    let n_u = tau.len();
    let mut h_u = vec![0.0; n_u * d * d];
    pes.expect_products(&mut axes_along(&uniq, d));
    for column in 0..d {
        for bead in 0..n_u {
            let geometry = &uniq[bead * d..(bead + 1) * d];
            let mut direction = vec![0.0; d];
            direction[column] = 1.0;
            let image = pes.product(geometry, &direction)?;
            for row in 0..d {
                h_u[(bead * d + row) * d + column] = image[row];
            }
        }
    }
    for bead in 0..n_u {
        for row in 0..d {
            for column in (row + 1)..d {
                let i = (bead * d + row) * d + column;
                let j = (bead * d + column) * d + row;
                let mean = 0.5 * (h_u[i] + h_u[j]);
                h_u[i] = mean;
                h_u[j] = mean;
            }
        }
    }
    Ok(h_u)
}

/// Unfold distinct-node Hessians of an `nq`-point grid and weight them by
/// the inverse square roots of the masses.
pub fn mass_weighted_full(h_u: &[f64], nq: usize, masses: &[f64]) -> Vec<f64> {
    let d = masses.len();
    let h = scatter_fold(h_u, nq, d * d);
    let mut w = vec![0.0; nq * d * d];
    let inv: Vec<f64> = masses.iter().map(|m| 1.0 / m.sqrt()).collect();
    for t in 0..nq {
        for a in 0..d {
            for b in 0..d {
                w[(t * d + a) * d + b] = inv[a] * h[(t * d + a) * d + b] * inv[b];
            }
        }
    }
    w
}

/// Values of even, `β`-periodic functions at the `nq/2 + 1` distinct nodes of
/// an `nq`-point grid, from their values at the `n/2 + 1` distinct nodes of
/// an `n`-point grid (`n` even, `n <= nq`), by the trigonometric interpolant
/// through the coarse samples: the cosine series up to mode `n/2`, with the
/// Nyquist mode halved. Each sample carries `tail` functions.
pub fn interpolate_even_samples(coarse: &[f64], n: usize, nq: usize, tail: usize) -> Vec<f64> {
    let half = n / 2;
    let modes = half + 1;
    let mut a = vec![0.0; modes * tail];
    for l in 0..modes {
        for j in 0..=half {
            let weight = if j == 0 || j == half { 1.0 } else { 2.0 };
            let c = weight * (2.0 * PI * (l * j) as f64 / n as f64).cos() / n as f64;
            for f in 0..tail {
                a[l * tail + f] += c * coarse[j * tail + f];
            }
        }
    }
    let fine = unique_fold_count(nq);
    let mut out = vec![0.0; fine * tail];
    for t in 0..fine {
        let phase = 2.0 * PI * t as f64 / nq as f64;
        for l in 0..modes {
            let weight = if l == 0 || l == half { 1.0 } else { 2.0 };
            let c = weight * (phase * l as f64).cos();
            for f in 0..tail {
                out[t * tail + f] += c * a[l * tail + f];
            }
        }
    }
    out
}

#[cfg(test)]
mod even_interpolation {
    use super::{interpolate_even_samples, PI};

    #[test]
    fn a_band_limited_even_function_is_reproduced_on_the_fine_grid() {
        // Modes up to n/2 - 1 are exact; f carries modes 0..3 and n = 8.
        let f = |phase: f64| {
            0.7 + 1.3 * phase.cos() - 0.4 * (2.0 * phase).cos() + 0.25 * (3.0 * phase).cos()
        };
        let (n, nq) = (8usize, 64usize);
        let coarse: Vec<f64> = (0..=n / 2)
            .map(|j| f(2.0 * PI * j as f64 / n as f64))
            .collect();
        let fine = interpolate_even_samples(&coarse, n, nq, 1);
        for (t, value) in fine.iter().enumerate() {
            let exact = f(2.0 * PI * t as f64 / nq as f64);
            assert!(
                (value - exact).abs() < 1e-13,
                "node {t}: {value} against {exact}"
            );
        }
    }

    #[test]
    fn the_coarse_nodes_are_kept() {
        let coarse = [3.0, -1.0, 2.0, 0.5, 4.0];
        let fine = interpolate_even_samples(&coarse, 8, 32, 1);
        for (j, value) in coarse.iter().enumerate() {
            assert!((fine[4 * j] - value).abs() < 1e-13);
        }
    }
}

pub fn log_abs_det3(a: &[f64; 9]) -> Result<f64, SiError> {
    if a.iter().any(|value| !value.is_finite()) {
        return Err(SiError::NonFiniteInertia);
    }
    let det = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6])
        + a[2] * (a[3] * a[7] - a[4] * a[6]);
    if !det.is_finite() {
        return Err(SiError::NonFiniteInertia);
    }
    if det == 0.0 || det.is_subnormal() {
        return Err(SiError::SingularDeterminant { factor: det });
    }
    let log_det = det.abs().ln();
    if !log_det.is_finite() {
        return Err(SiError::SingularDeterminant { factor: det });
    }
    Ok(log_det)
}

#[cfg(test)]
mod zero_mode_phase {
    use super::{kinetic_integrals, log_abs_det3, log_two_sinh, thermal_phase, PI};

    /// Thermal κ from the path-integral measure, the free ring, and the
    /// zero-mode Jacobian. Every 2π is accounted for. The bare
    /// Callan–Coleman factor is not the rate: `kT/h` puts one back.
    #[test]
    fn an_infinite_kinetic_weight_is_not_a_thermal_phase() {
        let err = thermal_phase(f64::INFINITY).expect_err("infinite kinetic weight");
        assert!(
            matches!(
                err,
                crate::error::SiError::Runtime(ref payload)
                    if payload == "the orbit has no kinetic weight"
            ),
            "{err}"
        );
    }

    #[test]
    fn a_finite_kinetic_weight_near_overflow_keeps_a_finite_thermal_phase() {
        // ½(ln(2π) + ln B). The product 2πB is infinite for both of these.
        let huge = thermal_phase(1.0e308).expect("finite 1e308");
        assert!((huge - 355.5170428542877).abs() < 1.0e-9, "{huge}");
        let max = thermal_phase(f64::MAX).expect("finite max");
        assert!((max - 355.81029497989664).abs() < 1.0e-9, "{max}");
    }

    #[test]
    fn a_vanished_inertia_determinant_is_not_a_log_rate() {
        let err = log_abs_det3(&[0.0; 9]).expect_err("singular inertia");
        assert!(
            matches!(err, crate::error::SiError::SingularDeterminant { factor } if factor == 0.0),
            "{err}"
        );
    }

    #[test]
    fn thermal_rate_keeps_half_ln_two_pi_b() {
        let beta = 2.0;
        let amplitude = 0.3;
        let mut coeff = vec![0.0; 2];
        coeff[1] = amplitude;
        let (_, b_int) = kinetic_integrals(&coeff, 2, 1, beta, &[1.0]);
        // x = a cos(2π τ / β), mass 1.
        // dx/dτ = −a (2π/β) sin(2π τ / β)
        // B = ∫_0^β (dx/dτ)² dτ = a² (2π/β)² (β/2) = a² 2 π² / β.
        let kinetic = amplitude * amplitude * 2.0 * PI * PI / beta;
        let kinetic_ops = 14.0;
        let kinetic_bar = kinetic_ops * f64::EPSILON * kinetic.abs();
        assert!(
            (b_int - kinetic).abs() <= kinetic_bar,
            "B {b_int} analytic {kinetic} bar {kinetic_bar}"
        );

        // Gaussian measure on a mode coefficient: ∫ dc/√(2π) exp(−λ c²/2) = λ^{−1/2}.
        // The 2π in that measure is the same for the instanton and the free ring,
        // so a ratio of eigenvalue products does not contain it.
        // Time shift: c = δτ √B, so dc/√(2π) = √(B / 2π) dτ.
        let callan = 0.5 * (b_int / (2.0 * PI)).ln();
        // Eyring reference at ℏ = 1: kT/h = 1/(2π β), so ln(kT/h) = −ln(2π) − ln(β).
        // The ln(2π) stays in κ. The ln β does not: the bead spring product
        // cancels the free eigenvalues' powers of N/β, and the continuum
        // raw is −ln(2 sinh(βω/2)), whose β is the sinh argument.
        let eyring = (2.0 * PI).ln();
        let net = callan + eyring;
        let production = thermal_phase(b_int).expect("positive kinetic weight");
        // callan: quotient, log, half. eyring: product, log. net: one add.
        // production: product, product, log, half.
        let ops = 9.0;
        let bar = ops * f64::EPSILON * eyring.abs();
        assert!(
            (net - production).abs() <= bar,
            "κ uses ½ ln(2π B): callan {callan} plus ln(2π) is {net}, production {production}, bar {bar}"
        );

        // Free-ring frequencies ν_n = 2π n / β. The product
        // ∏_{n=1}^∞ (ν_n² + ω²) / ν_n² = sinh(a)/a, a = β ω / 2,
        // is the identity the Matsubara ratio evaluates. The 2π in ν_n
        // is the same π as in sinh(π z)/(π z) after z = a/π.
        let omega = 0.5;
        let a = 0.5 * beta * omega;
        let closed = (a.sinh() / a).ln();
        let mut partial = 0.0;
        let mut n = 1.0;
        let mut terms = 0.0;
        loop {
            let nu = 2.0 * PI * n / beta;
            let ratio = (nu * nu + omega * omega) / (nu * nu);
            partial += ratio.ln();
            terms += 1.0;
            let tail = (beta * omega / (2.0 * PI)).powi(2) / n;
            let round = terms * f64::EPSILON * (1.0 + partial.abs());
            if tail <= round {
                let bound = round + tail;
                assert!(
                    (partial - closed).abs() <= bound,
                    "Matsubara product {partial} sinh {closed} bound {bound}"
                );
                break;
            }
            n += 1.0;
        }
    }

    /// The 100 K bead limit is ln κ = ln(κ_∞) from the recorded extrapolation.
    /// A phase short by ln(2π) would miss that limit by far more than its bar.
    #[test]
    fn log_two_sinh_matches_the_small_argument_and_stays_finite() {
        let x = 0.5_f64;
        let direct = (2.0 * x.sinh()).ln();
        let stable = log_two_sinh(x).expect("moderate argument");
        let gap = (direct - stable).abs();
        // Two library evaluations of sinh / expm1 / ln, plus the arithmetic.
        let ops = 16.0_f64;
        let bar = ops * f64::EPSILON * direct.abs();
        assert!(gap <= bar, "ln(2 sinh) gap {gap} bar {bar}");
        let large_argument = 40.0_f64;
        let large = log_two_sinh(large_argument).expect("large argument");
        let miss = (large - large_argument).abs();
        let large_bar = f64::EPSILON * large_argument;
        assert!(
            miss <= large_bar,
            "large ln(2 sinh) left the argument by {miss}"
        );
    }

    #[test]
    fn bead_limit_at_100_k_resolves_the_two_pi() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("testdata/cbe_curve_inf.json");
        let text = std::fs::read_to_string(&path).expect("cbe curve");
        let marker = "\"T\": 100.0";
        let at = text.find(marker).expect("100 K point");
        let window = &text[at..];
        let kappa = field(window, "kappa_inf");
        let low = field(window, "kappa_low");
        let high = field(window, "kappa_high");
        let limit = kappa.ln();
        let half = 0.5 * (high.ln() - low.ln());
        // ln(κ_∞) is one logarithm. Its rounding is one operation times
        // eps times the value. The published half-width sits far above that.
        let round = f64::EPSILON * limit.abs();
        assert!(
            half > round,
            "bead-limit half-width {half} round {round} limit {limit}"
        );
        let miss = (2.0 * PI).ln();
        assert!(
            miss > half + half,
            "the 100 K bead limit is {limit}; dropping ln(2π) moves it by {miss}, outside the half-width {half}"
        );
    }

    fn field(window: &str, name: &str) -> f64 {
        let key = format!("\"{name}\":");
        let start = window.find(&key).expect(name) + key.len();
        let rest = window[start..].trim_start();
        let end = rest
            .find(|c: char| c == ',' || c == '\n' || c == '}')
            .expect("value");
        rest[..end].trim().parse().expect(name)
    }
}

#[cfg(test)]
mod rigid_count {
    use super::{
        cartesian_atoms, cell_motion, eckart_basis, molecule_is_linear, moment_floor,
        present_moments, principal_axes, principal_inertia, projection_basis, rigid_modes,
        rotation_axes, ExternalMotion, PrincipalInertia,
    };
    use crate::error::SiError;

    fn refused<T>(result: Result<T, SiError>, text: &str) -> bool {
        matches!(result, Err(error) if error.to_string().contains(text))
    }

    /// Each operand of the moment and inertia refusals, alone with every
    /// other input valid.
    #[test]
    fn moment_and_inertia_refusals_hold_for_each_operand_alone() {
        let moment = "a principal moment is not finite";
        assert!(refused(
            moment_floor(&[f64::NAN, 2.0, 3.0], 1.0, 1.0),
            moment
        ));
        assert!(refused(
            moment_floor(&[f64::INFINITY, 2.0, 3.0], 1.0, 1.0),
            moment
        ));
        assert!(refused(
            moment_floor(&[1.0, 2.0, 3.0], f64::INFINITY, 0.0),
            moment
        ));
        assert!(refused(
            moment_floor(&[1.0, 2.0, 3.0], f64::NAN, 0.0),
            moment
        ));
        assert!(refused(
            moment_floor(&[1.0, 2.0, 3.0], 1.0, f64::INFINITY),
            moment
        ));
        assert!(refused(moment_floor(&[1.0, 2.0, 3.0], -1.0, 0.0), moment));
        assert!(refused(moment_floor(&[1.0, 2.0, 3.0], 1.0, -1.0), moment));
        let spectral = 14.0_f64.sqrt() * 3.0 * f64::EPSILON;
        assert_eq!(
            moment_floor(&[1.0, 2.0, 3.0], 0.0, 1.0).ok(),
            Some(spectral)
        );
        assert_eq!(
            moment_floor(&[1.0, 2.0, 3.0], 1.0, 0.0).ok(),
            Some(spectral)
        );

        let x = [-10.0, -2.0, -0.5, -14.0, -5.0, -0.5, -10.0, -8.0, -0.5];
        let masses = [2.0, 2.0, 2.0, 5.0, 5.0, 5.0, 3.0, 3.0, 3.0];
        assert!(principal_inertia(&x, &masses).is_ok());
        let geometry = "a molecular geometry is not finite";
        let mut bad_x = x;
        bad_x[4] = f64::NAN;
        assert!(refused(principal_inertia(&bad_x, &masses), geometry));
        let mut bad_masses = masses;
        bad_masses[1] = f64::NAN;
        assert!(refused(principal_inertia(&x, &bad_masses), geometry));
        let negative = masses.map(|m| -m);
        assert!(refused(principal_inertia(&x, &negative), moment));
        assert!(refused(principal_inertia(&x, &[0.0; 9]), moment));
    }

    #[test]
    fn a_linear_molecule_has_no_rotation_about_its_line() {
        let at_floor = PrincipalInertia {
            moments: vec![1.0, 2.0, 3.0],
            axes: Vec::new(),
            floor: 1.0,
        };
        assert_eq!(present_moments(&at_floor, true), vec![1, 2]);
        assert_eq!(present_moments(&at_floor, false), vec![0, 1, 2]);
    }

    #[test]
    fn the_count_follows_the_frame() {
        let none = rigid_modes(ExternalMotion::None, 6);
        assert_eq!(none.count(), 0);
        let atom = rigid_modes(ExternalMotion::Molecule { linear: false }, 1);
        assert_eq!((atom.translations, atom.rotations), (3, 0));
        let diatomic = rigid_modes(ExternalMotion::Molecule { linear: false }, 2);
        assert_eq!((diatomic.translations, diatomic.rotations), (3, 2));
        let linear = rigid_modes(ExternalMotion::Molecule { linear: true }, 4);
        assert_eq!((linear.translations, linear.rotations), (3, 2));
        let bent = rigid_modes(ExternalMotion::Molecule { linear: false }, 4);
        assert_eq!((bent.translations, bent.rotations), (3, 3));
        let cell = rigid_modes(ExternalMotion::Periodic, 4);
        assert_eq!((cell.translations, cell.rotations), (3, 0));
        assert_eq!(bent.with_phase(), 1 + bent.count());
    }

    /// A coordinate count divisible by three is not a molecule. The empty
    /// basis is what the saddle term keeps for that surface.
    #[test]
    fn a_multiple_of_three_without_a_molecule_has_no_rigid_basis() {
        for d in [3usize, 6] {
            let x = vec![0.0; d];
            let masses = vec![1.0; d];
            let (q, _, _) = projection_basis(&x, &masses, ExternalMotion::None).expect("basis");
            assert!(q.is_empty(), "d={d}");
            assert!(cartesian_atoms(d).is_some());
        }
    }

    #[test]
    fn a_collinear_triatomic_loses_the_vanished_rotation() {
        let mut x = vec![0.0; 9];
        x[3] = 1.0;
        x[6] = 2.0;
        let masses = vec![1.0; 9];
        assert!(molecule_is_linear(&x, &masses).expect("class"));
        let (q, _, _) = eckart_basis(&x, &masses).expect("eckart");
        let rank = q.len() / x.len();
        let expected = rigid_modes(ExternalMotion::Molecule { linear: true }, 3).count();
        assert_eq!(rank, expected);
    }

    /// The linear flag is the Eckart rank, so the two cannot disagree.
    #[test]
    fn linearity_and_eckart_rank_share_the_moment_floor() {
        let masses = vec![1.0; 9];
        for delta in [0.0, 1e-12, 1e-9, 1e-8, 1e-6, 1e-2] {
            let mut x = vec![0.0; 9];
            x[0] = 0.0;
            x[3] = 1.0;
            x[4] = delta;
            x[6] = 2.0;
            let linear = molecule_is_linear(&x, &masses).expect("class");
            let (q, _, _) = eckart_basis(&x, &masses).expect("eckart");
            let rank = q.len() / x.len();
            let want = rigid_modes(ExternalMotion::Molecule { linear }, 3).count();
            assert_eq!(rank, want, "delta {delta} linear {linear} rank {rank}");
        }
    }

    /// Exactly collinear frames stay linear, and the Eckart rank stays the
    /// linear count, when the molecule sits far from the origin.
    #[test]
    fn shifted_collinear_frames_match_the_eckart_rank() {
        fn draw(state: &mut u64) -> f64 {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let value = (*state >> 11) as f64 / ((1u64 << 53) as f64);
            value * 2.0 - 1.0
        }
        fn direction(state: &mut u64) -> [f64; 3] {
            loop {
                let raw = [draw(state), draw(state), draw(state)];
                let norm = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
                if norm > 0.1 {
                    return [raw[0] / norm, raw[1] / norm, raw[2] / norm];
                }
            }
        }
        let mut state = 0x00d1_5ea5_u64;
        let offsets = [0.0, 10.0, 1.0e3, 1.0e5];
        for atoms in 3..=6 {
            let expect = rigid_modes(ExternalMotion::Molecule { linear: true }, atoms).count();
            for _trial in 0..24 {
                let axis = direction(&mut state);
                let shift_axis = direction(&mut state);
                let mut masses = vec![0.0; atoms * 3];
                let mut stations = vec![0.0; atoms];
                for atom in 0..atoms {
                    let mass = 1.0 + (draw(&mut state) + 1.0) * 0.5 * 239.0;
                    masses[atom * 3] = mass;
                    masses[atom * 3 + 1] = mass;
                    masses[atom * 3 + 2] = mass;
                    let along = 12.0 * (atom as f64) / ((atoms - 1) as f64);
                    stations[atom] = along + draw(&mut state) * 0.05;
                }
                for offset in offsets {
                    let mut geometry = vec![0.0; atoms * 3];
                    for atom in 0..atoms {
                        for component in 0..3 {
                            geometry[atom * 3 + component] =
                                offset * shift_axis[component] + stations[atom] * axis[component];
                        }
                    }
                    let linear = molecule_is_linear(&geometry, &masses).expect("class");
                    let (q, _, _) = eckart_basis(&geometry, &masses).expect("eckart");
                    let rank = q.len() / geometry.len();
                    assert!(
                        linear,
                        "atoms {atoms} offset {offset} axis {axis:?} classified nonlinear"
                    );
                    assert_eq!(rank, expect, "atoms {atoms} offset {offset} rank {rank}");
                }
            }
        }
    }

    #[test]
    fn a_fixed_environment_is_not_periodic() {
        assert_eq!(cell_motion(8, 3).expect("anchored"), ExternalMotion::None);
        assert_eq!(cell_motion(4, 0).expect("frozen"), ExternalMotion::None);
        assert_eq!(cell_motion(0, 0).expect("empty"), ExternalMotion::None);
        assert_eq!(cell_motion(5, 5).expect("mobile"), ExternalMotion::Periodic);
        assert!(cell_motion(2, 3).is_err());
    }

    /// A transverse kink of 1e-6 on a bond of length 1, placed at laboratory
    /// 1e8, is below [`moment_floor`]. The linear classification, the Eckart
    /// rank, and the principal-axis count all drop that moment.
    #[test]
    fn a_far_transverse_kink_shares_the_moment_floor() {
        let masses = vec![1.0; 9];
        let frame = vec![
            1.0e8,
            0.0,
            0.0,
            1.0e8 + 1.0,
            1.0e-6,
            0.0,
            1.0e8 + 2.0,
            0.0,
            0.0,
        ];
        let linear = molecule_is_linear(&frame, &masses).expect("class");
        assert!(linear, "the far kink is classified as linear");
        let (q, _, _) = eckart_basis(&frame, &masses).expect("eckart");
        let rank = q.len() / frame.len();
        let want = rigid_modes(ExternalMotion::Molecule { linear: true }, 3).count();
        assert_eq!(rank, want);
        let axes = principal_axes(&frame, &[1.0, 1.0, 1.0], 2).expect("two axes");
        assert_eq!(axes.len(), 2);
        let err = principal_axes(&frame, &[1.0, 1.0, 1.0], 3)
            .expect_err("the third moment is below the floor");
        match err {
            SiError::Runtime(message) => {
                assert_eq!(message, "the inertia rank is below the rotation count");
            }
            other => panic!("expected SiError::Runtime, got {other:?}"),
        }
    }

    /// A diatomic at laboratory 1e12. The bond moment is `μ r²`. The third
    /// moment is the null direction, and the laboratory offset puts it under
    /// [`moment_floor`]. Asking for three axes is the rank refusal.
    #[test]
    fn a_shifted_diatomic_null_moment_stays_under_the_shared_floor() {
        let frame = [
            1.0e12,
            -3.0e11,
            2.0e10,
            1.0e12 + 0.4,
            -3.0e11 + 0.2,
            2.0e10 - 0.1,
        ];
        let masses = [1.0, 1.0, 1.0, 2.0, 2.0, 2.0];
        let inertia = principal_inertia(&frame, &masses).expect("inertia");
        let mut moments = inertia.moments.clone();
        moments.sort_by(|left, right| left.total_cmp(right));
        // The last digits of these coordinates are 1e-4.
        assert!((0.0..1e-12).contains(&moments[0]), "{moments:?}");
        for moment in &moments[1..] {
            assert!((moment - 0.14001609).abs() < 1e-7, "{moments:?}");
        }
        assert!(
            (inertia.floor - 0.00049475675).abs() < 1e-9,
            "{}",
            inertia.floor
        );
        assert_eq!(
            moments
                .iter()
                .filter(|moment| **moment > inertia.floor)
                .count(),
            2
        );
        let err = principal_axes(&frame, &[1.0, 2.0], 3)
            .expect_err("the null moment is below the shared floor");
        match err {
            SiError::Runtime(message) => {
                assert_eq!(message, "the inertia rank is below the rotation count");
            }
            other => panic!("expected SiError::Runtime, got {other:?}"),
        }
        let axes = principal_axes(&frame, &[1.0, 2.0], 2).expect("two axes");
        assert_eq!(axes.len(), 2);
        let bond = [0.4_f64, 0.2, -0.1];
        let norm = (bond[0] * bond[0] + bond[1] * bond[1] + bond[2] * bond[2]).sqrt();
        for axis in &axes {
            let along = (axis[0] * bond[0] + axis[1] * bond[1] + axis[2] * bond[2]).abs() / norm;
            assert!(
                along < 1.0e-4,
                "axis {axis:?} follows the bond, which is the null direction"
            );
        }
    }

    #[test]
    fn two_rotations_follow_the_nonzero_principal_axes() {
        let masses = vec![1.0; 6];
        let orientations: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.3, -0.7, 0.4]];
        for bond in orientations {
            let norm = (bond[0] * bond[0] + bond[1] * bond[1] + bond[2] * bond[2]).sqrt();
            let mut geometry = vec![0.0; 6];
            geometry[3] = bond[0];
            geometry[4] = bond[1];
            geometry[5] = bond[2];
            let axes = rotation_axes(&geometry, &masses, 2).expect("axes");
            assert_eq!(axes.len(), 2);
            for axis in &axes {
                let along =
                    (axis[0] * bond[0] + axis[1] * bond[1] + axis[2] * bond[2]).abs() / norm;
                assert!(
                    along < 1e-8,
                    "axis {axis:?} is not perpendicular to {bond:?}"
                );
            }
            let lab = rotation_axes(&geometry, &masses, 3).expect("lab");
            assert_eq!(lab, vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        }
    }

    /// A bent molecule scaled far past the SVD cutoff loses its translations.
    /// The floor still counts three rotations, so the lost columns are a
    /// value error rather than a linear classification.
    #[test]
    fn a_huge_bent_molecule_is_not_a_linear_classification() {
        let masses = vec![1.0; 9];
        let bent = [0.0, 0.0, 0.0, 1.0, 0.2, 0.0, 2.0, 0.0, 0.0];
        let ordinary = molecule_is_linear(&bent, &masses).expect("class");
        assert!(!ordinary);
        for scale in [1.0e15, 1.0e16, 1.0e18] {
            let geometry: Vec<f64> = bent.iter().map(|value| value * scale).collect();
            assert_eq!(molecule_is_linear(&geometry, &masses).ok(), Some(false));
            let refused = eckart_basis(&geometry, &masses);
            assert!(
                matches!(refused, Err(SiError::Value(_))),
                "scale {scale} has a basis"
            );
        }
    }

    #[test]
    fn a_non_finite_geometry_is_a_value_error() {
        let masses = vec![1.0; 9];
        let mut geometry = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0];
        geometry[4] = f64::NAN;
        let refused = principal_inertia(&geometry, &masses);
        assert!(matches!(refused, Err(SiError::Value(_))));
        geometry[4] = f64::INFINITY;
        let refused = molecule_is_linear(&geometry, &masses);
        assert!(matches!(refused, Err(SiError::Value(_))));
    }

    #[test]
    fn moment_floor_inertia_and_projection_basis_validate_inputs_and_invariants() {
        assert_eq!(cartesian_atoms(0), None);
        assert_eq!(cartesian_atoms(2), None);
        assert_eq!(cartesian_atoms(3), Some(1));

        // moment_floor negative and non-finite checks + formula verification
        assert!(moment_floor(&[1.0, 2.0, 3.0], -1.0, 1.0).is_err());
        assert!(moment_floor(&[1.0, 2.0, 3.0], 1.0, -1.0).is_err());
        assert!(moment_floor(&[1.0, 2.0, 3.0], f64::NAN, 1.0).is_err());
        assert!(moment_floor(&[1.0, 2.0, 3.0], 1.0, f64::NAN).is_err());
        assert!(moment_floor(&[1.0e200, 2.0, 3.0], 1.0, 1.0).is_err());
        let f_zero_rad = moment_floor(&[3.0, 4.0], 10.0, 0.0).expect("zero radius");
        let expected_spectral = 5.0 * 2.0 * f64::EPSILON;
        assert_eq!(f_zero_rad.to_bits(), expected_spectral.to_bits());
        let f_shifted = moment_floor(&[3.0, 4.0], 6.0, 2.0).expect("shifted");
        let expected_shifted = expected_spectral + expected_spectral * (6.0 / 2.0);
        assert_eq!(f_shifted.to_bits(), expected_shifted.to_bits());

        // principal_inertia input validation and laboratory/radius tracking
        assert!(principal_inertia(&[0.0; 6], &[1.0; 3]).is_err());
        assert!(principal_inertia(&[0.0; 6], &[1.0, 1.0, 1.0, f64::NAN, 1.0, 1.0]).is_err());
        assert!(principal_inertia(&[0.0; 6], &[0.0; 6]).is_err());
        let x_neg = [-10.0, -2.0, -0.5, -14.0, -5.0, -0.5, -10.0, -8.0, -0.5];
        let m_unequal = [2.0, 2.0, 2.0, 5.0, 5.0, 5.0, 3.0, 3.0, 3.0];
        let pi = principal_inertia(&x_neg, &m_unequal).expect("principal inertia");
        let expected_floor = moment_floor(&pi.moments, 14.0, 3.3).expect("floor");
        assert!((pi.floor - expected_floor).abs() <= 1e-14 * expected_floor);

        // rotation_axes invalid counts
        assert!(rotation_axes(&x_neg, &m_unequal, 0).expect("0").is_empty());
        assert!(rotation_axes(&x_neg, &m_unequal, 1).is_err());
        assert!(rotation_axes(&x_neg, &m_unequal, 2).is_err());
        assert!(molecule_is_linear(&[0.0; 6], &[1.0; 3]).is_err());

        // projection_basis for Periodic and Molecule validation + orthonormal columns
        assert!(projection_basis(
            &[0.0; 6],
            &[1.0; 3],
            ExternalMotion::Molecule { linear: false }
        )
        .is_err());
        assert!(projection_basis(
            &[0.0; 4],
            &[1.0; 4],
            ExternalMotion::Molecule { linear: false }
        )
        .is_err());
        assert!(projection_basis(&[0.0; 6], &[1.0; 3], ExternalMotion::Periodic).is_err());
        assert!(projection_basis(&[0.0; 4], &[1.0; 4], ExternalMotion::Periodic).is_err());

        let (q_per, log_i_per, mom_per) =
            projection_basis(&x_neg, &m_unequal, ExternalMotion::Periodic).expect("periodic basis");
        assert_eq!(log_i_per, 0.0);
        assert!(mom_per.is_empty());
        assert_eq!(q_per.len(), 9 * 3);
        // The 3 columns of q_per must span the 3 pure mass-weighted translations
        let msum_sqrt = (2.0_f64 + 5.0 + 3.0).sqrt();
        for axis in 0..3 {
            let mut trans = [0.0; 9];
            for atom in 0..3 {
                trans[atom * 3 + axis] = m_unequal[atom * 3].sqrt() / msum_sqrt;
            }
            let mut proj = [0.0; 9];
            for col in 0..3 {
                let mut dot = 0.0;
                for i in 0..9 {
                    dot += q_per[i * 3 + col] * trans[i];
                }
                for i in 0..9 {
                    proj[i] += dot * q_per[i * 3 + col];
                }
            }
            let err: f64 = trans
                .iter()
                .zip(&proj)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(
                err < 1e-14,
                "axis {axis} translation not in periodic span: {err}"
            );
        }

        // eckart_basis log_i and orthogonality to pure translation and COM-shifted rotation
        let (q_eck, log_i_eck, mom_eck) = eckart_basis(&x_neg, &m_unequal).expect("eckart");
        assert_eq!(q_eck.len(), 9 * 6);
        let want_log_i: f64 = mom_eck.iter().map(|m| m.ln()).sum();
        assert!((log_i_eck - want_log_i).abs() < 1e-14);
        // Compute COM and check that a pure rigid rotation around COM lies completely in span(q_eck)
        let msum = 10.0;
        let mut com = [0.0; 3];
        for a in 0..3 {
            for c in 0..3 {
                com[c] += m_unequal[a * 3] * x_neg[a * 3 + c] / msum;
            }
        }
        let omega = [0.3, -0.7, 1.1];
        let mut rot_vec = [0.0; 9];
        for a in 0..3 {
            let r = [
                x_neg[a * 3] - com[0],
                x_neg[a * 3 + 1] - com[1],
                x_neg[a * 3 + 2] - com[2],
            ];
            let cx = [
                omega[1] * r[2] - omega[2] * r[1],
                omega[2] * r[0] - omega[0] * r[2],
                omega[0] * r[1] - omega[1] * r[0],
            ];
            for c in 0..3 {
                rot_vec[a * 3 + c] = m_unequal[a * 3].sqrt() * cx[c];
            }
        }
        // Project rot_vec onto the 6 columns of q_eck; residual must be ~0
        let mut proj = [0.0; 9];
        for col in 0..6 {
            let mut dot = 0.0;
            for i in 0..9 {
                dot += q_eck[i * 6 + col] * rot_vec[i];
            }
            for i in 0..9 {
                proj[i] += dot * q_eck[i * 6 + col];
            }
        }
        let res_norm: f64 = rot_vec
            .iter()
            .zip(&proj)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(
            res_norm < 1e-13,
            "rigid rotation not in eckart span: {res_norm}"
        );
    }
}

#[cfg(test)]
mod rigid_counts {
    use super::{
        cartesian_molecule, classify_rigid_rank, eckart_rank_basis, rigid_layout, rigid_mode_count,
        ts_terms, ExternalMotion, MolecularBody,
    };
    use crate::error::SiError;

    #[test]
    fn mode_count_follows_dimension_atoms_linearity_and_rank() -> Result<(), SiError> {
        let layout = rigid_layout(18, 6)?;
        assert_eq!(layout.spatial, 3);
        assert_eq!(layout.translations, layout.spatial);
        assert_eq!(layout.rotations_algebra, 3);
        assert_eq!(
            layout.trial_generators,
            layout.translations + layout.rotations_algebra
        );
        assert_eq!(cartesian_molecule(18)?.n_atoms, 6);
        assert_eq!(rigid_mode_count(18, 6, false, 6)?, 6);
        assert_eq!(rigid_mode_count(18, 6, true, 5)?, 5);
        assert!(matches!(
            rigid_mode_count(18, 6, false, 5),
            Err(SiError::RigidRankMismatch {
                orbit_rank: 5,
                ts_rank: 6
            })
        ));
        let (body, count) = classify_rigid_rank(18, 6, 5)?;
        assert_eq!(body, MolecularBody::Linear);
        assert_eq!(count, 5);
        let (body, count) = classify_rigid_rank(9, 3, 6)?;
        assert_eq!(body, MolecularBody::Nonlinear);
        assert_eq!(count, 6);
        assert_eq!(cartesian_molecule(3)?.n_atoms, 1);
        assert_eq!(rigid_mode_count(3, 1, false, 3)?, 3);
        assert!(matches!(
            rigid_mode_count(3, 1, true, 3),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            rigid_mode_count(3, 1, false, 6),
            Err(SiError::RigidRankMismatch {
                orbit_rank: 6,
                ts_rank: 3
            })
        ));
        let (body, count) = classify_rigid_rank(3, 1, 3)?;
        assert_eq!(body, MolecularBody::Monatomic);
        assert_eq!(count, 3);
        assert!(matches!(
            classify_rigid_rank(3, 1, 5),
            Err(SiError::RigidRankMismatch {
                orbit_rank: 5,
                ts_rank: 3
            })
        ));
        Ok(())
    }

    #[test]
    fn eckart_rank_is_three_for_monatomic_five_on_a_line_and_six_when_bent() -> Result<(), SiError>
    {
        let atom_masses = [12.0, 12.0, 12.0];
        let atom_x = [1.25, -0.4, 0.75];
        let (q_atom, log_i_atom, atom_evals) = eckart_rank_basis(&atom_x, &atom_masses)?;
        assert_eq!(q_atom.len() / atom_masses.len(), 3);
        assert_eq!(log_i_atom, 0.0);
        assert!(atom_evals.iter().all(|&value| value == 0.0));
        let terms = ts_terms(
            &atom_x,
            &[0.0; 9],
            &atom_masses,
            10.0,
            ExternalMotion::Molecule { linear: true },
        )?;
        assert_eq!(terms.n_external, 3);
        assert_eq!(terms.log_det_i, 0.0);
        assert_eq!(terms.log_2sinh, 0.0);
        assert_eq!(terms.unstable, 0.0);

        let masses = [1.0; 9];
        let line = [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let (q_line, _, evals) = eckart_rank_basis(&line, &masses)?;
        assert_eq!(q_line.len() / masses.len(), 5);
        assert!(evals.iter().all(|value| value.is_finite()));
        let bent = [-1.0, 0.0, 0.0, 0.0, 0.4, 0.0, 1.0, 0.0, 0.0];
        let (q_bent, _, _) = eckart_rank_basis(&bent, &masses)?;
        assert_eq!(q_bent.len() / masses.len(), 6);
        let mut infinite = line;
        infinite[0] = f64::INFINITY;
        assert!(matches!(
            eckart_rank_basis(&infinite, &masses),
            Err(SiError::NonFiniteInertia)
        ));
        Ok(())
    }

    #[test]
    fn eckart_rank_refuses_a_malformed_non_leading_mass() -> Result<(), SiError> {
        let line = [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let good = [1.0; 9];
        let (q, _, _) = eckart_rank_basis(&line, &good)?;
        assert_eq!(q.len() / good.len(), 5);
        // Non-leading slots only. Index 0 of each atom stays a positive mass.
        let cases = [
            (1usize, f64::NAN, "not positive"),
            (2, 0.0, "not positive"),
            (5, -1.0, "not positive"),
            (7, 2.0, "do not agree"),
        ];
        for (index, bad, needle) in cases {
            let mut masses = good;
            masses[index] = bad;
            match eckart_rank_basis(&line, &masses) {
                Err(SiError::Value(message)) if message.contains(needle) => {}
                other => {
                    return Err(SiError::runtime(format!(
                        "non-leading mass {bad} at slot {index} returned {other:?}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Empty dimensions, non-Cartesian lengths, and every accepted rank.
    ///
    /// A zero coordinate count with a positive atom count is not a layout.
    /// A length that is not a Cartesian block is refused by `cartesian_molecule`
    /// itself. Partial spans are nonlinear ranks; a translation-only count on
    /// a multiatom body is monatomic; a count the span loop does not derive
    /// is a mismatch.
    #[test]
    fn shape_checks_and_every_rigid_rank_branch() -> Result<(), SiError> {
        assert!(
            matches!(rigid_layout(0, 3), Err(SiError::Value(_))),
            "zero coordinates are not a layout of three atoms"
        );
        assert!(
            matches!(rigid_layout(4, 0), Err(SiError::Value(_))),
            "zero atoms are not a layout"
        );
        assert!(
            matches!(rigid_layout(5, 2), Err(SiError::Value(_))),
            "five coordinates are not two equal blocks"
        );
        for len in [0usize, 1, 2, 4, 5] {
            match cartesian_molecule(len) {
                Err(SiError::Value(message)) => assert!(
                    message.contains("Cartesian block"),
                    "length {len} was refused as {message}"
                ),
                other => panic!("length {len} returned {other:?}"),
            }
        }

        // One-dimensional pair: no rotational algebra. A rank other than the
        // single translation is a mismatch, not a linear-body value error.
        assert!(matches!(
            classify_rigid_rank(2, 2, 0),
            Err(SiError::RigidRankMismatch {
                orbit_rank: 0,
                ts_rank: 1
            })
        ));

        // Translations only, on a body that also has linear and nonlinear ranks.
        let (body, count) = classify_rigid_rank(6, 2, 3)?;
        assert_eq!((body, count), (MolecularBody::Monatomic, 3));
        assert!(matches!(
            classify_rigid_rank(6, 2, 4),
            Err(SiError::RigidRankMismatch {
                orbit_rank: 4,
                ts_rank: 6
            })
        ));

        // spatial 4, six atoms: span 2 derives rank 9 and nothing derives 4,
        // so 4 stays the translation (monatomic) count.
        let (body, count) = classify_rigid_rank(24, 6, 9)?;
        assert_eq!((body, count), (MolecularBody::Nonlinear, 9));
        let (body, count) = classify_rigid_rank(24, 6, 4)?;
        assert_eq!((body, count), (MolecularBody::Monatomic, 4));

        // spatial 5, eight atoms: span 2 derives 12. That is the rank whose
        // remainder is `spatial - span`, not `spatial / span` or `spatial + span`.
        let (body, count) = classify_rigid_rank(40, 8, 12)?;
        assert_eq!((body, count), (MolecularBody::Nonlinear, 12));

        // spatial 5, three atoms takes the else branch (`max_span = n_atoms - 1`).
        // Rank 14 is a wider span than that branch derives.
        assert!(matches!(
            classify_rigid_rank(15, 3, 14),
            Err(SiError::RigidRankMismatch {
                orbit_rank: 14,
                ts_rank: 15
            })
        ));
        Ok(())
    }
}
