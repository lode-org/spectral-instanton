//! Harmonic partition functions, the golden-rule rate expression, and the
//! classical and weak-coupling limits at the crossing point.

use ndarray::{concatenate, Array1, Array2, Axis};
use rgsafemath_core::{
    blue_norm2, exact_dot_f64, exact_sum_f64, gamma, ln_certified, log_sinh_positive,
    ndarray_ext::gemm_dot2_nd,
};

use super::dense::{from_row_major, mass_weighted, row_major, symmetrize};
use super::mesh::{
    orthonormal_columns, path_rigid_generators, surface_gradients, surface_hessians, SurfaceCalls,
};
use super::{LobattoGoldenOptions, LobattoGoldenSeed};
use crate::error::{Gamma2Refusal, SiError};
use crate::golden::DiabaticPair;
use crate::linalg;
use crate::line::different_rigid_motions;
use crate::pes::Pes;
use crate::rigid::cartesian_rigid_symmetry;
use crate::spectral::{cross, inertia_tensor};
use crate::ward::{mass_center, ward_project_hessian, ward_rigid_basis};

const PI: f64 = std::f64::consts::PI;
const LN_2: f64 = std::f64::consts::LN_2;

/// Largest error of `ln Z_R` from a reactant geometry beside the minimum.
///
/// It lets optimized minima of molecules pass. Three of them, with 13 and 22 atoms
/// and B3LYP, lie 2e-8 to 5e-7 hartree above the harmonic minimum. This is at most
/// 0.0006 of `k_B T` at 300 K and 0.0033 at 50 K.
const REACTANT_OFFSET: f64 = 0.01;
/// Largest error of `ln k` from a crossing point beside the minimum of the seam.
///
/// It lets optimized crossing points of molecules pass. Four of them, with 13 and
/// 22 atoms and B3LYP, lie 9e-8 to 1.9e-6 hartree above the minimum. This is at
/// most 0.002 of `k_B T` at 300 K and 0.012 at 50 K.
const CROSSING_OFFSET: f64 = 0.05;
/// Smallest moment about a line over those across it that is more than rounding.
const NO_MOMENT: f64 = 1e-12;
/// Largest rigid part of the gradients of a free molecule over their largest component.
///
/// The integration grid of an electronic-structure method leaves a net torque. At four
/// crossing points with 13 and 22 atoms and B3LYP the rigid part is 0.00007 to 0.0013 of
/// the largest component.
pub(crate) const RIGID_FORCE: f64 = 0.01;

/// Rigid and internal directions of one geometry in mass-weighted coordinates.
pub(crate) struct RigidSplit {
    /// Number `r` of rigid motions.
    pub modes: usize,
    /// `ln det G` of the Gram matrix of the mass-weighted rigid motions.
    pub log_det: f64,
    /// Orthonormal rigid directions, one per column.
    pub rigid: Array2<f64>,
    /// Orthonormal internal directions, one per column.
    pub internal: Array2<f64>,
}

impl RigidSplit {
    /// Without `free` the coordinates have no rigid motion.
    pub fn new(x: &[f64], masses: &[f64], free: bool) -> Result<Self, SiError> {
        let d = masses.len();
        if !free {
            return Ok(Self {
                modes: 0,
                log_det: 0.0,
                rigid: Array2::zeros((d, 0)),
                internal: Array2::eye(d),
            });
        }
        let basis = ward_rigid_basis(x, &vec![0.0; d], masses, true)?;
        let logs: Vec<f64> = basis
            .sigma
            .iter()
            .map(|sigma| 2.0 * rgsafemath_core::ln_certified(*sigma))
            .collect();
        Ok(Self {
            modes: basis.rank,
            log_det: exact_sum_f64(&logs),
            rigid: from_row_major(d, basis.rank, basis.u)?,
            internal: from_row_major(d, d - basis.rank, basis.q)?,
        })
    }

    /// `-(r/2) ln(beta hbar) + 1/2 ln det G`, what the rigid motions give to a partition
    /// function.
    pub fn log_factor(&self, period: f64) -> f64 {
        log_rigid_factor(self.modes, self.log_det, period)
    }

    /// The block of `a` between internal directions.
    pub fn reduce(&self, a: &Array2<f64>) -> Array2<f64> {
        if self.modes == 0 {
            symmetrize(a)
        } else {
            congruence(a, &self.internal)
        }
    }
}

/// [`RigidSplit::log_factor`] from its parts.
pub(crate) fn log_rigid_factor(modes: usize, log_det: f64, period: f64) -> f64 {
    0.5 * log_det - 0.5 * modes as f64 * ln_certified(period)
}

/// Logarithm of what the rigid motions leave in a rate beside [`log_rigid_factor`], for a hop and
/// a reactant with these numbers of them. `None` when the two cannot belong together.
///
/// A bent molecule turns in the volume `8 pi^2` and a linear one in `4 pi`, and every motion has
/// the factor `(2 pi)^(-1/2)`. With one more turn at the hop this leaves `(2 pi)^(1/2)`. The
/// vibration that a linear molecule has more is one of its two equal bends, and all bent
/// structures that differ by a turn about its axis are in this volume.
pub(crate) fn log_extra_turn(hop: usize, reactant: usize) -> Option<f64> {
    let turn = || 0.5 * ln_certified(2.0 * PI);
    match (hop, reactant) {
        (6, 5) => Some(turn()),
        (5, 6) => Some(-turn()),
        _ => (hop == reactant).then_some(0.0),
    }
}

/// `Q^T A Q` of a symmetric `A`.
fn congruence(a: &Array2<f64>, basis: &Array2<f64>) -> Array2<f64> {
    symmetrize(&gemm_dot2_nd(
        gemm_dot2_nd(basis.t(), a.view()).view(),
        basis.view(),
    ))
}

/// Reactant minimum to second order.
#[derive(Debug, Clone, Copy)]
pub struct ReactantWell<'a> {
    pub coordinates: &'a [f64],
    pub energy: f64,
    /// Row-major Cartesian Hessian.
    pub hessian: &'a [f64],
    /// Electronic degeneracy `g_R` of the reactant state.
    pub spin_degeneracy: f64,
}

/// Minimum-energy crossing point of two surfaces to second order. The reactant
/// comes first in each pair.
#[derive(Debug, Clone, Copy)]
pub struct CrossingPoint<'a> {
    pub coordinates: &'a [f64],
    pub energy: f64,
    pub gradients: [&'a [f64]; 2],
    /// Row-major Cartesian Hessians.
    pub hessians: [&'a [f64]; 2],
    /// Diabatic coupling at the crossing point.
    pub coupling: f64,
}

/// Result of [`na_tst_and_wc_rate`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct NaTstWcRate {
    /// Rate of nonadiabatic transition-state theory.
    pub na_tst_rate: f64,
    pub log_na_tst_rate: f64,
    /// `kappa_wc * na_tst_rate`.
    pub wc_rate: f64,
    /// `exp((T_o / T)^3)`, the tunnelling factor of crossed linear potentials.
    pub kappa_wc: f64,
    /// `T_o / T = beta k_B T_o`.
    pub t_onset_over_t: f64,
    /// `k_B T_o` in the energy unit of the surfaces.
    pub kb_t_onset: f64,
    /// Energy of the crossing point above the reactant minimum.
    pub barrier: f64,
    /// Energy of the crossing point above the harmonic minimum of the seam, over
    /// `k_B T`. The logarithm of the rate at that minimum is larger by this
    /// number.
    pub seam_offset: f64,
    /// Norm of the difference of the mass-weighted gradients.
    pub delta_grad_mw: f64,
    /// Mass-weighted slopes of the reactant and the product along the normal of
    /// the seam.
    pub slopes_mw: (f64, f64),
    /// Frequencies inside the seam.
    pub seam_frequencies: Vec<f64>,
    pub reactant_frequencies: Vec<f64>,
}

pub(crate) struct HarmonicPartition {
    pub log: f64,
    /// Bound of the rounding error of `log` from the curvatures, to first order.
    pub rounding: f64,
    pub frequencies: Vec<f64>,
}

/// `-(r/2) ln(beta hbar) + 1/2 ln det G - sum_j ln(2 sinh(beta hbar omega_j / 2))`.
///
/// `omega_j^2` are the eigenvalues of `vibrations`. One that is inside its rounding
/// error is refused. The volume and the angular factor of the rigid motions are left
/// out, because they cancel in a rate.
fn harmonic_partition(
    split: &RigidSplit,
    vibrations: &Array2<f64>,
    period: f64,
    place: &str,
) -> Result<HarmonicPartition, SiError> {
    let mut terms = vec![
        -0.5 * split.modes as f64 * rgsafemath_core::ln_certified(period),
        0.5 * split.log_det,
    ];
    let n = vibrations.nrows();
    let mut frequencies = Vec::with_capacity(n);
    let mut rounding = 0.0;
    let entries = row_major(vibrations);
    // The backward error of the eigensolver and the rounding of the entries.
    let margin = (n as f64 * linalg::EPS + gamma(4)) * blue_norm2(&entries);
    for curvature in linalg::eigvalsh_values(&entries, n)? {
        if !(curvature.is_finite() && curvature > margin) {
            return Err(SiError::runtime(format!(
                "the {place} has a vibration with the curvature {curvature:.3e}, which has a rounding \
                 error of up to {margin:.1e}"
            )));
        }
        let frequency = curvature.sqrt();
        let phase = 0.5 * period * frequency;
        terms.push(-(LN_2 + log_sinh_positive(phase)));
        // d ln sinh(phase) = phase coth(phase) d ln(curvature) / 2
        rounding -= 0.5 * phase / rgsafemath_core::tanh_certified(phase)
            * rgsafemath_core::ln1p_certified(-margin / curvature);
        frequencies.push(frequency);
    }
    Ok(HarmonicPartition {
        log: exact_sum_f64(&terms),
        rounding,
        frequencies,
    })
}

fn all_finite(values: &[f64], length: usize) -> bool {
    values.len() == length && values.iter().all(|value| value.is_finite())
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

/// `ln Z_R = ln g_R - beta V_R` plus [`harmonic_partition`], and the number of
/// rigid motions of the reactant.
pub(crate) fn reactant_partition(
    well: &ReactantWell<'_>,
    masses: &[f64],
    period: f64,
    hbar: f64,
    free: bool,
) -> Result<(HarmonicPartition, usize), SiError> {
    let d = masses.len();
    let valid = d > 0
        && masses.iter().all(|&mass| positive(mass))
        && all_finite(well.coordinates, d)
        && all_finite(well.hessian, d * d)
        && well.energy.is_finite()
        && positive(well.spin_degeneracy)
        && positive(period)
        && positive(hbar);
    if !valid {
        return Err(SiError::value(
            "a reactant partition function needs a finite geometry, energy and Hessian of one size, \
             and positive masses, degeneracy, temperature and hbar",
        ));
    }
    let split = RigidSplit::new(well.coordinates, masses, free)?;
    let vibrations = split.reduce(&mass_weighted(well.hessian, masses)?);
    let mut partition = harmonic_partition(&split, &vibrations, period, "reactant minimum")?;
    partition.log = exact_sum_f64(&[
        rgsafemath_core::ln_certified(well.spin_degeneracy),
        -well.energy * period / hbar,
        partition.log,
    ]);
    Ok((partition, split.modes))
}

/// The Hessian of a free molecule with every curvature raised by the noise that the Hessian
/// shows itself.
///
/// The gradient fixes the rigid rows and columns, so what is wrong in them is the noise of
/// the elements.
pub(crate) fn raised_by_noise(
    x: &[f64],
    gradient: &[f64],
    hessian: &[f64],
    masses: &[f64],
) -> Result<Vec<f64>, SiError> {
    let d = masses.len();
    let exact = ward_project_hessian(x, gradient, masses, hessian)?;
    let wrong: Vec<f64> = hessian.iter().zip(&exact).map(|(a, b)| a - b).collect();
    let internal = d - 3 - cartesian_rigid_symmetry(x, masses, 3)?.rotations;
    let noise = blue_norm2(&wrong) / ((d * d - internal * internal) as f64).sqrt();
    let mut raised = hessian.to_vec();
    raised
        .iter_mut()
        .step_by(d + 1)
        .for_each(|value| *value += noise);
    Ok(raised)
}

/// `M^-1/2 g`, the gradient by mass-weighted coordinates.
pub(crate) fn per_root_mass(gradient: &[f64], masses: &[f64]) -> Vec<f64> {
    gradient
        .iter()
        .zip(masses)
        .map(|(g, m)| g / m.sqrt())
        .collect()
}

/// Largest component of the rigid part of the gradients of a free molecule, one row of
/// `points` and `gradients` per point.
///
/// With the orthonormal rigid motions `U` of a point in mass-weighted coordinates, the rigid
/// part of its gradient is `M^1/2 U U^T M^-1/2 g`. It is what the net force and the net
/// torque leave.
pub(crate) fn rigid_part(
    points: &[f64],
    gradients: &[f64],
    masses: &[f64],
) -> Result<f64, SiError> {
    let d = masses.len();
    let mut rigid = 0.0_f64;
    for (x, gradient) in points.chunks_exact(d).zip(gradients.chunks_exact(d)) {
        let mut motions = path_rigid_generators(x, masses, &[(0, true)], d)?;
        for (mut row, mass) in motions.rows_mut().into_iter().zip(masses) {
            row *= mass.sqrt();
        }
        let motions = orthonormal_columns(&motions)?;
        let force = Array1::from(per_root_mass(gradient, masses));
        let part = motions.dot(&motions.t().dot(&force));
        rigid = part.iter().zip(masses).fold(rigid, |most, (part, mass)| {
            most.max((part * mass.sqrt()).abs())
        });
    }
    Ok(rigid)
}

/// The part of the `velocity` of a free molecule at `x` that changes its shape: neither the
/// motion of its centre of mass nor its turn with the same angular momentum.
pub(super) fn internal_velocity(
    x: &[f64],
    velocity: &[f64],
    masses: &[f64],
) -> Result<Vec<f64>, SiError> {
    let (center, drift) = (mass_center(x, masses)?, mass_center(velocity, masses)?);
    let from = |v: &[f64], origin: [f64; 3]| [0, 1, 2].map(|k| v[k] - origin[k]);
    let atoms = || {
        let atoms = x.chunks_exact(3).zip(velocity.chunks_exact(3));
        atoms.map(|(r, v)| (from(r, center), from(v, drift)))
    };
    let mut momentum = [0.0; 3];
    for ((r, v), mass) in atoms().zip(masses.iter().step_by(3)) {
        for (sum, part) in momentum.iter_mut().zip(cross(r, v)) {
            *sum += mass * part;
        }
    }
    let per_atom: Vec<f64> = masses.iter().copied().step_by(3).collect();
    let turn = turn_with(&inertia_tensor(x, &per_atom), momentum);
    Ok(atoms()
        .flat_map(|(r, v)| from(&v, cross(turn, r)))
        .collect())
}

/// Angular velocity of a molecule with this moment of `inertia` and angular `momentum`. It has
/// no part along the line of a straight molecule, and a single atom has none.
fn turn_with(inertia: &[f64; 9], momentum: [f64; 3]) -> [f64; 3] {
    let [a, b, c] = [0, 3, 6].map(|row| [inertia[row], inertia[row + 1], inertia[row + 2]]);
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    // The two moments across the line of a straight molecule, and more than that of a bent one.
    let across = 0.5 * (a[0] + b[1] + c[2]);
    if across == 0.0 {
        return [0.0; 3];
    }
    let columns = [cross(b, c), cross(c, a), cross(a, b)];
    let determinant = dot(a, columns[0]);
    if determinant <= NO_MOMENT * across.powi(3) {
        return momentum.map(|component| component / across);
    }
    [0, 1, 2].map(|k| (0..3).map(|i| columns[i][k] * momentum[i]).sum::<f64>() / determinant)
}

/// Largest component of the gradients.
pub(crate) fn largest_component<'a>(gradients: impl IntoIterator<Item = &'a [f64]>) -> f64 {
    let components = gradients.into_iter().flatten();
    components.fold(0.0, |most, value| most.max(value.abs()))
}

/// [`rigid_part`] of both surfaces over the largest component of their gradients, or the refusal
/// of one above [`RIGID_FORCE`].
pub(super) fn rigid_force(surfaces: [(&[f64], &[f64]); 2], masses: &[f64]) -> Result<f64, SiError> {
    let mut rigid = 0.0_f64;
    for (points, gradients) in surfaces {
        rigid = rigid.max(rigid_part(points, gradients, masses)?);
    }
    let largest = largest_component(surfaces.map(|(_, gradients)| gradients));
    let fraction = if rigid > 0.0 { rigid / largest } else { 0.0 };
    if fraction <= RIGID_FORCE {
        return Ok(fraction);
    }
    Err(SiError::value(format!(
        "the surfaces of a free molecule have no net force and no torque, but the rigid part of these \
         gradients is {fraction:.3e} of their largest component, and at most {RIGID_FORCE} is accepted"
    )))
}

/// The gradient `g` in the span of `basis`, and `W^-1 g`, the way from the harmonic minimum
/// there. `vibrations` is `W` between the columns of `basis`.
fn way_from_minimum(
    gradient: &[f64],
    basis: &Array2<f64>,
    vibrations: &Array2<f64>,
) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    let force: Vec<f64> = basis
        .axis_iter(Axis(1))
        .map(|direction| exact_dot_f64(&direction.to_vec(), gradient))
        .collect();
    let shift = linalg::solve(&row_major(vibrations), force.len(), &force)?;
    Ok((force, shift))
}

/// `beta / 2 g^T W^-1 g` in the span of `basis`, the energy of a geometry above the
/// harmonic minimum over `k_B T`, and the norm of `g` in that span. `vibrations` is
/// `W` between the columns of `basis`.
fn height_above_minimum(
    gradient: &[f64],
    basis: &Array2<f64>,
    vibrations: &Array2<f64>,
    beta: f64,
) -> Result<(f64, f64), SiError> {
    let (force, shift) = way_from_minimum(gradient, basis, vibrations)?;
    Ok((
        0.5 * beta * exact_dot_f64(&force, &shift),
        blue_norm2(&force),
    ))
}

/// Energy of a reactant geometry above the harmonic minimum, and the norm of the internal
/// part of its mass-weighted gradient.
pub(crate) fn height_of_minimum(
    x: &[f64],
    gradient: &[f64],
    hessian: &[f64],
    masses: &[f64],
    free: bool,
) -> Result<(f64, f64), SiError> {
    if !all_finite(gradient, masses.len()) {
        return Err(SiError::value(
            "the gradient at the reactant minimum needs a finite number for every coordinate",
        ));
    }
    let split = RigidSplit::new(x, masses, free)?;
    let weighted = per_root_mass(gradient, masses);
    let vibrations = split.reduce(&mass_weighted(hessian, masses)?);
    height_above_minimum(&weighted, &split.internal, &vibrations, 1.0)
}

/// Minimum of the harmonic surface about a geometry `x` of a free molecule, without a
/// translation or a rotation between the two.
pub(crate) fn harmonic_minimum(
    x: &[f64],
    gradient: &[f64],
    hessian: &[f64],
    masses: &[f64],
) -> Result<Vec<f64>, SiError> {
    let split = RigidSplit::new(x, masses, true)?;
    let weighted = per_root_mass(gradient, masses);
    let vibrations = split.reduce(&mass_weighted(hessian, masses)?);
    let (_, shift) = way_from_minimum(&weighted, &split.internal, &vibrations)?;
    let step = split.internal.dot(&Array1::from(shift));
    let moved = x.iter().zip(&step).zip(masses);
    Ok(moved
        .map(|((x, step), mass)| x - step / mass.sqrt())
        .collect())
}

/// Energy of a reactant geometry above the harmonic minimum over `k_B T`, or the
/// refusal of one that is not the minimum.
///
/// The minimum of the harmonic surface lies `1/2 g^T W^-1 g` below the
/// geometry, which changes `ln Z_R` by that energy times `beta`.
pub(crate) fn minimum_offset(
    x: &[f64],
    gradient: &[f64],
    hessian: &[f64],
    masses: &[f64],
    beta: f64,
    free: bool,
) -> Result<f64, SiError> {
    let (height, size) = height_of_minimum(x, gradient, hessian, masses, free)?;
    let offset = beta * height.abs();
    if offset <= REACTANT_OFFSET {
        return Ok(offset);
    }
    Err(SiError::gamma2(Gamma2Refusal::ReactantOptimization {
        gradient: size,
        tolerance: size * (REACTANT_OFFSET / offset).sqrt(),
    }))
}

/// How the reactant geometry of a seed is shown to be the minimum of the surface.
///
/// A gradient shows it. The harmonic minimum has to lie less than `0.01 k_B T` below
/// the geometry.
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub enum ReactantCheck {
    /// The reactant surface is asked for its gradient. This is one evaluation of its
    /// own when the caller gives both the energy and the Hessian.
    #[default]
    Surface,
    /// This is the gradient of the reactant surface there.
    Gradient(Vec<f64>),
    /// Nothing is checked, because the energy and the Hessian belong to another surface
    /// than the one of the pair. The caller has to give both.
    OtherSurface,
    /// The pair has no bound reactant, or its partition function is not wanted. `ln Z_R` is
    /// zero, so that [`LobattoGoldenRate::rate`](super::LobattoGoldenRate::rate) is
    /// `k Z_R`. The reactant of the seed is not used.
    NoReactant,
}

/// What the reactant of a seed contributes to the rate.
#[derive(Debug, Clone, Copy)]
pub(super) struct ReactantFactor {
    /// `ln Z_R`.
    pub log_partition: f64,
    /// Bound of its rounding error.
    pub rounding: f64,
    /// Number of rigid motions, where there is a reactant.
    pub modes: Option<usize>,
    /// Energy of the geometry above the minimum over `k_B T`, where it is checked.
    pub offset: Option<f64>,
    /// Change of `ln Z_R` by the noise of the Hessian of a free molecule.
    pub noise: f64,
}

impl ReactantFactor {
    /// [`log_extra_turn`] of a hop with `modes` rigid motions, or the refusal of one that cannot
    /// belong to this reactant.
    pub fn log_extra_turn(&self, modes: usize) -> Result<f64, SiError> {
        let own = self.modes.unwrap_or(modes);
        log_extra_turn(modes, own).ok_or_else(|| different_rigid_motions("the hop"))
    }
}

/// Partition function at the reactant geometry of a seed, which has to be the minimum,
/// see [`ReactantCheck`].
pub(super) fn reactant_factor<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    seed: &LobattoGoldenSeed,
    options: &LobattoGoldenOptions,
    calls: &mut SurfaceCalls,
) -> Result<ReactantFactor, SiError> {
    if options.reactant_check == ReactantCheck::NoReactant {
        return Ok(ReactantFactor {
            log_partition: 0.0,
            rounding: 0.0,
            modes: None,
            offset: Some(0.0),
            noise: 0.0,
        });
    }
    let d = pair.masses.len();
    let x = &seed.reactant;
    let free = options.free_cartesian;
    let check = &options.reactant_check;
    let energy = seed.reactant_energy_override;
    let hessian = options.reactant_hessian_override.clone();
    let (energy, gradient, hessian) = match (check, energy, hessian) {
        (ReactantCheck::OtherSurface, Some(energy), Some(hessian)) => (energy, None, hessian),
        (ReactantCheck::OtherSurface, ..) => {
            return Err(SiError::value(
                "a reactant minimum of another surface needs its energy and its Hessian",
            ))
        }
        (ReactantCheck::Gradient(gradient), Some(energy), Some(hessian)) => {
            (energy, Some(gradient.clone()), hessian)
        }
        (_, energy, hessian) => {
            let (at_seed, own, hessian) = match hessian {
                Some(hessian) => {
                    let (energy, gradient) = surface_gradients(&mut pair.reactant, x, d, calls)?;
                    (energy, gradient, hessian)
                }
                None => {
                    let (energy, gradient, hessians) =
                        surface_hessians(&mut pair.reactant, x, d, calls)?;
                    (energy, gradient, hessians.concat())
                }
            };
            let gradient = match check {
                ReactantCheck::Gradient(given) => given.clone(),
                _ => own,
            };
            (energy.unwrap_or(at_seed[0]), Some(gradient), hessian)
        }
    };
    let well = ReactantWell {
        coordinates: x,
        energy,
        hessian: &hessian,
        spin_degeneracy: options.spin_degeneracy_reactant,
    };
    let (partition, modes) = reactant_partition(&well, &pair.masses, pair.period, pair.hbar, free)?;
    let beta = pair.period / pair.hbar;
    let noise = match &gradient {
        Some(gradient) if free => {
            let raised = raised_by_noise(x, gradient, &hessian, &pair.masses)?;
            let raised = ReactantWell {
                hessian: &raised,
                ..well
            };
            let (other, _) =
                reactant_partition(&raised, &pair.masses, pair.period, pair.hbar, free)?;
            (other.log - partition.log).abs()
        }
        _ => 0.0,
    };
    let offset = gradient
        .map(|gradient| minimum_offset(x, &gradient, &hessian, &pair.masses, beta, free))
        .transpose()?;
    Ok(ReactantFactor {
        log_partition: partition.log,
        rounding: partition.rounding,
        modes: Some(modes),
        offset,
        noise,
    })
}

/// `ln(k Z_R)` of Richardson, Bauer and Thoss, J. Chem. Phys. 143, 134115
/// (2015), Eqs. (50) and (51), from the action, its curvature by `tau`, and the
/// logarithm of the fluctuation factor.
pub(super) fn log_unnormalized_rate<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    hop: &[f64],
    action: f64,
    tau_curvature: f64,
    log_fluctuation: f64,
) -> Result<f64, SiError> {
    let coupling = pair.resolve_coupling(hop)?;
    Ok(exact_sum_f64(&[
        0.5 * rgsafemath_core::ln_certified(2.0 * PI * pair.hbar),
        2.0 * rgsafemath_core::ln_certified(coupling.abs() / pair.hbar),
        -0.5 * rgsafemath_core::ln_certified(tau_curvature.abs()),
        log_fluctuation,
        -action / pair.hbar,
    ]))
}

/// Nonadiabatic transition-state theory at a minimum-energy crossing point, Harvey,
/// Phys. Chem. Chem. Phys. 9, 331 (2007), doi:10.1039/b614390c, and the
/// weak-coupling rate with the tunnelling factor of crossed linear potentials.
///
/// The factor is the thermal mean of the transition probability of two linear
/// potentials with a weak coupling, Delos, J. Chem. Phys. 59, 2365 (1973),
/// doi:10.1063/1.1680345, over the classical mean. The onset temperature in it is the
/// one of Heller and Richardson, Angew. Chem. Int. Ed. 61, e202206314 (2022),
/// doi:10.1002/anie.202206314.
///
/// Along the seam the surface is `lambda V_R + (1 - lambda) V_P` with the
/// multiplier `lambda` that makes the crossing point stationary. A point whose
/// gradient along the seam does not vanish is no such point. It is refused when
/// the harmonic minimum of the seam lies more than `0.05 k_B T` lower.
///
/// When only one of the two structures is linear, one of its equal bends is the turn about the
/// long axis of the other one, see [`log_extra_turn`]. The bent structure has a harmonic bend and
/// a rigid rotation, which is too much for one that is almost linear.
///
/// With `free_cartesian` the surfaces must not change under translations and rotations.
/// Gradients with a rigid part above 0.01 of their largest component are refused.
pub fn na_tst_and_wc_rate(
    crossing: &CrossingPoint<'_>,
    reactant: &ReactantWell<'_>,
    masses: &[f64],
    beta: f64,
    hbar: f64,
    free_cartesian: bool,
) -> Result<NaTstWcRate, SiError> {
    let d = masses.len();
    let period = beta * hbar;
    let (reactant_part, reactant_modes) =
        reactant_partition(reactant, masses, period, hbar, free_cartesian)?;
    let valid = all_finite(crossing.coordinates, d)
        && crossing
            .gradients
            .iter()
            .all(|gradient| all_finite(gradient, d))
        && crossing
            .hessians
            .iter()
            .all(|hessian| all_finite(hessian, d * d))
        && crossing.energy.is_finite()
        && crossing.coupling.is_finite()
        && crossing.coupling != 0.0;
    if !valid {
        return Err(SiError::value(
            "a crossing point needs a finite geometry, energy, gradients and Hessians of one size, \
             and a nonzero coupling",
        ));
    }
    if free_cartesian {
        let at = |gradient| (crossing.coordinates, gradient);
        rigid_force(crossing.gradients.map(at), masses)?;
    }

    let weighted = crossing
        .gradients
        .map(|gradient| per_root_mass(gradient, masses));
    let difference: Vec<f64> = weighted[0]
        .iter()
        .zip(&weighted[1])
        .map(|(r, p)| r - p)
        .collect();
    let delta_grad_mw = blue_norm2(&difference);
    if !positive(delta_grad_mw) {
        return Err(SiError::value(
            "the surfaces need different gradients at the crossing point",
        ));
    }
    let normal: Vec<f64> = difference
        .iter()
        .map(|value| value / delta_grad_mw)
        .collect();
    let slope_r = exact_dot_f64(&normal, &weighted[0]);
    let slope_p = exact_dot_f64(&normal, &weighted[1]);
    let lambda = -slope_p / (slope_r - slope_p);

    let split = RigidSplit::new(crossing.coordinates, masses, free_cartesian)?;
    let extra_turn = log_extra_turn(split.modes, reactant_modes)
        .ok_or_else(|| different_rigid_motions("the crossing point"))?;
    let excluded = concatenate(
        Axis(1),
        &[split.rigid.view(), from_row_major(d, 1, normal)?.view()],
    )
    .map_err(|_| SiError::runtime("the excluded directions have the wrong size"))?;
    let (_, rank) = linalg::orthonormal_span(&row_major(&excluded), d, excluded.ncols())?;
    if rank != excluded.ncols() {
        return Err(SiError::value(
            "the normal of the seam is a rigid motion of the crossing point",
        ));
    }
    let seam = from_row_major(
        d,
        d - rank,
        linalg::orthonormal_complement(&row_major(&excluded), d, rank)?,
    )?;
    let curvature = mass_weighted(crossing.hessians[0], masses)? * lambda
        + mass_weighted(crossing.hessians[1], masses)? * (1.0 - lambda);
    let vibrations = congruence(&curvature, &seam);
    let crossing_part = harmonic_partition(&split, &vibrations, period, "crossing seam")?;
    // The gradients differ along the normal only, so along the seam each of them is the one
    // of `lambda V_R + (1 - lambda) V_P`.
    let (seam_offset, _) = height_above_minimum(&weighted[0], &seam, &vibrations, beta)?;
    if seam_offset > CROSSING_OFFSET {
        return Err(SiError::value(format!(
            "the crossing point lies {seam_offset:.3e} k_B T above the minimum of the seam, \
             and at most {CROSSING_OFFSET} is accepted"
        )));
    }

    let log_na_tst_rate = exact_sum_f64(&[
        0.5 * rgsafemath_core::ln_certified(2.0 * PI / (beta * hbar * hbar)),
        2.0 * rgsafemath_core::ln_certified(crossing.coupling.abs()),
        -rgsafemath_core::ln_certified(hbar),
        -rgsafemath_core::ln_certified(delta_grad_mw),
        crossing_part.log,
        extra_turn,
        -reactant_part.log,
        -beta * crossing.energy,
    ]);
    let na_tst_rate = rgsafemath_core::exp_certified(log_na_tst_rate);
    // (k_B T_o)^3 = (hbar^2 / 24) (s_R s_P / (s_R - s_P))^2
    let kb_t_onset = rgsafemath_core::cbrt_certified(
        hbar * hbar / 24.0 * (slope_r * slope_p / (slope_r - slope_p)).powi(2),
    );
    let t_onset_over_t = beta * kb_t_onset;
    let kappa_wc = rgsafemath_core::exp_certified(t_onset_over_t.powi(3));
    Ok(NaTstWcRate {
        na_tst_rate,
        log_na_tst_rate,
        wc_rate: na_tst_rate * kappa_wc,
        kappa_wc,
        t_onset_over_t,
        kb_t_onset,
        barrier: crossing.energy - reactant.energy,
        seam_offset,
        delta_grad_mw,
        slopes_mw: (slope_r, slope_p),
        seam_frequencies: crossing_part.frequencies,
        reactant_frequencies: reactant_part.frequencies,
    })
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn a_soft_vibration_has_an_error_bound_or_is_refused() {
        // Two modes with the curvatures `soft` and 1, turned against the coordinates.
        let split = RigidSplit::new(&[0.0; 2], &[1.0; 2], false).unwrap();
        let (sin, cos) = 0.6_f64.sin_cos();
        for power in 1..=18 {
            let soft = 10.0_f64.powi(-power);
            let mixed = (soft - 1.0) * sin * cos;
            let block = array![
                [soft * cos * cos + sin * sin, mixed],
                [mixed, soft * sin * sin + cos * cos]
            ];
            let exact = -2.0 * LN_2 - log_sinh_positive(2.0 * soft.sqrt()) - log_sinh_positive(2.0);
            match harmonic_partition(&split, &block, 4.0, "well") {
                Ok(found) => {
                    let error = (found.log - exact).abs();
                    let bound = found.rounding;
                    assert!(error <= bound, "{soft:e}: {error:.2e} above {bound:.2e}");
                    assert!(power < 17, "{soft:e}: {bound:.2e}");
                }
                Err(refused) => assert!(power > 13, "{soft:e}: {refused}"),
            }
        }
    }

    /// What is left has no momentum and no angular momentum, and it is the whole velocity of a
    /// motion that has none.
    #[test]
    fn an_internal_velocity_neither_moves_nor_turns() {
        let bent = [0.1, 0.0, 0.2, 1.7, 0.3, -0.1, -0.4, 1.6, 0.5];
        let straight = [0.0, 0.0, 0.0, 0.6, 0.6, 0.6, -0.9, -0.9, -0.9];
        let masses = [16.0, 1.0, 2.0].map(|mass| [mass; 3]).concat();
        let velocity = [0.3, -0.2, 0.5, 0.1, 0.9, -0.4, -0.7, 0.2, 0.6];
        for (x, atoms) in [(bent, 3), (straight, 3), (bent, 2), (bent, 1)] {
            let (x, masses) = (&x[..3 * atoms], &masses[..3 * atoms]);
            let internal = internal_velocity(x, &velocity[..3 * atoms], masses).unwrap();
            let mut sums = [0.0; 6];
            for (atom, mass) in masses.iter().step_by(3).enumerate() {
                let [r, v] = [x, &internal].map(|v| [0, 1, 2].map(|k| v[3 * atom + k]));
                let parts = v.into_iter().chain(cross(r, v));
                sums.iter_mut()
                    .zip(parts)
                    .for_each(|(sum, part)| *sum += mass * part);
            }
            assert!(sums.iter().all(|sum| sum.abs() < 1e-12), "{sums:?}");
            let again = internal_velocity(x, &internal, masses).unwrap();
            let apart = again.iter().zip(&internal).map(|(a, b)| (a - b).abs());
            assert!(apart.fold(0.0, f64::max) < 1e-13);
            assert_eq!(blue_norm2(&internal) > 1e-3, atoms > 1);
        }
    }
}
