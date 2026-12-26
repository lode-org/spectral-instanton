//! The stationary point behind the geometry of a file.
//!
//! `ln κ` compares the orbit with the saddle, and the orbit does not know the
//! geometry of the file. A distance `d` between that geometry and the saddle
//! changes the vibrations in first order and the energy in second order, so a
//! file with three decimals is off by far more than any error bar of the rate.
//! A linear molecule off its axis by the last decimal also gets a third
//! rotation.

use serde::Serialize;

use super::WorkflowConfig;
use crate::cbe::{saddle_modes, SaddleModes};
use crate::spectral::{self, ExternalMotion};
use crate::units::BOHR_TO_ANGSTROM;
use crate::{Pes, Phase, SiError};

/// Largest component of the gradient, in hartree per bohr, of a geometry that
/// is taken as it is.
const STATIONARY_GRADIENT: f64 = 1.0e-10;
/// Newton step of an atom, in bohr, that is the last one.
const FOUND: f64 = 1.0e-9;
/// Distance in bohr that an atom may move with the same modes.
const SAME_MODES: f64 = 1.0e-2;
/// Distance in bohr from the file at which an atom belongs to another structure.
const FARTHEST: f64 = 0.5;
/// Largest energy above or below the saddle, in units of the temperature, of a
/// geometry at which noisy forces end the search.
const LARGEST_OFFSET: f64 = 0.05;
/// Largest component of the gradient, in hartree per bohr, with which a
/// curvature that is not that of a saddle is left to the solver to refuse.
const NEARLY_STATIONARY: f64 = 1.0e-4;
const STEPS: usize = 60;
/// A molecule with a smaller ratio of the principal moments is linear, and
/// its atoms are put on the axis. The optimizer leaves them this close to it.
const LINEAR_MOMENT_RATIO: f64 = 1.0e-6;

/// The saddle that the rates refer to, where it is not the geometry of the file.
#[derive(Clone, Debug, Serialize)]
pub struct SaddleShift {
    /// Largest distance of an atom from its place in the file.
    pub moved_angstrom: f64,
    /// Energy of the saddle minus that of the file.
    pub energy_change_hartree: f64,
    /// Largest component of the gradient at the geometry of the file.
    pub gradient_hartree_per_bohr: f64,
    pub coordinates_angstrom: Vec<[f64; 3]>,
    /// Surface calls of the search, which the rows do not count.
    pub forces: u64,
    pub hvps: u64,
}

pub(super) struct Saddle {
    pub x: Vec<f64>,
    pub energy: f64,
    gradient: f64,
    forces: u64,
    hvps: u64,
}

impl Saddle {
    pub fn shift(&self, coordinates: &[f64], from: &[f64], energy: f64) -> SaddleShift {
        SaddleShift {
            moved_angstrom: farthest(coordinates, from) * BOHR_TO_ANGSTROM,
            energy_change_hartree: self.energy - energy,
            gradient_hartree_per_bohr: self.gradient,
            coordinates_angstrom: coordinates
                .chunks_exact(3)
                .map(|atom| [0, 1, 2].map(|i| atom[i] * BOHR_TO_ANGSTROM))
                .collect(),
            forces: self.forces,
            hvps: self.hvps,
        }
    }
}

/// The Newton step to the stationary point of the harmonic surface, and the
/// distance in energy `½ gᵀ|H|⁻¹g` from it.
pub(super) fn newton_step(
    modes: &SaddleModes,
    gradient: &[f64],
    masses: &[f64],
) -> (Vec<f64>, f64) {
    let mut step = vec![0.0; masses.len()];
    let mut offset = 0.0;
    for (curvature, mode) in modes.values.iter().zip(&modes.vectors) {
        let slope: f64 = (mode.iter().zip(gradient).zip(masses))
            .map(|((component, slope), mass)| component * slope / mass.sqrt())
            .sum();
        if slope != 0.0 {
            offset += 0.5 * slope * slope / curvature.abs();
        }
        for ((moved, component), mass) in step.iter_mut().zip(mode).zip(masses) {
            *moved -= component * slope / (curvature * mass.sqrt());
        }
    }
    (step, offset)
}

/// Put the atoms of an almost linear molecule on its axis, so that its bend
/// is not taken for a rotation about that axis.
pub(super) fn straighten(x: &mut [f64], masses: &[f64]) -> Result<(), SiError> {
    let inertia = spectral::principal_inertia(x, masses)?;
    let smallest = (0..3)
        .min_by(|a, b| inertia.moments[*a].total_cmp(&inertia.moments[*b]))
        .unwrap_or(0);
    let largest = inertia.moments.iter().copied().fold(0.0, f64::max);
    if x.len() < 9 || inertia.moments[smallest] > LINEAR_MOMENT_RATIO * largest {
        return Ok(());
    }
    let axis = inertia.axes[smallest];
    let total: f64 = masses.iter().step_by(3).sum();
    let mut origin = [0.0; 3];
    for (i, (value, mass)) in x.iter().zip(masses).enumerate() {
        origin[i % 3] += value * mass / total;
    }
    for block in x.chunks_mut(3) {
        let along: f64 = (0..3).map(|i| (block[i] - origin[i]) * axis[i]).sum();
        for i in 0..3 {
            block[i] = origin[i] + along * axis[i];
        }
    }
    Ok(())
}

/// Largest distance of an atom between two geometries.
fn farthest(x: &[f64], y: &[f64]) -> f64 {
    let moved: Vec<f64> = x.iter().zip(y).map(|(x, y)| x - y).collect();
    longest(&moved)
}

fn longest(step: &[f64]) -> f64 {
    let length = |atom: &[f64]| atom.iter().map(|value| value * value).sum::<f64>().sqrt();
    step.chunks(3).map(length).fold(0.0, f64::max)
}

fn unstable(modes: &SaddleModes) -> usize {
    modes.values.iter().filter(|value| **value < 0.0).count()
}

/// The saddle next to `start`, or `None` where `start` is taken as it is: it is
/// stationary, or its curvature is not that of a saddle and the solver says so.
pub(super) fn locate<P: Pes>(
    config: &WorkflowConfig,
    pes: &mut P,
    start: &[f64],
    masses: &[f64],
    molecule: bool,
    periodic: bool,
) -> Result<Option<Saddle>, SiError> {
    // The surrogate is an expansion about the geometry of the file.
    if config.pes.kind() == "gpridge" {
        return Ok(None);
    }
    pes.set_phase(Phase::Saddle);
    let mut forces = 0;
    let mut point = |pes: &mut P, x: &[f64]| -> Result<(f64, Vec<f64>), SiError> {
        forces += 1;
        let point = pes.try_evaluate(x, 1, x.len(), 1)?;
        match (point.energy.first(), point.gradient) {
            (Some(energy), Some(gradient))
                if energy.is_finite() && gradient.iter().all(|value| value.is_finite()) =>
            {
                Ok((*energy, gradient))
            }
            _ => Err(SiError::runtime(
                "the surface returned no finite energy and gradient at the saddle",
            )),
        }
    };
    let motion = |x: &mut [f64]| -> Result<ExternalMotion, SiError> {
        if !molecule || periodic {
            return Ok(spectral::external_motion(molecule, periodic, false));
        }
        straighten(x, masses)?;
        let linear = spectral::molecule_is_linear(x, masses)?;
        Ok(ExternalMotion::Molecule { linear })
    };
    let mut x = start.to_vec();
    let mut frame = motion(&mut x)?;
    let (mut energy, mut gradient) = point(pes, &x)?;
    let largest = |gradient: &[f64]| gradient.iter().fold(0.0_f64, |a, g| a.max(g.abs()));
    let given = largest(&gradient);
    if given <= STATIONARY_GRADIENT && x == start {
        return Ok(None);
    }
    let no_saddle = || {
        SiError::value(format!(
            "system.geometry is no saddle of this surface, and none was found within {:.2} \
             angstrom of it: the largest component of its gradient is {given:.1e} hartree/bohr. \
             Optimise the saddle on this surface first",
            FARTHEST * BOHR_TO_ANGSTROM
        ))
    };
    let mut modes = saddle_modes(pes, &x, masses, frame)?;
    let mut hvps = modes.products;
    if unstable(&modes) != 1 {
        return if given > NEARLY_STATIONARY {
            Err(no_saddle())
        } else {
            Ok(None)
        };
    }
    let mut of_modes = x.clone();
    let mut best = (f64::INFINITY, x.clone(), energy);
    for _ in 0..STEPS {
        if farthest(&x, &of_modes) > SAME_MODES {
            frame = motion(&mut x)?;
            modes = saddle_modes(pes, &x, masses, frame)?;
            hvps += modes.products;
            if unstable(&modes) != 1 {
                break;
            }
            of_modes.clone_from(&x);
        }
        let (step, offset) = newton_step(&modes, &gradient, masses);
        // Rounding or the noise of the forces ends the search.
        if offset.is_nan() || offset >= 0.5 * best.0 {
            break;
        }
        best = (offset, x.clone(), energy);
        for (value, moved) in x.iter_mut().zip(&step) {
            *value += moved;
        }
        if longest(&step) <= FOUND {
            // This step changes no digit of the energy.
            best.1.clone_from(&x);
            break;
        }
        if farthest(&x, start) > FARTHEST {
            break;
        }
        (energy, gradient) = point(pes, &x)?;
    }
    let (offset, mut x, energy) = best;
    let coldest = (config.temperatures.iter())
        .map(|temperature| super::effective_temperature(config, *temperature))
        .fold(f64::INFINITY, f64::min);
    let allowed = LARGEST_OFFSET * crate::KB_DEFAULT * coldest;
    if offset.is_nan() || offset > allowed {
        return Err(no_saddle());
    }
    motion(&mut x)?;
    if x == start {
        return Ok(None);
    }
    Ok(Some(Saddle {
        x,
        energy,
        gradient: given,
        forces,
        hvps,
    }))
}
