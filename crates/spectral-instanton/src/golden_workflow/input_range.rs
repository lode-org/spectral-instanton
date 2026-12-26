//! Values of a `golden-rule` configuration that are too large or too small to work with.
//!
//! The limits are far from every system. Outside them a rate overflows or is zero, or the
//! path needs more memory than a computer has.

use super::molecule::SurfacesConfig;
use super::{GoldenConfig, Model, ModelConfig, INVERSE_CM};
use crate::error::SiError;
use crate::linalg;
use crate::nonadiabatic_lobatto::{mass_weighted, row_major};
use crate::units::KB_HARTREE;

/// The rate is proportional to the square of the coupling.
const COUPLING_CM1: [f64; 2] = [1e-100, 1e100];
const LARGEST_ENERGY_KCAL_MOL: f64 = 1e6;
const LARGEST_CUTOFF_CM1: f64 = 1e6;
const LARGEST_TEMPERATURE_K: f64 = 1e6;
/// Largest `beta hbar w` of the stiffest vibration. A path has a number of panels that is
/// proportional to it.
const COLDEST: f64 = 3e4;

fn require_at_most(key: &str, value: f64, largest: f64, unit: &str) -> Result<(), SiError> {
    if value.is_finite() && value.abs() > largest {
        return Err(SiError::value(format!(
            "{key} is {value:e} {unit}, and its size can be at most {largest:e} {unit}"
        )));
    }
    Ok(())
}

/// Refuses a zero or endless coupling as well.
fn require_coupling(value: f64) -> Result<(), SiError> {
    let [smallest, largest] = COUPLING_CM1;
    if (smallest..=largest).contains(&value.abs()) {
        return Ok(());
    }
    Err(SiError::value(format!(
        "model.coupling_cm1 is {value:e} cm^-1, and its size has to be from {smallest:e} to \
         {largest:e} cm^-1"
    )))
}

/// The minimum of the reactant is its lowest point, so every crossing point is above it.
fn require_height(value: f64) -> Result<(), SiError> {
    if value > 0.0 && value <= LARGEST_ENERGY_KCAL_MOL {
        return Ok(());
    }
    Err(SiError::value(format!(
        "model.surfaces.crossing_height_kcal_mol is {value:?} kcal/mol, and the crossing point has \
         to be above the minimum of the reactant, by at most {LARGEST_ENERGY_KCAL_MOL:e} kcal/mol"
    )))
}

/// Refuses a value of the configuration that is out of range by itself.
pub(super) fn require(config: &GoldenConfig) -> Result<(), SiError> {
    for temperature in config.temperatures.iter().flatten() {
        require_at_most("temperatures", *temperature, LARGEST_TEMPERATURE_K, "K")?;
    }
    match &config.model {
        ModelConfig::SpinBoson {
            reorganization_energy_kcal_mol,
            driving_force_kcal_mol,
            cutoff_cm1,
            coupling_cm1,
            ..
        } => {
            for (key, value) in [
                (
                    "model.reorganization_energy_kcal_mol",
                    *reorganization_energy_kcal_mol,
                ),
                ("model.driving_force_kcal_mol", *driving_force_kcal_mol),
            ] {
                require_at_most(key, value, LARGEST_ENERGY_KCAL_MOL, "kcal/mol")?;
            }
            require_at_most("model.cutoff_cm1", *cutoff_cm1, LARGEST_CUTOFF_CM1, "cm^-1")?;
            require_coupling(*coupling_cm1)
        }
        ModelConfig::CrossingLines { coupling_cm1, .. } => require_coupling(*coupling_cm1),
        ModelConfig::Molecule {
            coupling_cm1,
            surfaces,
            ..
        } => {
            if let SurfacesConfig::Quadratic {
                crossing_height_kcal_mol: Some(height),
                ..
            } = surfaces
            {
                require_height(*height)?;
            }
            require_coupling(*coupling_cm1)
        }
        ModelConfig::Diabatic { .. } => Ok(()),
    }
}

/// Largest frequency of a surface with this Hessian, as a wavenumber. An unstable direction
/// counts too, because a path needs as many panels for it.
fn stiffest_wavenumber(hessian: &[f64], masses: &[f64]) -> Result<f64, SiError> {
    let weighted = row_major(&mass_weighted(hessian, masses)?);
    let curvatures = linalg::eigvalsh_values(&weighted, masses.len())?;
    let largest = curvatures.iter().fold(0.0_f64, |most, k| most.max(k.abs()));
    Ok(largest.sqrt() / INVERSE_CM)
}

/// Refuses a temperature that is too low for the vibrations of the reactant at its minimum or
/// of either surface at a crossing point.
pub(super) fn require_warm(temperatures: &[f64], model: &Model) -> Result<(), SiError> {
    let (mut wavenumbers, crossings): (Vec<f64>, _) = match model {
        Model::SpinBoson(bath) => {
            let wavenumbers = bath.frequencies().iter().map(|w| w / INVERSE_CM);
            (wavenumbers.collect(), Vec::new())
        }
        Model::Molecule(molecule) => (
            molecule.summary().reactant_frequencies_cm1,
            molecule.crossing_hessians(),
        ),
        Model::Diabatic(model) => (
            model.summary().reactant_frequencies_cm1,
            model.crossing_hessians(),
        ),
        Model::CrossedLines(_) => return Ok(()),
    };
    for (hessian, masses) in &crossings {
        wavenumbers.push(stiffest_wavenumber(hessian, masses)?);
    }
    let stiffest = wavenumbers.into_iter().fold(0.0, f64::max);
    let coldest = stiffest * INVERSE_CM / (COLDEST * KB_HARTREE);
    match temperatures.iter().find(|kelvin| **kelvin < coldest) {
        None => Ok(()),
        Some(kelvin) => Err(SiError::value(format!(
            "temperatures has {kelvin:e} K, and this model needs at least {coldest:.2} K: at a lower \
             temperature its stiffest vibration, {stiffest:.0} cm^-1, is more than {COLDEST:e} times k_B T"
        ))),
    }
}
