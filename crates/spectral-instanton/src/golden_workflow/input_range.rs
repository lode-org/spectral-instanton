//! Values of a `golden-rule` or `any-coupling` configuration that are too large or too small to
//! work with.
//!
//! The limits are far from every system. Outside them a rate overflows or is zero, or the
//! path needs more memory than a computer has.

use super::molecule::SurfacesConfig;
use super::{Model, ModelConfig, INVERSE_CM};
use crate::error::SiError;
use crate::linalg;
use crate::nonadiabatic_lobatto::{mass_weighted, row_major};
use crate::units::KB_HARTREE;

/// The rate is proportional to the square of the coupling.
const COUPLING_CM1: [f64; 2] = [1e-100, 1e100];
const LARGEST_ENERGY_KCAL_MOL: f64 = 1e6;
const LARGEST_FREQUENCY_CM1: f64 = 1e6;
const LARGEST_TEMPERATURE_K: f64 = 1e6;
/// Sizes of the data of a crossing point.
const VIBRATION_CM1: [f64; 2] = [1e-3, 1e6];
const MASS_AMU: [f64; 2] = [1e-6, 1e6];
const MOMENT_AMU_BOHR2: [f64; 2] = [1e-6, 1e12];
const SLOPE_HARTREE_BOHR: [f64; 2] = [1e-10, 1e6];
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

fn require_between(key: &str, value: f64, limits: [f64; 2], unit: &str) -> Result<(), SiError> {
    let [smallest, largest] = limits;
    if (smallest..=largest).contains(&value.abs()) {
        return Ok(());
    }
    Err(SiError::value(format!(
        "{key} is {value:e} {unit}, and its size has to be from {smallest:e} to {largest:e} {unit}"
    )))
}

/// Both couplings of a bridge that has them as numbers.
fn require_bridge_couplings(couplings: [(&str, Option<f64>); 2]) -> Result<(), SiError> {
    for (key, value) in couplings {
        if let Some(value) = value {
            require_between(key, value, COUPLING_CM1, "cm^-1")?;
        }
    }
    Ok(())
}

/// Refuses a zero or endless coupling as well.
pub(super) fn require_coupling(value: f64) -> Result<(), SiError> {
    require_between("model.coupling_cm1", value, COUPLING_CM1, "cm^-1")
}

/// A list of the configuration with its key, limits and unit.
type Sizes<'a> = (&'static str, &'a [f64], [f64; 2], &'static str);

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
pub(super) fn require(temperatures: &[f64], model: &ModelConfig) -> Result<(), SiError> {
    for temperature in temperatures {
        require_at_most("temperatures", *temperature, LARGEST_TEMPERATURE_K, "K")?;
    }
    match model {
        ModelConfig::SpinBoson {
            reorganization_energy_kcal_mol,
            driving_force_kcal_mol,
            cutoff_cm1,
            oscillator_cm1,
            friction_cm1,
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
            for (key, value) in [
                ("model.cutoff_cm1", cutoff_cm1),
                ("model.oscillator_cm1", oscillator_cm1),
                ("model.friction_cm1", friction_cm1),
            ] {
                if let Some(value) = value {
                    require_at_most(key, *value, LARGEST_FREQUENCY_CM1, "cm^-1")?;
                }
            }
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
        ModelConfig::CrossingPoint {
            reduced_mass_amu,
            mean_gradient_hartree_bohr,
            gradient_difference_hartree_bohr,
            masses_amu,
            reactant_gradient_hartree_bohr,
            product_gradient_hartree_bohr,
            coupling_cm1,
            crossing_height_kcal_mol,
            reactant_frequencies_cm1,
            crossing_frequencies_cm1,
            reactant_moments_amu_bohr2,
            crossing_moments_amu_bohr2,
            ..
        } => {
            require_at_most(
                "model.crossing_height_kcal_mol",
                *crossing_height_kcal_mol,
                LARGEST_ENERGY_KCAL_MOL,
                "kcal/mol",
            )?;
            let sizes: [Sizes<'_>; 8] = [
                (
                    "model.reactant_frequencies_cm1",
                    reactant_frequencies_cm1,
                    VIBRATION_CM1,
                    "cm^-1",
                ),
                (
                    "model.crossing_frequencies_cm1",
                    crossing_frequencies_cm1,
                    VIBRATION_CM1,
                    "cm^-1",
                ),
                (
                    "model.reactant_moments_amu_bohr2",
                    reactant_moments_amu_bohr2.as_ref().map_or(&[], |own| own),
                    MOMENT_AMU_BOHR2,
                    "amu bohr^2",
                ),
                (
                    "model.crossing_moments_amu_bohr2",
                    crossing_moments_amu_bohr2.as_ref().map_or(&[], |own| own),
                    MOMENT_AMU_BOHR2,
                    "amu bohr^2",
                ),
                (
                    "model.masses_amu",
                    masses_amu.as_deref().unwrap_or_default(),
                    MASS_AMU,
                    "amu",
                ),
                (
                    "model.reduced_mass_amu",
                    reduced_mass_amu.as_slice(),
                    MASS_AMU,
                    "amu",
                ),
                (
                    "model.mean_gradient_hartree_bohr",
                    mean_gradient_hartree_bohr.as_slice(),
                    SLOPE_HARTREE_BOHR,
                    "hartree/bohr",
                ),
                (
                    "model.gradient_difference_hartree_bohr",
                    gradient_difference_hartree_bohr.as_slice(),
                    SLOPE_HARTREE_BOHR,
                    "hartree/bohr",
                ),
            ];
            for (key, values, limits, unit) in sizes {
                // The model refuses a value that is not positive.
                for value in values.iter().filter(|value| **value > 0.0) {
                    require_between(key, *value, limits, unit)?;
                }
            }
            for (key, gradient) in [
                (
                    "model.reactant_gradient_hartree_bohr",
                    reactant_gradient_hartree_bohr,
                ),
                (
                    "model.product_gradient_hartree_bohr",
                    product_gradient_hartree_bohr,
                ),
            ] {
                for component in gradient.iter().flatten().flatten() {
                    require_at_most(key, *component, SLOPE_HARTREE_BOHR[1], "hartree/bohr")?;
                }
            }
            require_coupling(*coupling_cm1)
        }
        ModelConfig::Diabatic { .. } => Ok(()),
        ModelConfig::Bridge(bridge) => {
            if let Some(SurfacesConfig::Quadratic {
                crossing_height_kcal_mol: Some(height),
                ..
            }) = &bridge.surfaces
            {
                require_height(*height)?;
            }
            require_bridge_couplings(bridge.couplings_cm1())
        }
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

/// Refuses a temperature that is too low for the vibrations of the reactant in any of its
/// wells or of either surface at a crossing point.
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
        Model::Diabatic(model) => {
            let summary = model.summary();
            let mut wavenumbers = summary.reactant_frequencies_cm1;
            for well in summary.other_wells {
                wavenumbers.extend(well.frequencies_cm1);
            }
            (wavenumbers, model.crossing_hessians())
        }
        Model::CrossingPoint(crossing) => (crossing.wavenumbers(), Vec::new()),
        Model::Bridge(model) => (model.summary().reactant_frequencies_cm1, model.hessians()),
        // The path of two lines has a closed form.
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
