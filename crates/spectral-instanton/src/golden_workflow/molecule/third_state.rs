//! A molecule whose reactant and product couple only through a third state.
//!
//! The path is the one between the reactant and the product, and the bridge changes its rate by a
//! factor. That comes from the integral over the times on the bridge for the quadratic surfaces of
//! the three states at the crossing point, over the same without the bridge.

use std::cell::RefCell;
use std::time::Instant;

use rgsafemath_core::{exp_certified, ln_certified};

use super::{
    coordinate_masses, distance, engine_gate, force_calls, mass_weighted, per_root_mass, read_xyz,
    row_major, Channel, EngineGate, HvpMethod, Molecule, Quadratic, Rotation, State, SurfacePoint,
    SurfacesConfig, SAME_POINT,
};
use crate::bridge_state::path::log_partition;
use crate::bridge_state::quadratic::{at_crossing, AtCrossing};
use crate::dft::AU_TIME_S;
use crate::error::SiError;
use crate::golden_workflow::bridge::{
    coupling_order, next_order, BridgeErrors, BridgeRecord, BridgeSummary, BridgeSurfaceConfig,
    Mechanisms, ABOVE_MOLECULE,
};
use crate::golden_workflow::{INVERSE_CM, KCAL_MOL};
use crate::lower_adiabatic::Local;
use crate::units::KB_HARTREE;

/// Error of `ln k` that every row has, from quadratic surfaces for the bridge.
const SMALLEST_ERROR: f64 = 0.13;
/// Part of the distance between the factor of the bridge and `1 / gap^2` in the error, and what
/// it has more with the bridge below the crossing.
const FROM_GAP: f64 = 0.4;
const BELOW_CROSSING: [f64; 2] = [1.5, 0.5];
/// Largest error of the rate through the bridge in a row that is `ok`.
const LARGEST_ERROR: f64 = 0.7;
/// The error without an integral over the times on the bridge.
const WITHOUT_INTEGRAL: f64 = 3.0;

/// The outer states of a molecule, and the bridge at their crossing point.
pub(in crate::golden_workflow) struct BridgedMolecule {
    molecule: Molecule,
    /// With the energy from the minimum of the reactant.
    bridge: State,
    /// Of the bridge to the reactant and to the product.
    couplings: [f64; 2],
}

impl BridgedMolecule {
    pub fn read(
        masses_amu: &[f64],
        surfaces: &SurfacesConfig,
        bridge: &BridgeSurfaceConfig,
        couplings: [f64; 2],
    ) -> Result<Self, SiError> {
        let mut molecule = Molecule::read(masses_amu, surfaces)?;
        let bridge = match (surfaces, &bridge.engine, &bridge.config, &bridge.file) {
            (SurfacesConfig::Quadratic { reactant, .. }, None, None, Some(file)) => {
                let point = SurfacePoint::read(file)?;
                let reactant = SurfacePoint::read(reactant)?;
                if point.elements != reactant.elements
                    || distance(&point.coordinates_bohr, &reactant.coordinates_bohr) > SAME_POINT
                {
                    return Err(SiError::value(
                        "model.bridge.file has to be at the crossing point of the reactant and \
                         the product",
                    ));
                }
                let above = point.energy_hartree - reactant.energy_hartree;
                State {
                    energy: molecule.crossed[0].energy + above,
                    ..State::of_point(point)
                }
            }
            (SurfacesConfig::Rgpot { crossing, .. }, Some(engine), Some(config), None) => {
                let crossing = read_xyz(crossing, Some(masses_amu))?;
                let hessians = Some(HvpMethod::FourCall);
                let (gate, engine, _): (EngineGate, _, _) =
                    engine_gate(engine, config, hessians, None, false, None, &crossing)?;
                let mut state = State::of_engine(&RefCell::new(gate), &molecule.crossing)?;
                let engines = molecule.engines.as_mut();
                let engines =
                    engines.ok_or_else(|| SiError::value("the surfaces have no engine"))?;
                state.energy -= engines.zero;
                engines.first_calls += force_calls(&engine)?;
                state
            }
            _ => {
                return Err(SiError::value(
                    "model.bridge needs engine and config next to surfaces from rgpot engines, \
                     and file next to quadratic ones",
                ));
            }
        };
        Ok(Self {
            molecule,
            bridge,
            couplings: couplings.map(f64::abs),
        })
    }

    pub fn modes(&self) -> usize {
        self.molecule.modes()
    }

    pub fn molecule(&self) -> &Molecule {
        &self.molecule
    }

    /// Energy of the bridge over the reactant at the crossing point.
    fn gap(&self) -> f64 {
        self.bridge.energy - self.molecule.crossed[0].energy
    }

    pub fn summary(&self) -> BridgeSummary {
        let molecule = &self.molecule;
        let [first, second] = self.couplings.map(|coupling| coupling / INVERSE_CM);
        BridgeSummary {
            states: None,
            coordinates: None,
            masses_amu: molecule.masses_amu.clone(),
            minimum_bohr: molecule.minimum.clone(),
            reactant_frequencies_cm1: molecule.summary().reactant_frequencies_cm1,
            crossing_bohr: molecule.crossing.clone(),
            crossing_height_kcal_mol: molecule.crossed[0].energy / KCAL_MOL,
            bridge_above_crossing_kcal_mol: self.gap() / KCAL_MOL,
            reactant_bridge_coupling_cm1: first,
            bridge_product_coupling_cm1: second,
        }
    }

    pub fn hessians(&self) -> Vec<(Vec<f64>, Vec<f64>)> {
        let mut all = self.molecule.crossing_hessians();
        let masses = coordinate_masses(&self.molecule.masses_amu);
        all.push((self.bridge.hessian.clone(), masses));
        all
    }

    /// The bridge at the crossing points of one kind.
    fn at_kind(&self, channel: &Channel<'_>, beta: f64) -> Result<AtCrossing, SiError> {
        let local = |own: &Quadratic| Local {
            energy: own.energy,
            gradient: own.gradient.clone(),
            hessian: own.hessian.clone(),
        };
        let slope = per_root_mass(&self.bridge.gradient, &channel.masses);
        let columns = channel.split.internal.columns().into_iter();
        let weighted = mass_weighted(&self.bridge.hessian, &channel.masses)?;
        let bridge = Local {
            energy: self.bridge.energy,
            gradient: columns
                .map(|column| column.iter().zip(&slope).map(|(a, b)| a * b).sum())
                .collect(),
            hessian: row_major(&channel.split.reduce(&weighted)),
        };
        let [reactant, product] = channel.internal.each_ref().map(local);
        at_crossing([&reactant, &bridge, &product], beta, None)
    }

    pub fn thermal_row(&self, temperature: f64) -> BridgeRecord {
        let started = Instant::now();
        let beta = 1.0 / (KB_HARTREE * temperature);
        let gap = self.gap();
        let [first, second] = self.couplings;
        let over_gap = 1.0 / gap.abs().max(1.0 / beta);
        // The two states alone, with the coupling of a bridge that is far away.
        let row = self
            .molecule
            .thermal_row(temperature, first * second * over_gap);
        let per_second = ln_certified(AU_TIME_S);
        let kinds = self.molecule.channels(Rotation::Without);
        let all: Vec<AtCrossing> = kinds
            .iter()
            .flatten()
            .filter_map(|channel| self.at_kind(channel, beta).ok())
            .collect();
        let count: usize = (self.molecule.crossings.kinds.iter())
            .map(|kind| kind.count)
            .sum();
        let partition = log_partition(&self.molecule.frequencies, beta);
        let step = |which: usize| {
            let log = all.first()?.steps[which]?;
            let log = log + 2.0 * ln_certified(self.couplings[which]) + ln_certified(count as f64);
            Some(log - partition - per_second).filter(|log| log.is_finite())
        };
        let mut reasons: Vec<String> = Vec::new();
        let (alone, order) = match (row.ln_rate, row.classical_rate_per_s) {
            (Some(log), _) => {
                let order = row
                    .harmonic_ratio_to_exact
                    .map(|ratio| -ln_certified(ratio));
                (Some(log), order.filter(|order| order.is_finite()))
            }
            (None, Some(rate)) if rate > 0.0 => (Some(ln_certified(rate)), None),
            _ => (None, None),
        };
        if let Some(refusal) = &row.refusal {
            reasons.push(format!(
                "the reactant and the product have no path between them, so the rate is the \
                 classical one: {}",
                refusal.reason
            ));
        } else if row.status != "ok" {
            reasons.push(row.warning.clone().unwrap_or_else(|| {
                "the rate of the reactant and the product alone is approximate".to_string()
            }));
        }

        let factors: Vec<_> = all.iter().filter_map(|one| one.factor.as_ref()).collect();
        let main = factors.first().filter(|_| factors.len() == all.len());
        let away = |log: f64| (log - 2.0 * ln_certified(over_gap)).abs();
        let mut errors = BridgeErrors {
            numerical: row.ln_rate_error,
            next_order: next_order(&[order.unwrap_or(0.0)], 0.0),
            quadratic_surfaces: SMALLEST_ERROR,
            ..BridgeErrors::default()
        };
        if row.refusal.is_some() {
            errors.numerical = Some(WITHOUT_INTEGRAL);
        }
        let factor = match main {
            Some(found) => {
                errors.quadratic_surfaces += FROM_GAP * away(found.log);
                if gap <= 0.0 {
                    let [more, constant] = BELOW_CROSSING;
                    errors.quadratic_surfaces += more * away(found.log) + constant;
                    reasons.push("the bridge is below the crossing point".to_string());
                }
                errors.coupling = coupling_order(
                    (first * first + second * second) * found.mean_time * found.mean_time,
                );
                errors.other_crossings = (factors.iter())
                    .map(|other| (other.log - found.log).abs())
                    .fold(0.0, f64::max);
                found.log
            }
            None => {
                errors.quadratic_surfaces += WITHOUT_INTEGRAL + (beta * gap).abs();
                reasons.push(
                    "the integral over the time on the bridge has no value for the quadratic \
                     surfaces of the crossing point, so the coupling is D_RB D_BP / gap"
                        .to_string(),
                );
                2.0 * ln_certified(over_gap)
            }
        };
        let own = errors.through_bridge();
        if let Some(own) = own.filter(|own| reasons.is_empty() && *own >= LARGEST_ERROR) {
            reasons.push(format!(
                "the error of the rate through the bridge is {own:.2} in ln k, mostly because the \
                 surfaces of the bridge are quadratic here"
            ));
        }
        let correction = order.unwrap_or(0.0) + factor - 2.0 * ln_certified(over_gap);
        let found = Mechanisms {
            through_bridge: alone.map(|log| log + correction),
            first_step: step(0),
            second_step: step(1),
            errors,
            left: main.map_or(f64::NEG_INFINITY, |found| found.left),
            has_path: main.is_some(),
            reasons,
            above: ABOVE_MOLECULE,
            gap: Some(gap),
            effective_coupling: Some(first * second * exp_certified(0.5 * factor)),
            mean_time: main.map(|found| found.mean_time),
        };
        found.row(temperature, row.engine_calls, started)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{lose_the_noise, pyramid, LIGHT};
    use super::*;
    use crate::golden_workflow::bridge::csv_cells;

    /// The bridge has the shape of the reactant, 25 kcal/mol higher.
    fn bridged(molecule: Molecule) -> BridgedMolecule {
        let mut bridge = molecule.crossed[0].clone();
        bridge.energy += 0.04;
        BridgedMolecule {
            molecule,
            bridge,
            couplings: [1e-3, 1e-3],
        }
    }

    #[test]
    fn a_rate_without_a_known_error_has_none_through_a_bridge() {
        let known = bridged(pyramid([LIGHT; 3], true)).thermal_row(4_000.0);
        let part = |row: &BridgeRecord| row.error_parts.unwrap().numerical;
        assert!(known.ln_rate_error.is_some() && part(&known).is_some());

        let mut molecule = pyramid([LIGHT; 3], true);
        lose_the_noise(&mut molecule);
        let row = bridged(molecule).thermal_row(4_000.0);
        assert_eq!((row.status, row.ln_rate), ("approximate", known.ln_rate));
        assert_eq!((row.ln_rate_error, row.ln_rate_range), (None, None));
        assert_eq!(part(&row), None);
        let warning = row.warning.clone().unwrap();
        for text in [
            "the engine gave no forces",
            "is not known, so there is none",
        ] {
            assert!(warning.contains(text), "{warning}");
        }
        let cells = csv_cells(&row);
        assert!(cells[4..7].iter().all(String::is_empty), "{cells:?}");
    }
}
