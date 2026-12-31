//! A molecule whose reactant and product couple only through a third state.
//!
//! The path is the one between the reactant and the product, and the bridge changes its rate by a
//! factor. That comes from the integral over the times on the bridge, over the same without the
//! bridge, see [`super::bridge_factor`].

use std::cell::{OnceCell, RefCell};
use std::time::Instant;

use rgsafemath_core::{exp_certified, ln_certified};

use super::bridge_factor::{AtKind, Place};
use super::level_mean::BoundProduct;
use super::{
    coordinate_masses, distance, engine_gate, force_calls, read_xyz, Channel, Cost, EngineGate,
    HvpMethod, LobattoGoldenRate, Molecule, OppositeOrders, Rotation, State, SurfacePoint,
    SurfacesConfig, CHOICE_OF_PATH, SAME_POINT,
};
use crate::bridge_state::path::log_partition;
use crate::dft::AU_TIME_S;
use crate::error::SiError;
use crate::golden_workflow::bridge::{
    coupling_order, next_order, BridgeErrors, BridgeRecord, BridgeSummary, BridgeSurfaceConfig,
    Mechanisms, ABOVE_MOLECULE,
};
use crate::golden_workflow::bond::level_rates::ProductLimit;
use crate::golden_workflow::{INVERSE_CM, KCAL_MOL};
use crate::units::KB_HARTREE;
use crate::workflow::FOUR_CALL_STEP_BOHR;

/// Largest error of the rate through the bridge in a row that is `ok`.
const LARGEST_ERROR: f64 = 0.7;
/// The error without an integral over the times on the bridge.
const WITHOUT_INTEGRAL: f64 = 3.0;

/// The outer states of a molecule, and the bridge at their crossing point.
pub(in crate::golden_workflow) struct BridgedMolecule {
    molecule: Molecule,
    /// With the energy from the minimum of the reactant.
    bridge: State,
    engine: Option<RefCell<EngineGate>>,
    /// Of the bridge to the reactant and to the product.
    couplings: [f64; 2],
    /// Where the bridge of two atoms lets their bond go, once a row asked for it.
    limit: OnceCell<Option<ProductLimit>>,
}

impl BridgedMolecule {
    pub fn read(
        masses_amu: &[f64],
        surfaces: &SurfacesConfig,
        bridge: &BridgeSurfaceConfig,
        couplings: [f64; 2],
    ) -> Result<Self, SiError> {
        let mut molecule = Molecule::read(masses_amu, surfaces)?;
        let mut own_engine = None;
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
                let step = Some(FOUR_CALL_STEP_BOHR);
                let (gate, engine, _): (EngineGate, _, _) =
                    engine_gate(engine, config, hessians, step, false, None, &crossing)?;
                let gate = RefCell::new(gate);
                let mut state = State::of_engine(&gate, &molecule.crossing)?;
                let engines = molecule.engines.as_mut();
                let engines =
                    engines.ok_or_else(|| SiError::value("the surfaces have no engine"))?;
                state.energy -= engines.zero;
                engines.first_calls += force_calls(&engine)?;
                own_engine = Some(gate);
                state
            }
            _ => {
                return Err(SiError::value(
                    "model.bridge needs engine and config next to surfaces from rgpot engines, \
                     and file next to quadratic ones",
                ));
            }
        };
        molecule.has_bridge = true;
        Ok(Self {
            molecule,
            bridge,
            engine: own_engine,
            couplings: couplings.map(f64::abs),
            limit: OnceCell::new(),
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

    /// What a row of two atoms says of a step whose last state holds their bond at the energy of
    /// its hop. A step without a rate in the row has nothing to say.
    fn bound_steps(&self, found: &AtKind) -> Option<String> {
        let [first, second] = found.steps.map(|step| step.is_some());
        let has_both = first && second && found.second_unknown.is_none();
        let below = |limit: Option<ProductLimit>, hop: Option<f64>| {
            Some(limit?.energy - hop?).filter(|below| *below > 0.0)
        };
        let bridge = || {
            let limit = || self.molecule.limit_of(self.engine.as_ref()?);
            *self.limit.get_or_init(limit)
        };
        let held = [
            first.then(|| below(bridge(), found.hops[0])).flatten(),
            has_both
                .then(|| below(self.molecule.product_limit(), found.hops[1]))
                .flatten(),
        ];
        let rates = match held {
            [None, None] => return None,
            [Some(_), _] if has_both => "first_step_rate_per_s and two_step_rate_per_s hold",
            [Some(_), _] => "first_step_rate_per_s holds",
            [None, Some(_)] => "two_step_rate_per_s holds",
        };
        let names = [("bridge", "first"), ("product", "second")];
        let places = names.iter().zip(held).filter_map(|((state, step), below)| {
            let place = format!("the {state} holds the bond at the energy of the {step} step");
            below.map(|below| match below.is_finite() {
                true => format!("{place}, {:.1} kcal/mol below its limit", below / KCAL_MOL),
                false => place,
            })
        });
        let places: Vec<String> = places.collect();
        Some(format!(
            "{}. Without a width the rate between bound levels is not defined, so {rates} only for \
             an average over them",
            places.join(", and ")
        ))
    }

    pub fn thermal_row(&self, temperature: f64) -> BridgeRecord {
        let started = Instant::now();
        let beta = 1.0 / (KB_HARTREE * temperature);
        let gap = self.gap();
        let [first, second] = self.couplings;
        let over_gap = 1.0 / gap.abs().max(1.0 / beta);
        // The two states alone, with the coupling of a bridge that is far away.
        let calls = || {
            let own = (self.engine.as_ref()).map_or(0, |engine| engine.borrow().calls());
            self.molecule.engine_calls().map(|outer| outer + own)
        };
        let calls_before = calls();
        let (row, crossed) =
            self.molecule
                .row_of_paths(temperature, first * second * over_gap, true);
        let per_second = ln_certified(AU_TIME_S);
        let channels = self.molecule.channels(Rotation::Without);
        let with_paths = crossed.len() == self.molecule.crossings.kinds.len();
        let places: Vec<(&Channel<'_>, Option<&LobattoGoldenRate>)> = if with_paths {
            (crossed.iter())
                .map(|one| (&one.channel, Some(&one.path)))
                .collect()
        } else {
            let channels = channels.iter().flatten();
            channels.map(|channel| (channel, None)).collect()
        };
        let crossings = &self.molecule.crossings;
        let ways: f64 = (crossings.kinds.iter())
            .map(|kind| crossings.ways(kind))
            .sum();
        let partition = log_partition(&self.molecule.frequencies, beta);
        // What `ln(k Z)` of a step at a coupling of 1 lacks to be the logarithm of its rate.
        let of_step = |which: usize| {
            2.0 * ln_certified(self.couplings[which]) + ln_certified(ways) - partition - per_second
        };
        let over_first_step =
            (row.ln_rate).map(|log| log - 2.0 * ln_certified(over_gap) - of_step(0));
        // The warning of a row that is not `ok` is among the reasons below.
        let choice = (places.iter())
            .filter(|_| row.status == "ok")
            .filter_map(|(channel, path)| channel.opposite_orders((*path)?, beta, CHOICE_OF_PATH));
        let choice = OppositeOrders::worst(choice);
        let all: Vec<AtKind> = (places.into_iter())
            .filter_map(|(channel, path)| {
                let without_rotation = (channels.iter().flatten())
                    .find(|one| std::ptr::eq(one.kind, channel.kind))
                    .unwrap_or(channel);
                let place = Place {
                    channel,
                    without_rotation,
                    path,
                    bridge: &self.bridge,
                    bridge_engine: self.engine.as_ref(),
                    beta,
                    over_first_step,
                };
                place.find().ok()
            })
            .collect();
        let flat = self.molecule.require_reactant_bend(beta).is_err();
        let step = |which: usize| {
            if flat {
                return None;
            }
            let log = all.first()?.steps[which]?;
            Some(log + of_step(which)).filter(|log| log.is_finite())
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
        if let Some(refusal) = row.refusal.as_ref().filter(|_| alone.is_none()) {
            reasons.push(refusal.reason.clone());
        } else if let Some(refusal) = &row.refusal {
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

        let bound = self.molecule.bound_at_the_hop(beta, &crossed);
        let bound = bound.filter(|_| alone.is_some());
        reasons.extend(bound.iter().map(BoundProduct::warning));
        // A row with a rate has this in its own warning.
        let parabolas = self.molecule.only_parabolas().filter(|_| alone.is_some());
        reasons.extend(parabolas.iter().filter(|_| row.refusal.is_some()).cloned());
        // With more atoms this is in the warning of the row.
        if self.molecule.modes() == 1 && bound.is_none() && row.ln_rate.is_some() {
            let mut cost = Cost::default();
            reasons.extend(self.molecule.next_to_the_opening(beta, &mut cost));
        }

        let factors: Vec<_> = all.iter().filter_map(|one| one.factor.as_ref()).collect();
        let main = factors.first().filter(|_| factors.len() == all.len());
        // For one vibration the ratio of the harmonic surfaces is the next order of the rate. With
        // more of them it is only a measure of the error, see [`super::super::miss`], and mostly
        // `ln_rate_error` has it already.
        let order = order.unwrap_or(0.0);
        let (in_rate, next_order) = if self.molecule.modes() == 1 {
            (order, next_order(&[order], 0.0))
        } else if channels.iter().flatten().all(Channel::can_miss) {
            (0.0, 0.0)
        } else {
            (0.0, order.abs())
        };
        let mut errors = BridgeErrors {
            numerical: row.ln_rate_error.filter(|_| bound.is_none()),
            next_order,
            ..BridgeErrors::default()
        };
        if row.refusal.is_some() && bound.is_none() && parabolas.is_none() {
            errors.numerical = Some(WITHOUT_INTEGRAL);
        }
        let factor = match main {
            Some(found) => {
                errors.quadratic_surfaces = found.error;
                if found.only_crossing {
                    reasons.push(
                        "the integral over the time on the bridge has no value with the states \
                         along the path, so the surfaces are the quadratic ones of the crossing \
                         point"
                            .to_string(),
                    );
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
                errors.quadratic_surfaces = WITHOUT_INTEGRAL + (beta * gap).abs();
                reasons.push(
                    "the integral over the time on the bridge has no value, so the coupling is \
                     D_RB D_BP / gap"
                        .to_string(),
                );
                2.0 * ln_certified(over_gap)
            }
        };
        let own = errors.through_bridge();
        if let Some(own) = own.filter(|own| reasons.is_empty() && *own >= LARGEST_ERROR) {
            reasons.push(format!(
                "the error of the rate through the bridge is {own:.2} in ln k, and at most \
                 {LARGEST_ERROR} is accepted"
            ));
        }
        let correction = in_rate + factor - 2.0 * ln_certified(over_gap);
        let found = Mechanisms {
            through_bridge: alone.map(|log| log + correction),
            first_step: step(0),
            first_step_is_limit: all.first().is_some_and(|one| one.limit),
            second_step: step(1),
            second_unknown: all.first().and_then(|one| one.second_unknown),
            errors,
            left: main.map_or(f64::NEG_INFINITY, |found| found.left),
            has_path: main.is_some(),
            reasons,
            notes: (all.first().and_then(|one| one.note).into_iter())
                .map(String::from)
                .chain(all.first().and_then(|one| self.bound_steps(one)))
                .chain(choice.map(|orders| orders.warning()))
                .collect(),
            above: ABOVE_MOLECULE,
            gap: Some(gap),
            effective_coupling: Some(first * second * exp_certified(0.5 * factor)),
            mean_time: main.map(|found| found.mean_time),
        };
        let engine_calls = calls().zip(calls_before).map(|(now, before)| now - before);
        found.row(temperature, engine_calls, started)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{
        bond_with_a_bound_product, bond_with_engines, in_opposite_orders, lose_the_noise,
        one_is_linear, pyramid, steep_pyramid, LIGHT,
    };
    use super::*;
    use crate::golden_workflow::bridge::csv_cells;

    /// The bridge has the shape of the reactant, 25 kcal/mol higher.
    fn bridged(molecule: Molecule) -> BridgedMolecule {
        let mut bridge = molecule.crossed[0].clone();
        bridge.energy += 0.04;
        BridgedMolecule {
            molecule,
            bridge,
            engine: None,
            couplings: [1e-3, 1e-3],
            limit: OnceCell::new(),
        }
    }

    /// The effective coupling is that of a direct rate which is as fast. With one linear structure
    /// the error of that rate does not have the ratio.
    #[test]
    fn with_several_vibrations_the_harmonic_ratio_is_an_error_and_no_factor() {
        for (molecule, temperature, is_in_direct) in [
            (steep_pyramid(1, 1.3), 300.0, true),
            (one_is_linear(true), 1_000.0, false),
        ] {
            let three = bridged(molecule);
            let row = three.thermal_row(temperature);
            let coupling = row.effective_coupling_cm1.unwrap() * INVERSE_CM;
            let direct = three.molecule.thermal_row(temperature, coupling);
            let ratio = direct.harmonic_ratio_to_exact.unwrap().ln().abs();
            assert!(ratio > 0.01, "{ratio}");
            let off = (row.through_bridge_per_s.unwrap() / direct.rate_per_s.unwrap()).ln();
            assert!(off.abs() < 1e-9, "{off} {ratio}");
            let parts = row.error_parts.unwrap();
            let numerical = parts.numerical.unwrap();
            assert!((numerical - direct.ln_rate_error.unwrap()).abs() < 1e-9);
            assert_eq!(parts.next_order == 0.0, is_in_direct);
            assert!(numerical + parts.next_order > ratio);
        }
    }

    #[test]
    fn a_bridge_has_the_error_for_the_choice_of_the_path_too() {
        let row = bridged(in_opposite_orders()).thermal_row(2_000.0);
        assert_eq!(row.error_parts.unwrap().numerical, Some(CHOICE_OF_PATH));
        assert!(row.ln_rate_error.unwrap() >= CHOICE_OF_PATH);
        let warning = row.warning.unwrap();
        assert_eq!(
            warning.matches("have opposite orders").count(),
            1,
            "{warning}"
        );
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

    #[test]
    fn a_rate_between_bound_levels_has_no_error_through_a_bridge() {
        let row = bridged(bond_with_a_bound_product()).thermal_row(300.0);
        assert_eq!((row.status, row.ln_rate_error), ("approximate", None));
        assert!(row.ln_rate.is_some());
        assert_eq!(row.error_parts.unwrap().numerical, None);
        let warning = row.warning.unwrap();
        assert!(
            warning.contains("the product holds the bond at"),
            "{warning}"
        );
    }

    /// A bond of 1.83 bohr with a bridge, each state on an engine. A Morse curve has its lowest
    /// energy, depth, range and length.
    fn bonds_over_a_bridge(product: [f64; 4], bridge: [f64; 4]) -> BridgedMolecule {
        let morse = |[low, deep, wide, rest]: [f64; 4], r: f64| {
            let part = (-wide * (r - rest)).exp();
            let slope = 2.0 * deep * wide * part * (1.0 - part);
            let curvature = 2.0 * deep * wide * wide * part * (2.0 * part - 1.0);
            [low + deep * (1.0 - part).powi(2), slope, curvature]
        };
        let reactant = [0.0, 0.17, 1.2, 1.83];
        let gap = |r: f64| morse(product, r)[0] - morse(reactant, r)[0];
        let mut ends = [1.83, 3.0];
        for _ in 0..60 {
            let middle = 0.5 * (ends[0] + ends[1]);
            ends[usize::from(gap(middle) < 0.0)] = middle;
        }
        let bond = [1.83, ends[0]];
        let masses = [15.994_914_62, 1.007_825_03];
        let of = |last: [f64; 4]| {
            bond_with_engines(masses, bond, move |r, is_product| {
                morse(if is_product { last } else { reactant }, r)
            })
        };
        // The second state of another molecule is the bridge.
        let mut other = of(bridge);
        let bridge = other.crossed[1].clone();
        let engine = other.engines.take().map(|engines| {
            let [_, engine] = engines.states;
            engine
        });
        BridgedMolecule {
            molecule: of(product),
            bridge,
            engine,
            couplings: [1e-4, 1e-4],
            limit: OnceCell::new(),
        }
    }

    #[test]
    fn a_step_into_bound_levels_is_named() {
        let bound = [[-0.02, 0.15, 1.2, 2.7], [0.03, 0.15, 1.2, 2.3]];
        // Walls that fall to their limit.
        let [product, near, far] =
            [[-0.02, 4.0], [-0.02, 3.4], [0.01, 4.2]].map(|[low, rest]| [low, 0.002, 1.2, rest]);
        let first = "the bridge holds the bond at the energy of the first step, ";
        let second = "the product holds the bond at the energy of the second step, ";
        for (states, named, end) in [
            (
                bound,
                [true, true],
                "so first_step_rate_per_s and two_step_rate_per_s hold only for an average",
            ),
            (
                [product, bound[1]],
                [true, false],
                "so first_step_rate_per_s and two_step_rate_per_s hold only for an average",
            ),
            (
                [bound[0], near],
                [false, true],
                "so two_step_rate_per_s holds only for an average",
            ),
            ([product, far], [false, false], ""),
        ] {
            let row = bonds_over_a_bridge(states[0], states[1]).thermal_row(500.0);
            assert!(row.first_step_rate_per_s.is_some(), "{row:?}");
            assert_eq!(
                row.two_step_rate_per_s.is_some(),
                named != [false, false],
                "{row:?}"
            );
            let warning = row.warning.unwrap();
            let found = [first, second].map(|text| warning.contains(text));
            assert_eq!(found, named, "{warning}");
            assert!(warning.contains(end), "{warning}");
        }
    }

    /// The product holds the bond, but the second step is not known.
    #[test]
    fn a_step_without_a_rate_is_not_named() {
        let three = bonds_over_a_bridge([-0.02, 0.15, 1.2, 2.7], [0.01, 0.002, 1.2, 4.2]);
        let row = three.thermal_row(500.0);
        assert_eq!(row.two_step_rate_per_s, None);
        let warning = row.warning.unwrap();
        assert!(
            warning.contains("the second step from the bridge is not known"),
            "{warning}"
        );
        assert!(!warning.contains("of the second step"), "{warning}");
    }

    #[test]
    fn a_bridge_that_falls_along_a_vibration_has_no_first_step() {
        let mut molecule = bridged(pyramid([LIGHT; 3], true));
        let stable = molecule.thermal_row(4_000.0);
        assert!(stable.first_step_rate_per_s.is_some() && stable.ln_rate_range.is_some());

        for curvature in &mut molecule.bridge.hessian {
            *curvature *= -0.1;
        }
        let row = molecule.thermal_row(4_000.0);
        assert_eq!(row.status, "approximate");
        assert_eq!(
            (row.first_step_rate_per_s, row.two_step_rate_per_s),
            (None, None)
        );
        assert!(row.through_bridge_per_s.is_some());
        assert_eq!((row.ln_rate_error, row.ln_rate_range), (None, None));
        let warning = row.warning.unwrap();
        for text in ["falls along a vibration", "not known whether the bridge"] {
            assert!(warning.contains(text), "{warning}");
        }
    }

    #[test]
    fn a_first_step_far_from_the_crossing_point_is_not_known() {
        // The bridge has the slopes of the product, so it meets the reactant close by. The atoms
        // swing the farther around that place the hotter they are.
        let mut molecule = bridged(pyramid([LIGHT; 3], true));
        molecule.bridge.energy = molecule.molecule.crossed[0].energy + 0.01;
        molecule.bridge.gradient = molecule.molecule.crossed[1].gradient.clone();
        let near = molecule.thermal_row(1_000.0);
        assert!(near.first_step_rate_per_s.is_some(), "{:?}", near.warning);
        // The bridge falls beside the product and never meets it, so there is no second step.
        assert_eq!(near.two_step_rate_per_s, None);
        let warning = near.warning.unwrap();
        assert!(!warning.contains("first step to"), "{warning}");
        assert!(warning.contains("second step from the bridge is not known"));
        let far = molecule.thermal_row(4_000.0);
        assert_eq!(far.status, "approximate");
        assert_eq!(
            (far.first_step_rate_per_s, far.two_step_rate_per_s),
            (None, None)
        );
        assert!(far.through_bridge_per_s.is_some());
        let warning = far.warning.unwrap();
        for text in ["too far from the crossing", "not known whether the bridge"] {
            assert!(warning.contains(text), "{warning}");
        }
    }
}
