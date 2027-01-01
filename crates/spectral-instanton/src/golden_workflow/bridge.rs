//! Rows of the `golden-rule` command for two states that couple only through a third one.
//!
//! [`crate::bridge_state`] has the rate through a bridge that is only passed. The rate of the two
//! steps over a populated bridge, with the way back from it, is next to it. A row is `ok` where
//! the first step is slow against the rate through the bridge, and `approximate` with the sum of
//! both and a wide error where it is not.

use std::path::{Path, PathBuf};
use std::time::Instant;

use rgsafemath_core::{exact_dot_f64, exp_certified, ln_certified};
use serde::{Deserialize, Serialize};

use super::molecule::third_state::BridgedMolecule;
use super::{joined, no_number, SurfacesConfig, INVERSE_CM, KCAL_MOL};
use crate::bridge_state::path::{log_partition, ThreeStates};
use crate::bridge_state::quadratic::log_add;
use crate::bridge_state::ring::Surface;
use crate::bridge_state::End;
use crate::dft::AU_TIME_S;
use crate::diabatic_states::bridged::{BridgedStates, BridgedStatesConfig};
use crate::error::SiError;
use crate::linalg;
use crate::units::KB_HARTREE;
use crate::workflow::{optional, resolve_path, Refusal};

/// Largest `ln(1 + k_1 / k)` of a row that is `ok`, with the rate `k_1` of the first step to the
/// bridge and the rate `k` through it.
const PASSED: f64 = 0.1;
/// `ln` of what the integral over the times on the bridge can miss in such a row.
const COMPLETE: f64 = -5.0;
/// Smallest numerical error of `ln k`.
const NUMERICAL: f64 = 0.01;
/// Factor of the coupling order in the error.
const COUPLING_ORDER: f64 = 2.0;
/// What the error of an `approximate` row has more: at its lower end, at its upper end for states
/// that have a value everywhere, and there for a molecule.
const BELOW: f64 = 1.0;
const ABOVE: f64 = 0.7;
pub(super) const ABOVE_MOLECULE: f64 = 1.0;
/// The error without a path through the bridge.
const WITHOUT_PATH: f64 = 3.0;
/// The error of the resolution where only one has a result.
const UNCHECKED: f64 = 0.5;
/// Femtoseconds in the atomic unit of time.
const FEMTOSECONDS: f64 = AU_TIME_S * 1e15;

/// Two states and the bridge between them.
///
/// Either `states` has all three in coordinates of their own. Or `surfaces` has the outer two of a
/// molecule, `bridge` the third one, and the two couplings are numbers.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BridgeConfig {
    /// Masses in the order of the coordinates in the file of the states, or of the atoms.
    pub masses_amu: Vec<f64>,
    #[serde(default)]
    pub states: Option<BridgedStatesConfig>,
    #[serde(default)]
    pub surfaces: Option<SurfacesConfig>,
    #[serde(default)]
    pub bridge: Option<BridgeSurfaceConfig>,
    #[serde(default)]
    pub reactant_bridge_coupling_cm1: Option<f64>,
    #[serde(default)]
    pub bridge_product_coupling_cm1: Option<f64>,
}

/// The surface of the bridge of a molecule: an rgpot engine with its settings, or a file with its
/// energy, gradient and Hessian at the crossing point of the other two.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BridgeSurfaceConfig {
    #[serde(default)]
    pub engine: Option<PathBuf>,
    #[serde(default)]
    pub config: Option<PathBuf>,
    #[serde(default)]
    pub file: Option<PathBuf>,
}

impl BridgeConfig {
    pub(super) fn resolve(&mut self, base: &Path) {
        if let Some(states) = &mut self.states {
            states.resolve(base);
        }
        if let Some(surfaces) = &mut self.surfaces {
            surfaces.resolve(base);
        }
        if let Some(bridge) = &mut self.bridge {
            let paths = [&mut bridge.engine, &mut bridge.config, &mut bridge.file];
            for path in paths.into_iter().flatten() {
                resolve_path(base, path);
            }
        }
    }

    pub(super) fn couplings_cm1(&self) -> [(&'static str, Option<f64>); 2] {
        [
            (
                "model.reactant_bridge_coupling_cm1",
                self.reactant_bridge_coupling_cm1,
            ),
            (
                "model.bridge_product_coupling_cm1",
                self.bridge_product_coupling_cm1,
            ),
        ]
    }

    pub(super) fn build(&self) -> Result<Bridged, SiError> {
        match (
            &self.states,
            &self.surfaces,
            &self.bridge,
            self.reactant_bridge_coupling_cm1,
            self.bridge_product_coupling_cm1,
        ) {
            (Some(states), None, None, None, None) => BridgeModel::read(&self.masses_amu, states)
                .map(|model| Bridged::States(Box::new(model))),
            (None, Some(surfaces), Some(bridge), Some(first), Some(second)) => {
                let couplings = [first, second].map(|coupling| coupling * INVERSE_CM);
                BridgedMolecule::read(&self.masses_amu, surfaces, bridge, couplings)
                    .map(|molecule| Bridged::Molecule(Box::new(molecule)))
            }
            _ => Err(SiError::value(
                "a bridge needs either model.states with all three states, or model.surfaces, \
                 model.bridge, reactant_bridge_coupling_cm1 and bridge_product_coupling_cm1",
            )),
        }
    }
}

/// What the files of the three states were read as.
#[derive(Clone, Debug, Serialize)]
pub struct BridgeSummary {
    /// Names of the reactant, the bridge and the product.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub states: Option<[String; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coordinates: Option<Vec<String>>,
    pub masses_amu: Vec<f64>,
    pub minimum_bohr: Vec<f64>,
    pub reactant_frequencies_cm1: Vec<f64>,
    /// Lowest crossing of the reactant and the product, and its height above the minimum of the
    /// reactant.
    pub crossing_bohr: Vec<f64>,
    pub crossing_height_kcal_mol: f64,
    /// Energy of the bridge there above that of the crossing.
    pub bridge_above_crossing_kcal_mol: f64,
    pub reactant_bridge_coupling_cm1: f64,
    pub bridge_product_coupling_cm1: f64,
}

/// One temperature. A rate is the sum of the one through the bridge and that of the two steps.
#[derive(Clone, Debug, Serialize)]
pub struct BridgeRecord {
    pub temperature_k: f64,
    /// `ok`, `approximate` where the formula does not hold, or `refused` without any number.
    pub status: &'static str,
    pub rate_per_s: Option<f64>,
    /// `ln k` with `k` in inverse seconds.
    pub ln_rate: Option<f64>,
    /// Distance of `ln_rate` to the farther end of `ln_rate_range`. There is neither where the
    /// first step to the bridge has no rate, and for a molecule where the error of its outer two
    /// states alone is not known.
    pub ln_rate_error: Option<f64>,
    /// Where the exact `ln k` is expected.
    pub ln_rate_range: Option<[f64; 2]>,
    /// The rate through the bridge as if it had no population.
    pub through_bridge_per_s: Option<f64>,
    /// The two steps with the way back from the bridge. `None` where one of them is not known.
    pub two_step_rate_per_s: Option<f64>,
    /// The first step alone, which bounds the rate of the two.
    pub first_step_rate_per_s: Option<f64>,
    /// Energy of the bridge above that of the hop of the path without it.
    pub bridge_gap_kcal_mol: Option<f64>,
    /// The direct coupling of the outer states that has the rate through the bridge.
    pub effective_coupling_cm1: Option<f64>,
    /// Mean of the time that a path spends on the bridge, along the imaginary axis.
    pub mean_bridge_time_fs: Option<f64>,
    pub error_parts: Option<BridgeErrors>,
    /// Every call of the engines of a molecule in this row.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine_calls: Option<u64>,
    pub warning: Option<String>,
    pub refusal: Option<Refusal>,
    pub wall_seconds: f64,
}

/// Parts of the error of `ln k` for the rate through the bridge. The error of an `ok` row has them
/// and [`Self::two_steps`]. That of an `approximate` one also reaches over the two mechanisms.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct BridgeErrors {
    /// Resolution of the paths and of the integral over the times on the bridge, or for a molecule
    /// the error of the outer two states alone. `None` where that is not known, and then the row
    /// has no error.
    pub numerical: Option<f64>,
    /// Half of the next order in `hbar`, which is in the rate, and the squares of its parts. For a
    /// molecule with several vibrations the rate does not have it. This is then all of it, or 0
    /// where `numerical` has it.
    pub next_order: f64,
    /// The orders after the second one in each coupling.
    pub coupling: f64,
    /// Change of the couplings over the width of the path.
    pub coupling_change: f64,
    /// The bridge from the quadratic surfaces at the crossing point, for a molecule.
    pub quadratic_surfaces: f64,
    /// A second crossing of the outer states, or a second kind of it.
    pub other_crossings: f64,
    /// `ln(1 + k_1 / k)` with the rate of the first step.
    pub two_steps: f64,
}

impl BridgeErrors {
    /// `None` where a part is not known.
    pub(super) fn through_bridge(&self) -> Option<f64> {
        let sum = exact_dot_f64(
            &[
                self.numerical?,
                self.next_order,
                self.coupling,
                self.coupling_change,
                self.quadratic_surfaces,
                self.other_crossings,
            ],
            &[1.0; 6],
        );
        Some(sum)
    }
}

/// The rates of a row as `ln k` with `k` in inverse seconds, and how far they hold.
pub(super) struct Mechanisms {
    pub through_bridge: Option<f64>,
    pub first_step: Option<f64>,
    /// Whether the first step is an upper limit and not a rate.
    pub first_step_is_limit: bool,
    /// A rough value where `second_unknown` says why it is not known.
    pub second_step: Option<f64>,
    pub second_unknown: Option<&'static str>,
    pub errors: BridgeErrors,
    /// `ln` of the part of the integral over the times on the bridge that is missing.
    pub left: f64,
    /// Whether `through_bridge` has the integral over the times on the bridge or is an estimate.
    pub has_path: bool,
    /// Reasons against `ok` that the caller has.
    pub reasons: Vec<String>,
    /// What else the warning says.
    pub notes: Vec<String>,
    /// What the upper end of an `approximate` row has more.
    pub above: f64,
    pub gap: Option<f64>,
    pub effective_coupling: Option<f64>,
    pub mean_time: Option<f64>,
}

impl Mechanisms {
    /// `ln k` of both steps with the way back. Without the second step it is that of the first one,
    /// which is as fast as they can be.
    fn two_steps(&self) -> Option<f64> {
        let first = self.first_step?;
        Some(match self.second_step {
            Some(second) => first + second - log_add(first, second),
            None => first,
        })
    }

    pub fn row(
        mut self,
        temperature: f64,
        engine_calls: Option<u64>,
        started: Instant,
    ) -> BridgeRecord {
        let two_steps = self.two_steps();
        let known = two_steps.filter(|_| self.second_unknown.is_none());
        let passed = self.through_bridge.zip(self.first_step);
        self.errors.two_steps = passed.map_or(0.0, |(v, first)| log_add(v, first) - v);
        let own = self.errors.through_bridge();
        let missing = exp_certified(self.left.min(0.0));
        let mut reasons = std::mem::take(&mut self.reasons);
        let mut notes = std::mem::take(&mut self.notes);
        if own.is_none() && self.through_bridge.is_some() {
            reasons.push(
                "the error of the rate of the reactant and the product alone is not known, so \
                 there is none for the rate through the bridge"
                    .to_string(),
            );
        }
        if self.through_bridge.is_some() && self.first_step.is_none() {
            reasons.push(
                "the first step to the bridge has no rate here, so it is not known whether the \
                 bridge is populated, and ln_rate has no error"
                    .to_string(),
            );
        }
        if self.errors.two_steps >= PASSED {
            let what = if self.first_step_is_limit {
                "it is not known whether the bridge is populated: its first step has at most"
            } else {
                "the bridge is populated: its first step has"
            };
            reasons.push(format!(
                "{what} {:.1e} times the rate through the bridge. ln_rate is for a bridge in \
                 thermal equilibrium, through_bridge_per_s for a molecule that nothing disturbs, \
                 where heat does not fill the bridge, and first_step_rate_per_s for a first step \
                 without return",
                exp_certified(self.errors.two_steps) - 1.0
            ));
        }
        if self.has_path && self.left >= COMPLETE {
            reasons.push(
                "the paths stay on the bridge for as long as they can, so the time on it has no \
                 end of its own"
                    .to_string(),
            );
        }
        if let Some(why) = self.second_unknown.filter(|_| two_steps.is_some()) {
            let instead = match self.second_step {
                _ if self.through_bridge.is_none() || reasons.is_empty() => "",
                Some(_) => ". rate_per_s has a rough value of it",
                None => ". rate_per_s has the first step in place of both",
            };
            notes.push(format!(
                "the second step from the bridge is not known: {why}. So there is no \
                 two_step_rate_per_s, which is at most first_step_rate_per_s{instead}"
            ));
        } else if known.is_some() && self.first_step_is_limit {
            notes.push("two_step_rate_per_s is an upper limit too".into());
        }
        let found = match (self.through_bridge, two_steps) {
            (Some(v), _) if reasons.is_empty() => {
                let error = own.map(|own| own + self.errors.two_steps + 2.0 * missing);
                Some(("ok", v, error.map(|error| [v - error, v + error])))
            }
            (Some(v), steps) => {
                let steps = steps.unwrap_or(v);
                // The two steps add to the rate through the bridge and do not take from it.
                let lowest = if self.has_path { v } else { v.min(steps) };
                Some((
                    "approximate",
                    if two_steps.is_some() {
                        log_add(v, steps)
                    } else {
                        v
                    },
                    // Nothing bounds the rate from above without a first step.
                    own.zip(self.first_step).map(|(own, first)| {
                        [lowest - own - BELOW, log_add(v, first) + own + self.above]
                    }),
                ))
            }
            (None, Some(steps)) if known.is_some() => {
                let first = self.first_step.unwrap_or(steps);
                reasons.push("there is no rate through the bridge, only that of two steps".into());
                Some((
                    "approximate",
                    steps,
                    Some([steps - WITHOUT_PATH, first + WITHOUT_PATH]),
                ))
            }
            (None, _) => None,
        };
        let found = found.filter(|(_, value, range)| {
            value.is_finite() && range.iter().flatten().all(|end| end.is_finite())
        });
        let range = found.and_then(|(.., range)| range);
        let rate = |log: Option<f64>| log.map(exp_certified).filter(|rate| rate.is_finite());
        let value = found.map(|(_, value, _)| value);
        let warning = joined(reasons.into_iter().chain(notes));
        BridgeRecord {
            temperature_k: temperature,
            status: found.map_or("refused", |(status, ..)| status),
            rate_per_s: rate(value),
            ln_rate: value,
            ln_rate_error: value
                .zip(range)
                .map(|(value, [low, high])| (value - low).max(high - value)),
            ln_rate_range: range,
            through_bridge_per_s: rate(self.through_bridge),
            two_step_rate_per_s: rate(known),
            first_step_rate_per_s: rate(self.first_step),
            bridge_gap_kcal_mol: self.gap.map(|gap| gap / KCAL_MOL),
            effective_coupling_cm1: self.effective_coupling.map(|own| own / INVERSE_CM),
            mean_bridge_time_fs: self.mean_time.map(|time| time * FEMTOSECONDS),
            error_parts: found.map(|_| self.errors),
            engine_calls,
            refusal: found.is_none().then(|| match &warning {
                Some(why) if self.through_bridge.is_none() && known.is_none() => Refusal {
                    reason: format!("no rate through the bridge and none of two steps: {why}"),
                    ..no_number()
                },
                _ => no_number(),
            }),
            warning: warning.filter(|_| found.is_some()),
            wall_seconds: started.elapsed().as_secs_f64(),
        }
    }
}

/// Half of the next order and what may come after it.
pub(super) fn next_order(orders: &[f64], beyond: f64) -> f64 {
    0.5 * orders.iter().map(|order| order.abs()).sum::<f64>() + beyond
}

pub(super) fn coupling_order(squares: f64) -> f64 {
    COUPLING_ORDER * squares
}

/// Three states with a bridge between the outer two.
pub(super) enum Bridged {
    States(Box<BridgeModel>),
    Molecule(Box<BridgedMolecule>),
}

impl Bridged {
    pub fn modes(&self) -> usize {
        match self {
            Self::States(model) => model.states.masses.len(),
            Self::Molecule(molecule) => molecule.modes(),
        }
    }

    pub fn thermal_row(&self, temperature: f64) -> BridgeRecord {
        match self {
            Self::States(model) => model.thermal_row(temperature),
            Self::Molecule(molecule) => molecule.thermal_row(temperature),
        }
    }

    pub fn summary(&self) -> BridgeSummary {
        match self {
            Self::States(model) => model.summary(),
            Self::Molecule(molecule) => molecule.summary(),
        }
    }

    /// Hessians of all surfaces where the paths go, with the masses of their coordinates.
    pub fn hessians(&self) -> Vec<(Vec<f64>, Vec<f64>)> {
        match self {
            Self::States(model) => model.hessians(),
            Self::Molecule(molecule) => molecule.hessians(),
        }
    }
}

/// The states of a file with the vibrations of the reactant.
pub(super) struct BridgeModel {
    states: BridgedStates,
    frequencies: Vec<f64>,
}

impl BridgeModel {
    fn read(masses_amu: &[f64], config: &BridgedStatesConfig) -> Result<Self, SiError> {
        let states = BridgedStates::read(masses_amu, config)?;
        let [reactant, _, _] = states.mass_weighted();
        let hessian = reactant.local(&reactant.weighted(&states.minimum)).hessian;
        let curvatures = linalg::eigvalsh_values(&hessian, states.masses.len())?;
        Ok(Self {
            frequencies: curvatures
                .iter()
                .map(|curvature| curvature.sqrt())
                .collect(),
            states,
        })
    }

    fn hessians(&self) -> Vec<(Vec<f64>, Vec<f64>)> {
        let states = &self.states;
        let crossing = &states.crossings[0];
        let hessians = states.states.iter().map(|state| state.hessian(crossing));
        hessians
            .map(|hessian| (hessian, states.masses.clone()))
            .collect()
    }

    fn summary(&self) -> BridgeSummary {
        let states = &self.states;
        let crossing = &states.crossings[0];
        let height = states.states[0].energy(crossing);
        let [first, second] = [0, 1].map(|k| states.couplings[k].energy(crossing) / INVERSE_CM);
        BridgeSummary {
            states: Some(states.names.clone()),
            coordinates: Some(states.coordinates.clone()),
            masses_amu: states.masses_amu.clone(),
            minimum_bohr: states.minimum.clone(),
            reactant_frequencies_cm1: self.frequencies.iter().map(|w| w / INVERSE_CM).collect(),
            crossing_bohr: crossing.clone(),
            crossing_height_kcal_mol: height / KCAL_MOL,
            bridge_above_crossing_kcal_mol: (states.states[1].energy(crossing) - height) / KCAL_MOL,
            reactant_bridge_coupling_cm1: first,
            bridge_product_coupling_cm1: second,
        }
    }

    fn thermal_row(&self, temperature: f64) -> BridgeRecord {
        let started = Instant::now();
        let beta = 1.0 / (KB_HARTREE * temperature);
        let states = &self.states;
        let [reactant, bridge, product] = states.mass_weighted();
        let weighted = |x: &Vec<f64>| reactant.weighted(x);
        let minimum = weighted(&states.minimum);
        let [first, second] = states.bridge_crossings.each_ref().map(weighted);
        let direct = weighted(&states.crossings[0]);
        let log_couplings = |which: usize, y: &[f64]| {
            let x = reactant.unweighted(y);
            let value = states.couplings[which].energy(&x);
            let gradient = states.couplings[which].gradient(&x);
            let gradient = reactant.unweighted(&gradient);
            (
                rgsafemath_core::ln_certified(value.abs()),
                gradient.iter().map(|slope| slope / value).collect(),
            )
        };
        let model = ThreeStates {
            reactant: &reactant,
            bridge: &bridge,
            product: &product,
            minimum: &minimum,
            frequencies: &self.frequencies,
            crossings: [&first, &second, &direct],
            log_couplings: &log_couplings,
        };
        let shift = -log_partition(&self.frequencies, beta) - ln_certified(AU_TIME_S);
        let steps = [false, true].map(|second| {
            let (log, from) = model.log_step(second, beta).ok()?;
            Some((log + shift, from)).filter(|(log, _)| log.is_finite())
        });
        let mut found = Mechanisms {
            through_bridge: None,
            first_step: steps[0].map(|(log, _)| log),
            first_step_is_limit: steps[0].is_some_and(|(_, from)| from.is_limit()),
            second_step: steps[1].map(|(log, _)| log),
            second_unknown: steps[1]
                .is_none()
                .then_some("it has no path and no crossing"),
            errors: BridgeErrors {
                numerical: Some(0.0),
                ..BridgeErrors::default()
            },
            left: f64::NEG_INFINITY,
            has_path: false,
            reasons: Vec::new(),
            notes: (steps[0].and_then(|(_, from)| from.note()).into_iter())
                .chain(steps[1].and_then(|(_, from)| from.second_note()))
                .map(String::from)
                .collect(),
            above: ABOVE,
            gap: None,
            effective_coupling: None,
            mean_time: None,
        };
        // A second crossing of the outer states has paths of its own, which are not looked for.
        if let [lowest, next, ..] = states.crossings.as_slice() {
            let [lowest, next] = [lowest, next].map(|x| states.states[0].energy(x));
            found.errors.other_crossings =
                ln_certified(1.0 + exp_certified(beta * (lowest - next)));
        }
        match model.through(beta) {
            Ok(through) => {
                found.errors = BridgeErrors {
                    numerical: Some(match through.numerical {
                        Some(difference) => difference.max(NUMERICAL),
                        None => UNCHECKED,
                    }),
                    next_order: next_order(
                        &[through.time_order, through.point_order],
                        through.beyond,
                    ),
                    coupling: coupling_order(through.coupling_order),
                    coupling_change: through.coupling_width,
                    ..found.errors
                };
                found.through_bridge = Some(through.log + shift);
                found.left = through.left;
                found.has_path = true;
                found.gap = Some(through.gap);
                found.mean_time = Some(through.mean_time);
                let without_orders = through.log - through.time_order - through.point_order;
                found.effective_coupling =
                    Some(exp_certified(0.5 * (without_orders - through.log_direct)));
                if let Some(difference) = through.numerical.filter(|one| *one > UNCHECKED) {
                    found.reasons.push(format!(
                        "two resolutions of the paths differ by {difference:.2} in ln k"
                    ));
                }
                if through.end == End::Rises && through.left >= COMPLETE {
                    found.reasons.push(
                        "the paths with a long time on the bridge do not die out, which is the \
                         start of the two steps"
                            .to_string(),
                    );
                }
            }
            Err(_) => {
                if let Ok((log, gap)) = model.at_crossing(beta) {
                    found.through_bridge = Some(log + shift).filter(|log| log.is_finite());
                    found.gap = Some(gap);
                    found.errors.numerical = Some(WITHOUT_PATH);
                    found.reasons.push(
                        "no path through the bridge is found at this temperature, so its rate is \
                         that of the crossing with the coupling D_RB D_BP / gap"
                            .to_string(),
                    );
                }
            }
        }
        found.row(temperature, None, started)
    }
}

pub(super) const CSV_COLUMNS: [&str; 16] = [
    "temperature_k",
    "status",
    "rate_per_s",
    "ln_rate",
    "ln_rate_error",
    "ln_rate_low",
    "ln_rate_high",
    "through_bridge_per_s",
    "two_step_rate_per_s",
    "first_step_rate_per_s",
    "bridge_gap_kcal_mol",
    "effective_coupling_cm1",
    "mean_bridge_time_fs",
    "warning",
    "refusal_reason",
    "engine_calls",
];

pub(super) fn csv_cells(row: &BridgeRecord) -> Vec<String> {
    let end = |k: usize| optional(row.ln_rate_range.map(|range| range[k]));
    let cells: [String; CSV_COLUMNS.len()] = [
        row.temperature_k.to_string(),
        row.status.to_string(),
        optional(row.rate_per_s),
        optional(row.ln_rate),
        optional(row.ln_rate_error),
        end(0),
        end(1),
        optional(row.through_bridge_per_s),
        optional(row.two_step_rate_per_s),
        optional(row.first_step_rate_per_s),
        optional(row.bridge_gap_kcal_mol),
        optional(row.effective_coupling_cm1),
        optional(row.mean_bridge_time_fs),
        row.warning.clone().unwrap_or_default(),
        (row.refusal.as_ref()).map_or_else(String::new, |refusal| refusal.reason.clone()),
        row.engine_calls.map(|n| n.to_string()).unwrap_or_default(),
    ];
    cells.into()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A row with a small error and a first step at this distance from the rate, in `ln k`.
    fn row(first: Option<f64>, limit: bool) -> BridgeRecord {
        row_with(Some(10.0), first, limit)
    }

    fn row_with(through_bridge: Option<f64>, first: Option<f64>, limit: bool) -> BridgeRecord {
        rates(through_bridge, first, limit).row(300.0, None, Instant::now())
    }

    fn rates(through_bridge: Option<f64>, first: Option<f64>, limit: bool) -> Mechanisms {
        Mechanisms {
            through_bridge,
            first_step: first.map(|first| 10.0 + first),
            first_step_is_limit: limit,
            second_step: Some(30.0),
            second_unknown: None,
            errors: BridgeErrors {
                numerical: Some(0.01),
                ..BridgeErrors::default()
            },
            left: f64::NEG_INFINITY,
            has_path: true,
            reasons: Vec::new(),
            notes: vec!["a note on the first step".into()],
            above: ABOVE,
            gap: Some(-0.01),
            effective_coupling: None,
            mean_time: None,
        }
    }

    #[test]
    fn two_steps_have_no_rate_without_the_second_one() {
        let without = |through: Option<f64>, first: f64, second: Option<f64>| {
            let mut found = rates(through, Some(first), false);
            found.second_step = second;
            found.second_unknown = Some("its path ends");
            found.row(300.0, None, Instant::now())
        };
        for (first, status, second, text) in [
            (-10.0, "ok", Some(1.0), "at most first_step_rate_per_s"),
            (2.0, "approximate", Some(1.0), "a rough value of it"),
            (2.0, "approximate", None, "the first step in place of both"),
        ] {
            let row = without(Some(10.0), first, second);
            assert_eq!((row.status, row.two_step_rate_per_s), (status, None));
            assert!(row.first_step_rate_per_s.is_some() && row.ln_rate_range.is_some());
            let warning = row.warning.unwrap();
            for text in ["is not known: its path ends", text] {
                assert!(warning.contains(text), "{warning}");
            }
            assert_eq!(warning.contains("rate_per_s has"), status != "ok");
        }
        // Without a rate through the bridge there is nothing left.
        let row = without(None, 2.0, Some(1.0));
        assert_eq!((row.status, row.rate_per_s), ("refused", None));
        assert!(row.first_step_rate_per_s.is_some());
        assert!(row.refusal.unwrap().reason.contains("its path ends"));
    }

    #[test]
    fn an_upper_limit_of_the_first_step_is_one_of_both() {
        for limit in [true, false] {
            let row = row(Some(-10.0), limit);
            assert!(row.two_step_rate_per_s.is_some());
            let warning = row.warning.unwrap();
            let text = "two_step_rate_per_s is an upper limit too";
            assert_eq!(warning.contains(text), limit, "{warning}");
        }
    }

    #[test]
    fn a_populated_bridge_is_never_ok() {
        assert_eq!(row(Some(-10.0), false).status, "ok");
        for first in [-2.0, 0.0, 5.0] {
            let row = row(Some(first), false);
            assert_eq!(row.status, "approximate");
            let [low, high] = row.ln_rate_range.unwrap();
            // From an undisturbed molecule to a first step without return.
            assert!(low < 10.0 && high > log_add(10.0, 10.0 + first));
            let warning = row.warning.unwrap();
            for text in [
                "is populated",
                "through_bridge_per_s",
                "first_step_rate_per_s",
            ] {
                assert!(warning.contains(text), "{warning}");
            }
        }
    }

    #[test]
    fn a_bridge_whose_population_is_not_known_is_not_ok() {
        let none = row(None, false);
        assert_eq!(none.status, "approximate");
        assert_eq!((none.ln_rate_error, none.ln_rate_range), (None, None));
        assert!(none.through_bridge_per_s.is_some());
        let limit = row(Some(2.0), true);
        assert_eq!(limit.status, "approximate");
        assert!(limit.ln_rate_range.is_some());
        for row in [none, limit] {
            let warning = row.warning.unwrap();
            assert!(warning.contains("not known whether"), "{warning}");
            assert!(!warning.starts_with("the bridge is populated"), "{warning}");
        }
        let refusal = row_with(None, None, false).refusal.unwrap();
        assert!(refusal.reason.contains("a note"), "{}", refusal.reason);
    }
}
