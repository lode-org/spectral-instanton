//! Rows of the `golden-rule` command for diabatic states in coordinates of their own.
//!
//! [`crate::diabatic_states`] reads them. The rate is the sum over the paths from each well of
//! the reactant through each crossing, and the wells are in equilibrium with each other.

use std::ops::{Deref, RangeInclusive};
use std::time::Instant;

use rgsafemath_core::{blue_norm2, exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};
use serde::Serialize;

use super::bound_to_free::{BoundToFree, ExactRate};
use super::line_integral::{beside_barrier, integral_over_leading};
use super::line_paths::{CrossingLines, LinePath};
use super::{
    far_from_exact, instanton, joined, refused, GoldenRecord, ThermalPaths, INVERSE_CM, KCAL_MOL,
};
use crate::dft::AU_TIME_S;
use crate::diabatic_states::{DiabaticStates, Polynomial, StatesConfig};
use crate::error::{GoldenRefusal, SiError};
use crate::golden::DiabaticPair;
use crate::linalg;
use crate::nonadiabatic_lobatto::{
    lobatto_golden_rule_guided_rate, lobatto_golden_rule_rate, mass_weighted, na_tst_and_wc_rate,
    per_root_mass, reactant_partition, row_major, CrossingPoint, LobattoGoldenOptions,
    LobattoGoldenRate, LobattoGoldenSeed, NaTstWcRate, ReactantCheck, ReactantWell,
};
use crate::rearrangements::distance;
use crate::units::KB_HARTREE;
use crate::workflow::Refusal;

/// Smallest part of the thermal time on either state at the start.
const START_SHARE: f64 = 0.1;
/// Largest time on the reactant at the start of an inverted path, in thermal times.
const INVERTED_SHARE: f64 = 2.0;

/// Largest change of the coupling over the width of the reactant, relative to its value at the
/// hop. The rate has the square of the value and misses about the square of this change.
const COUPLING_CHANGE: f64 = 0.5;

/// Range of the thermal integral over the energy, divided by its value by steepest descent, that
/// needs no warning.
///
/// For model A of Ye et al. (2025), four other tilts of its wells and two of model B the instanton
/// rates within 10 % of the exact ones had 0.92 to 1.19. Those that had less than 0.9 were 1.10 to
/// 2.2 times the exact rate, and those that had more than 1.2 were 0.54 to 0.77 times it.
const STEEPEST_DESCENT: RangeInclusive<f64> = 0.9..=1.2;

/// The warning where the integral over the energy cannot be compared.
const UNCHECKED: &str = "the crossing is next to a barrier of the reactant, and the straight \
    lines to the wells have no path at this temperature that could tell whether steepest \
    descent holds";

/// Difference of two paths that are one: of the time over `beta hbar`, the action over `hbar`
/// and the turning points in bohr.
const SAME_PATH: f64 = 1e-6;

/// Boltzmann factor of a path below the minimum of its well from which the row has a warning,
/// and the one above which the path is refused.
const BELOW_MINIMUM: [f64; 2] = [1.2, 2.0];

/// What the file of the states was read as.
#[derive(Clone, Debug, Serialize)]
pub struct StatesSummary {
    pub coordinates: Vec<String>,
    pub masses_amu: Vec<f64>,
    pub reactant: String,
    pub product: String,
    /// The minimum of the reactant.
    pub minimum_bohr: Vec<f64>,
    pub reactant_frequencies_cm1: Vec<f64>,
    /// The other wells of the reactant.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub other_wells: Vec<WellSummary>,
    pub crossings: Vec<CrossingSummary>,
}

#[derive(Clone, Debug, Serialize)]
pub struct WellSummary {
    pub minimum_bohr: Vec<f64>,
    /// Energy above the first minimum.
    pub height_kcal_mol: f64,
    pub frequencies_cm1: Vec<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CrossingSummary {
    pub coordinates_bohr: Vec<f64>,
    /// Energy above the minimum of the reactant.
    pub height_kcal_mol: f64,
    pub coupling_cm1: f64,
}

/// A path from one well of the reactant through one crossing.
#[derive(Clone, Debug, Serialize)]
pub struct PathRecord {
    pub minimum_bohr: Vec<f64>,
    pub crossing_bohr: Vec<f64>,
    /// Where the path changes the state.
    pub hop_bohr: Option<Vec<f64>>,
    pub turning_reactant_bohr: Option<Vec<f64>>,
    pub turning_product_bohr: Option<Vec<f64>>,
    pub rate_per_s: Option<f64>,
    /// Estimated error of the logarithm of the rate as a solution of the equations.
    pub ln_error: Option<f64>,
    /// `S / hbar`.
    pub action: Option<f64>,
    /// Share of `beta hbar` that the path spends on the product.
    pub product_time_fraction: Option<f64>,
    pub refusal: Option<Refusal>,
}

/// The model of a file with the vibrations of its reactant.
pub(super) struct Diabatic {
    model: DiabaticStates,
    /// Frequencies of each well of the reactant in atomic units.
    pub(super) frequencies: Vec<Vec<f64>>,
}

/// The path from one well through one crossing, by their places in the lists.
struct Found {
    well: usize,
    crossing: usize,
    /// `None` when the well has no path at this temperature.
    rate: Option<Result<LobattoGoldenRate, NoRate>>,
}

/// Why a path has no rate.
#[derive(Clone, Debug)]
enum NoRate {
    Error(SiError),
    /// The path is this energy below the minimum of its well.
    BelowMinimum(f64),
}

impl From<SiError> for NoRate {
    fn from(error: SiError) -> Self {
        Self::Error(error)
    }
}

impl From<NoRate> for SiError {
    fn from(none: NoRate) -> Self {
        match none {
            NoRate::Error(error) => error,
            NoRate::BelowMinimum(_) => Self::value(none.refusal().reason),
        }
    }
}

impl NoRate {
    fn refusal(&self) -> Refusal {
        match self {
            Self::Error(error) => refused(error),
            Self::BelowMinimum(depth) => Refusal {
                kind: "below-minimum".to_string(),
                reason: format!(
                    "the path is {:.2} kcal/mol below the minimum of the reactant, where the \
                     reactant has no states: its surface at the crossing point goes on below the \
                     minimum, and the rate would be too large",
                    depth / KCAL_MOL
                ),
            },
        }
    }
}

impl Found {
    fn solved(&self) -> Option<&LobattoGoldenRate> {
        self.rate.as_ref()?.as_ref().ok()
    }
}

impl Deref for Diabatic {
    type Target = DiabaticStates;

    fn deref(&self) -> &DiabaticStates {
        &self.model
    }
}

impl Diabatic {
    pub fn read(masses_amu: &[f64], states: &StatesConfig) -> Result<Self, SiError> {
        let mut read = Self {
            model: DiabaticStates::read(masses_amu, states)?,
            frequencies: Vec::new(),
        };
        // The frequencies do not depend on the temperature.
        for well in 0..=read.other_minima.len() {
            read.frequencies.push(read.partition(well, 1.0)?.1);
        }
        Ok(read)
    }

    /// The first minimum of the reactant and then the others.
    fn minima(&self) -> impl Iterator<Item = &Vec<f64>> {
        std::iter::once(&self.minimum).chain(&self.other_minima)
    }

    fn minimum(&self, well: usize) -> &[f64] {
        match well {
            0 => &self.minimum,
            _ => &self.other_minima[well - 1],
        }
    }

    /// `ln Z` of a well and its frequencies.
    fn partition(&self, well: usize, beta: f64) -> Result<(f64, Vec<f64>), SiError> {
        let coordinates = self.minimum(well);
        let well = ReactantWell {
            coordinates,
            energy: self.states[0].energy(coordinates),
            hessian: &self.states[0].hessian(coordinates),
            spin_degeneracy: 1.0,
        };
        let (partition, _) = reactant_partition(&well, &self.masses, beta, 1.0, false)?;
        Ok((partition.log, partition.frequencies))
    }

    /// `ln Z` of the first well and of all wells.
    pub(super) fn log_partitions(&self, beta: f64) -> Result<[f64; 2], SiError> {
        let logs: Result<Vec<f64>, SiError> = (0..=self.other_minima.len())
            .map(|well| Ok(self.partition(well, beta)?.0))
            .collect();
        let logs = logs?;
        Ok([logs[0], log_sum(&logs)])
    }

    fn well<'a>(&'a self, hessian: &'a [f64]) -> ReactantWell<'a> {
        ReactantWell {
            coordinates: &self.minimum,
            energy: 0.0,
            hessian,
            spin_degeneracy: 1.0,
        }
    }

    pub fn modes(&self) -> usize {
        self.masses.len()
    }

    pub fn summary(&self) -> StatesSummary {
        let [reactant, product] = self.names.clone();
        let crossing = |x: &Vec<f64>| CrossingSummary {
            coordinates_bohr: x.clone(),
            height_kcal_mol: self.states[0].energy(x) / KCAL_MOL,
            coupling_cm1: self.coupling.energy(x) / INVERSE_CM,
        };
        let frequencies =
            |own: &[f64]| -> Vec<f64> { own.iter().map(|w| w / INVERSE_CM).collect() };
        StatesSummary {
            coordinates: self.coordinates.clone(),
            masses_amu: self.masses_amu.clone(),
            reactant,
            product,
            minimum_bohr: self.minimum.clone(),
            reactant_frequencies_cm1: frequencies(&self.frequencies[0]),
            other_wells: (self.other_minima.iter().zip(&self.frequencies[1..]))
                .map(|(x, own)| WellSummary {
                    minimum_bohr: x.clone(),
                    height_kcal_mol: self.states[0].energy(x) / KCAL_MOL,
                    frequencies_cm1: frequencies(own),
                })
                .collect(),
            crossings: self.crossings.iter().map(crossing).collect(),
        }
    }

    /// Hessians of both states at every crossing, with the masses of the coordinates.
    pub fn crossing_hessians(&self) -> Vec<(Vec<f64>, Vec<f64>)> {
        let points = self.crossings.iter();
        let hessians = points.flat_map(|x| self.states.each_ref().map(|state| state.hessian(x)));
        hessians
            .map(|hessian| (hessian, self.masses.clone()))
            .collect()
    }

    /// Nonadiabatic transition-state theory for one crossing.
    fn classical(&self, crossing: &[f64], beta: f64) -> Result<NaTstWcRate, SiError> {
        let [reactant, product] = &self.states;
        let gradients = [reactant.gradient(crossing), product.gradient(crossing)];
        let hessians = [reactant.hessian(crossing), product.hessian(crossing)];
        let point = CrossingPoint {
            coordinates: crossing,
            energy: reactant.energy(crossing),
            gradients: [&gradients[0], &gradients[1]],
            hessians: [&hessians[0], &hessians[1]],
            coupling: self.coupling.energy(crossing),
        };
        let hessian = reactant.hessian(&self.minimum);
        na_tst_and_wc_rate(&point, &self.well(&hessian), &self.masses, beta, 1.0, false)
    }

    fn pair(
        &self,
        beta: f64,
        coupling: f64,
    ) -> Result<DiabaticPair<Polynomial, Polynomial>, SiError> {
        let [reactant, product] = self.states.clone();
        let field = self.coupling.clone();
        Ok(
            DiabaticPair::new(reactant, product, coupling, 1.0, self.masses.clone(), beta)?
                .with_coupling_field(move |hop| Ok(field.energy(hop))),
        )
    }

    /// Energy of the minimum of a well above that of a path. The path has no velocity where it
    /// turns.
    fn below_minimum(&self, well: usize, path: &LobattoGoldenRate) -> f64 {
        let reactant = &self.states[0];
        reactant.energy(self.minimum(well)) - reactant.energy(path.orbit.turning_reactant())
    }

    /// The warning for a path that is a little below the minimum of its well.
    fn barely_below_minimum(&self, paths: &[Found], beta: f64) -> Option<String> {
        let depths = paths
            .iter()
            .filter_map(|path| Some(self.below_minimum(path.well, path.solved()?)));
        let depth = depths.fold(0.0, f64::max);
        (beta * depth > ln_certified(BELOW_MINIMUM[0])).then(|| {
            format!(
                "the path is {:.2} kcal/mol below the minimum of the reactant, where the reactant \
                 has no states, and the rate can be too large",
                depth / KCAL_MOL
            )
        })
    }

    /// Refuses a coupling that changes too much around the hop, where it is taken. It can be
    /// zero there, as in the plane of a molecule.
    fn require_even_coupling(&self, well: usize, hop: &[f64], beta: f64) -> Result<(), SiError> {
        let slope = per_root_mass(&self.coupling.gradient(hop), &self.masses);
        let d = slope.len();
        let hessian = self.states[0].hessian(self.minimum(well));
        let hessian = row_major(&mass_weighted(&hessian, &self.masses)?);
        let (curvatures, modes) = linalg::eigh(&hessian, d)?;
        let parts = curvatures.iter().enumerate().map(|(k, curvature)| {
            let mode: Vec<f64> = modes.iter().skip(k).step_by(d).copied().collect();
            let frequency = curvature.sqrt();
            let square = 0.5 / (frequency * (0.5 * beta * frequency).tanh());
            exact_dot_f64(&mode, &slope).powi(2) * square
        });
        let change = exact_sum_f64(&parts.collect::<Vec<_>>()).sqrt();
        let value = self.coupling.energy(hop).abs();
        if change <= COUPLING_CHANGE * value {
            return Ok(());
        }
        Err(SiError::value(format!(
            "the coupling is {:.2e} cm^-1 at the hop and changes by {:.2e} cm^-1 over the width of \
             the reactant, and at most {COUPLING_CHANGE} of the value is accepted. The rate takes \
             the coupling at the hop only",
            value / INVERSE_CM,
            change / INVERSE_CM
        )))
    }

    pub(super) fn exact(&self, beta: f64) -> Result<ExactRate, SiError> {
        let [mass] = self.masses.as_slice() else {
            return Err(SiError::value(
                "the exact golden-rule rate is known for one coordinate only",
            ));
        };
        let minima: Vec<f64> = self.minima().map(|x| x[0]).collect();
        let heights = self.crossings.iter().map(|x| self.states[0].energy(x));
        BoundToFree {
            reactant: &self.states[0],
            product: &self.states[1],
            coupling: &self.coupling,
            mass: *mass,
            minima: [
                minima.iter().copied().fold(f64::INFINITY, f64::min),
                minima.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            ],
            crossing: heights.fold(f64::NEG_INFINITY, f64::max),
        }
        .log_rate(beta)
    }

    /// The straight lines from one crossing to every well.
    fn lines(&self, crossing: usize) -> Vec<CrossingLines<'_>> {
        let point = &self.crossings[crossing];
        let away = |x: &Vec<f64>| {
            let parts = x.iter().zip(point).zip(&self.masses);
            blue_norm2(
                &parts
                    .map(|((a, b), m)| (a - b) * m.sqrt())
                    .collect::<Vec<_>>(),
            )
        };
        let range = self.minima().map(away).fold(0.0, f64::max);
        self.minima()
            .map(|well| CrossingLines::new(&self.states, &self.masses, point, well, range))
            .collect()
    }

    /// The thermal integral over the energy, divided by its value by steepest descent, for the
    /// crossings that are next to a barrier, and `None` without one. `parts` are the shares of
    /// the crossings in the rate.
    fn integral_over_leading(
        &self,
        lines: &[Vec<CrossingLines<'_>>],
        parts: &[f64],
        beta: f64,
    ) -> Result<Option<f64>, String> {
        if !lines.iter().any(|wells| beside_barrier(wells)) {
            return Ok(None);
        }
        let mut ratio = 0.0;
        for (wells, part) in lines.iter().zip(parts) {
            let own = if beside_barrier(wells) {
                integral_over_leading(wells, beta).ok_or(UNCHECKED)?
            } else {
                1.0
            };
            ratio += part * own;
        }
        Ok(Some(ratio))
    }

    /// The paths from every well through one crossing.
    ///
    /// They start from the paths along straight lines. A reactant with one well also has the
    /// search along the split of the period, which needs no straight line.
    fn paths_through(&self, crossing: usize, lines: &[CrossingLines<'_>], beta: f64) -> Vec<Found> {
        let point = &self.crossings[crossing];
        let mut found: Vec<Found> = Vec::new();
        for (well, (minimum, lines)) in self.minima().zip(lines).enumerate() {
            let starts = lines.paths(beta);
            let mut rates: Vec<Result<LobattoGoldenRate, SiError>> = starts
                .iter()
                .map(|start| {
                    let near = NearLine {
                        model: self,
                        point,
                        minimum,
                        start,
                    };
                    instanton(&near, beta, 1.0)
                })
                .collect();
            // The lines are the exact paths of one coordinate.
            if self.masses.len() > 1
                && self.other_minima.is_empty()
                && rates.len() < 2
                && !rates.iter().any(Result::is_ok)
            {
                let searched = instanton(&Crossing::new(self, point), beta, 1.0);
                if searched.is_ok() || rates.is_empty() {
                    rates = vec![searched];
                }
            }
            let missing = rates.is_empty().then_some(None);
            let rates = rates.into_iter().map(Some).chain(missing);
            for rate in rates {
                // The coupling is that of the hop.
                let rate = rate.map(|rate| {
                    let rate = rate?;
                    let depth = self.below_minimum(well, &rate);
                    if beta * depth > ln_certified(BELOW_MINIMUM[1]) {
                        return Err(NoRate::BelowMinimum(depth));
                    }
                    self.require_even_coupling(well, rate.orbit.hop(), beta)?;
                    Ok(rate)
                });
                let one = Found {
                    well,
                    crossing,
                    rate,
                };
                let same = |other: &Found| match (one.solved(), other.solved()) {
                    (Some(a), Some(b)) => {
                        (a.orbit.tau() - b.orbit.tau()).abs() < SAME_PATH * beta
                            && (a.orbit.action() - b.orbit.action()).abs() < SAME_PATH
                            && distance(a.orbit.turning_reactant(), b.orbit.turning_reactant())
                                < SAME_PATH
                    }
                    _ => false,
                };
                if !found.iter().any(same) {
                    found.push(one);
                }
            }
        }
        found
    }

    /// The path of a model with one well and one crossing. It is refused where steepest descent
    /// does not hold for it, because `any-coupling` has no other rate then.
    pub(super) fn only_path(&self, beta: f64) -> Result<LobattoGoldenRate, SiError> {
        let lines = [self.lines(0)];
        let mut found = Vec::new();
        for path in self.paths_through(0, &lines[0], beta) {
            found.extend(path.rate.transpose()?);
        }
        let several = found.len();
        let path = match found.pop() {
            Some(path) if several == 1 => path,
            Some(_) => {
                return Err(SiError::value(format!(
                    "the well has {several} golden-rule paths through the crossing at this \
                     temperature, and any-coupling joins the limits of one"
                )))
            }
            None => {
                return Err(SiError::value(
                    "the well has no golden-rule path through the crossing at this temperature",
                ))
            }
        };
        match self.integral_over_leading(&lines, &[1.0], beta) {
            Ok(Some(ratio)) if !STEEPEST_DESCENT.contains(&ratio) => {
                Err(SiError::value(unreliable(ratio)))
            }
            Ok(_) => Ok(path),
            Err(unchecked) => Err(SiError::value(unchecked)),
        }
    }

    pub fn thermal_row(&self, temperature: f64) -> GoldenRecord {
        let started = Instant::now();
        let beta = 1.0 / (KB_HARTREE * temperature);
        let per_second = ln_certified(AU_TIME_S);
        let partitions = self.log_partitions(beta);
        let crossings = 0..self.crossings.len();
        let lines: Vec<_> = crossings.map(|crossing| self.lines(crossing)).collect();
        let paths: Vec<Found> = (lines.iter().enumerate())
            .flat_map(|(crossing, lines)| self.paths_through(crossing, lines, beta))
            .collect();
        let total = match &partitions {
            Ok([_, all]) => Total::of(&paths, self.crossings.len(), *all),
            Err(error) => Err(NoRate::Error(error.clone())),
        };
        let classical: Result<Vec<f64>, SiError> = self
            .crossings
            .iter()
            .map(|crossing| Ok(self.classical(crossing, beta)?.na_tst_rate))
            .collect();
        // Those rates are for the first well alone.
        let classical = classical.and_then(|rates| {
            let [first, all] = partitions.clone()?;
            Ok(exact_sum_f64(&rates) * exp_certified(first - all - per_second))
        });
        let exact = self.exact(beta);

        let found = total.as_ref().ok();
        let ratio = found.map(|total| self.integral_over_leading(&lines, &total.parts, beta));
        // With one coordinate the lines are the paths, so the integral is the better rate.
        let exact_lines = self.masses.len() == 1;
        let (warning, ratio) = match ratio {
            Some(Ok(ratio)) => {
                let fails = ratio.filter(|ratio| !STEEPEST_DESCENT.contains(ratio));
                (fails.map(|own| merging_paths(own, exact_lines)), ratio)
            }
            Some(Err(unchecked)) => (Some(unchecked), None),
            None => (None, None),
        };
        let correction = match ratio {
            Some(ratio) if exact_lines && warning.is_some() => ln_certified(ratio),
            _ => 0.0,
        };
        let solved: Vec<&LobattoGoldenRate> = paths.iter().filter_map(Found::solved).collect();
        let single = match solved.as_slice() {
            [only] => found.map(|_| *only),
            _ => None,
        };
        let log_rate = found.map(|total| total.log + correction - per_second);
        let rate = log_rate.map(exp_certified);
        let far = log_rate
            .zip(exact.as_ref().ok())
            .and_then(|(found, exact)| {
                far_from_exact("the instanton rate", found + per_second - exact.log_rate)
            });
        let below = found.and_then(|_| self.barely_below_minimum(&paths, beta));
        let exact_rate = exact.as_ref().ok();
        let exact_rate = exact_rate.map(|rate| exp_certified(rate.log_rate - per_second));
        let classical_rate = classical.as_ref().ok().copied();
        let over_classical = |rate: Option<f64>| rate.zip(classical_rate).map(|(a, b)| a / b);
        let count = |of: fn(&LobattoGoldenRate) -> usize| {
            found.map(|_| solved.iter().map(|path| of(path)).sum::<usize>())
        };
        GoldenRecord {
            temperature_k: temperature,
            status: match (found, &warning) {
                (None, _) => "refused",
                (Some(_), None) => "ok",
                (Some(_), Some(_)) => "approximate",
            },
            integral_over_leading: ratio,
            correlation_return: None,
            ratio_to_classical: over_classical(rate),
            exact_ratio_to_classical: over_classical(exact_rate),
            rate_per_s: rate,
            exact_rate_per_s: exact_rate,
            classical_rate_per_s: classical_rate,
            ln_rate: log_rate,
            ln_rate_error: found.and_then(|total| total.error),
            action: single.map(|path| path.orbit.action()),
            product_time_fraction: single.map(|path| 1.0 - path.orbit.tau() / beta),
            newton_steps: count(|path| path.orbit.iterations()),
            gradients: count(|path| path.calls.gradients),
            hessians: count(|path| path.calls.hessians),
            warning: joined(warning.into_iter().chain(below).chain(far)),
            refusal: total.as_ref().err().map(NoRate::refusal),
            exact_refusal: exact.as_ref().err().map(|error| Refusal {
                kind: "no-exact-result".to_string(),
                reason: error.to_string(),
            }),
            classical_refusal: classical.as_ref().err().map(refused),
            channels: None,
            paths: Some(self.records(&paths, found, beta)),
            wall_seconds: started.elapsed().as_secs_f64(),
        }
    }

    fn records(&self, paths: &[Found], total: Option<&Total>, beta: f64) -> Vec<PathRecord> {
        let log_partition = total.map(|total| total.log_partition);
        let record = |path: &Found| {
            let found = path.solved();
            let orbit = found.map(|path| &path.orbit);
            PathRecord {
                minimum_bohr: self.minimum(path.well).to_vec(),
                crossing_bohr: self.crossings[path.crossing].clone(),
                hop_bohr: orbit.map(|orbit| orbit.hop().to_vec()),
                turning_reactant_bohr: orbit.map(|orbit| orbit.turning_reactant().to_vec()),
                turning_product_bohr: orbit.map(|orbit| orbit.turning_product().to_vec()),
                rate_per_s: found.zip(log_partition).map(|(path, log_partition)| {
                    let log = path.log_rate_times_zr - log_partition;
                    exp_certified(log - ln_certified(AU_TIME_S))
                }),
                ln_error: found.and_then(|path| path.error.total()),
                action: orbit.map(|orbit| orbit.action()),
                product_time_fraction: orbit.map(|orbit| 1.0 - orbit.tau() / beta),
                refusal: match &path.rate {
                    Some(rate) => rate.as_ref().err().map(NoRate::refusal),
                    None => Some(Refusal {
                        kind: "no-path".to_string(),
                        reason: "this well has no path through the crossing at this temperature"
                            .to_string(),
                    }),
                },
            }
        };
        paths.iter().map(record).collect()
    }
}

/// The warning for paths that steepest descent does not hold for. `corrected` tells that the rate
/// is that of the integral.
fn merging_paths(ratio: f64, corrected: bool) -> String {
    let rate = if corrected {
        "the rate is that of the integral"
    } else {
        "the rate is still that of the paths, because the lines are not the paths in several \
         coordinates"
    };
    format!("{}, and {rate}", unreliable(ratio))
}

fn unreliable(ratio: f64) -> String {
    format!(
        "next to the barrier of the reactant paths merge and disappear close to this temperature, \
         and their rate by steepest descent is not reliable: the integral over the energy along \
         straight lines to the wells is {ratio:.2} times it"
    )
}

/// `ln sum exp`.
pub(super) fn log_sum(logs: &[f64]) -> f64 {
    let largest = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let shares = logs.iter().map(|log| exp_certified(log - largest));
    largest + ln_certified(exact_sum_f64(&shares.collect::<Vec<_>>()))
}

/// `ln k` of all paths together.
struct Total {
    log: f64,
    error: Option<f64>,
    log_partition: f64,
    /// Share of each crossing.
    parts: Vec<f64>,
}

impl Total {
    /// Sum over the paths, or the first refusal. Every crossing needs a path.
    fn of(paths: &[Found], crossings: usize, log_partition: f64) -> Result<Self, NoRate> {
        let mut parts = Vec::with_capacity(paths.len());
        let mut through = Vec::with_capacity(paths.len());
        for own in paths {
            let Some(rate) = &own.rate else { continue };
            let path = rate.as_ref().map_err(NoRate::clone)?;
            parts.push((path.log_rate_times_zr, path.error.total()));
            through.push(own.crossing);
        }
        for crossing in 0..crossings {
            let mut own = paths.iter().filter(|path| path.crossing == crossing);
            if !own.any(|path| path.rate.is_some()) {
                return Err(NoRate::Error(SiError::value(
                    "no well has a path through one of the crossings at this temperature",
                )));
            }
        }
        let log = log_sum(&parts.iter().map(|(log, _)| *log).collect::<Vec<_>>());
        let shares: Vec<f64> = parts
            .iter()
            .map(|(own, _)| exp_certified(own - log))
            .collect();
        let mut of_crossing = vec![0.0; crossings];
        for (crossing, share) in through.into_iter().zip(&shares) {
            of_crossing[crossing] += share;
        }
        let errors: Option<Vec<f64>> = parts.iter().map(|(_, error)| *error).collect();
        Ok(Self {
            log: log - log_partition,
            error: errors.map(|errors| exact_dot_f64(&shares, &errors)),
            log_partition,
            parts: of_crossing,
        })
    }
}

/// The path next to one along straight lines.
struct NearLine<'a> {
    model: &'a Diabatic,
    point: &'a [f64],
    minimum: &'a [f64],
    start: &'a LinePath<'a>,
}

impl ThermalPaths for NearLine<'_> {
    fn options(&self, beta: f64) -> LobattoGoldenOptions {
        path_options((0.0..=beta).contains(&self.start.tau))
    }

    fn path(
        &self,
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
    ) -> Result<LobattoGoldenRate, SiError> {
        let mut pair = self.model.pair(beta, coupling)?;
        let seed = LobattoGoldenSeed {
            hop: self.point.to_vec(),
            tau: self.start.tau,
            reactant: self.minimum.to_vec(),
            reactant_energy_override: Some(self.model.states[0].energy(self.minimum)),
            turning_reactant: None,
            turning_product: None,
        };
        let guide = |alpha: usize, part: f64| self.start.at(alpha, part, beta);
        let rate = lobatto_golden_rule_guided_rate(&mut pair, &seed, &guide, options);
        match rate {
            // Next to a barrier the hop of an inverted path can be unstable with the time held.
            Err(SiError::Golden(GoldenRefusal::OrbitIndex { odd: 0, .. })) if !options.hop_held => {
                let held = LobattoGoldenOptions {
                    hop_held: true,
                    ..options.clone()
                };
                lobatto_golden_rule_guided_rate(&mut pair, &seed, &guide, &held).or(rate)
            }
            rate => rate,
        }
    }
}

/// `normal` is a positive time on both states.
fn path_options(normal: bool) -> LobattoGoldenOptions {
    LobattoGoldenOptions {
        reactant_check: ReactantCheck::NoReactant,
        // The states can be straight or curve down together along the normal of the seam. A
        // path of the inverted regime has a value in this form only next to a barrier.
        hop_held: normal,
        ..LobattoGoldenOptions::default()
    }
}

/// Paths through one crossing.
struct Crossing<'a> {
    model: &'a Diabatic,
    point: &'a [f64],
    /// Share of the thermal time on the reactant for two lines along the normal of the seam.
    share: f64,
}

impl<'a> Crossing<'a> {
    fn new(model: &'a Diabatic, point: &'a [f64]) -> Self {
        let slopes = model.states.each_ref().map(|state| {
            let gradient = state.gradient(point);
            let parts = gradient.iter().zip(&model.masses);
            parts.map(|(g, mass)| g / mass.sqrt()).collect::<Vec<_>>()
        });
        let difference: Vec<f64> = slopes[0]
            .iter()
            .zip(&slopes[1])
            .map(|(r, p)| r - p)
            .collect();
        let [reactant, product] = slopes
            .each_ref()
            .map(|slope| exact_dot_f64(slope, &difference));
        let share = -product / (reactant - product);
        let share = if (0.0..=1.0).contains(&share) {
            share.clamp(START_SHARE, 1.0 - START_SHARE)
        } else {
            share.clamp(1.0 - INVERTED_SHARE, INVERTED_SHARE)
        };
        Self {
            model,
            point,
            share: if share.is_nan() { 0.5 } else { share },
        }
    }

    /// A hop at the crossing, a turning point on the way to the minimum and one down the
    /// product. Neither is farther away than the minimum.
    fn seed(&self, beta: f64) -> LobattoGoldenSeed {
        let DiabaticStates {
            states,
            masses,
            minimum,
            ..
        } = &self.model.model;
        let farthest = distance(self.point, minimum);
        let fall = |state: &Polynomial, share: f64| -> Vec<f64> {
            let time = 0.5 * share * beta;
            let step: Vec<f64> = state
                .gradient(self.point)
                .iter()
                .zip(masses)
                .map(|(g, mass)| -0.5 * time * time * g / mass)
                .collect();
            let size = blue_norm2(&step);
            let scale = if size > farthest {
                farthest / size
            } else {
                1.0
            };
            step.iter().map(|value| scale * value).collect()
        };
        let depth = (blue_norm2(&fall(&states[0], self.share)) / farthest).min(1.0);
        let towards = self.point.iter().zip(minimum);
        let down = fall(&states[1], 1.0 - self.share);
        LobattoGoldenSeed {
            hop: self.point.to_vec(),
            tau: self.share * beta,
            reactant: minimum.clone(),
            reactant_energy_override: Some(0.0),
            turning_reactant: Some(towards.map(|(x, end)| x + depth * (end - x)).collect()),
            turning_product: Some(
                self.point
                    .iter()
                    .zip(&down)
                    .map(|(x, step)| x + step)
                    .collect(),
            ),
        }
    }
}

impl ThermalPaths for Crossing<'_> {
    fn options(&self, _beta: f64) -> LobattoGoldenOptions {
        path_options((0.0..=1.0).contains(&self.share))
    }

    fn path(
        &self,
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
    ) -> Result<LobattoGoldenRate, SiError> {
        let mut pair = self.model.pair(beta, coupling)?;
        lobatto_golden_rule_rate(&mut pair, &self.seed(beta), options)
    }
}
