//! The general method for a golden-rule rate.
//!
//! The rate is a sum over closed paths that spend a part of the time on the first surface and
//! the rest on the second one. No well, no crossing point and no shape of a surface goes into
//! it, so it also has a rate where the other methods of `golden-rule` don't. The paths ask for
//! millions of energies, many more than an engine can give. They run on surfaces that are
//! learned from a few hundred calls of the engine.

mod engines;
mod kernel;
mod learning;
mod quadratic;
mod rate;
mod reference;
mod returns;
mod ring;
mod sampler;
mod surface;
mod waves;

use std::time::Instant;

use rgsafemath_core::exp_certified;
use serde::{Deserialize, Serialize};

use self::engines::{Couplings, Opened};
use self::learning::Learning;
use self::quadratic::Expansion;
use self::rate::{none, Problem, Rate, WINDOW};
use super::{input_range, joined, refused, too_wide};
use super::{GoldenConfig, GoldenReport, GoldenResults, Refusal, KCAL_MOL, VALIDITY};
use crate::dft::AU_TIME_S;
use crate::error::SiError;
use crate::rearrangements::{equivalent_crossings, other_crossings, other_wells, CrossingStates};
use crate::units::KB_HARTREE;
use crate::workflow::{optional, provenance};

/// The method for any crossing of a molecule of three or four atoms.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeneralConfig {
    /// Most calls of the engines for each temperature. A call gives the energy and the gradient
    /// of one state, or of the coupling, at one geometry.
    #[serde(default = "engine_calls")]
    pub engine_calls: usize,
    /// Start of the random numbers. The same one gives the same rate.
    #[serde(default = "seed")]
    pub seed: u64,
}

fn engine_calls() -> usize {
    500
}

fn seed() -> u64 {
    1
}

/// What `ln_rate_error` of a [`GeneralRecord`] is the sum of.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct GeneralErrors {
    /// The random numbers of the paths, or what the choice of the quadratic surfaces that they are
    /// compared with changes, whichever is larger.
    pub paths: f64,
    /// The curve between the times of the paths.
    pub curve: f64,
    /// The points that a path consists of.
    pub points: f64,
    /// Times after the paths and molecules that come back to the crossing.
    pub returns: f64,
    /// The grid on which the molecule comes back.
    pub grid: f64,
    /// The learned surfaces.
    pub surfaces: f64,
}

/// The rate of the general method at one temperature.
#[derive(Clone, Debug, Serialize)]
pub struct GeneralRecord {
    pub temperature_k: f64,
    /// `approximate` or `refused`.
    pub status: &'static str,
    pub rate_per_s: Option<f64>,
    /// `ln k` with `k` in inverse seconds.
    pub ln_rate: Option<f64>,
    /// Estimated error of `ln_rate` for 19 of 20 rates.
    pub ln_rate_error: Option<f64>,
    pub errors: Option<GeneralErrors>,
    /// What the random numbers alone make of `errors.paths`. A quarter of the paths doubles it.
    pub noise: Option<f64>,
    /// Share of `beta hbar` that the paths spend on the product.
    pub product_time_fraction: Option<f64>,
    /// Crossings of the same shape that the reactant reaches, over the wells that share one.
    pub equivalent_crossings: Option<f64>,
    /// Energies with their gradients. Those before the first row are in the first one.
    pub engine_calls: usize,
    pub warning: Option<String>,
    pub refusal: Option<Refusal>,
    pub wall_seconds: f64,
}

pub(super) fn execute(
    config: &GoldenConfig,
    options: &GeneralConfig,
) -> Result<GoldenReport, SiError> {
    let temperatures = config.temperatures.as_deref().unwrap_or_default();
    input_range::require(temperatures, &config.model)?;
    let hottest = temperatures.iter().copied().fold(0.0, f64::max);
    let started = Instant::now();
    let opened = Opened::read(&config.model)?;
    let atoms = opened.elements.len();
    let mut molecule = LearnedMolecule::new(opened, options, (KB_HARTREE * hottest).recip())?;
    let mut start = started.elapsed().as_secs_f64();
    let rows = temperatures.iter().map(|temperature| {
        let mut row = molecule.row(*temperature);
        row.wall_seconds += std::mem::take(&mut start);
        row
    });
    Ok(GoldenReport {
        schema_version: 1,
        command: "golden-rule",
        validity: VALIDITY,
        system: config.system.name.clone(),
        model: config.model.kind(),
        modes: 3 * atoms - 6,
        provenance: provenance(),
        energy_reference: None,
        molecule: None,
        crossing_point: None,
        states: None,
        bridge: None,
        results: GoldenResults::General(rows.collect()),
        averages: None,
    })
}

struct LearnedMolecule<'a> {
    learning: Learning<'a>,
    /// Names of the atoms from [`kinds_of_atoms`].
    elements: Vec<String>,
    masses_amu: Vec<f64>,
    /// The structure in the file of the minimum.
    structure: Vec<f64>,
    /// The coupling in hartree, where it is constant.
    coupling: Option<f64>,
    seed: u64,
}

/// Crossings of one shape.
struct EqualCrossings {
    /// Their number for each well.
    ways: f64,
    /// The other wells and the other crossings that are images of these.
    images: [Vec<Vec<f64>>; 2],
    /// What is open about their count.
    doubts: Vec<String>,
}

/// A rate with its count of crossings.
struct Counted {
    rate: Rate,
    log: f64,
    surfaces: f64,
    ways: f64,
    doubts: Vec<String>,
}

impl<'a> LearnedMolecule<'a> {
    fn new(opened: Opened<'a>, options: &GeneralConfig, least_beta: f64) -> Result<Self, SiError> {
        let coupling = match opened.coupling {
            Couplings::Constant(coupling) => Some(coupling),
            Couplings::OfPlaces => None,
        };
        let structure = opened.given.minimum.clone();
        let limit = options.engine_calls;
        let mut learning =
            Learning::new(opened.engine, opened.given, least_beta, limit, options.seed)?;
        let elements = kinds_of_atoms(&opened.elements, |pair| learning.is_same_after_swap(pair))?;
        Ok(Self {
            learning,
            elements,
            masses_amu: opened.masses_amu,
            structure,
            coupling,
            seed: options.seed,
        })
    }

    fn row(&mut self, temperature: f64) -> GeneralRecord {
        let started = Instant::now();
        let found = self.rate((KB_HARTREE * temperature).recip());
        let mut row = GeneralRecord {
            temperature_k: temperature,
            status: "refused",
            rate_per_s: None,
            ln_rate: None,
            ln_rate_error: None,
            errors: None,
            noise: None,
            product_time_fraction: None,
            equivalent_crossings: None,
            engine_calls: self.learning.take_calls(),
            warning: None,
            refusal: None,
            wall_seconds: started.elapsed().as_secs_f64(),
        };
        match found {
            Err(error) => row.refusal = Some(refused(&error)),
            Ok(found) => {
                let Rate {
                    degree,
                    beads,
                    returns,
                    grid,
                    noise,
                    ..
                } = found.rate;
                let error = found.rate.error + found.surfaces;
                row.status = "approximate";
                row.rate_per_s = Some(exp_certified(found.log));
                row.ln_rate = Some(found.log);
                row.ln_rate_error = Some(error);
                row.errors = Some(GeneralErrors {
                    paths: found.rate.error - degree - beads - returns - grid,
                    curve: degree,
                    points: beads,
                    returns,
                    grid,
                    surfaces: found.surfaces,
                });
                row.noise = Some(noise);
                row.product_time_fraction = found.rate.shares.first().copied();
                row.equivalent_crossings = Some(found.ways);
                let window = found.rate.needs_window.then(|| WINDOW_WARNING.to_string());
                let reasons = too_wide(error).into_iter().chain(window);
                row.warning = joined(reasons.chain(found.doubts));
            }
        }
        row
    }

    fn rate(&mut self, beta: f64) -> Result<Counted, SiError> {
        let settled = self.learning.settle(beta)?;
        let learning = &self.learning;
        let equal = self.equal_crossings()?;
        let problem = Problem {
            surfaces: learning.surfaces(),
            frame: &learning.frame,
            wells: &learning.wells,
            crossings: &learning.crossings,
            images: [&equal.images[0], &equal.images[1]],
            beta,
            window: WINDOW,
            known: &settled.pairs,
        };
        let rate = problem.rate(self.seed)?;
        let coupling = self.coupling.unwrap_or(learning.coupling);
        Ok(Counted {
            log: rate.log + 2.0 * coupling.ln() - AU_TIME_S.ln() + equal.ways.ln(),
            surfaces: settled.error,
            rate,
            ways: equal.ways,
            doubts: equal.doubts,
        })
    }

    /// The paths start at one crossing and in one well.
    fn equal_crossings(&self) -> Result<EqualCrossings, SiError> {
        let learning = &self.learning;
        let at = |state: usize, place: &[f64]| {
            let point = learning.frame.coordinates(place);
            let surfaces = learning.surfaces();
            Expansion::at(&learning.frame, surfaces, state, point.as_ref())
                .map(|found| learning.frame.over_places(&found))
        };
        let (well, crossing) = (&learning.wells[0], &learning.crossings[0]);
        let (_, hessian) = at(0, well)?;
        let [reactant, product] = [at(0, crossing)?, at(1, crossing)?];
        let reactant_well = (&self.structure[..], &well[..], &hessian[..]);
        let found = equivalent_crossings(
            &self.elements,
            &self.masses_amu,
            reactant_well,
            crossing,
            CrossingStates {
                gradients: [&reactant.0, &product.0],
                hessians: [&reactant.1, &product.1],
            },
        )?;
        let [kind] = &found.kinds[..] else {
            return Err(none(
                "isotopes of one element have different places in the equal crossings, and each of \
                 these crossings has a rate of its own",
            ));
        };
        let mut doubts = Vec::new();
        if let Some(away) = found.undecided_image {
            doubts.push(format!(
                "an image of the crossing point is {away:.2} bohr away and counts as the same one: \
                 if it is another one, the rate is up to twice as large"
            ));
        }
        if let Some(energy) = found.undecided_minimum.filter(|energy| energy.is_finite()) {
            doubts.push(format!(
                "an image of the minimum is {:.1} kcal/mol higher and counts as the same one: if \
                 the minimum is not symmetric, the rate is up to {:.1} times too large",
                energy / KCAL_MOL,
                found.ways(kind) / found.certain_ways(kind)
            ));
        }
        if found.undecided_sharing.is_some() || found.undecided_force.is_some() {
            doubts.push(
                "it is not certain how many wells share the crossing point: if there are more, the \
                 rate is at least twice too large"
                    .to_string(),
            );
        }
        Ok(EqualCrossings {
            ways: found.ways(kind),
            images: [
                other_wells(&self.elements, reactant_well),
                other_crossings(&self.elements, crossing),
            ],
            doubts,
        })
    }
}

/// Names that only atoms of one element share which the engine treats alike.
fn kinds_of_atoms(
    elements: &[String],
    mut is_same: impl FnMut([usize; 2]) -> Result<bool, SiError>,
) -> Result<Vec<String>, SiError> {
    let mut first: Vec<usize> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    for (atom, element) in elements.iter().enumerate() {
        let mut others = first.iter().filter(|other| elements[**other] == *element);
        let known = others.find_map(|other| match is_same([*other, atom]) {
            Ok(true) => Some(Ok(*other)),
            Ok(false) => None,
            Err(error) => Some(Err(error)),
        });
        names.push(match known.transpose()? {
            Some(other) => names[other].clone(),
            None => {
                first.push(atom);
                format!("{element}{atom}")
            }
        });
    }
    Ok(names)
}

const WINDOW_WARNING: &str =
    "the rate depends on the window of 1 kcal/mol that the energies of the two states may differ \
     by, because the levels of the product are far apart";

pub(super) const CSV_COLUMNS: [&str; 10] = [
    "temperature_k",
    "status",
    "rate_per_s",
    "ln_rate",
    "ln_rate_error",
    "product_time_fraction",
    "refusal_kind",
    "refusal_reason",
    "warning",
    "engine_calls",
];

pub(super) fn csv_cells(row: &GeneralRecord) -> Vec<String> {
    let refusal = row.refusal.as_ref();
    let cells: [String; CSV_COLUMNS.len()] = [
        row.temperature_k.to_string(),
        row.status.to_string(),
        optional(row.rate_per_s),
        optional(row.ln_rate),
        optional(row.ln_rate_error),
        optional(row.product_time_fraction),
        refusal.map(|item| item.kind.clone()).unwrap_or_default(),
        refusal.map(|item| item.reason.clone()).unwrap_or_default(),
        row.warning.clone().unwrap_or_default(),
        row.engine_calls.to_string(),
    ];
    cells.into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atoms_that_the_engine_tells_apart_have_names_of_their_own() {
        let elements = ["H", "C", "H", "H"].map(String::from);
        let kinds = |same: &[[usize; 2]]| {
            let mut asked = 0;
            let is_same = |pair| {
                asked += 1;
                Ok(same.contains(&pair))
            };
            let names = kinds_of_atoms(&elements, is_same).unwrap();
            let numbers = names
                .iter()
                .map(|name| names.iter().position(|own| own == name));
            (numbers.flatten().collect::<Vec<_>>(), asked)
        };
        assert_eq!(kinds(&[[0, 2], [0, 3]]), (vec![0, 1, 0, 0], 2));
        assert_eq!(kinds(&[[0, 3]]), (vec![0, 1, 2, 0], 2));
        assert_eq!(kinds(&[]), (vec![0, 1, 2, 3], 3));
    }
}
