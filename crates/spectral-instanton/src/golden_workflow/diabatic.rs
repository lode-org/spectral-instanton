//! Rows of the `golden-rule` command for diabatic states in coordinates of their own.
//!
//! [`crate::diabatic_states`] reads them. The rate is the sum over the crossings.

use std::ops::Deref;
use std::time::Instant;

use rgsafemath_core::{blue_norm2, exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};
use serde::Serialize;

use super::bound_to_free::{BoundToFree, ExactRate};
use super::harmonic_orders::{harmonic_orders, HarmonicOrders};
use super::{far_from_exact, instanton, refused, GoldenRecord, ThermalPaths, INVERSE_CM, KCAL_MOL};
use crate::dft::AU_TIME_S;
use crate::diabatic_states::{DiabaticStates, Polynomial, StatesConfig};
use crate::error::SiError;
use crate::golden::DiabaticPair;
use crate::linalg;
use crate::nonadiabatic_lobatto::{
    lobatto_golden_rule_rate, mass_weighted, na_tst_and_wc_rate, per_root_mass, reactant_partition,
    row_major, CrossingPoint, LobattoGoldenOptions, LobattoGoldenRate, LobattoGoldenSeed,
    NaTstWcRate, ReactantCheck, ReactantWell,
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
    pub crossings: Vec<CrossingSummary>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CrossingSummary {
    pub coordinates_bohr: Vec<f64>,
    /// Energy above the minimum of the reactant.
    pub height_kcal_mol: f64,
    pub coupling_cm1: f64,
}

/// The path through one crossing in a row.
#[derive(Clone, Debug, Serialize)]
pub struct PathRecord {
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
    /// Frequencies of the reactant in atomic units.
    pub(super) frequencies: Vec<f64>,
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
        let hessian = read.states[0].hessian(&read.minimum);
        let (partition, _) =
            reactant_partition(&read.well(&hessian), &read.masses, 1.0, 1.0, false)?;
        read.frequencies = partition.frequencies;
        Ok(read)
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
        StatesSummary {
            coordinates: self.coordinates.clone(),
            masses_amu: self.masses_amu.clone(),
            reactant,
            product,
            minimum_bohr: self.minimum.clone(),
            reactant_frequencies_cm1: self.frequencies.iter().map(|w| w / INVERSE_CM).collect(),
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

    /// Refuses a coupling that changes too much around the hop, where it is taken. It can be
    /// zero there, as in the plane of a molecule.
    pub(super) fn require_even_coupling(&self, hop: &[f64], beta: f64) -> Result<(), SiError> {
        let slope = per_root_mass(&self.coupling.gradient(hop), &self.masses);
        let d = slope.len();
        let hessian = self.states[0].hessian(&self.minimum);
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
        let ([mass], [minimum]) = (self.masses.as_slice(), self.minimum.as_slice()) else {
            return Err(SiError::value(
                "the exact golden-rule rate is known for one coordinate only",
            ));
        };
        let heights = self.crossings.iter().map(|x| self.states[0].energy(x));
        BoundToFree {
            reactant: &self.states[0],
            product: &self.states[1],
            coupling: &self.coupling,
            mass: *mass,
            minimum: *minimum,
            crossing: heights.fold(f64::NEG_INFINITY, f64::max),
        }
        .log_rate(beta)
    }

    /// Whether both states are quadratic and the coupling is one number, so that the
    /// correlation function of the harmonic surfaces is the exact one.
    pub(super) fn is_harmonic(&self) -> bool {
        self.states.iter().all(|state| state.degree() <= 2) && self.coupling.degree() == 0
    }

    /// What the instanton leaves out for the quadratic surfaces of the states at `point`, with
    /// the path at the product time `time`.
    pub(super) fn harmonic_orders(
        &self,
        beta: f64,
        time: f64,
        point: &[f64],
    ) -> Result<Option<HarmonicOrders>, SiError> {
        let locals = self.states.each_ref().map(|state| state.local(point));
        let slopes = locals
            .each_ref()
            .map(|local| per_root_mass(&local.gradient, &self.masses));
        let [reactant, product] = locals
            .each_ref()
            .map(|local| mass_weighted(&local.hessian, &self.masses));
        let hessians = [row_major(&reactant?), row_major(&product?)];
        let surface = |k: usize| (locals[k].energy, &slopes[k][..], &hessians[k][..]);
        harmonic_orders([surface(0), surface(1)], beta, time)
    }

    /// `ln` of the harmonic partition function of the reactant from its minimum.
    pub(super) fn log_partition(&self, beta: f64) -> Result<f64, SiError> {
        let hessian = self.states[0].hessian(&self.minimum);
        let (partition, _) =
            reactant_partition(&self.well(&hessian), &self.masses, beta, 1.0, false)?;
        Ok(partition.log)
    }

    pub fn thermal_row(&self, temperature: f64) -> GoldenRecord {
        let started = Instant::now();
        let beta = 1.0 / (KB_HARTREE * temperature);
        let per_second = ln_certified(AU_TIME_S);
        let partition = self.log_partition(beta);
        let paths: Vec<Result<LobattoGoldenRate, SiError>> = self
            .crossings
            .iter()
            .map(|crossing| {
                // The coupling is that of the hop.
                let path = instanton(&Crossing::new(self, crossing), beta, 1.0)?;
                self.require_even_coupling(path.orbit.hop(), beta)?;
                Ok(path)
            })
            .collect();
        let total = partition.and_then(|log_partition| Total::of(&paths, log_partition));
        let classical: Result<Vec<f64>, SiError> = self
            .crossings
            .iter()
            .map(|crossing| Ok(self.classical(crossing, beta)?.na_tst_rate))
            .collect();
        let classical = classical.map(|rates| exact_sum_f64(&rates) * exp_certified(-per_second));
        let exact = self.exact(beta);

        let found = total.as_ref().ok();
        let solved: Vec<&LobattoGoldenRate> = paths.iter().flatten().collect();
        let single = match paths.as_slice() {
            [Ok(only)] => found.map(|_| only),
            _ => None,
        };
        let rate = found.map(|total| exp_certified(total.log - per_second));
        let exact_rate = exact.as_ref().ok();
        let exact_rate = exact_rate.map(|rate| exp_certified(rate.log_rate - per_second));
        let classical_rate = classical.as_ref().ok().copied();
        let over_classical = |rate: Option<f64>| rate.zip(classical_rate).map(|(a, b)| a / b);
        let count = |of: fn(&LobattoGoldenRate) -> usize| {
            found.map(|_| solved.iter().map(|path| of(path)).sum::<usize>())
        };
        GoldenRecord {
            temperature_k: temperature,
            status: if found.is_some() { "ok" } else { "refused" },
            correlation_return: None,
            ratio_to_classical: over_classical(rate),
            exact_ratio_to_classical: over_classical(exact_rate),
            rate_per_s: rate,
            exact_rate_per_s: exact_rate,
            classical_rate_per_s: classical_rate,
            ln_rate: found.map(|total| total.log - per_second),
            ln_rate_error: found.and_then(|total| total.error),
            action: single.map(|path| path.orbit.action()),
            product_time_fraction: single.map(|path| 1.0 - path.orbit.tau() / beta),
            newton_steps: count(|path| path.orbit.iterations()),
            gradients: count(|path| path.calls.gradients),
            hessians: count(|path| path.calls.hessians),
            warning: found
                .zip(exact.as_ref().ok())
                .map(|(total, exact)| total.log - exact.log_rate)
                .and_then(|log_ratio| far_from_exact("the instanton rate", log_ratio)),
            refusal: total.as_ref().err().map(refused),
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

    fn records(
        &self,
        paths: &[Result<LobattoGoldenRate, SiError>],
        total: Option<&Total>,
        beta: f64,
    ) -> Vec<PathRecord> {
        let log_partition = total.map(|total| total.log_partition);
        let record = |(crossing, path): (&Vec<f64>, &Result<LobattoGoldenRate, SiError>)| {
            let found = path.as_ref().ok();
            let orbit = found.map(|path| &path.orbit);
            PathRecord {
                crossing_bohr: crossing.clone(),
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
                refusal: path.as_ref().err().map(refused),
            }
        };
        self.crossings.iter().zip(paths).map(record).collect()
    }
}

/// `ln k` of all paths together.
struct Total {
    log: f64,
    error: Option<f64>,
    log_partition: f64,
}

impl Total {
    /// Sum over the paths, or the first refusal.
    fn of(
        paths: &[Result<LobattoGoldenRate, SiError>],
        log_partition: f64,
    ) -> Result<Self, SiError> {
        let mut parts = Vec::with_capacity(paths.len());
        for path in paths {
            let path = path.as_ref().map_err(SiError::clone)?;
            parts.push((path.log_rate_times_zr, path.error.total()));
        }
        let largest = parts.iter().fold(f64::MIN, |most, (log, _)| most.max(*log));
        let shares: Vec<f64> = parts
            .iter()
            .map(|(log, _)| exp_certified(log - largest))
            .collect();
        let sum = exact_sum_f64(&shares);
        let errors: Option<Vec<f64>> = parts.iter().map(|(_, error)| *error).collect();
        Ok(Self {
            log: largest + ln_certified(sum) - log_partition,
            error: errors.map(|errors| exact_dot_f64(&shares, &errors) / sum),
            log_partition,
        })
    }
}

/// Paths through one crossing.
pub(super) struct Crossing<'a> {
    model: &'a Diabatic,
    point: &'a [f64],
    /// Share of the thermal time on the reactant for two lines along the normal of the seam.
    share: f64,
}

impl<'a> Crossing<'a> {
    pub(super) fn new(model: &'a Diabatic, point: &'a [f64]) -> Self {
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
        LobattoGoldenOptions {
            reactant_check: ReactantCheck::NoReactant,
            // The states can be straight or curve down together along the normal of the seam.
            // A path of the inverted regime has no value in this form.
            hop_held: (0.0..=1.0).contains(&self.share),
            ..LobattoGoldenOptions::default()
        }
    }

    fn path(
        &self,
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
    ) -> Result<LobattoGoldenRate, SiError> {
        let model = self.model;
        let [reactant, product] = model.states.clone();
        let masses = model.masses.clone();
        let field = model.coupling.clone();
        let mut pair = DiabaticPair::new(reactant, product, coupling, 1.0, masses, beta)?
            .with_coupling_field(move |hop| Ok(field.energy(hop)));
        lobatto_golden_rule_rate(&mut pair, &self.seed(beta), options)
    }
}
