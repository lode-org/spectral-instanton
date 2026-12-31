//! Rows of the `golden-rule` command at a fixed energy.

use std::cell::{Cell, RefCell};
use std::f64::consts::PI;
use std::time::Instant;

use rgsafemath_core::{exact_sum_f64, exp_certified, expm1_certified, ln_certified};
use serde::Serialize;

use super::correlation::{window, Average, WIDTHS, WINDOWS};
use super::lowest_levels::{SharpLevel, SmoothPart};
use super::molecule::PATH_GOAL;
use super::{
    far_from_exact, joined, no_number, on_a_fine_mesh, path_on, within, ChannelRecord, Lines,
    ThermalPaths, FINE_ENOUGH, KCAL_MOL, WRONG,
};
use crate::dft::AU_TIME_S;
use crate::error::SiError;
use crate::laplace_inversion::{
    inverse_laplace_at, inverse_laplace_with_noise, AtEnergy, ThermalLog, WithoutNoise, INTERVALS,
};
use crate::nonadiabatic_lobatto::{
    ElementLengths, LobattoGoldenOptions, LobattoGoldenRate, ReactantCheck,
};
use crate::spin_boson::{log_vibrational_partition, SpinBoson, APPROXIMATE_RETURN};
use crate::state_count::{Rotation, Rotor};
use crate::units::KB_HARTREE;
use crate::workflow::{optional, refusal_kind, Refusal};

/// Next orders of steepest descent between which a rate is not approximate. A negative one is
/// in the rate, and about its square is missing. A positive one is missing itself.
const DESCENT: std::ops::Range<f64> = -0.2..0.05;

/// What steepest descent leaves from which on a rate is approximate.
const LARGEST_REMAINDER: f64 = 0.2;

/// What steepest descent leaves of the density of states from which on an energy is too low for a
/// path. A vibration has less than a fifth of a quantum on average there.
const NO_DENSITY: f64 = 1.0;

/// Widths of the thermal distribution above the lowest level of the reactant where a tenth of it
/// is below that level.
const NEAR: f64 = 1.3;

/// Scatter of the levels from which on a row has a warning.
const DOUBTFUL_SCATTER: f64 = 0.05;

/// One energy. The numbers of the instanton are absent from a refused row, and those of the
/// exact result stay.
#[derive(Clone, Debug, Serialize)]
pub struct EnergyRecord {
    pub energy_kcal_mol: f64,
    /// Angular momentum of a molecule, where the configuration has one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub angular_momentum: Option<u32>,
    /// `ok`, `approximate` or `refused`.
    pub status: &'static str,
    /// `N(E)` of the instanton to second order in the coupling, the sum of the reaction
    /// probabilities of all states of the reactant at this energy.
    pub cumulative_probability: Option<f64>,
    pub exact_cumulative_probability: Option<f64>,
    /// `k(E) = N(E) / (2 pi hbar rho(E))`, where the reactant has a density of states.
    pub rate_per_s: Option<f64>,
    pub exact_rate_per_s: Option<f64>,
    /// `rho(E)` of the reactant.
    pub reactant_states_per_kcal_mol: Option<f64>,
    pub ln_cumulative_probability: Option<f64>,
    /// Estimated distance of `ln k(E)` from the exact golden-rule rate over smooth densities of
    /// states: the errors of the equations, the logarithm of `time_integral_factor`, and what
    /// steepest descent leaves of `N(E)` and of the density of states. One vibration has the exact
    /// density of its levels, and its distance from the one of steepest descent takes the place of
    /// that. Two atoms with engines have the density of their real bond.
    /// That the vibrations of a larger molecule are not harmonic is not in the error. `None` when one
    /// of them is not known. The separate levels of a small molecule are not in it, see
    /// `level_scatter`.
    ///
    /// A molecule with an `energy_average` has the distance to its exact rate at the width `k_B T` in
    /// place of the parts that steepest descent and the integral over the time leave. With engines
    /// the larger one of both counts. It is `None` where this exact rate depends on the window.
    pub ln_error: Option<f64>,
    /// How far the row is from the exact rate of the harmonic surfaces of a molecule.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub energy_average: Option<EnergyAverage>,
    /// Of a molecule, the [`level_scatter`] of the reactant for a window of `k_B T` at the
    /// stationary temperature, over which `N(E)` changes by a factor of e.
    pub level_scatter: Option<f64>,
    /// `N(E)` with the whole integral over the time of the hop, divided by the one of the
    /// instanton, which has the leading order. A molecule has it from its harmonic surfaces.
    /// `ln_error` also has what steepest descent leaves of `N(E)` with this integral.
    pub time_integral_factor: Option<f64>,
    /// Part of `ln_error` that the noise of the forces of an engine sets.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub noise_bar: Option<f64>,
    /// Next order of steepest descent in the logarithm of `N(E)`. A negative one is contained
    /// in `N(E)`, see [`crate::laplace_inversion`].
    pub next_order: Option<f64>,
    /// The same for the density of states. `None` for a molecule with one vibration.
    pub reactant_next_order: Option<f64>,
    /// Temperature at which the thermal instanton has this energy.
    pub stationary_temperature_k: Option<f64>,
    /// [`SpinBoson::correlation_return`] at that temperature.
    pub correlation_return: Option<f64>,
    /// As at that temperature.
    pub harmonic_ratio_to_exact: Option<f64>,
    /// `S / hbar` of the thermal path at that temperature.
    pub action: Option<f64>,
    pub product_time_fraction: Option<f64>,
    /// Thermal instantons that the row needed.
    pub thermal_paths: usize,
    pub gradients: usize,
    pub hessians: usize,
    /// Every call of the engines of a molecule in this row.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine_calls: Option<u64>,
    /// Why the rate is less certain than its status says, as at a temperature. The exact rate is
    /// that at the energy, or for a bath the one at the stationary temperature. A molecule is
    /// checked at that temperature.
    pub warning: Option<String>,
    pub refusal: Option<Refusal>,
    pub exact_refusal: Option<Refusal>,
    /// Of a molecule, the levels that a smooth `N(E)` does not contain. The sum over them of
    /// `weight exp(-beta energy)` and the integral of `N(E) exp(-beta E)` of
    /// `without_lowest_levels` are together the thermal rate times `2 pi hbar Q`, when each of
    /// them has its `time_integral_factor`. Two atoms without the whole rotation have every level
    /// of the bond here, and `Q` is then the sum over the same levels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lowest_levels: Option<Vec<SharpLevel>>,
    /// `N(E)` of all other levels. A refused row has it too, when the energy is above the lowest
    /// level.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub without_lowest_levels: Option<SmoothPart>,
    /// Present where `N(E)` of a molecule of two atoms is that of the overlap of its wave
    /// functions along the bond.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bond_overlap: Option<BondOverlap>,
    /// The crossing points of a molecule.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub channels: Option<Vec<ChannelRecord>>,
    pub wall_seconds: f64,
}

/// The rate of a row against the exact rate on the harmonic surfaces. The levels of a molecule are
/// separate, so this rate is an average over energies, and close to the lowest level it depends on
/// the width of the average.
#[derive(Clone, Debug, Serialize)]
pub struct EnergyAverage {
    /// `k_B T` at the stationary temperature, which `ln_error` has, and one half and one quarter of
    /// it, where they do not take too many times.
    pub widths_kcal_mol: Vec<f64>,
    /// Instanton over exact rate for each of them. `None` where the average is not positive.
    pub ratios_to_exact: Vec<Option<f64>>,
    /// The first average, as the logarithm of the exact rate over that of the instanton.
    #[serde(skip)]
    thermal: Average,
}

/// Differences of the logarithm between the widths from which on a row has a warning.
const DOUBTFUL_WIDTHS: f64 = 0.1;

impl EnergyAverage {
    /// `distances` are the logarithms of the exact rate over that of the instanton, the first one for
    /// the width `thermal`.
    pub(super) fn new(thermal: f64, distances: &[Average]) -> Option<Self> {
        let widths = WIDTHS.iter().zip(distances);
        let ratio = |one: &Average| one.own().map(|log| exp_certified(-log));
        Some(Self {
            widths_kcal_mol: widths
                .map(|(width, _)| width * thermal / KCAL_MOL)
                .collect(),
            ratios_to_exact: distances.iter().map(ratio).collect(),
            thermal: *distances.first()?,
        })
    }

    /// Whether the exact rate at the first width is one that can check a rate.
    pub(super) fn is_steady(&self) -> bool {
        self.thermal.steady().is_some()
    }

    /// `estimate` is the error that the row would have without this comparison.
    pub(super) fn warning(&self, estimate: Option<f64>) -> Option<String> {
        let ends = |values: &mut dyn Iterator<Item = f64>| {
            values.fold((f64::INFINITY, 0.0_f64), |(least, most), value| {
                (least.min(value), most.max(value))
            })
        };
        if !self.is_steady() {
            let thermal = self.widths_kcal_mol[0];
            let [wide, narrow] = [WINDOWS[0], WINDOWS[2]].map(|window| window * thermal);
            let found = if self.thermal.0.contains(&None) {
                "it is not always positive".to_string()
            } else {
                let mut ratios = self
                    .thermal
                    .0
                    .iter()
                    .flatten()
                    .map(|log| exp_certified(-log));
                let (least, most) = ends(&mut ratios);
                format!("the instanton is {least:.2} to {most:.2} times it")
            };
            let estimate = estimate.map_or_else(String::new, |estimate| {
                format!(". The estimate of the error without this check is {estimate:.2}")
            });
            return Some(format!(
                "the levels of the harmonic surfaces show one by one, so the average of their exact \
                 rate over the energy depends on its window: for {narrow:.2} to {wide:.2} kcal/mol \
                 {found}. It cannot check this rate, and the row has no ln_error{estimate}"
            ));
        }
        let (least, most) = ends(&mut self.ratios_to_exact.iter().flatten().copied());
        let (narrow, wide) = ends(&mut self.widths_kcal_mol.iter().copied());
        let vanishes = self.ratios_to_exact.contains(&None);
        (vanishes || ln_certified(most / least) > DOUBTFUL_WIDTHS).then(|| {
            let vanishes = if vanishes {
                ", and for a narrow one this rate is not positive"
            } else {
                ""
            };
            format!(
                "the exact rate of the harmonic surfaces depends on the width of the average over \
                 the energy, because the levels show one by one: from {narrow:.2} to {wide:.2} \
                 kcal/mol the instanton is {least:.2} to {most:.2} times this rate{vanishes}. \
                 ln_error is for {wide:.2} kcal/mol"
            )
        })
    }
}

/// How a row of a molecule of two atoms has its `N(E)`.
#[derive(Clone, Debug, Serialize)]
pub struct BondOverlap {
    /// `ln N(E)` of the instanton, which above the crossing is the mean over the interference.
    /// Absent where there is no instanton.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ln_instanton_probability: Option<f64>,
    /// The two levels that `N(E)` is interpolated between. Absent at a level, and for a sum over
    /// the angular momenta.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub interpolated_between_levels: Option<[BondLevel; 2]>,
}

/// A level of the bond without rotation, or with the angular momentum of the row.
#[derive(Clone, Debug, Serialize)]
pub struct BondLevel {
    pub vibrational_quantum_number: usize,
    /// In the units and from the zero of the energy of the row.
    pub energy_kcal_mol: f64,
}

impl EnergyRecord {
    /// The same as [`GoldenRecord::with_a_number`](super::GoldenRecord), for `N(E)` too.
    pub(super) fn with_a_number(self) -> Self {
        let numbers = [self.cumulative_probability, self.rate_per_s];
        if numbers.into_iter().flatten().all(f64::is_finite) {
            return self;
        }
        Self {
            status: "refused",
            refusal: Some(no_number()),
            cumulative_probability: None,
            rate_per_s: None,
            reactant_states_per_kcal_mol: None,
            ln_cumulative_probability: None,
            ln_error: None,
            energy_average: None,
            time_integral_factor: None,
            next_order: None,
            reactant_next_order: None,
            stationary_temperature_k: None,
            action: None,
            product_time_fraction: None,
            warning: None,
            ..self
        }
    }
}

/// Kind of the refusal of a golden-rule probability above 1.
const STRONG_COUPLING: &str = "strong-coupling";

/// Why a row has no result, with the kind of the report.
#[derive(Clone)]
pub(super) struct NoResult {
    kind: &'static str,
    reason: String,
    /// The product has no state at this energy, so the rate of this crossing is zero.
    pub closed: bool,
}

impl NoResult {
    pub fn new(kind: &'static str, reason: impl Into<String>) -> Self {
        let reason = reason.into();
        Self {
            kind,
            reason,
            closed: false,
        }
    }

    /// The refusal of a crossing whose product has no state at this energy.
    pub fn closed(self) -> Self {
        Self {
            closed: true,
            ..self
        }
    }

    /// Whether this is the refusal of [`require_weak_coupling`].
    pub fn is_strong_coupling(&self) -> bool {
        self.kind == STRONG_COUPLING
    }

    pub fn refusal(&self) -> Refusal {
        Refusal {
            kind: self.kind.to_string(),
            reason: self.reason.clone(),
        }
    }
}

impl From<SiError> for NoResult {
    fn from(error: SiError) -> Self {
        Self::new(refusal_kind(&error), error.to_string())
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Cost {
    pub paths: usize,
    pub gradients: usize,
    pub hessians: usize,
}

/// `N(E) / (2 pi hbar)`, and the thermal path at its stationary temperature.
pub(super) struct Flux {
    /// Its errors leave out those of the Hessians, which finer elements do not make smaller.
    pub at: AtEnergy,
    pub path: LobattoGoldenRate,
    /// The same as `at` with the whole integral over the time of the hop.
    whole: Option<AtEnergy>,
    /// Largest error of `ln k` from the Hessians between the points where they are known.
    of_hessians: f64,
}

impl Flux {
    /// Logarithm of [`EnergyRecord::time_integral_factor`].
    pub fn log_time_factor(&self) -> Option<f64> {
        Some(self.whole?.log - self.at.log)
    }

    /// Estimated distance of the logarithm from the exact one. The whole integral depends on the
    /// temperature in another way than the instanton, so steepest descent leaves another part of
    /// each, and the larger one alone can be a little less than the distance. Where the integral
    /// changes nothing, both are the same part, so the smaller one counts up to that change.
    pub fn error(&self) -> Option<f64> {
        let [at, whole] = [self.at.remainder, self.whole?.remainder];
        let change = self.log_time_factor()?.abs();
        let remainder = at.max(whole) + at.min(whole).min(change);
        Some(self.total_error() + remainder + change).filter(|error| error.is_finite())
    }

    pub fn total_error(&self) -> f64 {
        self.at.total_error() + self.of_hessians
    }

    /// Takes the noise of an engine out of what steepest descent leaves. Every sample of `at` has
    /// it with the standard deviation `sample`. `harmonic` is the logarithm of a similar flux
    /// without noise and that of its whole integral over it.
    pub fn take_noise_out(
        &mut self,
        sample: f64,
        harmonic: [(f64, f64); INTERVALS + 1],
    ) -> Option<WithoutNoise> {
        let found = (self.at).without_noise(sample, harmonic.map(|(flux, _)| flux))?;
        self.at.remainder = found.remainder;
        if let Some(whole) = &mut self.whole {
            let similar = harmonic.map(|(flux, factor)| flux + factor);
            if let Some(found) = whole.without_noise(sample, similar) {
                whole.remainder = found.remainder;
            }
        }
        Some(found)
    }
}

/// Density of states of the reactant.
pub(super) struct Density {
    pub log: f64,
    pub error: f64,
    pub next_order: Option<f64>,
    /// What steepest descent leaves of `log`, or how far that is from the exact density of one vibration.
    pub remainder: f64,
}

/// The smooth density of states of harmonic vibrations at `energy` above their lowest level.
pub(super) fn vibrational_density(omega: &[f64], energy: f64) -> Result<AtEnergy, SiError> {
    thermal_density(omega.len(), energy, &|beta| {
        log_vibrational_partition(omega, beta)
    })
}

/// The smooth density of states at `energy` of a body with `modes` vibrations and this
/// logarithm of its partition function.
pub(super) fn thermal_density(
    modes: usize,
    energy: f64,
    log_partition: &dyn Fn(f64) -> f64,
) -> Result<AtEnergy, SiError> {
    inverse_laplace_at(energy, modes as f64 / energy, &mut |beta| {
        Ok(ThermalLog {
            log: log_partition(beta),
            error: 0.0,
        })
    })
}

/// The partition function of these vibrations and of the levels of a rotation at `beta + i time`,
/// over its value at `beta`: the modulus and the phase.
fn partition_decay(
    omega: &[f64],
    levels_of_turning: &dyn Fn(f64) -> (f64, f64),
    beta: f64,
    time: f64,
) -> (f64, f64) {
    let (mut size, mut phase) = levels_of_turning(time);
    for omega in omega {
        let filled = exp_certified(-beta * omega);
        let empty = -expm1_certified(-beta * omega);
        let turn = omega * time;
        size *= empty
            / rgsafemath_core::hypot_certified(
                empty,
                2.0 * filled.sqrt() * rgsafemath_core::sin_certified(0.5 * turn),
            );
        phase -= rgsafemath_core::atan2_certified(
            filled * rgsafemath_core::sin_certified(turn),
            1.0 - filled * rgsafemath_core::cos_certified(turn),
        );
    }
    (size, phase)
}

/// Logarithm of the levels of a body in a unit of energy, counted in a window around `energy`.
///
/// The window has the width `1 / longest` in the energy. It averages the levels with their Boltzmann
/// factors at `beta`, and has no second moment, so that a density with a curvature stays right. Where
/// few levels are in the window the count depends on `beta`, so one that divides an `N(E)` takes the
/// one of that. `turning` is that of [`level_scatter`], and
/// `log_partition` the logarithm of the whole partition function at `beta`. `None` where the window
/// has no positive number of levels.
///
/// The sum over the times is the count itself: with these steps it adds the same window at energies
/// that are far below the lowest level, or so far above that they have no weight.
pub(super) fn counted_density(
    omega: &[f64],
    turning: (f64, &dyn Fn(f64) -> (f64, f64)),
    log_partition: f64,
    [beta, longest]: [f64; 2],
    energy: f64,
) -> Option<f64> {
    /// The window leaves less than 1e-9 of the partition function after this time over `longest`.
    const LONGEST: f64 = 7.0;
    /// Distance in energy to the next window, over the thermal width and beyond the energy.
    const APART: f64 = 50.0;
    let (power, levels_of_turning) = turning;
    let step = 2.0 * PI * beta / (beta * energy + APART);
    let count = (LONGEST * longest / step).ceil() as usize;
    let terms = (0..=count).map(|k| {
        let time = k as f64 * step;
        let (size, phase) = partition_decay(omega, levels_of_turning, beta, time);
        let share = if k == 0 { 0.5 } else { 1.0 };
        let window = window((time / longest).powi(2));
        let classical = rgsafemath_core::pow_certified(
            beta / rgsafemath_core::hypot_certified(beta, time),
            power,
        );
        let angle = phase - power * rgsafemath_core::atan_certified(time / beta) + time * energy;
        share * size * classical * window * rgsafemath_core::cos_certified(angle)
    });
    let sum = exact_sum_f64(&terms.collect::<Vec<_>>()) * step / PI;
    (sum > 0.0).then(|| ln_certified(sum) + log_partition + beta * energy)
}

/// How far the separate levels of a body are from its smooth density of states at `energy`: the
/// typical relative difference of their number, for a Gaussian average with this width in energy.
///
/// The average is the integral of `Z(beta + i t) exp(i E t)` over `t` with a Gaussian factor. The
/// first decay of the partition function `Z` in `t` is the smooth density, and what comes back later
/// are the levels. That part oscillates with the energy, and its amplitude over the root of two is the
/// result. `beta` belongs to the energy, and `turning` is the [`Rotor::classical_power`] and the
/// [`Rotor::decay`] there. The classical part of the rotation has no levels, and it would hide those
/// of the vibrations, so it does not decide where the first decay ends. `None` close to the lowest
/// level, where `Z` does not decay.
pub(super) fn level_scatter(
    omega: &[f64],
    turning: (f64, &dyn Fn(f64) -> (f64, f64)),
    beta: f64,
    energy: f64,
    width: f64,
) -> Option<f64> {
    /// The average leaves less than 1e-7 of the function after this time.
    const LONGEST: f64 = 6.0;
    /// Values within the shortest time of the function.
    const VALUES: f64 = 12.0;
    /// Rise over the smallest value that ends the first decay.
    const RISE: f64 = 1.1;
    let fastest = omega.iter().copied().fold(0.0, f64::max);
    let step = (beta / (omega.len() as f64).sqrt()).min(2.0 * PI / fastest) / VALUES;
    let count = (LONGEST / (width * step)).ceil() as usize;
    let (power, levels_of_turning) = turning;
    let partition = |time: f64| partition_decay(omega, levels_of_turning, beta, time);
    let times: Vec<f64> = (0..=count).map(|k| k as f64 * step).collect();
    let values: Vec<(f64, f64)> = times.iter().map(|time| partition(*time)).collect();
    let mut end = 0;
    let risen = values.iter().enumerate().any(|(k, (value, _))| {
        if *value < values[end].0 {
            end = k;
        }
        *value > RISE * values[end].0
    });
    if !risen {
        return (values[end].0 < 0.5).then_some(0.0);
    }
    let sum = |range: std::ops::Range<usize>, turn: fn(f64) -> f64| {
        let terms = range.map(|k| {
            let ((size, phase), time) = (values[k], times[k]);
            let share = if k == 0 { 0.5 } else { 1.0 };
            let window = exp_certified(-0.5 * (time * width).powi(2));
            let classical = rgsafemath_core::pow_certified(
                beta / rgsafemath_core::hypot_certified(beta, time),
                power,
            );
            let angle = phase - power * rgsafemath_core::atan_certified(time / beta);
            let angle = angle + time * (energy + beta * width * width);
            share * size * classical * window * turn(angle)
        });
        exact_sum_f64(&terms.collect::<Vec<_>>())
    };
    let smooth = sum(0..end, rgsafemath_core::cos_certified);
    let levels = rgsafemath_core::hypot_certified(
        sum(end..count + 1, rgsafemath_core::cos_certified),
        sum(end..count + 1, rgsafemath_core::sin_certified),
    );
    (smooth > 0.0).then(|| levels / (2.0_f64.sqrt() * smooth))
}

/// Warning of a rate at an energy where the separate levels of the reactant count. `width` is that
/// of [`level_scatter`].
pub(super) fn separate_levels(
    scatter: f64,
    width: f64,
    average: Option<&EnergyAverage>,
) -> Option<String> {
    (scatter > DOUBTFUL_SCATTER).then(|| {
        let within = match average {
            Some(average) if average.is_steady() => {
                ". ln_error has this on the harmonic surfaces, for this width"
            }
            Some(_) => "",
            None => ". ln_error does not contain it",
        };
        format!(
            "the reactant has separate levels at this energy: averaged over {:.2} kcal/mol, the width \
             in which N(E) changes by a factor of e, their number differs by about {:.0} % from the \
             smooth density of states, and the exact rate can differ by twice as much from this \
             one{within}",
            width / KCAL_MOL,
            100.0 * scatter
        )
    })
}

/// Warning of an energy that is close to the lowest level of the reactant. The smooth `N(E)` goes
/// on below the level, and an average over the energies that the reactant has loses that part.
/// `widths` is the distance to that level over the [`AtEnergy::spread`].
pub(super) fn near_the_lowest_level(widths: f64) -> Option<String> {
    (0.0..NEAR).contains(&widths).then(|| {
        format!(
            "the energy is only {widths:.1} thermal widths above the lowest level of the reactant: \
             N(E) is smooth where the reactant has separate levels, and an average of such rows \
             over the energy is lower than the rate at a temperature"
        )
    })
}

/// Refusal of an energy that a bound reactant does not have.
pub(super) fn require_bound_energy(energy: f64) -> Result<(), NoResult> {
    if energy > 0.0 {
        return Ok(());
    }
    Err(NoResult::new(
        "no-rate",
        "the reactant has no state at this energy: it has to be above the lowest vibrational level",
    ))
}

/// Refusal of an energy at or below the lowest level of `state`. Both count from the lowest
/// level of the reactant. The thermal instantons have no stationary temperature there, and
/// the search for one would run into the cold.
pub(super) fn require_level(state: &str, level: f64, energy: f64) -> Result<(), NoResult> {
    if energy > level {
        return Ok(());
    }
    Err(NoResult::new(
        "no-rate",
        format!(
            "the {state} has no state at this energy: its lowest vibrational level is at {:.2} kcal/mol",
            level / KCAL_MOL
        ),
    ))
}

/// The smooth density of states at an energy `above` the lowest level of the reactant, or the
/// refusal of an energy where it has no meaning. A thermal path has its energy as an average over
/// many levels. Close to the lowest one the search for its temperature is long, and what it finds
/// can be wrong by orders of magnitude.
pub(super) fn reactant_states(
    omega: &[f64],
    rotor: &Rotor,
    rotation: Rotation,
    above: f64,
) -> Result<AtEnergy, NoResult> {
    let turning = rotor.log_partition(rotation)?;
    let density = thermal_density(omega.len(), above, &|beta| {
        log_vibrational_partition(omega, beta) + turning(beta)
    });
    let turns = rotation != Rotation::Whole || rotor.states_below(above) > 1.0;
    match density {
        Ok(density) if turns && density.remainder < NO_DENSITY => Ok(density),
        _ => Err(too_low(above)),
    }
}

pub(super) fn too_low(above: f64) -> NoResult {
    NoResult::new(
        "no-rate",
        format!(
            "the energy is too low for a path: it is {:.3} kcal/mol above the lowest level of the \
             reactant, and a path needs an average over many levels",
            above / KCAL_MOL
        ),
    )
}

/// Refusal of an energy that only a path below about 1 K has. The whole rotation then decides
/// `N(E)`, which mostly is `known` without that path.
pub(super) fn too_close_for_a_path(above: f64, known: bool) -> NoResult {
    let elsewhere = if known {
        ". N(E) is in without_lowest_levels"
    } else {
        ""
    };
    NoResult::new(
        "no-rate",
        format!(
            "the energy is only {:.4} kcal/mol above the lowest level that is open, too close for a \
             path{elsewhere}",
            above / KCAL_MOL
        ),
    )
}

/// Refusal of an energy at or below the lowest level that a state has with this rotation.
/// `vibrational` is its lowest level without the rotation.
pub(super) fn require_rotation(
    state: &str,
    rotor: &Rotor,
    rotation: Rotation,
    vibrational: f64,
    energy: f64,
) -> Result<(), NoResult> {
    let Rotation::Momentum(_) = rotation else {
        return require_level(state, vibrational, energy);
    };
    let level = vibrational + rotor.lowest_level(rotation)?;
    if energy > level {
        return Ok(());
    }
    Err(NoResult::new(
        "no-rate",
        format!(
            "the {state} has no state at this energy: its lowest level with this angular momentum is at {:.2} kcal/mol",
            level / KCAL_MOL
        ),
    ))
}

/// Refusal of a golden-rule probability of one coordinate that no probability can have. A sum
/// over the open states of the other coordinates can be above 1, because it counts them.
pub(super) fn require_weak_coupling(probability: f64) -> Result<(), NoResult> {
    if probability <= 1.0 {
        return Ok(());
    }
    Err(NoResult::new(
        STRONG_COUPLING,
        format!(
            "the golden rule gives a probability of {probability:.3} to change the state, which is \
             above 1: the coupling is too strong for the golden rule here"
        ),
    ))
}

/// A model of one crossing with rates at a fixed energy.
pub(super) trait FixedEnergy: ThermalPaths {
    /// Whether the method holds at this energy.
    fn require_energy(&self, energy: f64) -> Result<(), NoResult>;

    /// Number of coordinates. With one, `N(E)` is a probability.
    fn coordinates(&self) -> usize;

    /// [`require_weak_coupling`] for `ln N`, where `N` is a probability.
    fn require_probability(&self, log: f64) -> Result<(), NoResult> {
        if self.coordinates() == 1 {
            require_weak_coupling(exp_certified(log))
        } else {
            Ok(())
        }
    }

    /// Density of states of the reactant, where there is a bound one.
    fn reactant_density(&self, energy: f64) -> Result<Option<Density>, SiError>;

    /// `energy` on the scale of the surfaces.
    fn surface_energy(&self, energy: f64) -> f64;

    /// Start of the search for the stationary `beta`.
    fn start(&self, energy: f64) -> Result<f64, SiError>;

    /// Share of the correlation function that comes back at `beta`, or the refusal of one
    /// that does not decay.
    fn correlation_return(&self, beta: f64) -> (Option<f64>, Result<(), NoResult>);

    /// Logarithm of the exact `N(E)`.
    fn exact(&self, energy: f64, coupling: f64) -> Result<f64, NoResult>;

    /// Logarithm of the exact `k Z` at `beta` on the energy scale of the surfaces, for a model
    /// without an exact `N(E)`.
    fn exact_thermal_flux(&self, _beta: f64, _coupling: f64) -> Option<f64> {
        None
    }
}

impl FixedEnergy for SpinBoson {
    fn require_energy(&self, energy: f64) -> Result<(), NoResult> {
        require_bound_energy(energy)?;
        require_level("product", self.product_level(), energy)
    }

    fn coordinates(&self) -> usize {
        self.frequencies().len()
    }

    fn reactant_density(&self, energy: f64) -> Result<Option<Density>, SiError> {
        vibrational_density(self.frequencies(), energy).map(|found| {
            Some(Density {
                log: found.log,
                error: found.total_error(),
                next_order: Some(found.next_order),
                remainder: found.remainder,
            })
        })
    }

    fn surface_energy(&self, energy: f64) -> f64 {
        energy + self.zero_point_energy()
    }

    /// The bath of the reactant alone is colder when it also has to reach the barrier.
    fn start(&self, energy: f64) -> Result<f64, SiError> {
        Ok(vibrational_density(self.frequencies(), energy)?.beta)
    }

    fn correlation_return(&self, beta: f64) -> (Option<f64>, Result<(), NoResult>) {
        let no_rate = |error: SiError| NoResult::new("no-rate", error.to_string());
        (
            SpinBoson::correlation_return(self, beta).ok(),
            self.require_rate(beta).map(|_| ()).map_err(no_rate),
        )
    }

    fn exact(&self, _energy: f64, _coupling: f64) -> Result<f64, NoResult> {
        Err(NoResult::new(
            "no-exact-result",
            "a finite bath has separate levels, so its exact rate at one energy is no smooth function",
        ))
    }

    fn exact_thermal_flux(&self, beta: f64, coupling: f64) -> Option<f64> {
        let rate = self.exact_rate(beta, coupling).ok()?;
        let partition = self.log_reactant_partition(beta) - beta * self.zero_point_energy();
        Some(rate.log_rate + partition)
    }
}

impl FixedEnergy for Lines {
    fn require_energy(&self, energy: f64) -> Result<(), NoResult> {
        if energy <= 0.0 {
            return Ok(());
        }
        Err(NoResult::new(
            "above-crossing",
            "above the crossing two paths in real time interfere, and one instanton does not contain this",
        ))
    }

    fn coordinates(&self) -> usize {
        1
    }

    /// The levels of a vibration are one quantum apart.
    fn reactant_density(&self, _energy: f64) -> Result<Option<Density>, SiError> {
        Ok(self.attempt.map(|quantum| Density {
            log: -ln_certified(quantum),
            error: 0.0,
            next_order: None,
            remainder: 0.0,
        }))
    }

    fn surface_energy(&self, energy: f64) -> f64 {
        energy
    }

    fn start(&self, energy: f64) -> Result<f64, SiError> {
        Ok(self.lines.leading_beta(energy))
    }

    fn correlation_return(&self, _beta: f64) -> (Option<f64>, Result<(), NoResult>) {
        (None, Ok(()))
    }

    fn exact(&self, energy: f64, coupling: f64) -> Result<f64, NoResult> {
        let log = self.lines.log_exact_probability(energy, coupling)?.log;
        self.require_probability(log)?;
        Ok(log)
    }
}

/// `N(E)` at an energy on the scale of the surfaces.
///
/// Where the crossing point has two paths, the search can take some temperatures from each and
/// then finds no stationary one. It starts again on the path of `start` alone. Where that one ends
/// too early, or so close that its flux grows without limit, the path beyond the end has the flux.
pub(super) fn flux(
    model: &(impl ThermalPaths + ?Sized),
    surface_energy: f64,
    start: f64,
    coupling: f64,
    cost: &mut Cost,
) -> Result<Flux, SiError> {
    let found = flux_from(model, surface_energy, start, coupling, cost);
    if found.is_ok() || !model.keeps_to_one_path(true) {
        return found;
    }
    let left_out = |flux: &Result<Flux, SiError>| {
        (flux.as_ref()).map_or(f64::INFINITY, |flux| flux.at.next_order.abs())
    };
    let mut again = flux_from(model, surface_energy, start, coupling, cost);
    if let (true, Some(beyond)) = (left_out(&again) > 1.0, model.beyond_the_end()) {
        model.keeps_to_one_path(true);
        let other = flux_from(model, surface_energy, beyond, coupling, cost);
        if left_out(&other) < left_out(&again) {
            again = other;
        }
    }
    model.keeps_to_one_path(false);
    again.or(found)
}

/// `N(E)` at an energy on the scale of the surfaces, from paths on a mesh that is the same at
/// all temperatures, since a mesh that changes would leave a step in `ln(k Z)`. The next mesh
/// is finer where the last path needs it.
fn flux_from(
    model: &(impl ThermalPaths + ?Sized),
    surface_energy: f64,
    start: f64,
    coupling: f64,
    cost: &mut Cost,
) -> Result<Flux, SiError> {
    let coarsest = ElementLengths::of(&model.options(start));
    let mut start = start;
    let mut has_rate = false;
    let solve = |elements: &ElementLengths, steps: usize| {
        let mut finer = elements.finer(None);
        let no_value = Cell::new(false);
        let paths: RefCell<Vec<(f64, LobattoGoldenRate)>> = RefCell::default();
        let of_hessians = Cell::new(0.0_f64);
        let mut path = |beta: f64| -> Result<LobattoGoldenRate, SiError> {
            let options = model.options(beta);
            // What steepest descent leaves needs the fourth and fifth derivatives of `ln(k Z)`
            // over a short range of temperatures, and those enlarge the scatter that the solver
            // leaves from path to path.
            let options = LobattoGoldenOptions {
                reactant_check: ReactantCheck::NoReactant,
                max_iterations: options.max_iterations.min(steps),
                newton_goal: Some(PATH_GOAL),
                ..options
            };
            let found;
            (found, finer) = path_on(model, beta, coupling, elements, options);
            let found = found.inspect_err(|_| no_value.set(true))?;
            let of_this = found.error.hessians.unwrap_or(f64::INFINITY);
            of_hessians.set(of_hessians.get().max(of_this));
            cost.paths += 1;
            cost.gradients += found.calls.gradients;
            cost.hessians += found.calls.hessians;
            Ok(found)
        };
        let mut sample = |beta: f64| {
            let found = path(beta)?;
            let sample = ThermalLog {
                log: model.log_internal_flux(&found, beta),
                error: found.error.of_elements().unwrap_or(f64::INFINITY),
            };
            // The rotation of a coarse path need not have a value.
            if !sample.log.is_finite() {
                no_value.set(true);
            }
            paths.borrow_mut().push((beta, found));
            Ok(sample)
        };
        let noise = |beta: f64| model.noise(sampled(&paths.borrow(), beta)?);
        let found = inverse_laplace_with_noise(surface_energy, start, &mut sample, &noise);
        let found = found.and_then(|at| {
            let path = path(at.beta)?;
            Ok(Flux {
                at,
                path,
                whole: with_whole_integral(model, &at, &paths.borrow(), coupling),
                of_hessians: of_hessians.get(),
            })
        });
        if let Ok(flux) = &found {
            start = flux.at.beta;
            has_rate = true;
        }
        // With a flux at every temperature, a finer mesh does not find the one of the energy.
        // The rate of a coarser mesh stays.
        let another = has_rate || no_value.get();
        let found = match found {
            Err(error) if another || matches!(error, SiError::Coarse(_)) => Err(error),
            settled => Ok(settled),
        };
        (found, Ok(finer))
    };
    on_a_fine_mesh(coarsest, FINE_ENOUGH, solve, |found| {
        found
            .as_ref()
            .map_or(0.0, |flux| flux.at.error_by_samples())
    })?
}

/// The last path at one of the temperatures of the samples.
fn sampled(paths: &[(f64, LobattoGoldenRate)], beta: f64) -> Option<&LobattoGoldenRate> {
    let mut last = paths.iter().rev();
    last.find(|(sample, _)| *sample == beta)
        .map(|(_, path)| path)
}

/// `N(E)` when each of its thermal instantons gets the whole integral over the time of the hop.
/// `paths` are those of the samples.
fn with_whole_integral(
    model: &(impl ThermalPaths + ?Sized),
    at: &AtEnergy,
    paths: &[(f64, LobattoGoldenRate)],
    coupling: f64,
) -> Option<AtEnergy> {
    let betas = at.betas();
    let mut factors = betas;
    for (factor, beta) in factors.iter_mut().zip(betas) {
        *factor = model.log_time_factor(sampled(paths, beta)?, beta, coupling)?;
    }
    at.with(factors)
}

/// `ln k` in inverse seconds from `ln N` and the density of states: `k = N / (2 pi hbar rho)`.
pub(super) fn log_rate(log_probability: f64, density: &Density) -> f64 {
    log_probability - ln_certified(2.0 * PI) - density.log - ln_certified(AU_TIME_S)
}

/// Whether steepest descent is good enough with this next order.
pub(super) fn descends(next_order: Option<f64>) -> bool {
    next_order.is_none_or(|next| DESCENT.contains(&next))
}

/// Whether what steepest descent leaves is small.
pub(super) fn settles(remainder: f64) -> bool {
    remainder < LARGEST_REMAINDER
}

/// Why steepest descent makes a rate approximate, for the inverse transform `of` this quantity.
/// `certain` is what the noise of an engine cannot have made of its two measures.
pub(super) fn descent_warning(
    of: &str,
    next_order: Option<f64>,
    remainder: f64,
    certain: Option<&WithoutNoise>,
) -> Option<String> {
    let order = next_order
        .filter(|next| !descends(Some(*next)))
        .map(|next| format!("its next order is {next:.2}"));
    let left =
        (!settles(remainder)).then(|| format!("it leaves up to {remainder:.2} of the logarithm"));
    let reasons: Vec<String> = order.into_iter().chain(left).collect();
    if reasons.is_empty() {
        return None;
    }
    let noise = certain
        .filter(|one| descends(Some(one.certain_next_order)) && settles(one.certain_remainder))
        .map_or("", |_| ". Forces with less noise may show that it is less");
    Some(format!(
        "steepest descent for {of} makes the rate approximate: {}{noise}",
        reasons.join(" and ")
    ))
}

pub(super) fn row(model: &dyn FixedEnergy, energy_kcal_mol: f64, coupling: f64) -> EnergyRecord {
    let started = Instant::now();
    let energy = energy_kcal_mol * KCAL_MOL;
    let mut cost = Cost::default();
    let mut returned = None;
    let mut solve = || -> Result<(Flux, Option<Density>), NoResult> {
        model.require_energy(energy)?;
        let density = model.reactant_density(energy)?;
        if (density.as_ref()).is_some_and(|density| density.remainder >= NO_DENSITY) {
            return Err(too_low(energy));
        }
        let start = model.start(energy)?;
        let flux = flux(
            model,
            model.surface_energy(energy),
            start,
            coupling,
            &mut cost,
        )?;
        let (share, has_rate) = model.correlation_return(flux.at.beta);
        returned = share;
        has_rate?;
        model.require_probability(flux.at.log + ln_certified(2.0 * PI))?;
        Ok((flux, density))
    };
    let solved = solve();
    let exact = model.exact(energy, coupling);
    let found = solved.as_ref().ok();
    let flux = found.map(|(flux, _)| flux);
    let density = found.and_then(|(_, density)| density.as_ref());
    let exact_density = model.reactant_density(energy).ok().flatten();

    let rate =
        |log_probability: f64, density: &Density| exp_certified(log_rate(log_probability, density));
    let log_probability = flux.map(|flux| flux.at.log + ln_certified(2.0 * PI));
    let at_energy = log_probability.zip(exact.as_ref().ok());
    let at_energy = at_energy.map(|(found, exact)| found - exact);
    let thermal = flux.and_then(|flux| {
        let exact = model.exact_thermal_flux(flux.at.beta, coupling)?;
        let kelvin = 1.0 / (KB_HARTREE * flux.at.beta);
        let rate = format!("the rate at {kelvin:.0} K that this one comes from");
        let found = model.log_internal_flux(&flux.path, flux.at.beta);
        Some((rate, found - exact))
    });
    let close = [at_energy, thermal.as_ref().map(|(_, log_ratio)| *log_ratio)]
        .into_iter()
        .flatten()
        .all(|log_ratio| within(WRONG, log_ratio));
    let at_energy = at_energy.and_then(|ratio| far_from_exact("the instanton rate", ratio));
    let thermal = thermal.and_then(|(rate, log_ratio)| far_from_exact(&rate, log_ratio));
    let descent = flux.and_then(|flux| {
        descent_warning("N(E)", Some(flux.at.next_order), flux.at.remainder, None)
    });
    let states = density.and_then(|one| {
        descent_warning("the density of states", one.next_order, one.remainder, None)
    });
    let near = flux.and_then(|flux| near_the_lowest_level(energy / flux.at.spread));
    let next_order = flux.map(|flux| flux.at.next_order);
    let reactant_next_order = density.and_then(|density| density.next_order);
    let settled = found.is_some_and(|(flux, density)| {
        settles(flux.at.remainder) && (density.as_ref()).is_none_or(|one| settles(one.remainder))
    });
    let damped = returned.is_none_or(|share| share < APPROXIMATE_RETURN);
    EnergyRecord {
        energy_kcal_mol,
        angular_momentum: None,
        status: match found {
            None => "refused",
            Some(_)
                if damped
                    && settled
                    && close
                    && descends(next_order)
                    && descends(reactant_next_order) =>
            {
                "ok"
            }
            Some(_) => "approximate",
        },
        cumulative_probability: log_probability.map(exp_certified),
        exact_cumulative_probability: exact.as_ref().ok().copied().map(exp_certified),
        rate_per_s: log_probability
            .zip(density)
            .map(|(log, density)| rate(log, density)),
        exact_rate_per_s: exact
            .as_ref()
            .ok()
            .zip(exact_density.as_ref())
            .map(|(log, density)| rate(*log, density)),
        reactant_states_per_kcal_mol: density.map(|density| exp_certified(density.log) * KCAL_MOL),
        ln_cumulative_probability: log_probability,
        ln_error: flux
            .and_then(Flux::error)
            .map(|error| error + density.map_or(0.0, |density| density.error + density.remainder)),
        energy_average: None,
        level_scatter: None,
        time_integral_factor: flux.and_then(Flux::log_time_factor).map(exp_certified),
        noise_bar: None,
        next_order,
        reactant_next_order,
        stationary_temperature_k: flux.map(|flux| 1.0 / (KB_HARTREE * flux.at.beta)),
        correlation_return: returned,
        harmonic_ratio_to_exact: None,
        action: flux.map(|flux| flux.path.orbit.action()),
        product_time_fraction: flux.map(|flux| 1.0 - flux.path.orbit.tau() / flux.at.beta),
        thermal_paths: cost.paths,
        gradients: cost.gradients,
        hessians: cost.hessians,
        engine_calls: None,
        warning: joined(
            at_energy
                .into_iter()
                .chain(thermal)
                .chain(descent)
                .chain(states)
                .chain(near),
        ),
        refusal: solved.as_ref().err().map(NoResult::refusal),
        exact_refusal: exact.as_ref().err().map(NoResult::refusal),
        lowest_levels: None,
        without_lowest_levels: None,
        bond_overlap: None,
        channels: None,
        wall_seconds: started.elapsed().as_secs_f64(),
    }
    .with_a_number()
}

pub(super) const CSV_COLUMNS: [&str; 36] = [
    "energy_kcal_mol",
    "status",
    "cumulative_probability",
    "exact_cumulative_probability",
    "rate_per_s",
    "exact_rate_per_s",
    "reactant_states_per_kcal_mol",
    "ln_cumulative_probability",
    "ln_error",
    "level_scatter",
    "time_integral_factor",
    "next_order",
    "reactant_next_order",
    "stationary_temperature_k",
    "correlation_return",
    "harmonic_ratio_to_exact",
    "action",
    "product_time_fraction",
    "thermal_paths",
    "gradients",
    "hessians",
    "refusal_kind",
    "refusal_reason",
    "exact_refusal_reason",
    "warning",
    "engine_calls",
    "lowest_level_energies_kcal_mol",
    "lowest_level_weights_kcal_mol",
    "lowest_level_time_integral_factors",
    "probability_without_lowest_levels",
    "time_integral_factor_without_lowest_levels",
    "ln_error_without_lowest_levels",
    "average_widths_kcal_mol",
    "average_ratios_to_exact",
    "lowest_level_energy_errors_kcal_mol",
    "lowest_level_ln_weight_errors",
];

pub(super) fn csv_cells(row: &EnergyRecord) -> Vec<String> {
    let refusal = row.refusal.as_ref();
    let exact = row.exact_refusal.as_ref();
    let levels = |value: &dyn Fn(&SharpLevel) -> Option<f64>| {
        let levels = row.lowest_levels.iter().flatten();
        let values: Vec<String> = levels.map(|level| optional(value(level))).collect();
        values.join(";")
    };
    let smooth = row.without_lowest_levels;
    let averages = |values: fn(&EnergyAverage) -> Vec<Option<f64>>| {
        let values = row.energy_average.as_ref().map(values);
        let values: Vec<String> = values.into_iter().flatten().map(optional).collect();
        values.join(";")
    };
    let cells: [String; CSV_COLUMNS.len()] = [
        row.energy_kcal_mol.to_string(),
        row.status.to_string(),
        optional(row.cumulative_probability),
        optional(row.exact_cumulative_probability),
        optional(row.rate_per_s),
        optional(row.exact_rate_per_s),
        optional(row.reactant_states_per_kcal_mol),
        optional(row.ln_cumulative_probability),
        optional(row.ln_error),
        optional(row.level_scatter),
        optional(row.time_integral_factor),
        optional(row.next_order),
        optional(row.reactant_next_order),
        optional(row.stationary_temperature_k),
        optional(row.correlation_return),
        optional(row.harmonic_ratio_to_exact),
        optional(row.action),
        optional(row.product_time_fraction),
        row.thermal_paths.to_string(),
        row.gradients.to_string(),
        row.hessians.to_string(),
        refusal.map(|item| item.kind.clone()).unwrap_or_default(),
        refusal.map(|item| item.reason.clone()).unwrap_or_default(),
        exact.map(|item| item.reason.clone()).unwrap_or_default(),
        row.warning.clone().unwrap_or_default(),
        row.engine_calls.map(|n| n.to_string()).unwrap_or_default(),
        levels(&|level| Some(level.energy_kcal_mol)),
        levels(&|level| Some(level.weight_kcal_mol)),
        levels(&|level| level.time_integral_factor),
        optional(smooth.map(|part| part.cumulative_probability)),
        optional(smooth.and_then(|part| part.time_integral_factor)),
        optional(smooth.and_then(|part| part.ln_error)),
        averages(|average| average.widths_kcal_mol.iter().copied().map(Some).collect()),
        averages(|average| average.ratios_to_exact.clone()),
        levels(&|level| level.energy_error_kcal_mol),
        levels(&|level| level.ln_weight_error),
    ];
    cells.into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bath_has_no_rate_below_the_lowest_level_of_the_product() {
        let bath = SpinBoson::debye(12, 40.0 * KCAL_MOL, 2.278e-3, -10.0 * KCAL_MOL).unwrap();
        let refused = row(&bath, 9.9, 5e-5);
        let refusal = refused.refusal.unwrap();
        assert_eq!(refusal.kind, "no-rate");
        assert!(refusal.reason.contains("10.00"), "{}", refusal.reason);
        assert_eq!(refused.thermal_paths, 0);
        assert_ne!(row(&bath, 13.0, 5e-5).status, "refused");
    }

    /// Logarithm of the residue of `Z(beta) exp(beta E)` at `beta = 0`, the density of states
    /// without its oscillations, for `E` from the lowest level.
    fn log_smooth_density(omega: &[f64], energy: f64) -> f64 {
        let modes = omega.len();
        // Series of x / (1 - exp(-x)), from its reciprocal.
        let mut series = vec![1.0];
        for k in 1..modes {
            let mut factorial = 1.0;
            let mut next = 0.0;
            for j in 1..=k {
                factorial *= -((j + 1) as f64);
                next -= series[k - j] / factorial;
            }
            series.push(next);
        }
        let scale = omega.iter().sum::<f64>() / modes as f64;
        let mut product = vec![0.0; modes];
        product[0] = 1.0;
        for omega in omega {
            product = (0..modes)
                .map(|k| {
                    (0..=k)
                        .map(|j| product[k - j] * series[j] * (omega / scale).powi(j as i32))
                        .sum()
                })
                .collect();
        }
        // The coefficient of beta^(modes - 1), by Horner's rule from 1 / 0! to 1 / (modes - 1)!.
        let reduced = energy / scale;
        let sum = (0..modes).fold(0.0, |sum, k| {
            sum * reduced / (modes - k) as f64 + product[k]
        });
        let logs: f64 = omega.iter().map(|omega| (omega / scale).ln()).sum();
        sum.ln() - logs - scale.ln()
    }

    #[test]
    fn the_density_of_states_is_the_smooth_one() {
        let single = log_smooth_density(&[0.01], 0.3);
        assert!((single + 0.01_f64.ln()).abs() < 1e-12);
        // Two equal vibrations have the levels n w with n + 1 states.
        let pair = log_smooth_density(&[0.01, 0.01], 0.3);
        assert!((pair - (31.0_f64 / 0.01).ln()).abs() < 1e-12, "{pair}");

        // A molecule of five atoms, in cm^-1.
        let molecule = [
            900.0, 1000.0, 1100.0, 1400.0, 1450.0, 1500.0, 2900.0, 3000.0, 3100.0,
        ]
        .map(|wavenumber| wavenumber / 219_474.63);
        for (energy, second_order) in [(2.0, 0.12), (4.0, 0.07), (6.0, 0.05), (20.0, 0.02)] {
            let found = vibrational_density(&molecule, energy * KCAL_MOL).unwrap();
            let exact = log_smooth_density(&molecule, energy * KCAL_MOL);
            let distance = found.log - exact;
            assert!(distance.abs() < 0.01, "{energy}: {distance}");
            assert!(
                distance - found.next_order > second_order,
                "{energy}: {found:?}"
            );
        }
    }

    const SMALL_MOLECULE: [f64; 9] = [
        900.0, 1000.0, 1100.0, 1400.0, 1450.0, 1500.0, 2900.0, 3000.0, 3100.0,
    ];

    /// All levels below `top`.
    fn levels(omega: &[f64], top: f64) -> Vec<f64> {
        let mut levels = vec![0.0];
        for omega in omega {
            let below = std::mem::take(&mut levels);
            for level in below {
                let ladder = (0..).map(|n| level + n as f64 * omega);
                levels.extend(ladder.take_while(|level| *level < top));
            }
        }
        levels
    }

    /// The count is the sum over the levels themselves, also where the smooth density is wrong because
    /// the energy does not reach a quantum of the fast vibrations.
    #[test]
    fn the_counted_density_is_the_sum_over_the_levels() {
        let rotor = Rotor::new([3e4, 8e4, 9e4]).unwrap();
        let frozen = [300.0, 1600.0, 1900.0, 3400.0];
        for (molecule, energy, apart) in [
            (&frozen[..], 1.0, 0.52),
            (&frozen[..], 20.0, 0.0),
            (&SMALL_MOLECULE[..], 20.0, 0.0),
        ] {
            let omega: Vec<f64> = molecule.iter().map(|one| one / 219_474.63).collect();
            let energy = energy * KCAL_MOL;
            for rotation in [Rotation::Without, Rotation::Momentum(3)] {
                let turning = rotor.log_partition(rotation).unwrap();
                let log_partition =
                    |beta: f64| log_vibrational_partition(&omega, beta) + turning(beta);
                let beta = thermal_density(omega.len(), energy, &log_partition)
                    .unwrap()
                    .beta;
                let decay = rotor.decay(rotation, beta).unwrap();
                let found = counted_density(
                    &omega,
                    (0.0, &decay),
                    log_partition(beta),
                    [beta; 2],
                    energy,
                );
                let bodies = match rotation {
                    Rotation::Momentum(momentum) => rotor.levels(momentum).unwrap(),
                    _ => vec![0.0],
                };
                let vibrations = levels(&omega, energy + 9.0 / beta);
                let in_window = |level: f64| {
                    let above = beta * (level - energy);
                    let window = (1.5 - 0.5 * above * above) * (-0.5 * above * above).exp();
                    window * (-above).exp() * beta / (2.0 * PI).sqrt()
                };
                let sum: f64 = (bodies.iter())
                    .flat_map(|body| vibrations.iter().map(move |level| in_window(level + body)))
                    .sum();
                let distance = found.unwrap() - sum.ln();
                assert!(distance.abs() < 1e-6, "{energy} {rotation:?}: {distance:e}");
                let (smooth, _) =
                    crate::state_count::log_smooth_density(&omega, (&rotor, rotation), energy)
                        .unwrap()
                        .unwrap();
                let distance = (found.unwrap() - smooth).abs();
                assert!(
                    (distance - apart).abs() < 0.2 * apart + 0.01,
                    "{energy}: {distance}"
                );
            }
        }
    }

    /// Steepest descent follows the partition function, which knows that a fast vibration stays in its
    /// lowest level. The polynomial density is an average over its quanta too, and is wrong there. The
    /// levels count in a window of the thermal width with their Boltzmann factors.
    #[test]
    fn steepest_descent_has_the_density_below_the_quanta_of_the_fast_vibrations() {
        let soft = [51.0, 60.0, 92.0, 113.0, 182.0, 447.0, 665.0, 839.0, 3253.0];
        let softer = [
            65.0, 117.0, 131.0, 165.0, 235.0, 237.0, 1369.0, 2852.0, 3085.0,
        ];
        let frozen = [300.0, 1600.0, 1900.0, 3400.0];
        let distances = |molecule: &[f64], energy: f64| {
            let omega: Vec<f64> = molecule.iter().map(|one| one / 219_474.63).collect();
            let energy = energy * KCAL_MOL;
            let found = vibrational_density(&omega, energy).unwrap();
            let beta = found.beta;
            let in_window = |level: &f64| {
                let above = beta * (level - energy);
                let window = (1.5 - 0.5 * above * above) * (-0.5 * above * above).exp();
                window * (-above).exp() * beta / (2.0 * PI).sqrt()
            };
            let levels = levels(&omega, energy + 9.0 / beta);
            let counted = levels.iter().map(in_window).sum::<f64>().ln();
            let polynomial = log_smooth_density(&omega, energy);
            (found.log - counted, polynomial - counted, found.next_order)
        };
        for (molecule, energy, apart) in [
            (&soft[..], 1.5, 0.716),
            (&softer[..], 1.5, -1.639),
            (&frozen[..], 20.0, -0.008),
            (&SMALL_MOLECULE[..], 20.0, 0.0),
        ] {
            let (descent, polynomial, next_order) = distances(molecule, energy);
            assert!(descent.abs() < 0.02, "{energy}: {descent}");
            assert!((polynomial - apart).abs() < 0.01, "{energy}: {polynomial}");
            assert!(descends(Some(next_order)), "{energy}: {next_order}");
        }
        // Two levels below the energy are too few for steepest descent, and its next order says so.
        let (descent, _, next_order) = distances(&frozen, 1.0);
        assert!((descent + 0.359).abs() < 0.01, "{descent}");
        assert!(!descends(Some(next_order)), "{next_order}");
    }

    /// The levels themselves in a Gaussian average against the smooth density, over an interval of
    /// energies.
    #[test]
    fn the_scatter_of_the_levels_is_that_of_their_number() {
        let molecule = SMALL_MOLECULE.map(|wavenumber| wavenumber / 219_474.63);
        let levels = levels(&molecule, 20.0 * KCAL_MOL);
        let (step, kcal) = (0.02 * KCAL_MOL, KCAL_MOL);
        let smooth: Vec<f64> = (1..1000)
            .map(|k| step * log_smooth_density(&molecule, k as f64 * step).exp())
            .collect();
        for (energy, width) in [(3.0, 0.7), (4.0, 0.7), (8.0, 0.4), (8.0, 0.7), (13.0, 0.7)] {
            let width = width * kcal;
            let window = |level: f64, at: f64| (-0.5 * ((level - at) / width).powi(2)).exp();
            // Over about one oscillation.
            let square = |k: i32| {
                let at = (energy + 0.07 * k as f64) * kcal;
                let count: f64 = levels.iter().map(|level| window(*level, at)).sum();
                let mean: f64 = (1..)
                    .zip(&smooth)
                    .map(|(k, n)| n * window(k as f64 * step, at))
                    .sum();
                (count / mean - 1.0).powi(2)
            };
            let exact = ((-20..=20).map(square).sum::<f64>() / 41.0).sqrt();
            let beta = vibrational_density(&molecule, energy * kcal).unwrap().beta;
            let still = |_: f64| (1.0, 0.0);
            let scatter =
                |width: f64| level_scatter(&molecule, (0.0, &still), beta, energy * kcal, width);
            let found = scatter(width).unwrap();
            assert!(
                (0.5..2.0).contains(&(found / exact)),
                "{energy}, {width}: {found} and {exact}"
            );
            assert!(scatter(4.0 * width).unwrap() < 0.05 * found);
        }
    }

    /// The same with a classical rotation, which has the root of its energy as its density. The
    /// levels of the vibrations are still there.
    #[test]
    fn the_rotation_does_not_hide_the_levels_of_the_vibrations() {
        let molecule = SMALL_MOLECULE.map(|wavenumber| wavenumber / 219_474.63);
        let levels = levels(&molecule, 7.0 * KCAL_MOL);
        let (step, width) = (0.02 * KCAL_MOL, 0.5 * KCAL_MOL);
        let density = |energy: f64| {
            thermal_density(molecule.len(), energy, &|beta| {
                log_vibrational_partition(&molecule, beta) - 1.5 * beta.ln()
            })
            .unwrap()
        };
        let smooth: Vec<(f64, f64, f64)> = (40..350)
            .map(|k| {
                let energy = k as f64 * step;
                let own = levels.iter().map(|level| (energy - level).max(0.0).sqrt());
                let own = own.sum::<f64>() * 2.0 / PI.sqrt();
                (energy, own, density(energy).log.exp())
            })
            .collect();
        for energy in [3.0, 3.5, 4.0] {
            let square = |k: i32| {
                let at = (energy + 0.05 * k as f64) * KCAL_MOL;
                let [mut own, mut mean] = [0.0; 2];
                for (energy, one, other) in &smooth {
                    let window = (-0.5 * ((energy - at) / width).powi(2)).exp();
                    own += one * window;
                    mean += other * window;
                }
                (own / mean - 1.0).powi(2)
            };
            let exact = ((-20..=20).map(square).sum::<f64>() / 41.0).sqrt();
            let energy = energy * KCAL_MOL;
            let still = |_: f64| (1.0, 0.0);
            let beta = density(energy).beta;
            let found = level_scatter(&molecule, (1.5, &still), beta, energy, width).unwrap();
            assert!(
                (0.5..2.5).contains(&(found / exact)),
                "{energy}: {found} and {exact}"
            );
        }
    }

    /// A factor of the whole integral that changes with the temperature adds to what steepest
    /// descent leaves, and the error has to hold that too.
    #[test]
    fn the_error_has_what_is_left_of_the_whole_integral() {
        let bath = SpinBoson::debye(12, 40.0 * KCAL_MOL, 2.278e-3, 10.0 * KCAL_MOL).unwrap();
        let energy = 10.0 * KCAL_MOL;
        let start = FixedEnergy::start(&bath, energy).unwrap();
        let level = bath.surface_energy(energy);
        let mut flux = flux(&bath, level, start, 5e-5, &mut Cost::default()).unwrap();
        let bent = |beta: f64| 20.0 * ln_certified(beta / flux.at.beta).powi(4);
        let whole = flux.at.with(flux.at.betas().map(bent)).unwrap();
        assert!(whole.remainder > 3.0 * flux.at.remainder, "{whole:?}");
        flux.whole = Some(whole);
        let error = flux.error().unwrap();
        let expected = whole.remainder + flux.log_time_factor().unwrap().abs();
        assert!(error >= expected, "{error} {expected}");
    }

    /// The exact thermal rate of the bath has the same descent as the instanton, so only the
    /// integral over the time of the hop is between the two.
    #[test]
    fn the_bath_follows_its_exact_thermal_rate() {
        let coupling = 5e-5;
        let bath = SpinBoson::debye(12, 40.0 * KCAL_MOL, 2.278e-3, 10.0 * KCAL_MOL).unwrap();
        for (energy, largest) in [(3.0, 0.01), (10.0, 0.02), (25.0, 0.03)] {
            let row = row(&bath, energy, coupling);
            assert_eq!(row.status, "ok", "{row:?}");
            let start = 1.0 / (KB_HARTREE * row.stationary_temperature_k.unwrap());
            let exact = inverse_laplace_at(energy * KCAL_MOL, start, &mut |beta| {
                let rate = bath.exact_rate(beta, coupling)?;
                Ok(ThermalLog {
                    log: rate.log_rate + bath.log_reactant_partition(beta),
                    error: rate.error,
                })
            })
            .unwrap();
            let expected = exact.log + ln_certified(2.0 * PI);
            let distance = row.ln_cumulative_probability.unwrap() - expected;
            assert!(distance.abs() < largest, "{energy}: {distance}");
            let factor = row.time_integral_factor.unwrap().ln();
            assert!((distance + factor).abs() < 2e-4, "{energy}: {factor}");
            assert!(distance.abs() < row.ln_error.unwrap());
            assert!(row.ln_error.unwrap() < 0.03);
            assert!(row.exact_refusal.is_some());
        }
    }

    #[test]
    fn an_energy_close_to_the_lowest_level_has_a_warning() {
        let cutoff = 1000.0 * crate::golden_workflow::INVERSE_CM;
        let bath = SpinBoson::debye(12, 25.0 * KCAL_MOL, cutoff, 35.0 * KCAL_MOL).unwrap();
        for (energy, close) in [(0.1, true), (20.0, false)] {
            let row = row(&bath, energy, 5e-5);
            let warning = row.warning.unwrap_or_default();
            assert!(row.cumulative_probability.is_some(), "{:?}", row.refusal);
            assert_eq!(
                warning.contains("thermal widths"),
                close,
                "{energy}: {warning}"
            );
            for of in ["N(E)", "the density of states"] {
                let reason = format!("steepest descent for {of} makes the rate approximate");
                assert_eq!(warning.contains(&reason), close, "{energy}: {warning}");
            }
        }
    }

    #[test]
    fn steepest_descent_that_is_not_good_enough_is_said_in_words() {
        let certain = |certain_next_order, certain_remainder| WithoutNoise {
            remainder: 0.9,
            certain_next_order,
            certain_remainder,
        };
        let warning = |next, remainder, certain: Option<WithoutNoise>| {
            descent_warning("N(E)", Some(next), remainder, certain.as_ref())
        };
        assert_eq!(warning(-0.1, 0.1, Some(certain(0.0, 0.0))), None);
        let left = warning(-0.1, 0.9, None).unwrap();
        assert!(
            left.ends_with("it leaves up to 0.90 of the logarithm"),
            "{left}"
        );
        assert_eq!(warning(-0.1, 0.9, Some(certain(-0.1, 0.5))).unwrap(), left);
        let hidden = warning(-0.1, 0.9, Some(certain(0.0, 0.1))).unwrap();
        assert!(
            hidden.ends_with("less noise may show that it is less"),
            "{hidden}"
        );
        let both = warning(-0.4, 0.9, None).unwrap();
        assert!(
            both.contains("its next order is -0.40 and it leaves"),
            "{both}"
        );
    }

    /// `N(E)` is 1.68 times that of the exact thermal rates, and the thermal rate at the
    /// stationary temperature is 1.70 times the exact one.
    #[test]
    fn a_bath_far_from_its_exact_thermal_rate_has_a_warning() {
        let cutoff = 1000.0 * crate::golden_workflow::INVERSE_CM;
        let warning = |driving_force: f64| {
            let force = driving_force * KCAL_MOL;
            let bath = SpinBoson::debye(12, 25.0 * KCAL_MOL, cutoff, force).unwrap();
            row(&bath, 10.0, 5e-5).warning
        };
        assert_eq!(warning(35.0), None);
        let expected = "the rate at 955 K that this one comes from is 1.70 times the exact golden-rule rate of this model";
        assert_eq!(warning(50.0).as_deref(), Some(expected));
    }

    /// A bath without a flux on the coarsest mesh, or with one of a large error there. A finer
    /// mesh then has the same flux at every temperature, which is that of no energy.
    struct WithoutSomeRates {
        bath: SpinBoson,
        start: f64,
        coarsest: usize,
        has_coarsest: bool,
    }

    impl ThermalPaths for WithoutSomeRates {
        fn path(
            &self,
            beta: f64,
            coupling: f64,
            options: &LobattoGoldenOptions,
        ) -> Result<LobattoGoldenRate, SiError> {
            let elements: usize = options.element_shares.iter().flatten().map(Vec::len).sum();
            let is_coarsest = elements == self.coarsest;
            if self.has_coarsest && !is_coarsest {
                return self.bath.path(self.start, coupling, options);
            }
            let mut found = self.bath.path(beta, coupling, options)?;
            if self.has_coarsest {
                found.error.path = 0.02;
            } else if is_coarsest {
                found.log_rate_times_zr = f64::NAN;
            }
            Ok(found)
        }
    }

    #[test]
    fn a_mesh_without_a_flux_leaves_the_rate_of_the_others() {
        let bath = SpinBoson::debye(12, 40.0 * KCAL_MOL, 2.278e-3, 10.0 * KCAL_MOL).unwrap();
        let energy = 10.0 * KCAL_MOL;
        let start = bath.start(energy).unwrap();
        let coarsest = ElementLengths::of(&bath.options(start)).count();
        let at_energy = |model: &dyn ThermalPaths| {
            let mut cost = Cost::default();
            let found = flux(model, bath.surface_energy(energy), start, 5e-5, &mut cost);
            (found.unwrap().at, cost.paths)
        };
        let without = |has_coarsest: bool| WithoutSomeRates {
            bath: bath.clone(),
            start,
            coarsest,
            has_coarsest,
        };
        let (whole, once) = at_energy(&bath);
        let (kept, paths) = at_energy(&without(true));
        assert!(kept.error > 0.01 && paths > once, "{paths} and {once}");
        assert!((kept.log - whole.log).abs() < 1e-9);
        let (finer, _) = at_energy(&without(false));
        assert!(finer.error < 0.01, "{}", finer.error);
        assert!((finer.log - whole.log).abs() < 0.01);
    }
}
