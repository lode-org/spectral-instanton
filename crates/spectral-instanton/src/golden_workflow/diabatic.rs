//! Rows of the `golden-rule` command for diabatic states in coordinates of their own.
//!
//! [`crate::diabatic_states`] reads them. The rate is the sum over the paths from each well of
//! the reactant through each crossing, and the wells are in equilibrium with each other. A reactant
//! with one well has one integral over real time in place of the paths through all crossings of the
//! inverted regime, see [`super::real_time`]. With several wells each one where the product is
//! below the reactant has its own. The paths keep their rate where the correlation function does
//! not decay. The share of each well in the reactant has the anharmonic part of its partition
//! function.

mod closed;
mod unchecked;

use std::ops::{Deref, RangeInclusive};
use std::time::Instant;

use rgsafemath_core::{blue_norm2, exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};
use serde::Serialize;

use super::any_coupling::LARGEST_ERROR;
use super::bound_to_bound::{BoundToBound, LevelAverage};
use super::bound_to_free::{BoundToFree, ExactRate};
use super::correlation::Correlation;
use super::coupled_levels::{coupled_rate, CoupledLevelsRecord, CoupledRate};
use super::harmonic_orders::{harmonic_orders, HarmonicOrders};
use super::known_rate::KnownRate;
use super::line_check::Line;
use super::line_integral::{beside_barrier, integral_over_leading, ln_over_classical};
use super::line_paths::{CrossingLines, LinePath, OnLine};
use super::outgoing_waves::{ByWaves, OutgoingWavesRecord};
use super::real_time::{INSTANTON, RealTime, Taken, TimeIntegral, TimeIntegralRecord, Unsure};
use super::unlisted_wells::unlisted_wells;
use super::{
    error_from_exact, far_from_exact, in_target, instanton, is_normal, joined, refused,
    start_share, too_wide, within, GoldenRecord, ThermalPaths, FAR_FROM_EXACT, INVERSE_CM,
    KCAL_MOL, WRONG, NUMERICAL_ALONE,
};
use crate::dft::AU_TIME_S;
use crate::diabatic_states::{DiabaticStates, Polynomial, StatesConfig, Surface};
use crate::error::{GoldenRefusal, SiError};
use crate::golden::DiabaticPair;
use crate::linalg;
use crate::nonadiabatic_lobatto::{
    lobatto_golden_rule_guided_rate, lobatto_golden_rule_rate, mass_weighted, na_tst_and_wc_rate,
    per_root_mass, reactant_partition, row_major, BranchCrossing, BranchPart, CrossingPoint,
    LobattoGoldenOptions, LobattoGoldenRate, LobattoGoldenSeed, NaTstWcRate, ReactantCheck, counts,
    fall_of_theta, ReactantWell,
};
use crate::rearrangements::distance;
use crate::units::KB_HARTREE;
use crate::workflow::Refusal;
use unchecked::Estimate;

/// Largest change of the coupling over the width of the reactant, relative to its value at the
/// hop. The rate has the square of the value and misses about the square of this change.
const COUPLING_CHANGE: f64 = 0.5;

/// Distance from the hop, in bohr, within which a coupling may vanish without a rate. It is far
/// above the rounding of a hop and far below the width of a reactant.
const HOP_ROUNDING: f64 = 1e-6;

/// Range of the thermal integral over the energy, divided by its value by steepest descent, that
/// needs no warning.
///
/// For model A of Ye et al. (2025), four other tilts of its wells and two of model B the instanton
/// rates within 10 % of the exact ones had 0.92 to 1.19. Those that had less than 0.9 were 1.10 to
/// 2.2 times the exact rate, and those that had more than 1.2 were 0.54 to 0.77 times it.
const STEEPEST_DESCENT: RangeInclusive<f64> = 0.9..=1.2;

/// Factor to the exact rate on the line, in either direction, above which a rate is not `ok`. It
/// is smaller than [`WRONG`], since coupled coordinates add an error of their own.
pub(super) const WRONG_ON_LINE: f64 = 1.35;
/// Height of a hop above the bottom of the well, in quanta, from which on steepest descent holds in
/// the normal regime.
const HIGH_CROSSING: f64 = 1.0;
/// Factor to the exact rate, in either direction, above which a rate is refused.
pub(super) const USELESS_RATE: f64 = 100.0;
/// Said of a rate in several coordinates without an exact one when a part of [`Estimate`] is missing.
const NO_ESTIMATE: &str = "nothing says how far the instanton is from the exact rate, so the row \
                           has no error";
/// Factor of the error bar with several wells above which there is no rate.
const USELESS_WELLS: f64 = 10.0;
/// Smallest factor of the error bar with several wells and no exact rate. The checks do not see
/// what steepest descent leaves out. In 54 rows of random models it was at most 1.32.
const LEFT_OUT: f64 = 1.35;

/// The warning where the integral over the energy cannot be compared.
const UNCHECKED: &str = "the crossing is next to a barrier of the reactant, and the straight \
    lines to the wells have no path at this temperature that could tell whether steepest \
    descent holds";

/// Two wells with a lower barrier than one of these, in units of `k_B T` and of the quantum of the
/// higher well, have a warning.
///
/// The harmonic partition function of 2500 random pairs of wells in one coordinate was 0.86 to 1.00
/// times the sum over the levels above both.
const SEPARATE_WELLS: [f64; 2] = [4.0, 2.0];
/// A rate is not `ok` for two wells with a barrier below this part of the quantum of the higher
/// well, when that quantum is more than the second number times `k_B T`. Every one of those pairs
/// that was off by more than a factor of 1.5 is in here, down to a factor of 7.
const ONE_WELL: [f64; 2] = [0.75, 3.0];
/// Samples of the energy between two wells.
const BETWEEN_WELLS: usize = 1_000;

/// Next order of the integral next to a branch point from which a row has a warning.
const LARGE_NEXT_ORDER: f64 = 0.2;

/// Part of a path in the rate that needs no warning of its own. Next to a branch point the path is
/// rather too large.
const SMALL_SHARE: f64 = 0.01;

/// Difference of two paths that are one: of the time over `beta hbar`, the action over `hbar`
/// and the turning points in bohr.
const SAME_PATH: f64 = 1e-6;

/// Boltzmann factor of a path below the minimum of its well from which the row has a warning,
/// and the one above which the path is refused.
const BELOW_MINIMUM: [f64; 2] = [1.2, 2.0];

/// Frequency that the elements of a path over real time resolve, over the largest one at the
/// minimum and at the crossings.
const FASTEST: f64 = 1.3;

/// Place of a crossing between two wells, as a part of their distance, from which on it is at the
/// barrier, from either side. A crossing at an outer wall next to a shared coordinate is at zero or
/// one.
const BETWEEN: f64 = 0.05;

/// Error of a rate, as a factor, above which it is approximate.
pub(super) const APPROXIMATE: f64 = 2.0;

/// Largest two-loop term of `ln Z` that is taken as the anharmonic part of a well.
///
/// Set on 2534 pairs of a well and a temperature with one coordinate, against the sum over levels.
/// The share missed by less than 0.065 in 95 % of those with a term from 0.3 to 0.5, and by up to
/// 0.6 above.
const TRUSTED: f64 = 0.5;

/// Error of the two-loop term of a well, as a part of the term. In each range of the term below
/// [`TRUSTED`], 95 % of the same pairs missed by less than this.
const TWO_LOOP_ERROR: f64 = 0.15;

/// Points between two minima for the top of the barrier.
const SAMPLES: usize = 2_000;
/// Adiabatic limit of a path over its golden rule at a weak coupling. The joined rate is then a
/// tenth below the golden rule.
const WEAK: f64 = 10.0;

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
    /// Where the integral over real time crosses the real axis, when the path is close to a
    /// branch point of the flux correlation function.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub branch_point: Option<BranchRecord>,
    /// The instanton rate over the exact rate on the straight line from the minimum of the reactant
    /// to the hop, where the check of the row needs it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instanton_over_exact_on_line: Option<f64>,
    pub refusal: Option<Refusal>,
}

/// The rate next to a branch point. It is the integral over real time in front of it.
#[derive(Clone, Debug, Serialize)]
pub struct BranchRecord {
    /// Whether the branch point is between this place and the path.
    pub passed: bool,
    /// The rate divided by the leading one, or null behind the branch point.
    pub rate_over_leading: Option<f64>,
    /// The next order of the integral, which is in the rate.
    pub next_order: f64,
    pub hop_bohr: Vec<f64>,
    pub product_time_fraction: f64,
}

impl BranchRecord {
    fn new(crossing: &BranchCrossing, beta: f64) -> Self {
        Self {
            passed: crossing.passed,
            rate_over_leading: crossing.log_factor.map(exp_certified),
            next_order: crossing.next_order,
            hop_bohr: crossing.hop.clone(),
            product_time_fraction: 1.0 - crossing.tau / beta,
        }
    }
}

/// The model of a file with the vibrations of its reactant.
pub(super) struct Diabatic {
    model: DiabaticStates,
    /// Frequencies of each well of the reactant in atomic units.
    pub(super) frequencies: Vec<Vec<f64>>,
    /// How many of the last wells the file does not list.
    unlisted: usize,
    /// Whether this is only a part of the reactant, see [`Self::as_listed`].
    lacks_wells: bool,
    /// Its minima without a level of their own that the file does not list.
    flat: Vec<Vec<f64>>,
}

/// What is known about an instanton that has no ratio on its line because it rests in the product:
/// 36 rows of three random draws with two or three coordinates that have an exact rate, from a grid
/// or from the levels. 27 of them are within a factor of 2.
const RESTS_IN_PRODUCT: &str =
    "the rate has no error bar: in 36 known cases with two or three coordinates the instanton of \
     such a path was up to 6.4 times too low and up to 4.3 times too high";

/// What the golden rule knows about the instanton of states that have no exact rate.
pub(super) struct Doubts {
    /// Largest distance of `ln k` from a rate that it is compared with.
    pub away: f64,
    /// Error of the row, or `None` where nothing says how far the instanton is off.
    pub least: Option<f64>,
    /// `ln k` from the levels of both states in atomic units, where the row has this rate. It takes
    /// the place of the instanton, and `away` and `least` are not about it.
    pub levels: Option<f64>,
    pub is_ok: bool,
    pub warning: Option<String>,
}

/// The path from one well through one crossing, by their places in the lists.
struct Found {
    well: usize,
    crossing: usize,
    /// `None` when the well has no path at this temperature.
    rate: Option<Result<LobattoGoldenRate, NoRate>>,
    /// The well has an inverted crossing on the way to this one, and its path has this rate already.
    repeats: bool,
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

/// What the anharmonic part of a well changes in its share of the reactant.
#[derive(Clone, Copy, Debug, Default)]
struct Anharmonic {
    /// `ln` of the share over the harmonic one.
    log: f64,
    error: f64,
}

/// What the integral over real time gives for one well of a reactant with several.
struct OverTime {
    well: usize,
    found: Result<TimeIntegral, Unsure>,
    /// `ln (k Z)` of the rate that the well adds.
    log: Option<f64>,
    /// Lowest and highest value of it. A well without a rate can add nothing at all.
    range: [f64; 2],
    of_path: bool,
    /// Upper limit where the integral has no error.
    limit: Option<f64>,
    /// `ln` of the anharmonic share of the well over the harmonic one. The rates have it, `found`
    /// has not.
    share: f64,
}

impl OverTime {
    fn new(
        well: usize,
        found: Result<TimeIntegral, Unsure>,
        path: Option<f64>,
        beside_refused: Option<f64>,
        limit: Option<f64>,
    ) -> Result<Self, SiError> {
        let taken = match (&found, path) {
            (Ok(found), _) => {
                let mut taken = found.next_to(path);
                let more = beside_refused.map_or(0.0, |other| missed_beside(taken.log, other));
                taken.error = taken.error.map(|error| error.max(more));
                Some(taken)
            }
            (Err(unsure), Some(log)) => Some(Taken {
                log,
                error: Some(unsure.error(log)),
                of_path: true,
            }),
            (Err(unsure), None) => unsure.best(),
        };
        let taken = taken.and_then(|taken| Some((taken.log, taken.error?, taken.of_path)));
        let highest = limit.unwrap_or(f64::INFINITY);
        let (log, range, of_path) = match (taken, &found) {
            (Some((log, error, of_path)), _) => {
                let log = log.min(highest);
                let range = [log - error, highest.min(log + error)];
                (Some(log), range, of_path)
            }
            (None, _) if limit.is_some() => (None, [f64::NEG_INFINITY, highest], false),
            (None, Err(unsure)) => return Err(unsure.reason.clone()),
            (None, Ok(_)) => return Err(SiError::runtime("a well has no rate")),
        };
        Ok(Self {
            well,
            found,
            log,
            range,
            of_path,
            limit,
            share: 0.0,
        })
    }

    /// The rate with the anharmonic part of its well.
    fn with_share(mut self, own: Anharmonic) -> Self {
        self.log = self.log.map(|log| log + own.log);
        self.limit = self.limit.map(|limit| limit + own.log + own.error);
        self.range[0] += own.log - own.error;
        self.range[1] += own.log + own.error;
        self.share = own.log;
        self
    }

    /// Why the rate of this well is not that of its integral.
    fn doubt(&self) -> Option<String> {
        let whose = match (self.log, self.of_path) {
            (None, _) => "only an upper limit",
            (_, true) => "that of the instanton",
            (_, false) => "that of the integral over real time",
        };
        let reason = match &self.found {
            Err(unsure) => unsure.reason.to_string(),
            Ok(found) if found.large.is_some() => {
                "the next order in hbar is as large as the integral over real time".to_string()
            }
            Ok(_) => return None,
        };
        Some(format!(
            "the rate from one of the wells is {whose}: {reason}"
        ))
    }
}

impl Deref for Diabatic {
    type Target = DiabaticStates;

    fn deref(&self) -> &DiabaticStates {
        &self.model
    }
}

/// Largest change of the coupling within [`HOP_ROUNDING`] of the hop along one coordinate. A
/// smaller coupling can't be told from zero, and it changes by far more than its value over the
/// width of the reactant.
fn least_coupling(coupling: &Polynomial, hop: &[f64]) -> f64 {
    let value = coupling.energy(hop);
    let mut near = hop.to_vec();
    let mut least = f64::MIN_POSITIVE;
    for (k, &center) in hop.iter().enumerate() {
        for step in [-HOP_ROUNDING, HOP_ROUNDING] {
            near[k] = center + step;
            least = least.max((coupling.energy(&near) - value).abs());
        }
        near[k] = center;
    }
    least
}

impl Diabatic {
    pub fn read(masses_amu: &[f64], states: &StatesConfig) -> Result<Self, SiError> {
        Self::with_further_wells(DiabaticStates::read(masses_amu, states)?)
    }

    /// The model with the wells that the file does not list.
    fn with_further_wells(mut states: DiabaticStates) -> Result<Self, SiError> {
        let unlisted = unlisted_wells(&states);
        let count = unlisted.wells.len();
        states.other_minima.extend(unlisted.wells);
        Ok(Self {
            unlisted: count,
            flat: unlisted.flat,
            ..Self::of_states(states)?
        })
    }

    fn listed_states(&self) -> DiabaticStates {
        let mut model = self.model.clone();
        model
            .other_minima
            .truncate(self.other_minima.len() - self.unlisted);
        model
    }

    /// This model without the wells that the file does not list.
    pub(super) fn as_listed(&self) -> Result<Self, SiError> {
        Ok(Self {
            flat: self.flat.clone(),
            lacks_wells: self.unlisted > 0,
            ..Self::of_states(self.listed_states())?
        })
    }

    /// This model without the coordinates that cancel in the rate at every coupling, see
    /// [`DiabaticStates::without_spectators`].
    pub(super) fn without_spectators(&self) -> Result<Option<Self>, SiError> {
        let own = self.listed_states().without_spectators();
        own.map(Self::with_further_wells).transpose()
    }

    /// Why there is no rate when the model without the coordinates that take no part, or almost
    /// none, has an exact one far from `log_rate`. The limits are those of the row without these
    /// coordinates, so a vibration that takes no part does not decide whether a row has a rate.
    fn far_without_spectators(&self, log_rate: f64, beta: f64) -> Option<String> {
        // A well that the file does not list does not decide which coordinates take part.
        let listed = self.listed_states();
        let (cancelled, small): (Vec<usize>, Vec<usize>) = (0..self.masses.len())
            .filter(|k| listed.cancels(*k) || listed.takes_almost_no_part(*k, beta))
            .partition(|k| listed.cancels(*k));
        let out = [cancelled, small.clone()].concat();
        let held = |at: &[f64]| {
            let own = Self::with_further_wells(listed.held(&out, at).ok()??).ok()?;
            Some((own.exact(beta).ok()?.log_rate, own.other_minima.len()))
        };
        let (exact, others) = held(&self.minimum)?;
        let log_ratio = log_rate - exact;
        let largest = if others == 0 {
            USELESS_RATE
        } else {
            USELESS_WELLS
        };
        if within(largest, log_ratio) {
            return None;
        }
        let names = |own: &[usize]| {
            let names = own.iter().map(|k| self.coordinates[*k].as_str());
            names.collect::<Vec<_>>().join(" and ")
        };
        let text = format!(
            "the rate is {:.1e} times the exact one of the states without {}",
            exp_certified(log_ratio),
            names(&out)
        );
        if small.is_empty() {
            return Some(format!(
                "{text}, which is the same in both states and cancels in the rate"
            ));
        }
        // How far each of them moves the exact rate one thermal width from the minimum.
        let moved = |k: usize| {
            let changes = [-1.0, 1.0].map(|side| {
                let mut at = self.minimum.clone();
                at[k] += side * self.width(k, beta);
                held(&at).map(|(moved, _)| (moved - exact).abs())
            });
            Some(changes[0]?.max(changes[1]?))
        };
        let effect: Option<f64> = small.iter().map(|k| moved(*k)).sum();
        let beyond = (log_ratio.abs() - effect.unwrap_or(0.0)).max(0.0);
        (!within(largest, beyond)).then(|| {
            let part = effect.map(|effect| {
                let factor = exp_certified(effect);
                format!(", and that exact rate by a factor of at most {factor:.1}")
            });
            format!(
                "{text}. The terms of {} change the states by less than k_B T{}",
                names(&small),
                part.unwrap_or_default()
            )
        })
    }

    /// Whether the listed well has a path only in the model with the coordinates that cancel,
    /// `whole`. A well that the file does not list can lie between it and the crossing, and one
    /// coordinate alone has no path past that well. The rate of the path in `whole` must then be
    /// within the largest error of the exact golden rule, where there is one.
    pub(super) fn has_a_path_only_next_to(&self, whole: &Self, beta: f64) -> Result<bool, SiError> {
        if self.unlisted == 0 || self.as_listed()?.only_path(beta).is_ok() {
            return Ok(false);
        }
        let whole = whole.as_listed()?;
        let Ok((path, _)) = whole.only_path(beta) else {
            return Ok(false);
        };
        let alone = path.log_rate_times_zr - whole.log_partitions(beta)?[0];
        Ok(self.exact(beta).map_or(true, |exact| {
            (exact.log_rate - alone).abs() < LARGEST_ERROR * std::f64::consts::LN_10
        }))
    }

    /// What the row of the golden rule knows about the instanton of the only well. A rate that takes
    /// the place of the instanton is not in it, as the limit of the lower surface has the same path.
    pub(super) fn doubts(&self, beta: f64) -> Result<Doubts, SiError> {
        let row = self.row(1.0 / (KB_HARTREE * beta), None);
        if let Some(refusal) = row.refusal {
            return Err(SiError::value(format!(
                "the golden rule of these states is refused: {}",
                refusal.reason
            )));
        }
        if row.coupled_levels.is_some_and(|own| own.refusal.is_none()) {
            return Ok(Doubts {
                away: 0.0,
                least: row.ln_rate_error.map(|_| 0.0),
                levels: row
                    .ln_rate
                    .map(|log_rate| log_rate + ln_certified(AU_TIME_S)),
                is_ok: row.status == "ok",
                warning: row.warning,
            });
        }
        let paths = row.paths.iter().flatten();
        let on_lines = paths.filter_map(|path| path.instanton_over_exact_on_line);
        let levels = row.level_average.filter(LevelAverage::measures);
        let away = on_lines
            .map(ln_certified)
            .chain(levels.map(|levels| levels.farthest()))
            .chain(row.harmonic_ratio_to_exact.map(ln_certified));
        let reasons = row.warning.as_deref().unwrap_or_default().split("; ");
        // Both are about the error of that row alone.
        let is_about_error = |own: &str| own == NUMERICAL_ALONE || Estimate::is_warning(own);
        let reasons = reasons.filter(|own| !own.is_empty() && !is_about_error(own));
        Ok(Doubts {
            away: away.map(f64::abs).fold(0.0, f64::max),
            least: row.ln_rate_error,
            levels: None,
            is_ok: row.status == "ok",
            warning: joined(reasons.map(str::to_string)),
        })
    }

    /// `ln` of the largest coupling, as a factor of the one of the file, up to which the `exact`
    /// golden rule of this reactant, an `ln k`, is its rate. The rate from the first well to the
    /// others is then [`WEAK`] times as large, and so is the adiabatic limit of each path with a
    /// part of the rate. `limit` gives it over the golden rule of a path, as `ln`. Particles that
    /// cross by heat have no path, and their limit is that of the mean thermal speed.
    pub(super) fn ln_weak_factor(
        &self,
        exact: f64,
        beta: f64,
        limit: impl Fn(&LobattoGoldenRate) -> Result<f64, SiError>,
    ) -> Result<f64, SiError> {
        let crossing = &self.crossings[0];
        let slopes = [0, 1].map(|which| self.states[which].local(crossing).gradient);
        let gap: Vec<f64> = (slopes[1].iter().zip(&slopes[0]))
            .map(|(b, a)| b - a)
            .collect();
        let slope = blue_norm2(&per_root_mass(&gap, &self.masses));
        let speed = slope * (4.0 / (std::f64::consts::TAU * beta)).sqrt();
        let coupling = ln_certified(self.coupling.energy(crossing).abs());
        let thermal = ln_certified(speed) - ln_certified(std::f64::consts::TAU) - 2.0 * coupling;
        let mut lowest = thermal.min(self.ln_way_to_unlisted(beta)? - exact);
        let log_partition = self.log_partitions(beta)?[1];
        let paths = self.paths_through(0, &self.lines(0), beta);
        for path in paths.iter().filter(|path| !path.repeats) {
            let Some(path) = path.solved() else { continue };
            let log_rate = path.log_rate_times_zr - log_partition;
            if exp_certified(log_rate - exact) > SMALL_SHARE {
                lowest = lowest.min(limit(path)?);
            }
        }
        Ok(0.5 * (lowest - ln_certified(WEAK)))
    }

    /// `ln` of the classical rate from the first well over the barrier to a well that the file does
    /// not list, for the one that is reached most easily.
    pub(super) fn ln_way_to_unlisted(&self, beta: f64) -> Result<f64, SiError> {
        let reactant = &self.states[0];
        let base = reactant.energy(&self.minimum);
        let barriers = self.other_minima[self.other_minima.len() - self.unlisted..]
            .iter()
            .map(|well| {
                let (barrier, _) = self.between(&self.minimum, well);
                barrier + reactant.energy(well).max(base)
            });
        let lowest = barriers.fold(f64::INFINITY, f64::min);
        Ok(-beta * lowest
            - ln_certified(std::f64::consts::TAU * beta)
            - self.log_partitions(beta)?[0])
    }

    /// `ln` of the part of the first well in the population of all.
    pub(super) fn log_share_of_first(&self, beta: f64) -> Result<f64, SiError> {
        let [own, all] = self.log_partitions(beta)?;
        Ok(own - all)
    }

    /// What the wells that the file does not list can change in `ln k` of the first well. They
    /// have a part of the population, and their own paths add to the rate. `alone` is the
    /// instanton of the first well, which the row with all wells is compared with. That row can have
    /// a rate without an error. The change is then the least one, and the second value is `false`.
    pub(super) fn change_by_unlisted(&self, alone: f64, beta: f64) -> Result<(f64, bool), SiError> {
        if self.unlisted == 0 {
            return Ok((0.0, true));
        }
        let population = -self.log_share_of_first(beta)?;
        let row = self.row(1.0 / (KB_HARTREE * beta), None);
        let Some(rate) = row.ln_rate else {
            let reason = row.refusal.map(|refusal| refusal.reason);
            return Err(SiError::value(format!(
                "the reactant has a well that `minima_bohr` does not have, and the golden rule with \
                 it, which says how much it changes, is missing: {}",
                reason.unwrap_or_default()
            )));
        };
        let change = rate + ln_certified(AU_TIME_S) - alone;
        // The distance is known, so the error of the other rate comes on top of it.
        let error = row.ln_rate_error;
        let change = change.abs() + error.unwrap_or(0.0);
        Ok((population.max(change), error.is_some()))
    }

    pub(super) fn of_states(model: DiabaticStates) -> Result<Self, SiError> {
        let mut read = Self {
            model,
            frequencies: Vec::new(),
            unlisted: 0,
            lacks_wells: false,
            flat: Vec::new(),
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

    /// The share of each well over its harmonic share.
    ///
    /// In the rate from one well the anharmonic part of its partition function cancels. The share
    /// of the well still has it, and it is not the same for wells of different shape.
    fn anharmonic_shares(&self, beta: f64) -> Result<Vec<Anharmonic>, SiError> {
        let wells = self.other_minima.len() + 1;
        if wells == 1 {
            return Ok(vec![Anharmonic::default()]);
        }
        let logs: Result<Vec<f64>, SiError> = (0..wells)
            .map(|well| Ok(self.partition(well, beta)?.0))
            .collect();
        let logs = logs?;
        let two_loop: Vec<Option<f64>> = (0..wells)
            .map(|well| {
                self.over_time(well, beta)
                    .ok()?
                    .ln_anharmonic_partition()
                    .ok()
            })
            .collect();
        let is_trusted = |own: &Option<f64>| own.is_some_and(|own| own.abs() <= TRUSTED);
        let trusted = two_loop.iter().all(is_trusted);
        let levels = (!trusted).then(|| self.log_partitions_of_levels(beta));
        let terms: Vec<[f64; 2]> = match levels.flatten() {
            Some(levels) => {
                let terms = levels.iter().zip(&logs);
                terms
                    .map(|(exact, harmonic)| [exact - harmonic, 0.0])
                    .collect()
            }
            None => {
                let term = |own: &Option<f64>| match own {
                    Some(own) if own.abs() <= TRUSTED => [*own, TWO_LOOP_ERROR * own.abs()],
                    Some(own) => [*own, own.abs()],
                    None => [0.0, ln_certified(APPROXIMATE)],
                };
                two_loop.iter().map(term).collect()
            }
        };
        let own: Vec<f64> = logs
            .iter()
            .zip(&terms)
            .map(|(log, [term, _])| log + term)
            .collect();
        let (harmonic, all) = (log_sum(&logs), log_sum(&own));
        let populations: Vec<f64> = own.iter().map(|log| exp_certified(log - all)).collect();
        let errors: Vec<f64> = terms.iter().map(|[_, error]| *error).collect();
        let mean = exact_dot_f64(&populations, &errors);
        let shares = terms.iter().zip(&populations);
        Ok(shares
            .map(|([term, error], population)| Anharmonic {
                log: term - (all - harmonic),
                error: mean + error * (1.0 - 2.0 * population),
            })
            .collect())
    }

    /// `ln Z` of each well from the levels of the reactant, for one coordinate.
    fn log_partitions_of_levels(&self, beta: f64) -> Option<Vec<f64>> {
        let states = self.bound_to_free().ok()?;
        let minima: Vec<f64> = self.minima().map(|x| x[0]).collect();
        let mut order: Vec<usize> = (0..minima.len()).collect();
        order.sort_by(|a, b| minima[*a].total_cmp(&minima[*b]));
        let top = |pair: &[usize]| {
            let [from, to] = [minima[pair[0]], minima[pair[1]]];
            let points = (0..=SAMPLES).map(|i| from + (to - from) * i as f64 / SAMPLES as f64);
            let heights = points.map(|x| (x, self.states[0].energy(&[x])));
            heights.max_by(|a, b| a.1.total_cmp(&b.1)).map(|(x, _)| x)
        };
        let tops: Vec<f64> = order.windows(2).filter_map(top).collect();
        let sorted = states.log_partitions(&tops, beta).ok()?;
        let mut logs = vec![0.0; minima.len()];
        for (well, log) in order.into_iter().zip(sorted) {
            logs[well] = log;
        }
        logs.iter().all(|log| log.is_finite()).then_some(logs)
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
        // Rounding decides whether a coupling that vanishes at the hop is 0 or 1e-26 there, and
        // it can differ between two meshes. Both have a rate that follows the least coupling, so
        // that the path goes on and `require_even_coupling` refuses them for the coupling.
        let nonzero = move |hop: &[f64]| {
            let value = field.energy(hop);
            let least = least_coupling(&field, hop);
            if value.abs() < least {
                least
            } else {
                value
            }
        };
        Ok(
            DiabaticPair::new(reactant, product, coupling, 1.0, self.masses.clone(), beta)?
                .with_coupling_field(move |hop| Ok(nonzero(hop))),
        )
    }

    /// Energy of the minimum of a well above that of a path. The path has no velocity where it
    /// turns.
    fn below_minimum(&self, well: usize, path: &LobattoGoldenRate) -> f64 {
        let reactant = &self.states[0];
        reactant.energy(self.minimum(well)) - reactant.energy(path.orbit.turning_reactant())
    }

    /// The warning for a path that is a little below the minimum of its well. Only the
    /// paths that `counts` holds for are in the rate.
    fn barely_below_minimum(
        &self,
        paths: &[Found],
        counts: impl Fn(&Found) -> bool,
        beta: f64,
    ) -> Option<String> {
        let depths = paths
            .iter()
            .filter(|path| counts(path) && !path.repeats)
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
    pub(super) fn require_even_coupling(
        &self,
        well: usize,
        hop: &[f64],
        beta: f64,
    ) -> Result<(), SiError> {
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
        let change = change.max(least_coupling(&self.coupling, hop));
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
        self.bound_to_free()?.log_rate(beta)
    }

    fn bound_to_free(&self) -> Result<BoundToFree<'_>, SiError> {
        let [mass] = self.masses.as_slice() else {
            return Err(SiError::value(
                "the exact golden-rule rate is known for one coordinate only",
            ));
        };
        let minima: Vec<f64> = self.minima().map(|x| x[0]).collect();
        let heights = self.crossings.iter().map(|x| self.states[0].energy(x));
        Ok(BoundToFree {
            reactant: &self.states[0],
            product: &self.states[1],
            coupling: &self.coupling,
            mass: *mass,
            minima: [
                minima.iter().copied().fold(f64::INFINITY, f64::min),
                minima.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            ],
            crossing: heights.fold(f64::NEG_INFINITY, f64::max),
            product_within: None,
        })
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
            .map(|well| {
                let states = self.states.each_ref().map(|state| state as &dyn Surface);
                CrossingLines::new(states, &self.masses, point, well, range)
            })
            .collect()
    }

    /// The thermal integral over the energy, divided by its value by steepest descent, for the
    /// crossings that are next to a barrier, and `None` without one. `parts` are the shares of
    /// the crossings in the rate, and `counted` has the wells of each with their paths in it. With
    /// `rest` the rate has more than these parts, which stays as it is.
    fn integral_over_leading(
        &self,
        lines: &[Vec<CrossingLines<'_>>],
        inverted: &[bool],
        counted: &[Vec<bool>],
        parts: &[f64],
        rest: bool,
        beta: f64,
    ) -> Result<Option<f64>, String> {
        // The integral over real time needs no such correction.
        let corrected = |crossing: usize| {
            let own = lines[crossing].iter().zip(&counted[crossing]);
            let own = own.filter(|(_, counted)| **counted);
            !inverted[crossing] && beside_barrier(own.map(|(well, _)| well))
        };
        if !(0..lines.len()).any(corrected) {
            return Ok(None);
        }
        let mut ratio = match rest {
            true => 1.0 - exact_sum_f64(parts),
            false => 0.0,
        };
        for (crossing, part) in parts.iter().enumerate() {
            let own = if corrected(crossing) {
                integral_over_leading(&lines[crossing], &counted[crossing], beta)
                    .ok_or(UNCHECKED)?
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
        // The integral over the energy has the correction along the lines.
        let branch_points = !beside_barrier(lines);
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
                        branch_points,
                    };
                    let mut rate = instanton(&near, beta, 1.0)?;
                    if self.masses.len() > 1
                        && !branch_points
                        && near.is_near_branch_point(&rate, beta)
                    {
                        rate.branch = Some(BranchPart::Unknown);
                    }
                    Ok(rate)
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
                // With several coordinates a path can end in another well than its start.
                let solved = rate.as_ref().and_then(|rate| rate.as_ref().ok());
                let well = match solved {
                    Some(rate) if self.masses.len() > 1 => {
                        self.nearest_well(rate.orbit.turning_reactant())
                    }
                    _ => well,
                };
                // The coupling is that of the hop.
                let rate = rate.map(|rate| {
                    let rate = rate?;
                    let depth = self.below_minimum(well, &rate);
                    if beta * depth > ln_certified(BELOW_MINIMUM[1]) {
                        return Err(NoRate::BelowMinimum(depth));
                    }
                    self.require_even_coupling(well, rate.orbit.hop(), beta)?;
                    if let Some(BranchPart::Close(crossing)) = &rate.branch {
                        self.require_even_coupling(well, &crossing.hop, beta)?;
                    }
                    Ok(rate)
                });
                let one = Found {
                    well,
                    crossing,
                    rate,
                    repeats: false,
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
        each_integral_once(found, beta)
    }

    /// The path of a model with one well and one crossing. Where steepest descent does not hold
    /// for it, the integral over the energy, divided by its rate, comes with it. This is for one
    /// coordinate, and with more of them the path is refused there, because the straight lines
    /// are not the paths.
    pub(super) fn only_path(&self, beta: f64) -> Result<(LobattoGoldenRate, Option<f64>), SiError> {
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
        match self.integral_over_leading(&lines, &[false], &[vec![true]], &[1.0], false, beta) {
            Ok(Some(ratio)) if !STEEPEST_DESCENT.contains(&ratio) => {
                if self.masses.len() > 1 {
                    return Err(SiError::value(unreliable(ratio)));
                }
                Ok((path, Some(ratio)))
            }
            Ok(_) => Ok((path, None)),
            Err(unchecked) => Err(SiError::value(unchecked)),
        }
    }

    fn nearest_well(&self, point: &[f64]) -> usize {
        let away = |minimum: &[f64]| {
            let parts = point.iter().zip(minimum).zip(&self.masses);
            let squares: Vec<f64> = parts.map(|((x, x0), m)| m * (x - x0) * (x - x0)).collect();
            exact_sum_f64(&squares)
        };
        let wells = 0..=self.other_minima.len();
        wells
            .min_by(|a, b| away(self.minimum(*a)).total_cmp(&away(self.minimum(*b))))
            .unwrap_or(0)
    }

    /// The integral over real time for all paths that leave the minimum of a well.
    /// Its next order has the change of the coupling around the hop.
    fn over_time(&self, well: usize, beta: f64) -> Result<RealTime<'_>, SiError> {
        // A crossing behind an inverted one changes nothing, so it takes no finer elements either.
        let crossings = self.crossings.iter().zip(self.behind(&[]));
        let crossings = crossings.filter_map(|(point, behind)| (!behind).then_some(&point[..]));
        let points = std::iter::once(self.minimum(well)).chain(crossings);
        let mut largest = 0.0_f64;
        for (point, state) in points.flat_map(|x| self.states.iter().map(move |s| (x, s))) {
            let hessian = row_major(&mass_weighted(&state.hessian(point), &self.masses)?);
            let curvatures = linalg::eigvalsh_values(&hessian, self.masses.len())?;
            largest = curvatures.iter().fold(largest, |a, b| a.max(b.abs()));
        }
        RealTime::new(
            &self.states,
            &self.coupling,
            &self.masses,
            self.minimum(well),
            beta,
            FASTEST * largest.sqrt(),
        )
    }

    /// Whether an inverted crossing lies between this well and another one, with no well in between.
    fn is_at_barrier(&self, well: usize) -> bool {
        // With mass weights, `(to - from) . (end - from)`.
        let dot = |from: &[f64], to: &[f64], end: &[f64]| {
            let parts = from.iter().zip(to).zip(end).zip(&self.masses);
            let parts = parts.map(|(((x0, x), x1), m)| m * (x - x0) * (x1 - x0));
            exact_sum_f64(&parts.collect::<Vec<_>>())
        };
        let is_between = |point: &[f64], from: &[f64], to: &[f64]| {
            let along = dot(from, point, to) / dot(from, to, to);
            along > BETWEEN && along < 1.0 - BETWEEN
        };
        let own = self.minimum(well);
        let inverted = self.crossings.iter();
        let mut inverted = inverted.filter(|point| Crossing::new(self, point).share > 1.0);
        inverted.any(|point| {
            let away = |minimum: &[f64]| dot(minimum, point, point);
            let has_nearer = |other: &[f64]| {
                let mut wells = self.minima();
                wells.any(|third| away(third) < away(own) && is_between(point, third, other))
            };
            let mut others = self.minima();
            others.any(|other| is_between(point, own, other) && !has_nearer(other))
        })
    }

    /// The rates of the wells of a reactant with several that take the place of their paths.
    ///
    /// The product is below the reactant at the minimum of such a well, so that its correlation
    /// function has its lowest value at a negative time. The integral has every crossing. A
    /// reactant without an inverted crossing keeps its paths, and so does a well whose correlation
    /// function does not decay. The integral leaves out what passes over a barrier. So a well with
    /// the inverted crossing at the barrier keeps its paths too when every crossing has one, unless
    /// it has none itself or the integral is larger by more than its error. Where a path is
    /// refused, the integral takes the place of all paths of the well when it is certain to a
    /// factor of 2 and not smaller than the other paths by more than that. The first error is that
    /// of a well about which nothing is known.
    fn wells_over_time(
        &self,
        lines: &[Vec<CrossingLines<'_>>],
        paths: &[Found],
        beta: f64,
    ) -> Result<Vec<OverTime>, SiError> {
        let mut crossings = self.crossings.iter();
        let any_inverted = crossings.any(|point| Crossing::new(self, point).share > 1.0);
        if self.other_minima.is_empty() || !any_inverted {
            return Ok(Vec::new());
        }
        let below = |well: &usize| {
            let [reactant, product] = self.states.each_ref();
            let minimum = self.minimum(*well);
            product.energy(minimum) < reactant.energy(minimum)
        };
        let behind = self.behind(paths);
        let all_paths = (0..behind.len()).all(|crossing| {
            let mut own = paths.iter().filter(|path| path.crossing == crossing);
            behind[crossing] || own.any(|path| path.rate.is_some())
        });
        let mut wells = Vec::new();
        for well in (0..=self.other_minima.len()).filter(below) {
            let line = self.over_time(well, beta)?;
            let Some(found) = line.integral().transpose() else {
                continue;
            };
            let own = paths.iter().filter(|path| path.well == well);
            let path = log_of_paths(own.filter(|path| !behind[path.crossing] && !path.repeats));
            // The integral leaves out what passes over a barrier. A well there can have paths with
            // a rate next to a refused one, and they say how much is missing.
            let at_barrier = all_paths && self.is_at_barrier(well);
            let beside_refused = (at_barrier && path.is_none())
                .then(|| {
                    let own = paths.iter().filter(|path| path.well == well);
                    let own = own.filter(|path| !behind[path.crossing] && !path.repeats);
                    log_of_paths(own.filter(|path| path.solved().is_some()))
                })
                .flatten();
            if at_barrier {
                let mut own = paths.iter().filter(|path| path.well == well);
                let has_none = own.all(|path| path.rate.is_none());
                let is_better = |found: &TimeIntegral| match path {
                    Some(path) => found.log_rate_times_z() - found.error() > path,
                    None if has_none => true,
                    None => {
                        let factor = ln_certified(APPROXIMATE);
                        let missed = |other| other - found.log_rate_times_z() > factor;
                        found.error() < factor && !beside_refused.is_some_and(missed)
                    }
                };
                if !found.as_ref().is_ok_and(is_better) {
                    continue;
                }
            }
            let mut limit = found.as_ref().err().and_then(|_| line.limit());
            if found.is_err() && path.is_none() && limit.is_none() {
                let crossings = (0..behind.len()).filter(|crossing| !behind[*crossing]);
                let logs: Result<Vec<f64>, SiError> = crossings
                    .map(|crossing| self.along_lines(&lines[crossing], crossing, well, beta))
                    .collect();
                limit = Some(log_sum(&logs?) + ln_certified(INSTANTON));
            }
            wells.push(OverTime::new(well, found, path, beside_refused, limit)?);
        }
        wells.sort_by(|a, b| b.range[1].total_cmp(&a.range[1]));
        Ok(wells)
    }

    /// `ln (k Z)` of the wells `without` a path through a crossing, and the error of their shares.
    fn without_paths(
        &self,
        lines: &[Vec<CrossingLines<'_>>],
        without: &[&Found],
        shares: &[Anharmonic],
        beta: f64,
    ) -> Result<Vec<(f64, f64)>, SiError> {
        let log = |path: &&Found| {
            let own = &shares[path.well];
            let log = self.along_lines(&lines[path.crossing], path.crossing, path.well, beta)?;
            Ok((log + own.log, own.error))
        };
        without.iter().map(log).collect()
    }

    /// `ln (k Z)` of one well through one crossing from the integral over the energy along straight
    /// lines, or the classical one where the lines have none.
    fn along_lines(
        &self,
        lines: &[CrossingLines<'_>],
        crossing: usize,
        well: usize,
        beta: f64,
    ) -> Result<f64, SiError> {
        let classical = self.classical(&self.crossings[crossing], beta)?;
        let [first, _] = self.log_partitions(beta)?;
        let more = ln_over_classical(lines, well, beta);
        Ok(ln_certified(classical.na_tst_rate) + first + more.unwrap_or(0.0))
    }

    fn records_over_time(
        &self,
        wells: &[OverTime],
        log_unit: Option<f64>,
        beta: f64,
    ) -> Option<TimeIntegralRecord> {
        let mut records = wells.iter().map(|own| TimeIntegralRecord {
            minimum_bohr: Some(self.minimum(own.well).to_vec()),
            ln_rate_limit: own.limit.zip(log_unit).map(|(limit, unit)| limit - unit),
            ..TimeIntegralRecord::new(&own.found, log_unit.map(|unit| unit - own.share), beta)
        });
        let first = records.next()?;
        Some(TimeIntegralRecord {
            other_wells: records.collect(),
            ..first
        })
    }

    /// The crossings whose paths would have a negative time on the product, for a reactant with
    /// one well.
    fn inverted(&self) -> Vec<bool> {
        let one_well = self.other_minima.is_empty();
        let crossings = self.crossings.iter();
        crossings
            .map(|point| one_well && Crossing::new(self, point).share > 1.0)
            .collect()
    }

    /// The crossings behind an inverted one, where the product is again below the reactant and the
    /// time on the reactant is negative. Such a path has the rate of the one through the inverted
    /// crossing once more.
    ///
    /// With several wells such a crossing can also lie between two of them, and its path then counts.
    /// It is left out only when all of its `paths` repeat another one.
    fn behind(&self, paths: &[Found]) -> Vec<bool> {
        let shares = self.shares();
        let any_inverted = shares.iter().any(|share| *share > 1.0);
        let left_out = |crossing: usize| {
            let own = paths.iter().filter(|path| path.crossing == crossing);
            let mut own = own.filter(|path| path.rate.is_some()).peekable();
            self.other_minima.is_empty() || (own.peek().is_some() && own.all(|path| path.repeats))
        };
        (shares.iter().enumerate())
            .map(|(k, share)| *share < 0.0 && any_inverted && left_out(k))
            .collect()
    }

    fn shares(&self) -> Vec<f64> {
        let crossings = self.crossings.iter();
        crossings
            .map(|point| Crossing::new(self, point).share)
            .collect()
    }

    /// Marks the paths of several wells that repeat the one through an inverted crossing.
    fn mark_repeats(&self, paths: &mut [Found]) {
        if self.other_minima.is_empty() {
            return;
        }
        let shares = self.shares();
        let inverted = paths.iter().filter(|path| shares[path.crossing] > 1.0);
        let inverted: Vec<usize> = inverted
            .filter(|path| path.rate.is_some())
            .map(|path| path.well)
            .collect();
        for path in paths.iter_mut().filter(|path| shares[path.crossing] < 0.0) {
            path.repeats =
                inverted.contains(&path.well) && self.has_passed_inverted(path.well, path.crossing);
        }
    }

    /// Whether the line from the well comes to `crossing` from the side where the product is above the
    /// reactant, although it is below at the minimum. Then an inverted crossing is on the way.
    fn has_passed_inverted(&self, well: usize, crossing: usize) -> bool {
        let [reactant, product] = self.states.each_ref();
        let (minimum, point) = (self.minimum(well), &self.crossings[crossing]);
        let slopes = product.gradient(point).into_iter();
        let slopes = slopes.zip(reactant.gradient(point)).map(|(b, a)| b - a);
        let along: Vec<f64> = point.iter().zip(minimum).map(|(x, x0)| x - x0).collect();
        product.energy(minimum) < reactant.energy(minimum)
            && exact_dot_f64(&slopes.collect::<Vec<_>>(), &along) < 0.0
    }

    /// `ln k` through the first crossing, without the integral over the energy, and where its paths
    /// turn in the product.
    ///
    /// The line check compares this instanton with the exact rate on that line. Inverted crossings
    /// stay in the sum: this is not the row, which can replace them by the integral over real time.
    pub(super) fn paths_on_line(&self, beta: f64) -> Result<(f64, Vec<f64>), SiError> {
        let paths = self.paths_through(0, &self.lines(0), beta);
        let direct = [false];
        let total = Total::of(&paths, &direct, None, self.log_partitions(beta)?[1])?;
        let own = paths.iter().filter(|path| !path.repeats);
        let own = own.filter_map(Found::solved);
        let own = own
            .filter(|path| exp_certified(path.log_rate_times_zr - total.log_times_z) > SMALL_SHARE);
        let turns = own.map(|path| path.orbit.turning_product()[0]).collect();
        Ok((total.log, turns))
    }

    /// Where the wells are that the file does not list.
    pub(super) fn unlisted_places(&self) -> Option<String> {
        self.places(&self.other_minima[self.other_minima.len() - self.unlisted..])
    }

    /// The note on the wells that the file does not list, with what the `rate` does with them.
    pub(super) fn wells_not_in_the_file(&self, rate: &str) -> Option<String> {
        let wells = self.unlisted_places()?;
        Some(format!(
            "the reactant also has a well at {wells}, which `minima_bohr` does not have, and {rate}"
        ))
    }

    /// The warning for a minimum that is too flat for a level. The rate through a crossing next to
    /// it is larger than that of the paths.
    pub(super) fn flat_minima(&self, rate: &str) -> Option<String> {
        let minima = self.places(&self.flat)?;
        Some(format!(
            "the reactant also has a minimum at {minima}, which has no level below the barrier \
             around it, and {rate} does not have its effect"
        ))
    }

    fn places(&self, minima: &[Vec<f64>]) -> Option<String> {
        let place = |x: &Vec<f64>| {
            let height = self.states[0].energy(x) / KCAL_MOL;
            let x: Vec<String> = x.iter().map(|value| format!("{value:.3}")).collect();
            format!("[{}] bohr at {height:.2} kcal/mol", x.join(", "))
        };
        let places: Vec<String> = minima.iter().map(place).collect();
        (!places.is_empty()).then(|| places.join(" and "))
    }

    /// The warning for two wells that a low barrier on the straight line between them hardly
    /// separates, and whether the harmonic partition function can be far off for them.
    fn wells_that_are_one(&self, beta: f64) -> Option<(String, bool)> {
        let wells: Vec<&Vec<f64>> = self.minima().collect();
        let pairs = (1..wells.len()).flat_map(|b| (0..b).map(move |a| (a, b)));
        let own = pairs.map(|(a, b)| {
            let (barrier, quantum) = self.between(wells[a], wells[b]);
            let [part, cold] = ONE_WELL;
            let one = barrier < part * quantum && quantum * beta > cold;
            let [thermal, own] = SEPARATE_WELLS;
            let near = one || barrier < (thermal / beta).max(own * quantum);
            (barrier, near, one)
        });
        let own: Vec<_> = own.filter(|(_, near, _)| *near).collect();
        let lowest = own
            .iter()
            .map(|(barrier, ..)| *barrier)
            .min_by(f64::total_cmp)?;
        let text = format!(
            "two wells of the reactant have a barrier of only {:.1} k_B T between them, and the \
             harmonic partition function of separate wells is then mostly too small, which makes \
             the rate too high",
            lowest * beta
        );
        Some((text, own.iter().any(|(.., one)| *one)))
    }

    /// Height of the barrier on the straight line between two wells over the higher one, and the
    /// quantum of the vibration along this line there.
    fn between(&self, a: &[f64], b: &[f64]) -> (f64, f64) {
        let reactant = &self.states[0];
        let (low, high) = match reactant.energy(a) < reactant.energy(b) {
            true => (a, b),
            false => (b, a),
        };
        let at = |part: f64| -> Vec<f64> {
            let ends = high.iter().zip(low);
            ends.map(|(from, to)| from + part * (to - from)).collect()
        };
        let energies =
            (0..=BETWEEN_WELLS).map(|i| reactant.energy(&at(i as f64 / BETWEEN_WELLS as f64)));
        let top = energies.fold(f64::NEG_INFINITY, f64::max);
        let way: Vec<f64> = low.iter().zip(high).map(|(to, from)| to - from).collect();
        let hessian = reactant.hessian(high);
        let bends: Vec<f64> = (hessian.chunks(way.len()))
            .map(|row| exact_dot_f64(row, &way))
            .collect();
        let weighted: Vec<f64> = way.iter().zip(&self.masses).map(|(x, m)| x * m).collect();
        let square = exact_dot_f64(&bends, &way) / exact_dot_f64(&weighted, &way);
        (top - reactant.energy(high), square.max(0.0).sqrt())
    }

    pub fn thermal_row(&self, temperature: f64, waves: &ByWaves) -> GoldenRecord {
        self.row(temperature, Some(waves))
    }

    /// [`Self::thermal_row`], where only `with_known` lets a rate that is known without steepest
    /// descent take the place of the instanton.
    fn row(&self, temperature: f64, with_known: Option<&ByWaves>) -> GoldenRecord {
        let started = Instant::now();
        let beta = 1.0 / (KB_HARTREE * temperature);
        let per_second = ln_certified(AU_TIME_S);
        let partitions = self.log_partitions(beta);
        let crossings = 0..self.crossings.len();
        let lines: Vec<_> = crossings.map(|crossing| self.lines(crossing)).collect();
        let mut paths: Vec<Found> = (lines.iter().enumerate())
            .flat_map(|(crossing, lines)| self.paths_through(crossing, lines, beta))
            .collect();
        self.mark_repeats(&mut paths);
        // The paths through these crossings are there for comparison only.
        let mut inverted = self.inverted();
        let is_inverted = inverted.contains(&true);
        let time_integral = match is_inverted {
            true => match self.over_time(0, beta) {
                Ok(line) => line.integral().transpose(),
                Err(error) => Some(Err(error.into())),
            },
            false => None,
        };
        // With a product that is bound the paths keep their rate.
        if time_integral.is_none() {
            inverted = self.behind(&paths);
        }
        let path = log_of_paths(paths.iter().filter(|path| inverted[path.crossing]));
        let failed = paths
            .iter()
            .any(|path| inverted[path.crossing] && path.rate.as_ref().is_some_and(Result::is_err));
        let taken = match &time_integral {
            Some(Ok(found)) => Some(found.next_to(path)),
            // The best contour is all that is left when the instanton has no rate either. A well
            // without a path has none, because the contour can be off by any factor there.
            Some(Err(unsure)) if path.is_none() && failed => unsure.best(),
            _ => None,
        };
        let useless = time_integral.as_ref();
        let useless = useless.and_then(|found| found.as_ref().err());
        if useless.is_some() && taken.is_none() {
            inverted = self.behind(&paths);
        }
        // The correlation function of the one well has all of its crossings.
        if taken.is_some() {
            inverted.fill(true);
        }
        let over_time = self.wells_over_time(&lines, &paths, beta);
        // From here on the paths and the integrals have the anharmonic share of their well.
        let anharmonic = self.anharmonic_shares(beta);
        let shares = anharmonic.clone().unwrap_or_default();
        let several = !self.other_minima.is_empty();
        let over_time = over_time.and_then(|wells| {
            let shares = anharmonic?;
            let with_share = |own: OverTime| {
                let share = shares[own.well];
                own.with_share(share)
            };
            Ok(wells.into_iter().map(with_share).collect::<Vec<_>>())
        });
        for path in &mut paths {
            if let (Some(Ok(rate)), Some(own)) = (&mut path.rate, shares.get(path.well)) {
                rate.log_rate_times_zr += own.log;
                rate.error.path += own.error;
            }
        }
        let wells = over_time.as_deref().unwrap_or_default();
        let by_paths: Vec<bool> = (0..=self.other_minima.len())
            .map(|well| wells.iter().all(|own| own.well != well))
            .collect();
        // One that has no path counts in the error next to the integral over real time.
        let has_path = |crossing: usize, well: usize| {
            let mut own = paths.iter();
            own.any(|own| {
                (own.crossing, own.well) == (crossing, well) && own.rate.is_some() && !own.repeats
            })
        };
        // The integral over the energy has the classical flow of a well with levels at every
        // energy. For these wells the path has the whole rate already.
        let as_it_is = |crossing: usize, well: usize| {
            several && !inverted[crossing] && lines[crossing][well].has_no_flow_below()
        };
        // Next to such a well the others through the crossing can have no path that the integral
        // over the energy could correct. They then have that integral itself.
        let no_path_to_correct = |crossing: usize| {
            let mut own = (0..by_paths.len()).filter(|well| has_path(crossing, *well));
            let first = own.next().is_some_and(|well| as_it_is(crossing, well));
            first && own.all(|well| as_it_is(crossing, well))
        };
        let own_integral: Vec<bool> = (0..self.crossings.len()).map(no_path_to_correct).collect();
        let counted: Vec<Vec<bool>> = (0..self.crossings.len())
            .map(|crossing| {
                let counts = |(well, by_path): (usize, &bool)| {
                    *by_path
                        && !as_it_is(crossing, well)
                        && !own_integral[crossing]
                        && (wells.is_empty() || has_path(crossing, well))
                };
                by_paths.iter().enumerate().map(counts).collect()
            })
            .collect();
        let any_inverted = taken.is_some() || !wells.is_empty();
        // Without the integral over real time that over the energy has all other wells without a
        // path.
        let without: Vec<&Found> = (paths.iter())
            .filter(|path| path.rate.is_none() && !path.repeats)
            .filter(|path| by_paths[path.well] && !inverted[path.crossing])
            .collect();
        let (estimated, others): (Vec<&Found>, Vec<&Found>) = without
            .into_iter()
            .partition(|path| own_integral[path.crossing] && !as_it_is(path.crossing, path.well));
        // Such a row has a rate although a crossing has no path at all. What the deeper wells have
        // there is in the error: in the rate it made most of the known ones worse.
        let has_some = |crossing: usize| (0..by_paths.len()).any(|well| has_path(crossing, well));
        let shallow = |path: &Found| as_it_is(path.crossing, path.well);
        let lacks_some = !estimated.is_empty() || others.iter().any(|path| shallow(path));
        let unknown: Vec<&Found> = (others.into_iter())
            .filter(|path| {
                !wells.is_empty() || shallow(path) || (lacks_some && !has_some(path.crossing))
            })
            .collect();
        let total = match (&partitions, &over_time) {
            (Ok([_, all]), Ok(wells))
                if wells.is_empty() && unknown.is_empty() && estimated.is_empty() =>
            {
                Total::of(&paths, &inverted, taken.as_ref(), *all)
            }
            (Ok([_, all]), Ok(wells)) => {
                let without = |found: &[&Found]| {
                    self.without_paths(&lines, found, &shares, beta)
                        .map_err(NoRate::Error)
                };
                let own = paths
                    .iter()
                    .filter(|path| by_paths[path.well] && !path.repeats);
                let own: Vec<&Found> = own.filter(|path| !inverted[path.crossing]).collect();
                without(&estimated).and_then(|estimated| {
                    let unknown = without(&unknown)?;
                    let unknown: Vec<f64> = unknown.iter().map(|(log, more)| log + more).collect();
                    Total::with_wells(&own, wells, &estimated, &unknown, *all)
                })
            }
            (Err(error), _) | (_, Err(error)) => Err(NoRate::Error(error.clone())),
        };
        let total = match useless {
            Some(unsure) => total.map_err(|error| {
                let (reason, error) = (&unsure.reason, SiError::from(error));
                let both = format!("{reason}, and the instanton is refused: {error}");
                NoRate::Error(SiError::runtime(both))
            }),
            None => total,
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
        let ratio = found.map(|total| {
            let mut parts = vec![0.0; inverted.len()];
            for path in paths
                .iter()
                .filter(|path| !path.repeats && !inverted[path.crossing])
            {
                let rate = path.solved().filter(|_| counted[path.crossing][path.well]);
                if let Some(rate) = rate {
                    parts[path.crossing] +=
                        exp_certified(rate.log_rate_times_zr - total.log_times_z);
                }
            }
            let rest = inverted.contains(&true) || counted.iter().flatten().any(|own| !own);
            self.integral_over_leading(&lines, &inverted, &counted, &parts, rest, beta)
        });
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
        // Those whose rate is in the row. The others are there to compare with.
        let counts = |path: &Found| !inverted[path.crossing] && by_paths[path.well];
        let solved: Vec<&LobattoGoldenRate> = paths
            .iter()
            .filter(|path| counts(path) && !path.repeats)
            .filter_map(Found::solved)
            .collect();
        let error = found.and_then(|total| match (useless, any_inverted) {
            (Some(unsure), false) => {
                let own = total.log + correction + total.log_partition;
                Some(unsure.error(own).max(total.error.unwrap_or(0.0)))
            }
            _ => total.error,
        });
        let from_time = time_integral.is_some() || !wells.is_empty();
        // Next to a product that is bound behind a barrier no estimate sees the distance.
        let missed = found.zip(exact.as_ref().ok());
        let missed = missed.map(|(total, exact)| (total.log + correction - exact.log_rate).abs());
        let missed =
            missed.filter(|away| (is_inverted || from_time) && *away > ln_certified(APPROXIMATE));
        // The integral over real time has an error bar of its own, and all crossings of its well.
        let checked = match (found, &exact) {
            (Some(total), Err(_)) => self.check(&paths, counts, total, correction, beta),
            _ => PathCheck::default(),
        };
        let of_path = taken.as_ref().is_some_and(|taken| taken.of_path);
        let lower = (of_path || paths.iter().any(counts))
            .then(|| self.lower_crossing())
            .flatten();
        // The bar of a path is its numerical error. Without an exact rate the rest comes from the
        // check of the paths, the integral over the energy and the crossings that the file lacks.
        let more = checked.error
            + ratio.map_or(0.0, |ratio| ln_certified(ratio).abs())
            + lower.as_ref().map_or(0.0, |(depth, _)| beta * depth);
        let error = match several && exact.is_err() {
            true => error.map(|error| (error + more).max(ln_certified(LEFT_OUT))),
            false => error,
        };
        // An integral over real time and several wells have a bar that is more than that of a path.
        let to_levels = checked.levels.as_ref().filter(|_| from_time || several);
        let to_levels = to_levels.filter(|(levels, _)| levels.measures());
        let to_levels = to_levels.map_or(0.0, |(_, log_ratio)| log_ratio.abs());
        let error = error.map(|error| error.max(to_levels));
        let lower = lower.map(|(_, warning)| warning);
        // An exact rate shows the whole distance, and so does the one of quadratic states. An average
        // over the levels does not: the exact rate can be further from it than its widths differ.
        let away = match (found, &exact) {
            (Some(total), Ok(exact)) => {
                Some((total.log + correction - exact.log_rate).abs() + exact.error)
            }
            _ => checked.harmonic.map(|_| checked.error),
        };
        let estimated = from_time || several;
        let compared = estimated && error.zip(away).is_some_and(|(error, away)| away > error);
        let alone = !estimated && error.is_some() && away.is_none();
        let estimate = (alone && self.masses.len() > 1)
            .then(|| self.estimate(&paths, counts, &checked.on_line, beta));
        let lacks = estimate.as_ref().and_then(|own| own.as_ref().err());
        let estimated_away = estimate.as_ref().and_then(|own| own.as_ref().ok());
        let away = away.or(estimated_away.map(Estimate::log_error));
        let rests = lacks.is_some() && checked.past_product;
        // The numerical error alone would say that the rate is right.
        let error = error
            .filter(|_| lacks.is_none())
            .map(|error| match (away, estimated) {
                (Some(away), true) => error.max(away),
                (Some(away), false) => error_from_exact(error, away),
                (None, _) => error,
            });
        let about_error = match &estimate {
            _ if !alone => None,
            Some(Ok(estimate)) => Some(estimate.warning()),
            // This path has a warning of its own.
            Some(Err(_)) if rests => None,
            Some(Err(reason)) => Some(format!("{NO_ESTIMATE}: {reason}")),
            None => Some(NUMERICAL_ALONE.to_string()),
        };
        let compared = compared.then(|| {
            "the error bar is the distance to the exact rate, and no estimate of the formula"
                .to_string()
        });
        let wide = error.and_then(too_wide);
        let large = matches!(&time_integral, Some(Ok(found)) if found.large.is_some());
        let doubtful = match (useless, large, of_path) {
            (Some(unsure), ..) => {
                let whose = match (any_inverted, error) {
                    (true, None) => {
                        "integral over real time without an error bar, because there is no \
                         instanton"
                    }
                    (true, _) => "integral over real time, because there is no instanton",
                    (false, _) => "instanton",
                };
                Some(format!("the rate is that of the {whose}: {}", unsure.reason))
            }
            (None, true, true) => Some(
                "the next order in hbar is larger than the integral over real time, and the rate is \
                 that of the instanton"
                    .to_string(),
            ),
            (None, true, false) => {
                let bare = match path {
                    Some(_) => "",
                    None => ", and there is no instanton to check it",
                };
                Some(format!(
                    "the next order in hbar is as large as the integral over real time{bare}"
                ))
            }
            // The well with the largest rate comes first.
            (None, false, _) => wide
                .as_ref()
                .and_then(|_| wells.iter().find_map(OverTime::doubt)),
        }
        .filter(|_| found.is_some());
        let unclear = found.and_then(|total| {
            let share = |path: &LobattoGoldenRate| {
                exp_certified(path.log_rate_times_zr - total.log_partition - total.log)
            };
            let large = solved.iter().filter(|path| share(path) > SMALL_SHARE);
            large
                .into_iter()
                .find_map(|path| unclear_branch_point(path))
        });
        let single = match solved.as_slice() {
            [only] if !any_inverted => found.map(|_| *only),
            _ => None,
        };
        let log_rate = found.map(|total| total.log + correction - per_second);
        let rate = log_rate.map(exp_certified);
        let log_ratio = log_rate
            .zip(exact.as_ref().ok())
            .map(|(found_rate, exact)| found_rate + per_second - exact.log_rate);
        let far = log_ratio.and_then(|log_ratio| {
            let rate = match (any_inverted, inverted.contains(&false)) {
                (false, _) => "the instanton rate",
                (true, false) if !of_path => "the rate of the integral over real time",
                (true, _) => "the rate",
            };
            far_from_exact(rate, log_ratio)
        });
        let known = log_ratio.is_some_and(|log_ratio| within(WRONG, log_ratio));
        let closed = (is_inverted || from_time) && !known;
        let on_surface = (2..=3).contains(&self.masses.len());
        let closed = closed && !on_surface;
        let closed = closed.then(|| self.closed_product(beta)).flatten();
        // With more coordinates the way out can lead around the barrier.
        let (refuses, closed) = match exact_lines {
            true => (closed, None),
            false => (None, closed),
        };
        // The check of an instanton on its line lets the product go on falling.
        let share = |path: &LobattoGoldenRate, total: &Total| {
            exp_certified(path.log_rate_times_zr - total.log_partition - total.log)
        };
        let closed_to_path = found
            .filter(|_| exact.is_err() && !on_surface && !(is_inverted || from_time))
            .and_then(|total| {
                let own = paths.iter().filter(|path| counts(path) && !path.repeats);
                let own = own.filter_map(|path| Some((path.well, path.solved()?)));
                self.closed_to_paths(own.filter(|(_, path)| share(path, total) > SMALL_SHARE))
            });
        // The levels end with the first pass as well, and they need no path.
        let is_coupled = self.masses.len() > 1;
        let behind_pass = is_coupled.then(|| {
            let own = paths.iter().filter(|path| !path.repeats);
            let own = own.filter(|path| counts(path) || is_inverted || from_time);
            let own = own.filter_map(|path| Some((path.well, path.solved()?)));
            let own = found.map(|total| {
                own.filter(|(_, path)| share(path, total) > SMALL_SHARE)
                    .collect::<Vec<_>>()
            });
            let own = own.unwrap_or_default();
            match on_surface {
                true => self.closed_by_a_pass(&own),
                false => self.sends_back_on_lines(&own),
            }
        });
        let behind_pass = behind_pass.flatten();
        let closed_to_path = closed_to_path.or(behind_pass);
        let is_open = closed_to_path.is_none();
        let closed = closed.or(closed_to_path);
        let refuses = refuses.or_else(|| {
            let error = error.filter(|error| several && *error > ln_certified(USELESS_WELLS))?;
            let factor = exp_certified(error);
            let own = format!("the error bar of the rate is a factor of {factor:.1e}");
            joined(
                [Some(own), lower.clone(), checked.warning.clone()]
                    .into_iter()
                    .flatten(),
            )
        });
        let refuses = refuses.or_else(|| {
            let far = log_ratio.filter(|log_ratio| !within(USELESS_RATE, *log_ratio));
            let ratio = exp_certified(far?);
            Some(format!("the rate is {ratio:.1e} times the exact one"))
        });
        let refuses = refuses.or_else(|| {
            let total = found.filter(|_| exact.is_err())?;
            self.far_without_spectators(total.log + correction, beta)
        });
        let close = match log_ratio {
            Some(log_ratio) => within(WRONG, log_ratio),
            None => checked.good && lower.is_none() && closed.is_none(),
        };
        let below = found.and_then(|_| self.barely_below_minimum(&paths, counts, beta));
        let shown = partitions.as_ref().ok().map(|[_, all]| *all);
        let shown = shown.filter(|_| from_time || found.is_some());
        // An exact rate shows the error of the partition function itself.
        let one_well = match (found, &exact) {
            (Some(_), Err(_)) => self.wells_that_are_one(beta),
            _ => None,
        };
        let flat = match (found, &exact) {
            (Some(_), Err(_)) => self.flat_minima("the rate"),
            _ => None,
        };
        let far_off = one_well.as_ref().is_some_and(|(_, far)| *far);
        let one_well = one_well.map(|(text, _)| text);
        let exact_rate = exact.as_ref().ok();
        let exact_rate = exact_rate.map(|rate| exp_certified(rate.log_rate - per_second));
        let classical_rate = classical.as_ref().ok().copied();
        let over_classical = |rate: Option<f64>| rate.zip(classical_rate).map(|(a, b)| a / b);
        let log_unit = partitions.as_ref().ok().map(|[_, all]| all + per_second);
        let count = |of: fn(&LobattoGoldenRate) -> usize| {
            let some = found.filter(|_| !(any_inverted && solved.is_empty()));
            some.map(|_| solved.iter().map(|path| of(path)).sum::<usize>())
        };
        let doubts = [&warning, &unclear, &wide, &doubtful];
        let is_good = missed.is_none()
            && lacks.is_none()
            && close
            && !far_off
            && flat.is_none()
            && doubts.into_iter().all(Option::is_none);
        let is_good = is_good && !checked.past_product;
        let further = self.wells_not_in_the_file("the rate is that with it");
        let record = GoldenRecord {
            temperature_k: temperature,
            status: match found {
                None => "refused",
                Some(_) if is_good => "ok",
                Some(_) => "approximate",
            },
            integral_over_leading: ratio,
            correlation_return: None,
            harmonic_ratio_to_exact: checked.harmonic,
            ratio_to_classical: over_classical(rate),
            exact_ratio_to_classical: over_classical(exact_rate),
            rate_per_s: rate,
            exact_rate_per_s: exact_rate,
            classical_rate_per_s: classical_rate,
            ln_rate: log_rate,
            ln_rate_error: error.filter(|_| is_open),
            target_met: in_target(from_time.then_some(true), error.filter(|_| is_open)),
            noise_bar: None,
            action: single.map(|path| path.orbit.action()),
            product_time_fraction: single.map(|path| 1.0 - path.orbit.tau() / beta),
            newton_steps: count(|path| path.orbit.iterations()),
            gradients: count(|path| path.calls.gradients),
            hessians: count(|path| path.calls.hessians),
            engine_calls: None,
            warning: joined(
                [
                    warning,
                    unclear,
                    below,
                    doubtful,
                    wide.filter(|_| is_open),
                    far,
                    compared,
                    about_error.filter(|_| is_open),
                    checked.warning,
                    rests.then(|| RESTS_IN_PRODUCT.to_string()),
                    closed.clone().filter(|_| found.is_some()),
                    lower,
                    one_well,
                    flat,
                    further.clone(),
                ]
                .into_iter()
                .flatten(),
            ),
            refusal: total.as_ref().err().map(NoRate::refusal),
            exact_refusal: exact.as_ref().err().map(|error| Refusal {
                kind: "no-exact-result".to_string(),
                reason: error.to_string(),
            }),
            classical_refusal: classical.as_ref().err().map(refused),
            channels: None,
            paths: Some(self.records(&paths, shown, &checked.on_line, beta)),
            time_integral: match &time_integral {
                Some(found) => Some(TimeIntegralRecord::new(found, log_unit, beta)),
                None => self.records_over_time(wells, log_unit, beta),
            },
            level_mean: None,
            ln_rate_range: None,
            straight_levels: None,
            reach: None,
            state_sum: None,
            known_rate: None,
            level_average: checked.levels.map(|(levels, _)| levels),
            coupled_levels: None,
            outgoing_waves: None,
            wall_seconds: started.elapsed().as_secs_f64(),
        };
        let refuses = refuses.filter(|_| found.is_some());
        let record = match refuses {
            Some(reason) => {
                let refusal = refused(&SiError::runtime(reason));
                let mut record = record.without_rate(refusal.clone());
                if let Some(integral) = &mut record.time_integral {
                    integral.refuse(&refusal);
                }
                record
            }
            None => record.with_a_number(),
        };
        let refusal = record.refusal.map(|refusal| match exact {
            Ok(_) if with_known.is_some() => Refusal {
                reason: format!("{}. The exact rate is in exact_rate_per_s", refusal.reason),
                ..refusal
            },
            _ => refusal,
        });
        let record = GoldenRecord { refusal, ..record };
        // Only an exact rate brings back a refused row.
        let may_be_known = exact.is_err() && with_known.is_some();
        let has_rate = record.rate_per_s.is_some() && may_be_known;
        let in_row = |known: KnownRate| KnownRate {
            ln_rate: known.ln_rate - per_second,
            ..known
        };
        let waves = with_known.filter(|_| may_be_known);
        let by_waves = waves.and_then(|waves| waves.rate(temperature));
        let record = GoldenRecord {
            outgoing_waves: by_waves.as_ref().map(OutgoingWavesRecord::new),
            ..record
        };
        let known = may_be_known.then(|| self.exact_in_one_coordinate(beta));
        let known = known
            .flatten()
            .or_else(|| Some(by_waves?.ok()?.known()))
            .or_else(|| {
                let quadratic = has_rate.then(|| self.of_quadratic_states(beta));
                quadratic.flatten()
            });
        let is_known = known.is_some();
        let record = match known {
            Some(known) => {
                // The exact rate has what comes back from a barrier of the product.
                let closed = closed.clone().filter(|_| !known.is_exact);
                record.with_known_rate(in_row(known), closed, further.clone())
            }
            None => record,
        };
        let from_levels = (!is_known).then(|| self.rate_from_levels(beta)).flatten();
        let record = match from_levels {
            Some(Ok(rate)) => {
                let record = with_levels(record, &rate, closed.clone(), classical_rate);
                let ln_rate_error = record.ln_rate_error.filter(|_| is_open);
                let record = GoldenRecord {
                    ln_rate_error,
                    target_met: in_target(record.target_met, ln_rate_error),
                    ..record
                };
                match self.far_without_spectators(rate.log, beta) {
                    Some(reason) => record.without_rate(refused(&SiError::runtime(reason))),
                    None => record,
                }
            }
            other => {
                let refused = |error: SiError| CoupledLevelsRecord::refused(&error);
                let record = GoldenRecord {
                    coupled_levels: other.and_then(Result::err).map(refused),
                    ..record
                };
                let averaged = log_rate
                    .filter(|_| has_rate && !is_known)
                    .and_then(|log_rate| {
                        let levels = record.level_average.as_ref();
                        self.averaged_over_levels(levels, log_rate + per_second, beta)
                    });
                match averaged {
                    Some(known) => record.with_known_rate(in_row(known), closed, further),
                    None => record,
                }
            }
        };
        let is_unchecked = matches!(waves, Some(ByWaves::SwitchedOff)) && record.ln_rate.is_some();
        let unchecked = is_unchecked.then(|| ByWaves::NOT_CHECKED.to_string());
        GoldenRecord {
            warning: joined(record.warning.into_iter().chain(unchecked)),
            wall_seconds: started.elapsed().as_secs_f64(),
            ..record
        }
    }

    pub(super) fn has_one_well(&self) -> bool {
        !self.lacks_wells && self.other_minima.is_empty()
    }

    /// The rate from the levels of both states, for two or three coordinates with one well and one
    /// crossing, as nothing shows whether the levels have found another one. `None` for all others,
    /// and for quadratic states with one coupling, which have the closed form of
    /// [`Self::log_ratio_of_quadratic_states`].
    fn rate_from_levels(&self, beta: f64) -> Option<Result<CoupledRate, SiError>> {
        let [crossing] = self.crossings.as_slice() else {
            return None;
        };
        let known = (2..=3).contains(&self.masses.len()) && !self.is_harmonic();
        if !known || !self.has_one_well() || self.lower_crossing().is_some() {
            return None;
        }
        let [reactant, product] = &self.states;
        Some(coupled_rate(
            [reactant, product],
            &self.coupling,
            &self.masses,
            &self.minimum,
            reactant.energy(crossing) - reactant.energy(&self.minimum),
            beta,
        ))
    }

    /// `ln` of the rate over the exact one, when both states are quadratic and the coupling does
    /// not change. The integral of the correlation function over the time is then known in any
    /// number of coordinates.
    ///
    /// With `once` there is no ratio when the function comes back before it has died out.
    fn log_ratio_of_quadratic_states(&self, total: &Total, once: bool, beta: f64) -> Option<f64> {
        let (correlation, coupling) = self.correlation_of_quadratic_states(beta)?;
        if once && !correlation.passes_once() {
            return None;
        }
        let exact = correlation.log_first_pass()? + coupling;
        Some(total.log + total.log_partition - exact)
    }

    /// `ln (k Z)` and its error for quadratic states, when their correlation function dies out before
    /// it comes back.
    pub(super) fn first_pass_of_quadratic_states(&self, beta: f64) -> Option<(f64, f64)> {
        let (correlation, coupling) = self.correlation_of_quadratic_states(beta)?;
        let (log, error) = correlation.first_pass_once()?;
        Some((log + coupling, error))
    }

    /// The correlation function of two quadratic states, and `ln` of the square of the coupling.
    fn correlation_of_quadratic_states(&self, beta: f64) -> Option<(Correlation, f64)> {
        if !self.is_harmonic() {
            return None;
        }
        let scaled = |state: &Polynomial| -> Option<(f64, Vec<f64>, Vec<f64>)> {
            let local = state.local(&self.minimum);
            let hessian = mass_weighted(&local.hessian, &self.masses).ok()?;
            let gradient = per_root_mass(&local.gradient, &self.masses);
            Some((local.energy, gradient, row_major(&hessian)))
        };
        let scaled = [scaled(&self.states[0])?, scaled(&self.states[1])?];
        let surfaces = scaled.each_ref().map(|(e, g, h)| (*e, &g[..], &h[..]));
        let correlation = Correlation::new(surfaces, beta).ok()?;
        let coupling = ln_certified(self.coupling.energy(&self.minimum).abs());
        Some((correlation, 2.0 * coupling))
    }

    /// The rate over the average over the levels of a product that is bound in one coordinate.
    pub(super) fn level_average(&self, log_rate: f64, beta: f64) -> Result<LevelAverage, SiError> {
        let [mass] = self.masses.as_slice() else {
            return Err(SiError::value(
                "the levels of both states are known for one coordinate only",
            ));
        };
        let minima: Vec<f64> = self.minima().map(|x| x[0]).collect();
        let energy = |x: &Vec<f64>| self.states[0].energy(x);
        let first = self.minima().zip(&self.frequencies);
        let first = first.map(|(x, own)| energy(x) + own.iter().copied().fold(0.0, f64::max));
        BoundToBound {
            reactant: &self.states[0],
            product: &self.states[1],
            coupling: &self.coupling,
            mass: *mass,
            minima: [
                minima.iter().copied().fold(f64::INFINITY, f64::min),
                minima.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            ],
            highest: self
                .crossings
                .iter()
                .map(energy)
                .chain(first)
                .fold(f64::NEG_INFINITY, f64::max),
        }
        .compare(log_rate, beta)
    }

    /// Checks a rate that has no exact one beside it: with the levels of both states in one
    /// coordinate, and with the paths where there are no such levels or a path is inverted.
    /// `correction` is what the rate has on top of the `total`.
    fn check(
        &self,
        paths: &[Found],
        counts: impl Fn(&Found) -> bool,
        total: &Total,
        correction: f64,
        beta: f64,
    ) -> PathCheck {
        let levels = self.level_average(total.log + correction, beta).ok();
        let settled = levels.as_ref().is_some_and(LevelAverage::is_settled);
        let check = self.path_check(paths, counts, total, settled, beta);
        let Some(levels) = levels else {
            return check;
        };
        // Light atoms have few levels, and the average then changes with their width. What is far
        // off at every width is wrong all the same.
        let (log_ratio, far) = match settled {
            true => (levels.farthest(), FAR_FROM_EXACT),
            false => (levels.closest(), WRONG),
        };
        let warning = (!within(far, log_ratio)).then(|| levels.warning(log_ratio));
        PathCheck {
            good: check.good && within(WRONG, log_ratio),
            warning: joined(check.warning.into_iter().chain(warning)),
            levels: Some((levels, log_ratio)),
            ..check
        }
    }

    /// Compares the paths with the exact rate of quadratic states, or each of them with the exact
    /// rate on a line, see [`Line`]. Only the paths that `counts` holds for are in the rate, and
    /// with `inverted_only` those of the normal regime are taken as exact.
    fn path_check(
        &self,
        paths: &[Found],
        counts: impl Fn(&Found) -> bool,
        total: &Total,
        inverted_only: bool,
        beta: f64,
    ) -> PathCheck {
        let is_normal = |path: &LobattoGoldenRate| (0.0..=beta).contains(&path.orbit.tau());
        let share = |path: &LobattoGoldenRate| {
            exp_certified(path.log_rate_times_zr - total.log_partition - total.log)
        };
        let solved = paths.iter().filter(|path| counts(path) && !path.repeats);
        let solved: Vec<_> = solved.filter_map(Found::solved).collect();
        if solved.is_empty() {
            return PathCheck::default();
        }
        let inverted = solved.iter().filter(|path| !is_normal(path));
        let all_normal = inverted.map(|path| share(path)).sum::<f64>() <= SMALL_SHARE;
        if all_normal && inverted_only {
            return PathCheck::default();
        }
        if let Some(log_ratio) = self.log_ratio_of_quadratic_states(total, all_normal, beta) {
            return PathCheck {
                error: log_ratio.abs(),
                good: within(WRONG, log_ratio),
                warning: far_from_exact("the instanton rate", log_ratio),
                harmonic: Some(exp_certified(log_ratio)),
                ..PathCheck::default()
            };
        }
        if self.is_harmonic() && !all_normal {
            return PathCheck {
                error: ln_certified(APPROXIMATE),
                good: false,
                warning: Some(
                    "the rate is in the inverted regime, where it can be far from the exact one, \
                     and the check with the integral over the time was not possible: the \
                     correlation function of the quadratic states has no integral over its first decay"
                        .to_string(),
                ),
                ..PathCheck::default()
            };
        }
        let mut check = PathCheck {
            on_line: vec![None; paths.len()],
            ..PathCheck::default()
        };
        // The exact rate over the instanton rate.
        let mut parts = Vec::with_capacity(paths.len() + 1);
        // What is left is the integral over real time of other wells.
        let mut rest = 1.0;
        let mut unchecked = 0.0;
        // Each path as far above its share as it can be, so that no two of them cancel.
        let mut highest = Vec::with_capacity(paths.len() + 1);
        for (place, path) in paths.iter().enumerate() {
            let Some(rate) = path.solved().filter(|_| counts(path) && !path.repeats) else {
                continue;
            };
            let share = share(rate);
            rest -= share;
            let normal = is_normal(rate);
            if normal && inverted_only {
                parts.push(share);
                continue;
            }
            let hop = rate.orbit.hop();
            let line = Line::new(self, self.minimum(path.well), hop);
            let quanta = line.as_ref().map_or(0.0, Line::quanta_to_hop);
            match line.and_then(|line| line.log_ratio(beta)) {
                Ok(Some(log_ratio)) => {
                    parts.push(share * exp_certified(-log_ratio));
                    highest.push(share * log_ratio.abs().exp_m1());
                    check.on_line[place] = Some(exp_certified(log_ratio));
                }
                Err(_) if normal && quanta >= HIGH_CROSSING => parts.push(share),
                Ok(None) | Err(_) if unchecked + share <= SMALL_SHARE => {
                    unchecked += share;
                    parts.push(share);
                }
                Ok(None) => {
                    check.past_product = true;
                    parts.push(share);
                    highest.push(share * (APPROXIMATE - 1.0));
                }
                Err(error) => {
                    let whose = match normal {
                        false => "the rate is in the inverted regime".to_string(),
                        true => format!(
                            "the path changes the state {quanta:.2} quanta above the bottom of the \
                             well"
                        ),
                    };
                    check.good = false;
                    check.error = ln_certified(APPROXIMATE);
                    check.warning = Some(format!(
                        "{whose}, where it can be far from the exact one, and the check on a line \
                         was not possible: {error}"
                    ));
                    return check;
                }
            }
        }
        parts.push(rest.max(0.0));
        let log_ratio = -ln_certified(exact_sum_f64(&parts));
        check.error = exact_sum_f64(&highest).ln_1p();
        check.good = within(WRONG_ON_LINE, log_ratio);
        let far = (!within(FAR_FROM_EXACT, log_ratio)).then(|| {
            let ratio = exp_certified(log_ratio);
            let start = match all_normal {
                true => "",
                false => "the rate is in the inverted regime, and ",
            };
            format!(
                "{start}on the straight line from the minimum of the reactant to the hop the \
                 instanton rate is {ratio:.2} times the exact one"
            )
        });
        let past = check.past_product.then(|| {
            "on the straight line from the minimum of the reactant to the hop the product turns up \
             again next to the path, so there is no exact rate to compare the instanton with"
                .to_string()
        });
        check.warning = joined(far.into_iter().chain(past));
        check
    }

    /// Why neither the integral over real time nor the instanton is the rate into a product that a
    /// barrier closes at the lowest level of the reactant. The lines go from the minima to the inverted crossings.
    fn closed_product(&self, beta: f64) -> Option<String> {
        let crossings = self.crossings.iter();
        let inverted = crossings.filter(|point| Crossing::new(self, point).share > 1.0);
        let ways = inverted.flat_map(|point| self.minima().map(move |well| (well, point)));
        let barriers = ways.filter_map(|(well, point)| {
            let line = Line::new(self, well, point).ok()?;
            line.closing_barrier(f64::NEG_INFINITY)
        });
        let highest = barriers.max_by(f64::total_cmp)?;
        (highest * beta > 1.0).then(|| {
            format!(
                "on the line from the minimum through the crossing, a barrier of {:.1} kcal/mol \
                 above the lowest level of the reactant closes the product. The rate leaves out \
                 what comes back from the barrier, so it can be wrong by many powers of ten",
                highest / KCAL_MOL
            )
        })
    }

    /// Why an instanton is not the rate into a product that a barrier closes at the energy of the
    /// path. The lines go from the wells to the hops.
    fn closed_to_paths<'a>(
        &self,
        paths: impl Iterator<Item = (usize, &'a LobattoGoldenRate)>,
    ) -> Option<String> {
        let barriers = paths.filter_map(|(well, path)| {
            let energy = self.states[0].energy(path.orbit.turning_reactant());
            let line = Line::new(self, self.minimum(well), path.orbit.hop()).ok()?;
            line.closing_barrier(energy)
        });
        let highest = barriers.max_by(f64::total_cmp)?;
        Some(format!(
            "on the line from the minimum through the crossing, a barrier of {:.1} kcal/mol above \
             the energy of the path closes the product. The rate is that of the first pass and \
             leaves out what comes back from the barrier, so it can be too high by many powers of \
             ten",
            highest / KCAL_MOL
        ))
    }

    /// How far a crossing that the file does not have is below its lowest one, and the warning for
    /// it. It is looked for on the lines from the minima to the crossings of the file only.
    fn lower_crossing(&self) -> Option<(f64, String)> {
        let heights = self.crossings.iter().map(|x| self.states[0].energy(x));
        let named = heights.fold(f64::INFINITY, f64::min);
        let ways = (self.crossings.iter()).flat_map(|x| self.minima().map(move |well| (well, x)));
        let lines = ways.filter_map(|(well, x)| Line::new(self, well, x).ok());
        let lowest = lines
            .filter_map(|line| line.lower_crossing())
            .min_by(f64::total_cmp)?;
        (lowest < named - 1e-3 * KCAL_MOL).then(|| {
            let warning = format!(
                "the states also cross at {:.2} kcal/mol, below the crossing of the file at {:.2} \
                 kcal/mol, and the rate through that crossing is not in this one",
                lowest / KCAL_MOL,
                named / KCAL_MOL
            );
            (named - lowest, warning)
        })
    }

    fn records(
        &self,
        paths: &[Found],
        log_partition: Option<f64>,
        on_line: &[Option<f64>],
        beta: f64,
    ) -> Vec<PathRecord> {
        let record = |(place, path): (usize, &Found)| {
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
                branch_point: found
                    .and_then(LobattoGoldenRate::branch_crossing)
                    .map(|crossing| BranchRecord::new(crossing, beta)),
                instanton_over_exact_on_line: on_line.get(place).copied().flatten(),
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
        paths.iter().enumerate().map(record).collect()
    }
}

/// How far the rate of a row without an exact one can be trusted.
struct PathCheck {
    /// What the check adds to the error bar of a rate from several wells. For quadratic states it is
    /// the distance to the exact rate, and in the error bar of every rate.
    error: f64,
    good: bool,
    /// Whether a path has no ratio on its line because it runs to where the product turns up, see
    /// [`Line::log_ratio`].
    past_product: bool,
    warning: Option<String>,
    /// Rate over exact rate when the states are quadratic.
    harmonic: Option<f64>,
    /// Instanton rate over exact rate on the line of each path, where it was calculated.
    on_line: Vec<Option<f64>>,
    /// The average over the levels of a bound product, and `ln` of the rate over it.
    levels: Option<(LevelAverage, f64)>,
}

impl Default for PathCheck {
    fn default() -> Self {
        Self {
            error: 0.0,
            good: true,
            past_product: false,
            warning: None,
            harmonic: None,
            on_line: Vec::new(),
            levels: None,
        }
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

pub(super) fn unreliable(ratio: f64) -> String {
    format!(
        "next to the barrier of the reactant paths merge and disappear close to this temperature, \
         and their rate by steepest descent is not reliable: the integral over the energy along \
         straight lines to the wells is {ratio:.2} times it"
    )
}

/// Paths of one crossing without those that count an integral a second time. The rate of a path
/// behind a branch point is the integral in front of it, and that is also the rate of a path
/// there.
fn each_integral_once(mut found: Vec<Found>, beta: f64) -> Vec<Found> {
    // The surface of negative time and that time without its sign.
    let backward = |path: &LobattoGoldenRate| match path.orbit.tau() {
        tau if tau < 0.0 => Some((0, -tau)),
        tau if tau > beta => Some((1, tau - beta)),
        _ => None,
    };
    let places: Vec<_> = found
        .iter()
        .map(|one| {
            let path = one.solved()?;
            let passed = path.branch_crossing().is_some_and(|branch| branch.passed);
            Some((one.well, backward(path)?, passed))
        })
        .collect();
    let again = |(well, (surface, time), passed): &(usize, (usize, f64), bool)| {
        let in_front = |other: &(usize, (usize, f64), bool)| {
            other.0 == *well && other.1 .0 == *surface && other.1 .1 < *time
        };
        *passed && places.iter().flatten().any(in_front)
    };
    let mut again = places.iter().map(|place| place.as_ref().is_some_and(again));
    found.retain(|_| !again.next().unwrap_or(false));
    found
}

/// The warning for a path next to a branch point whose rate can be wrong.
fn unclear_branch_point(path: &LobattoGoldenRate) -> Option<String> {
    match path.branch.as_ref()? {
        BranchPart::Unknown => Some(
            "a branch point of the flux correlation function may be close to the path, and there \
             is no rate that takes it into account, so that of the path can be far too large"
                .to_string(),
        ),
        BranchPart::Close(crossing) if crossing.next_order.abs() > LARGE_NEXT_ORDER => {
            Some(format!(
                "next to a branch point of the flux correlation function the next order of the \
                 integral over real time is {:.2} of the rate",
                crossing.next_order
            ))
        }
        BranchPart::Close(_) => None,
    }
}

/// The row with the rate from the levels, and with the one that it had in `coupled_levels`. What
/// `closed` says holds for the levels too, as their integral ends with the first decay.
fn with_levels(
    row: GoldenRecord,
    rate: &CoupledRate,
    closed: Option<String>,
    classical: Option<f64>,
) -> GoldenRecord {
    let log_rate = rate.log - ln_certified(AU_TIME_S);
    let own = exp_certified(log_rate);
    let back = rate.comes_back().map(|(time, size)| {
        format!(
            "the product holds the system, and the correlation function comes back to {size:.2} of \
             its start after {time:.0} fs. The rate has the first pass only. The later ones can \
             make the true rate larger or smaller"
        )
    });
    let beside = CoupledLevelsRecord {
        ln_instanton_rate: row.ln_rate,
        ln_instanton_rate_error: row.ln_rate_error,
        instanton_status: Some(row.status),
        instanton_warning: row.warning,
        instanton_refusal: row.refusal,
        ..CoupledLevelsRecord::of(rate)
    };
    GoldenRecord {
        status: match closed {
            None => "ok",
            Some(_) => "approximate",
        },
        rate_per_s: Some(own),
        ln_rate: Some(log_rate),
        ln_rate_error: Some(rate.log_error()),
        ratio_to_classical: classical.map(|classical| own / classical),
        target_met: in_target(row.target_met, Some(rate.log_error())),
        warning: joined(closed.into_iter().chain(back)),
        refusal: None,
        coupled_levels: Some(beside),
        ..row
    }
    .with_a_number()
}

/// `ln sum exp`.
pub(super) fn log_sum(logs: &[f64]) -> f64 {
    let largest = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let shares = logs.iter().map(|log| exp_certified(log - largest));
    largest + ln_certified(exact_sum_f64(&shares.collect::<Vec<_>>()))
}

/// `ln` of the factor by which a well can have more than the integral over real time gives it. The
/// integral leaves out what passes over a barrier, and that is at most the rate `beside` of the
/// paths next to a refused one.
fn missed_beside(integral: f64, beside: f64) -> f64 {
    log_sum(&[integral, beside]) - integral
}

/// `ln (k Z)` of the paths, when each of them has a rate.
fn log_of_paths<'a>(paths: impl Iterator<Item = &'a Found>) -> Option<f64> {
    let logs: Option<Vec<f64>> = paths
        .filter_map(|path| path.rate.as_ref())
        .map(|rate| rate.as_ref().ok().map(|path| path.log_rate_times_zr))
        .collect();
    logs.filter(|logs| !logs.is_empty())
        .map(|logs| log_sum(&logs))
}

/// `ln k` of all paths together.
struct Total {
    log: f64,
    error: Option<f64>,
    log_partition: f64,
    /// `log` before the partition function.
    log_times_z: f64,
}

impl Total {
    /// Sum over the paths and the integral over real time of the `inverted` crossings, or the
    /// first refusal. Every other crossing needs a path.
    fn of(
        paths: &[Found],
        inverted: &[bool],
        time_integral: Option<&Taken>,
        log_partition: f64,
    ) -> Result<Self, NoRate> {
        let crossings = inverted.len();
        let mut parts = Vec::with_capacity(paths.len() + 1);
        let counted = |own: &&Found| !inverted[own.crossing] && !own.repeats;
        for own in paths.iter().filter(counted) {
            let Some(rate) = &own.rate else { continue };
            let path = rate.as_ref().map_err(NoRate::clone)?;
            parts.push((path.log_rate_times_zr, path.error.total()));
        }
        for crossing in (0..crossings).filter(|crossing| !inverted[*crossing]) {
            let mut own = paths.iter().filter(|path| path.crossing == crossing);
            if !own.any(|path| path.rate.is_some()) {
                return Err(no_path().into());
            }
        }
        if let Some(taken) = time_integral {
            parts.push((taken.log, taken.error));
        }
        let log = log_sum(&parts.iter().map(|(log, _)| *log).collect::<Vec<_>>());
        let shares: Vec<f64> = parts
            .iter()
            .map(|(own, _)| exp_certified(own - log))
            .collect();
        let errors: Option<Vec<f64>> = parts.iter().map(|(_, error)| *error).collect();
        Ok(Self {
            log: log - log_partition,
            error: errors.map(|errors| exact_dot_f64(&shares, &errors)),
            log_partition,
            log_times_z: log,
        })
    }

    /// Sum over the `paths` and the wells with an integral over real time. The error holds the sum
    /// of all lowest and of all highest rates, and the `unknown` ones that can come on top. The
    /// integral over real time from the other side of the crossing can have the same passages, so
    /// those count in the error only. The `estimated` rates count, with an error as large as they
    /// are and that of their share.
    fn with_wells(
        paths: &[&Found],
        wells: &[OverTime],
        estimated: &[(f64, f64)],
        unknown: &[f64],
        log_partition: f64,
    ) -> Result<Self, NoRate> {
        let mut logs: Vec<f64> = wells.iter().filter_map(|own| own.log).collect();
        let [mut lowest, mut highest] = [0, 1].map(|end| {
            let ends = wells.iter().map(|own| own.range[end]);
            ends.collect::<Vec<f64>>()
        });
        highest.extend(unknown);
        let mut known = true;
        for own in paths {
            let Some(rate) = &own.rate else { continue };
            let path = rate.as_ref().map_err(NoRate::clone)?;
            let (log, error) = (path.log_rate_times_zr, path.error.total());
            known &= error.is_some();
            logs.push(log);
            lowest.push(log - error.unwrap_or(0.0));
            highest.push(log + error.unwrap_or(0.0));
        }
        if logs.is_empty() {
            return Err(NoRate::Error(SiError::runtime(
                "no well has more than an upper limit of its rate",
            )));
        }
        logs.extend(estimated.iter().map(|(log, _)| log));
        highest.extend(
            estimated
                .iter()
                .map(|(log, more)| log + more + 2.0_f64.ln()),
        );
        let log = log_sum(&logs);
        let limits = wells.iter().filter(|own| own.log.is_none());
        let limits: Vec<f64> = limits
            .map(|own| own.range[1])
            .chain(unknown.iter().copied())
            .collect();
        if !limits.is_empty() && log_sum(&limits) > log + ln_certified(INSTANTON) {
            return Err(NoRate::Error(SiError::runtime(
                "a well without a rate can add more than all the others have",
            )));
        }
        let error = (log_sum(&highest) - log).max(log - log_sum(&lowest));
        Ok(Self {
            log: log - log_partition,
            error: known.then_some(error),
            log_partition,
            log_times_z: log,
        })
    }
}

fn no_path() -> SiError {
    SiError::value("no well has a path through one of the crossings at this temperature")
}

/// The path next to one along straight lines.
struct NearLine<'a> {
    model: &'a Diabatic,
    point: &'a [f64],
    minimum: &'a [f64],
    start: &'a LinePath<'a>,
    branch_points: bool,
}

impl NearLine<'_> {
    /// Whether the coordinates across the lines have a branch point of the correlation function
    /// that changes `rate`. True when this is not known.
    ///
    /// Next to a barrier `Theta` changes along the lines too. That part belongs to the integral
    /// over the energy, and it goes on in a path that turns back in one coordinate.
    fn is_near_branch_point(&self, rate: &LobattoGoldenRate, beta: f64) -> bool {
        if (0.0..=beta).contains(&rate.orbit.tau()) {
            return false;
        }
        let options = LobattoGoldenOptions {
            branch_points: false,
            ..self.options(beta)
        };
        let across = || {
            let mut pair = self.model.pair(beta, 1.0)?;
            let Some(all) = fall_of_theta(&mut pair, &rate.orbit, &options)? else {
                return Ok(false);
            };
            if !counts(all)? {
                return Ok(false);
            }
            let along = self.along_the_lines(beta, &options)?;
            counts(all - along)
        };
        across().unwrap_or(true)
    }

    /// [`fall_of_theta`] of the path in the one coordinate of the lines.
    fn along_the_lines(&self, beta: f64, options: &LobattoGoldenOptions) -> Result<f64, SiError> {
        let lines = AlongLines(self);
        let rate = instanton(&lines, beta, 1.0)?;
        fall_of_theta(&mut lines.pair(beta, 1.0)?, &rate.orbit, options)?
            .ok_or_else(|| SiError::runtime("the path along the lines is unstable"))
    }
}

/// The model in the one coordinate of the lines, for a path that turns back.
struct AlongLines<'a>(&'a NearLine<'a>);

impl AlongLines<'_> {
    fn pair(
        &self,
        beta: f64,
        coupling: f64,
    ) -> Result<DiabaticPair<OnLine<'_>, OnLine<'_>>, SiError> {
        let [reactant, product] = self.0.start.states();
        DiabaticPair::new(reactant, product, coupling, 1.0, vec![1.0], beta)
    }
}

impl ThermalPaths for AlongLines<'_> {
    fn options(&self, beta: f64) -> LobattoGoldenOptions {
        self.0.options(beta)
    }

    fn path(
        &self,
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
    ) -> Result<LobattoGoldenRate, SiError> {
        let start = self.0.start;
        let seed = LobattoGoldenSeed {
            hop: vec![0.0],
            tau: start.tau,
            reactant: vec![start.length()],
            reactant_energy_override: Some(self.0.model.states[0].energy(self.0.minimum)),
            turning_reactant: None,
            turning_product: None,
        };
        let guide = |alpha: usize, part: f64| {
            let [s, slope] = start.distance_at(alpha, part, beta);
            [vec![s], vec![slope]]
        };
        lobatto_golden_rule_guided_rate(&mut self.pair(beta, coupling)?, &seed, &guide, options)
    }
}

impl ThermalPaths for NearLine<'_> {
    fn options(&self, beta: f64) -> LobattoGoldenOptions {
        LobattoGoldenOptions {
            branch_points: self.branch_points,
            ..path_options((0.0..=beta).contains(&self.start.tau))
        }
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
        let one_unstable = match &rate {
            Ok(rate) => rate.branch_crossing().is_some_and(|branch| branch.passed),
            Err(SiError::Golden(GoldenRefusal::OrbitIndex { odd: 0, .. })) => true,
            Err(_) => false,
        };
        match rate {
            // Next to a barrier the hop of an inverted path can be unstable with the time held.
            rate if one_unstable && !options.hop_held => {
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
        branch_points: true,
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
        let slopes = slopes
            .each_ref()
            .map(|slope| exact_dot_f64(slope, &difference));
        Self {
            model,
            point,
            share: start_share(slopes),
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
        path_options(is_normal(self.share))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spin_boson::SpinBoson;

    #[test]
    fn a_well_can_have_the_integral_and_all_paths_beside_it() {
        let integral = -700.0;
        for (beside, factor) in [(integral, 2.0), (integral + ln_certified(2.0), 3.0)] {
            let missed = missed_beside(integral, beside);
            assert!((missed - ln_certified(factor)).abs() < 1e-12, "{missed}");
        }
        assert!(missed_beside(integral, integral - 50.0) < 1e-12);
    }

    #[test]
    fn a_rate_from_levels_meets_the_target_by_its_own_error() {
        let bath = SpinBoson::debye(20, 0.02, 5e-4, 0.01).unwrap();
        for (field, spread, expected) in [
            (Some(false), 0.05, Some(true)),
            (Some(true), 0.7, Some(false)),
            (None, 0.05, None),
        ] {
            let instanton = GoldenRecord {
                target_met: field,
                ..super::super::row(&bath, 300.0, 1e-4)
            };
            let rate = CoupledRate::with_spread(-20.0, spread);
            let row = with_levels(instanton, &rate, None, None);
            assert_eq!(row.ln_rate_error, Some(rate.log_error()));
            assert_eq!(row.target_met, expected, "{spread}");
        }
    }
}
