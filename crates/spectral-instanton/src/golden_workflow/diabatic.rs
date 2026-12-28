//! Rows of the `golden-rule` command for diabatic states in coordinates of their own.
//!
//! [`crate::diabatic_states`] reads them. The rate is the sum over the paths from each well of
//! the reactant through each crossing, and the wells are in equilibrium with each other. A reactant
//! with one well has one integral over real time in place of the paths through all crossings of the
//! inverted regime, see [`super::real_time`]. The paths keep their rate where the correlation
//! function does not decay.

use std::ops::{Deref, RangeInclusive};
use std::time::Instant;

use rgsafemath_core::{blue_norm2, exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};
use serde::Serialize;

use super::bound_to_free::{BoundToFree, ExactRate};
use super::correlation::Correlation;
use super::harmonic_orders::{harmonic_orders, HarmonicOrders};
use super::line_check::Line;
use super::line_integral::{beside_barrier, integral_over_leading};
use super::line_paths::{CrossingLines, LinePath, OnLine};
use super::real_time::{RealTime, Taken, TimeIntegral, TimeIntegralRecord, Unsure};
use super::{
    far_from_exact, instanton, is_normal, joined, refused, start_share, within, GoldenRecord,
    ThermalPaths, FAR_FROM_EXACT, INVERSE_CM, KCAL_MOL, WRONG,
};
use crate::dft::AU_TIME_S;
use crate::diabatic_states::{DiabaticStates, Polynomial, StatesConfig};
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

/// Factor to the exact rate on the line, in either direction, above which an inverted rate is not
/// `ok`. It is smaller than [`WRONG`], since coupled coordinates add an error of their own.
const WRONG_ON_LINE: f64 = 1.35;

/// The warning where the integral over the energy cannot be compared.
const UNCHECKED: &str = "the crossing is next to a barrier of the reactant, and the straight \
    lines to the wells have no path at this temperature that could tell whether steepest \
    descent holds";

/// Next order of the integral next to a branch point from which a row has a warning.
const LARGE_NEXT_ORDER: f64 = 0.2;

/// Part of a path in the rate that needs no warning of its own. Next to a branch point the path is
/// rather too large.
const SMALL_SHARE: f64 = 0.01;

/// Difference of two paths that are one: of the time over `beta hbar`, the action over `hbar`
/// and the turning points in bohr.
const SAME_PATH: f64 = 1e-6;

/// Frequency that the elements of a path over real time resolve, over the largest one at the
/// minimum and at the crossings.
const FASTEST: f64 = 1.3;

/// Error of a rate, as a factor, above which it is approximate.
pub(super) const APPROXIMATE: f64 = 2.0;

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
    /// For an inverted path in more than one coordinate: the instanton rate over the exact rate
    /// on the straight line from the minimum of the reactant to the hop.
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
}

/// The path from one well through one crossing, by their places in the lists.
struct Found {
    well: usize,
    crossing: usize,
    /// `None` when the well has no path at this temperature.
    rate: Option<Result<LobattoGoldenRate, SiError>>,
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
        Self::of_states(DiabaticStates::read(masses_amu, states)?)
    }

    pub(super) fn of_states(model: DiabaticStates) -> Result<Self, SiError> {
        let mut read = Self {
            model,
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
    fn log_partitions(&self, beta: f64) -> Result<[f64; 2], SiError> {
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
            product_within: None,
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

    /// `ln` of the harmonic partition function of the reactant over all its wells.
    pub(super) fn log_partition(&self, beta: f64) -> Result<f64, SiError> {
        Ok(self.log_partitions(beta)?[1])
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
        inverted: &[bool],
        parts: &[f64],
        beta: f64,
    ) -> Result<Option<f64>, String> {
        // The integral over real time needs no such correction.
        let corrected =
            |wells: &[CrossingLines<'_>], inverted: bool| !inverted && beside_barrier(wells);
        if !lines
            .iter()
            .zip(inverted)
            .any(|(wells, inverted)| corrected(wells, *inverted))
        {
            return Ok(None);
        }
        let mut ratio = match inverted.contains(&true) {
            true => 1.0 - exact_sum_f64(parts),
            false => 0.0,
        };
        for ((wells, inverted), part) in lines.iter().zip(inverted).zip(parts) {
            let own = if corrected(wells, *inverted) {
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
                // The coupling is that of the hop.
                let rate = rate.map(|rate| {
                    let rate = rate?;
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

    /// The integral over real time for all paths that leave the minimum of the reactant.
    /// Its next order has the change of the coupling around the hop. `None` when the correlation
    /// function does not decay.
    fn time_integral(&self, beta: f64) -> Result<Option<TimeIntegral>, Unsure> {
        // A crossing behind an inverted one changes nothing, so it takes no finer elements either.
        let crossings = self.crossings.iter().zip(self.behind(&[]));
        let crossings = crossings.filter_map(|(point, behind)| (!behind).then_some(point));
        let points = std::iter::once(&self.minimum).chain(crossings);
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
            &self.minimum,
            beta,
            FASTEST * largest.sqrt(),
        )?
        .integral()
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
    /// It is left out only when every well with a path through it, in `paths`, has the inverted
    /// crossing on the way.
    fn behind(&self, paths: &[Found]) -> Vec<bool> {
        let shares = self.crossings.iter();
        let shares: Vec<f64> = shares
            .map(|point| Crossing::new(self, point).share)
            .collect();
        let inverted: Vec<usize> = (0..shares.len()).filter(|k| shares[*k] > 1.0).collect();
        let one_well = self.other_minima.is_empty();
        let wells = |crossing: usize| {
            let own = paths.iter().filter(move |path| path.crossing == crossing);
            own.filter(|path| path.rate.is_some()).map(|path| path.well)
        };
        let passed = |well: usize, crossing: usize| {
            inverted.iter().any(|&first| {
                wells(first).any(|own| own == well) && self.is_beyond(well, first, crossing)
            })
        };
        let left_out = |crossing: usize| {
            one_well || {
                let mut own = wells(crossing).peekable();
                own.peek().is_some() && own.all(|well| passed(well, crossing))
            }
        };
        (shares.iter().enumerate())
            .map(|(k, share)| *share < 0.0 && !inverted.is_empty() && left_out(k))
            .collect()
    }

    /// Whether `crossing` is further from the well than the crossing `first`, in its direction.
    fn is_beyond(&self, well: usize, first: usize, crossing: usize) -> bool {
        let away = |point: &[f64]| -> Vec<f64> {
            let parts = point.iter().zip(self.minimum(well)).zip(&self.masses);
            parts.map(|((x, x0), m)| (x - x0) * m.sqrt()).collect()
        };
        let [first, crossing] = [first, crossing].map(|k| away(&self.crossings[k]));
        exact_dot_f64(&first, &crossing) > exact_dot_f64(&first, &first)
    }

    /// `ln k` through the first crossing, without the integral over the energy.
    ///
    /// The line check compares this instanton with the exact rate on that line. Inverted crossings
    /// stay in the sum: this is not the row, which can replace them by the integral over real time.
    pub(super) fn log_rate_of_paths(&self, beta: f64) -> Result<f64, SiError> {
        let paths = self.paths_through(0, &self.lines(0), beta);
        let direct = [false];
        Ok(Total::of(&paths, &direct, None, self.log_partition(beta)?)?.log)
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
        // The paths through these crossings are there for comparison only.
        let mut inverted = self.inverted();
        let is_inverted = inverted.contains(&true);
        let time_integral = match is_inverted {
            true => self.time_integral(beta).transpose(),
            false => None,
        };
        // With a product that is bound the paths keep their rate.
        if time_integral.is_none() {
            inverted = self.behind(&paths);
        }
        let path = log_of_paths(&paths, &inverted);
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
        let any_inverted = taken.is_some();
        let total = match &partitions {
            Ok([_, all]) => Total::of(&paths, &inverted, taken.as_ref(), *all),
            Err(error) => Err(error.clone()),
        };
        let total = match useless {
            Some(unsure) => total.map_err(|error| {
                let reason = &unsure.reason;
                SiError::runtime(format!("{reason}, and the instanton is refused: {error}"))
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
        let ratio =
            found.map(|total| self.integral_over_leading(&lines, &inverted, &total.parts, beta));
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
        let solved: Vec<&LobattoGoldenRate> = paths
            .iter()
            .filter(|path| !inverted[path.crossing])
            .filter_map(Found::solved)
            .collect();
        let error = found.and_then(|total| match (useless, any_inverted) {
            (Some(unsure), false) => {
                let own = total.log + correction + total.log_partition;
                Some(unsure.error(own).max(total.error.unwrap_or(0.0)))
            }
            _ => total.error,
        });
        // Next to a product that is bound behind a barrier no estimate sees the distance.
        let missed = found.zip(exact.as_ref().ok());
        let missed = missed.map(|(total, exact)| (total.log + correction - exact.log_rate).abs());
        let missed = missed.filter(|away| is_inverted && *away > ln_certified(APPROXIMATE));
        let error = match time_integral {
            Some(_) => error.map(|error| error.max(missed.unwrap_or(0.0))),
            None => error,
        };
        let wide = error
            .filter(|error| time_integral.is_some() && *error > ln_certified(APPROXIMATE))
            .map(|error| {
                let factor = exp_certified(error);
                format!("the rate is approximate: its error bar is a factor of {factor:.1}")
            });
        let large = matches!(&time_integral, Some(Ok(found)) if found.large.is_some());
        let of_path = taken.as_ref().is_some_and(|taken| taken.of_path);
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
            (None, false, _) => None,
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
        // The check judges the instanton. The row can already have replaced it by the integral
        // over real time, so the comparison uses the sum of the paths.
        let checked = match (found.is_some(), &exact) {
            (true, Err(_)) => {
                let direct = vec![false; self.crossings.len()];
                match partitions
                    .as_ref()
                    .ok()
                    .and_then(|[_, all]| Total::of(&paths, &direct, None, *all).ok())
                {
                    Some(total) => self.inverted_check(&paths, &total, beta),
                    None => InvertedCheck::default(),
                }
            }
            _ => InvertedCheck::default(),
        };
        let lower = self.lower_crossing();
        let close = log_ratio.map_or(checked.good && lower.is_none(), |log_ratio| {
            within(WRONG, log_ratio)
        });
        let shown = partitions.as_ref().ok().map(|[_, all]| *all);
        let shown = shown.filter(|_| time_integral.is_some() || found.is_some());
        let exact_rate = exact.as_ref().ok();
        let exact_rate = exact_rate.map(|rate| exp_certified(rate.log_rate - per_second));
        let classical_rate = classical.as_ref().ok().copied();
        let over_classical = |rate: Option<f64>| rate.zip(classical_rate).map(|(a, b)| a / b);
        let count = |of: fn(&LobattoGoldenRate) -> usize| {
            let some = found.filter(|_| !(any_inverted && solved.is_empty()));
            some.map(|_| solved.iter().map(|path| of(path)).sum::<usize>())
        };
        GoldenRecord {
            temperature_k: temperature,
            status: match found {
                None => "refused",
                Some(_) => {
                    let doubts = [&warning, &unclear, &wide, &doubtful];
                    match missed.is_none() && close && doubts.into_iter().all(Option::is_none) {
                        true => "ok",
                        false => "approximate",
                    }
                }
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
            ln_rate_error: error,
            target_met: time_integral
                .as_ref()
                .map(|_| error.is_some_and(|error| error <= ln_certified(APPROXIMATE))),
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
                    doubtful,
                    wide,
                    far,
                    checked.warning,
                    lower,
                ]
                .into_iter()
                .flatten(),
            ),
            refusal: total.as_ref().err().map(refused),
            exact_refusal: exact.as_ref().err().map(|error| Refusal {
                kind: "no-exact-result".to_string(),
                reason: error.to_string(),
            }),
            classical_refusal: classical.as_ref().err().map(refused),
            channels: None,
            paths: Some(self.records(&paths, shown, &checked.on_line, beta)),
            time_integral: time_integral.map(|found| {
                let log_unit = partitions.as_ref().ok().map(|[_, all]| all + per_second);
                TimeIntegralRecord::new(&found, log_unit, beta)
            }),
            reach: None,
            wall_seconds: started.elapsed().as_secs_f64(),
        }
        .with_a_number()
    }

    /// `ln` of the rate over the exact one, when both states are quadratic and the coupling does
    /// not change. The integral of the correlation function over the time is then known in any
    /// number of coordinates.
    fn log_ratio_of_quadratic_states(&self, total: &Total, tau: f64, beta: f64) -> Option<f64> {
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
        let exact = correlation.log_first_pass(beta - tau)? + 2.0 * coupling;
        Some(total.log + total.log_partition - exact)
    }

    /// Compares the inverted paths with the exact rate of quadratic states, or each of them with
    /// the exact rate on a line, see [`Line`].
    fn inverted_check(&self, paths: &[Found], total: &Total, beta: f64) -> InvertedCheck {
        let solved = paths.iter().filter_map(Found::solved);
        let inverted = solved.filter(|path| !(0.0..=beta).contains(&path.orbit.tau()));
        let Some(largest) =
            inverted.max_by(|a, b| a.log_rate_times_zr.total_cmp(&b.log_rate_times_zr))
        else {
            return InvertedCheck::default();
        };
        let tau = largest.orbit.tau();
        if let Some(log_ratio) = self.log_ratio_of_quadratic_states(total, tau, beta) {
            return InvertedCheck {
                good: within(WRONG, log_ratio),
                warning: far_from_exact("the instanton rate", log_ratio),
                harmonic: Some(exp_certified(log_ratio)),
                on_line: Vec::new(),
            };
        }
        if self.is_harmonic() {
            return InvertedCheck {
                good: false,
                warning: Some(
                    "the rate is in the inverted regime, where it can be far from the exact one, \
                     and the check with the integral over the time was not possible: the \
                     correlation function of the quadratic states does not die out"
                        .to_string(),
                ),
                ..InvertedCheck::default()
            };
        }
        let mut check = InvertedCheck {
            on_line: vec![None; paths.len()],
            ..InvertedCheck::default()
        };
        // The exact rate over the instanton rate, with the paths of the normal regime as exact.
        let mut parts = Vec::with_capacity(paths.len());
        let mut unchecked = 0.0;
        for (place, path) in paths.iter().enumerate() {
            let Some(rate) = path.solved() else { continue };
            let share = exp_certified(rate.log_rate_times_zr - total.log_partition - total.log);
            if (0.0..=beta).contains(&rate.orbit.tau()) {
                parts.push(share);
                continue;
            }
            let line = Line::new(self, self.minimum(path.well), rate.orbit.hop());
            match line.and_then(|line| line.log_ratio(beta)) {
                Ok(log_ratio) => {
                    parts.push(share * exp_certified(-log_ratio));
                    check.on_line[place] = Some(exp_certified(log_ratio));
                }
                Err(_) if unchecked + share <= SMALL_SHARE => {
                    unchecked += share;
                    parts.push(share);
                }
                Err(error) => {
                    check.good = false;
                    check.warning = Some(format!(
                        "the rate is in the inverted regime, where it can be far from the exact \
                         one, and the check on a line was not possible: {error}"
                    ));
                    return check;
                }
            }
        }
        let log_ratio = -ln_certified(exact_sum_f64(&parts));
        check.good = within(WRONG_ON_LINE, log_ratio);
        check.warning = (!within(FAR_FROM_EXACT, log_ratio)).then(|| {
            format!(
                "the rate is in the inverted regime, and on the straight line from the minimum of \
                 the reactant to the hop the instanton rate is {:.2} times the exact one",
                exp_certified(log_ratio)
            )
        });
        check
    }

    /// The warning for a crossing that the file does not have and that is lower than its lowest
    /// one. It is looked for on the lines from the minima to the crossings of the file only.
    fn lower_crossing(&self) -> Option<String> {
        let heights = self.crossings.iter().map(|x| self.states[0].energy(x));
        let named = heights.fold(f64::INFINITY, f64::min);
        let ways = (self.crossings.iter()).flat_map(|x| self.minima().map(move |well| (well, x)));
        let lines = ways.filter_map(|(well, x)| Line::new(self, well, x).ok());
        let lowest = lines
            .filter_map(|line| line.lower_crossing())
            .min_by(f64::total_cmp)?;
        (lowest < named - 1e-3 * KCAL_MOL).then(|| {
            format!(
                "the states also cross at {:.2} kcal/mol, below the crossing of the file at {:.2} \
                 kcal/mol, and the rate through that crossing is not in this one",
                lowest / KCAL_MOL,
                named / KCAL_MOL
            )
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
                    Some(rate) => rate.as_ref().err().map(refused),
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

/// How far the inverted paths of a row can be trusted.
struct InvertedCheck {
    good: bool,
    warning: Option<String>,
    /// Rate over exact rate when the states are quadratic.
    harmonic: Option<f64>,
    /// Instanton rate over exact rate on the line of each path, where it was calculated.
    on_line: Vec<Option<f64>>,
}

impl Default for InvertedCheck {
    fn default() -> Self {
        Self {
            good: true,
            warning: None,
            harmonic: None,
            on_line: Vec::new(),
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
    format!(
        "next to the barrier of the reactant paths merge and disappear close to this temperature, \
         and their rate by steepest descent is not reliable: the integral over the energy along \
         straight lines to the wells is {ratio:.2} times it, and {rate}"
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

/// `ln sum exp`.
pub(super) fn log_sum(logs: &[f64]) -> f64 {
    let largest = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let shares = logs.iter().map(|log| exp_certified(log - largest));
    largest + ln_certified(exact_sum_f64(&shares.collect::<Vec<_>>()))
}

/// `ln (k Z)` of the paths through the `inverted` crossings, when each path has one.
fn log_of_paths(paths: &[Found], inverted: &[bool]) -> Option<f64> {
    let own = paths.iter().filter(|path| inverted[path.crossing]);
    let logs: Option<Vec<f64>> = own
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
    /// Share of each crossing. Those of the integral over real time have none.
    parts: Vec<f64>,
}

impl Total {
    /// Sum over the paths and the integral over real time of the `inverted` crossings, or the
    /// first refusal. Every other crossing needs a path.
    fn of(
        paths: &[Found],
        inverted: &[bool],
        time_integral: Option<&Taken>,
        log_partition: f64,
    ) -> Result<Self, SiError> {
        let crossings = inverted.len();
        let mut parts = Vec::with_capacity(paths.len() + 1);
        let mut through = Vec::with_capacity(paths.len());
        for own in paths.iter().filter(|own| !inverted[own.crossing]) {
            let Some(rate) = &own.rate else { continue };
            let path = rate.as_ref().map_err(SiError::clone)?;
            parts.push((path.log_rate_times_zr, path.error.total()));
            through.push(own.crossing);
        }
        for crossing in (0..crossings).filter(|crossing| !inverted[*crossing]) {
            let mut own = paths.iter().filter(|path| path.crossing == crossing);
            if !own.any(|path| path.rate.is_some()) {
                return Err(SiError::value(
                    "no well has a path through one of the crossings at this temperature",
                ));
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
