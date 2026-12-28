//! All passes of a molecule whose product is held by a bend that curves down at the crossing.
//!
//! The vibrations fall into two groups that do not mix to second order. The bends without a
//! force, and the one vibration that they mix with, have the energies of the engines on a grid.
//! The others have a closed form, and the molecule turns as a rigid body. The trace is the
//! product of these three parts, and the integral over the time has every later pass.
//!
//! The closed form is second order. Each state can have it at the crossing or at the bottom of its
//! well, which gives four calculations. Between them are all terms of a higher order, and their
//! differences go into the error.
//!
//! The same trace has a first pass of its own, which is best with both states at their wells. It is
//! the rate of a row where no path is found. The factor of the later passes is that of the
//! surfaces at the crossing over their own first pass.
//!
//! A small molecule has separate rotational levels, and its integral may never settle. The
//! reactant is then not left for good. The error also holds the change that these levels make.

use std::cell::Cell;

use faer::c64;

use super::super::bend_grid::{BendLevels, BendSurface, Quality};
use super::super::correlation::{along, Correlation, FreeRotation, Surface, SETTLED};
use super::time_first::{limit, thermal_ceiling, ANHARMONIC, HIGHER};
use super::*;

/// Relative second derivative between two vibrations that counts as mixing, and the largest one
/// that is left out.
const MIXED: f64 = 0.02;
const LARGEST_LEFT_OUT: f64 = 0.15;
/// Most directions of the grid.
const MOST_BENDS: usize = 2;
/// Lengths of the windows of the integral, in femtoseconds. The first one is two periods of a
/// vibration of 1000 cm⁻¹, so the first pass alone does not look like the end.
const WINDOWS: [f64; 6] = [62.5, 125.0, 250.0, 500.0, 1000.0, 2000.0];
const PER_FEMTOSECOND: f64 = 41.341_373_335;
/// The window of the printed number. The integral has settled there if it does so at all.
const PRINTED: usize = 3;
/// Change of the integral with twice the window from which on it is on its first plateau.
const PLATEAU: f64 = 0.1;
/// Part of the frequencies in closed form by which the energies of the states can be off. The
/// harmonic frequencies of a molecule are 4 to 5 % above the real ones. Whether the levels of both
/// states meet depends on it, and with it the later passes.
const DETUNED: f64 = 0.05;
/// Step between the differences of the energies that are tried, in hartree.
const DETUNED_STEP: f64 = 1e-4;
/// The least error of the later passes of a molecule of three atoms. Its product has so few levels
/// that their exact energies decide how the passes add up, and no part of the error above shows
/// this. Chosen on 17 molecules with exact rates, where one factor was 1.13 off in its logarithm
/// with an error of 0.28.
const FEW_LEVELS: f64 = 1.5;
/// Inverse widths of the first pass that hold 95 % of it on each side.
const FIRST_PASS: f64 = 2.0;
/// Distance of the logarithms of two first passes above which neither is a rate.
const FARTHEST: f64 = 1.0;
/// Largest error of the logarithm for which a first pass and the later ones have a number, a
/// factor of 2.
const LARGEST_ERROR: f64 = std::f64::consts::LN_2;
/// Steps to the bottom of a state in the other vibrations, the longest one in mass-weighted
/// atomic units, and the slope at the end in hartree over that unit.
const MOST_STEPS: usize = 60;
const LONGEST_STEP: f64 = 8.0;
const FLAT: f64 = 1e-6;

/// The integral over the first pass alone.
#[derive(Clone, Copy, Debug)]
pub(super) struct FirstPass {
    /// Logarithm of the leading order at the time where the function is smallest, over the
    /// partition function of the reactant and the square of the coupling.
    pub log: f64,
    pub error: f64,
}

/// What the trace on the grid gives.
#[derive(Clone)]
pub(super) struct AllPasses {
    pub first: FirstPass,
    /// A refusal where the integral over the later passes has no value.
    pub later: Result<Later, NoResult>,
}

/// The integral over all passes.
#[derive(Clone, Copy, Debug)]
pub(super) struct Later {
    /// Logarithm of the integral over the first pass.
    pub log: f64,
    /// Holds the integral from its first plateau to the longest window.
    pub error: f64,
    pub settled: bool,
    /// Half of the time that the first pass takes, in femtoseconds.
    pub first_pass: f64,
}

impl AllPasses {
    /// See [`Later::change`]. `None` where the later passes have no value.
    pub fn change(&self) -> Option<f64> {
        Some(self.later.as_ref().ok()?.change())
    }
}

impl FirstPass {
    /// Whether it is known well enough for a rate.
    fn is_a_rate(&self) -> bool {
        self.error <= LARGEST_ERROR
    }
}

impl Later {
    /// Whether the later passes are known well enough for a number.
    pub fn has_a_number(&self) -> bool {
        self.error <= LARGEST_ERROR
    }

    /// Change of the logarithm of a first pass that all later ones can make.
    pub fn change(&self) -> f64 {
        self.log.abs() + self.error
    }
}

/// The rate of a row and the one with every later pass. The rate of the row stays that of the
/// first pass.
#[derive(Clone, Debug, Serialize)]
pub struct AllPassesRecord {
    /// The rate with every later pass, per second.
    pub rate_per_s: Option<f64>,
    /// This rate over `rate_per_s` of the same row. It does not belong to the instanton, which
    /// has no part of the integral over the time.
    pub factor_of_row_rate: Option<f64>,
    /// Estimated error of the logarithm of both.
    pub ln_error: Option<f64>,
    /// Whether the integral settles. A molecule where it does not has no rate of its own, only
    /// one with a bath or with a second way out of the product.
    pub settled: Option<bool>,
    /// Time before and after the crossing that the rate of the row is from, in femtoseconds.
    pub first_pass_fs: Option<f64>,
    /// Length of the window that this rate is from, in femtoseconds.
    pub window_fs: Option<f64>,
    /// Estimated error of the logarithm of the rate of the row as that of the first pass alone.
    /// `ln_rate_error` of the row has the later passes too. Null where only that one is known.
    pub first_pass_ln_error: Option<f64>,
    /// The first pass of the same calculation, per second. It needs no path.
    pub grid_first_pass_per_s: Option<f64>,
    /// Estimated error of its logarithm.
    pub grid_ln_error: Option<f64>,
    /// Why there is no number.
    pub refusal: Option<Refusal>,
}

/// One kind of crossing point: the logarithm of its rate, how many there are, and its later passes.
type Counted<'a> = (f64, f64, Result<&'a AllPasses, &'a NoResult>);

/// The first pass of the paths next to that on the grid.
#[derive(Clone, Copy, Debug)]
pub(super) enum Compared {
    /// Also where the product is not held, so that no grid is for it.
    Agree,
    /// The two rates per second at one crossing point. The first one is that of the paths.
    Differ([f64; 2]),
    /// One of the two or its error is not known.
    Unknown,
}

impl Compared {
    /// `log` and `error` are those of the rate by the paths. A refusal says that the two are too
    /// far from each other for a rate.
    pub fn new(
        log: f64,
        error: Option<f64>,
        grid: Option<&Result<AllPasses, NoResult>>,
        coupling: f64,
    ) -> Result<Self, NoResult> {
        let Some(grid) = grid else {
            return Ok(Self::Agree);
        };
        let Some((error, grid)) = error.zip(grid.as_ref().ok()) else {
            return Ok(Self::Unknown);
        };
        let other = per_second(&grid.first, coupling);
        let apart = (log - other).abs();
        let rates = [log, other].map(exp_certified);
        if apart <= error + grid.first.error {
            Ok(Self::Agree)
        } else if apart <= FARTHEST {
            Ok(Self::Differ(rates))
        } else {
            Err(NoResult::new(
                "no-rate",
                format!(
                    "the paths give a rate of {:.3e} per second and the trace on a grid {:.3e}, \
                     and their errors are too small for this difference",
                    rates[0], rates[1]
                ),
            ))
        }
    }

    pub fn agrees(self) -> bool {
        matches!(self, Self::Agree)
    }

    /// The error that the logarithm of the rate has at least.
    pub fn least_error(self) -> f64 {
        match self {
            Self::Differ([paths, grid]) => ln_certified(paths / grid).abs(),
            Self::Agree | Self::Unknown => 0.0,
        }
    }

    pub fn warning(self) -> Option<String> {
        match self {
            Self::Agree => None,
            Self::Differ([paths, grid]) => Some(format!(
                "at one crossing point the paths give a rate of {paths:.3e} per second and the \
                 trace on a grid {grid:.3e}, which is more than their errors. The rate is that of \
                 the paths, and ln_rate_error has the difference"
            )),
            Self::Unknown => Some(
                "the rate of the paths could not be compared with that of the trace on a grid"
                    .to_string(),
            ),
        }
    }
}

/// The two groups of vibrations, as directions in the internal coordinates of the crossing.
struct Groups {
    bends: Vec<Vec<f64>>,
    others: Vec<Vec<f64>>,
    /// Largest relative second derivative between them.
    left_out: f64,
}

/// One state in one calculation of the trace.
#[derive(Clone)]
struct Part {
    /// The surface of the other vibrations.
    others: Surface,
    bends: BendSurface,
    /// Place of the state in the other vibrations, for the moments of inertia.
    place: Vec<f64>,
}

fn combined(directions: &[Vec<f64>], values: &[f64]) -> Vec<f64> {
    let n = directions[0].len();
    let part = |i: usize| directions.iter().zip(values).map(|(d, x)| d[i] * x).sum();
    (0..n).map(part).collect()
}

/// An orthonormal basis of everything that `directions` do not span.
fn complement(directions: &[Vec<f64>], n: usize) -> Result<Vec<Vec<f64>>, SiError> {
    let part = |i: usize, j: usize| directions.iter().map(|d| d[i] * d[j]).sum::<f64>();
    let within: Vec<f64> = (0..n * n).map(|cell| part(cell / n, cell % n)).collect();
    let (_, columns) = linalg::eigh(&within, n)?;
    let kept = 0..n - directions.len();
    Ok(kept
        .map(|k| columns.iter().skip(k).step_by(n).copied().collect())
        .collect())
}

pub(super) fn refused(reason: impl Into<String>) -> NoResult {
    NoResult::new("no-later-passes", reason)
}

impl Groups {
    fn new(internal: &[Quadratic; 2], downward: Vec<Vec<f64>>) -> Result<Self, NoResult> {
        let n = internal[0].gradient.len();
        let mut bends = downward;
        let mut others = complement(&bends, n)?;
        let matrix = |state: usize, others: &[Vec<f64>], bends: &[Vec<f64>]| {
            let all = [others, bends].concat();
            along(internal[state].parts(), &all).2
        };
        let mixing = |others: &[Vec<f64>], bends: &[Vec<f64>]| -> f64 {
            let mut largest = 0.0_f64;
            for state in [0, 1] {
                let cells = matrix(state, others, bends);
                let at = |i: usize, j: usize| cells[i * n + j];
                for (i, j) in (0..others.len()).flat_map(|i| (others.len()..n).map(move |j| (i, j)))
                {
                    largest = largest.max(at(i, j).abs() / (at(i, i) * at(j, j)).abs().sqrt());
                }
            }
            largest
        };
        if bends.len() < MOST_BENDS && mixing(&others, &bends) > MIXED {
            // The product has the bend as a vibration of its own, so only the reactant mixes it.
            let cells = matrix(0, &others, &bends);
            let last = others.len();
            let row: Vec<f64> = (0..last).map(|i| cells[i * n + last]).collect();
            let size = blue_norm2(&row);
            let row: Vec<f64> = row.iter().map(|part| part / size).collect();
            bends.push(combined(&others, &row));
            others = complement(&bends, n)?;
        }
        if others.is_empty() || bends.len() > MOST_BENDS {
            return Err(refused(format!(
                "the product bends down in {} directions, and a grid has at most {MOST_BENDS} \
                 besides one vibration with a closed form",
                bends.len()
            )));
        }
        // The vibrations of the product are the axes in which the size of a mixing says most.
        let (_, slopes, cells) = along(internal[1].parts(), &others);
        let (_, columns) = linalg::eigh(&cells, slopes.len())?;
        let column = |k: usize| columns.iter().skip(k).step_by(slopes.len()).copied();
        others = (0..slopes.len())
            .map(|k| combined(&others, &column(k).collect::<Vec<_>>()))
            .collect();
        let left_out = mixing(&others, &bends);
        if left_out > LARGEST_LEFT_OUT {
            return Err(refused(format!(
                "the bend that holds the product mixes with more than one other vibration: {left_out:.2} \
                 of their second derivatives is left between the grid and the rest"
            )));
        }
        Ok(Self {
            bends,
            others,
            left_out,
        })
    }
}

impl Molecule {
    /// All passes for the sum over the crossing points. `None` where no product is held along a
    /// downward bend.
    pub(super) fn every_pass(
        &self,
        solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>,
        coupling: f64,
    ) -> Option<AllPassesRecord> {
        let channels = solved.as_ref().ok()?.iter().zip(&self.crossings.kinds);
        let open = channels.filter_map(|(solved, kind)| Some((solved.as_ref().ok()?, kind.count)));
        let counted: Option<Vec<Counted>> = open
            .map(|(one, count)| Some((one.log, count as f64, one.all_passes.as_ref()?.as_ref())))
            .collect();
        let own = solved.as_ref().ok()?.iter().flatten();
        let errors: Option<Vec<f64>> = own.map(|one| one.first_pass?.0).collect();
        Some(AllPassesRecord {
            first_pass_ln_error: errors.map(|errors| errors.into_iter().fold(0.0, f64::max)),
            ..sum_of_passes(&counted?, coupling)
        })
    }

    /// The row of the grid in place of one without a path that has the wall. The row stays where a
    /// kind of crossing point has no first pass on the grid. The second value says whether it was
    /// replaced.
    pub(super) fn from_the_grid(
        &self,
        row: GoldenRecord,
        grids: &[Option<Result<AllPasses, NoResult>>],
        cost: &Cost,
        coupling: f64,
    ) -> (GoldenRecord, bool) {
        let usable = |one: &&AllPasses| one.first.is_a_rate();
        let found: Option<Vec<&AllPasses>> = (grids.iter())
            .map(|one| one.as_ref()?.as_ref().ok().filter(usable))
            .collect();
        let Some(found) = found else {
            return (row, false);
        };
        let counts = self.crossings.kinds.iter().map(|kind| kind.count as f64);
        let counted: Vec<Counted> = (found.iter().zip(counts))
            .map(|(one, count)| (per_second(&one.first, coupling), count, Ok(*one)))
            .collect();
        let all = sum_of_passes(&counted, coupling);
        let Some(rate) = all.grid_first_pass_per_s.filter(|rate| *rate > 0.0) else {
            return (row, false);
        };
        let later: Option<Vec<&Later>> = found.iter().map(|one| one.later.as_ref().ok()).collect();
        // Without a value for the later passes the error is that of the first one alone.
        let known = later.is_some();
        let whole = |one: &AllPasses| {
            let later = one.change().filter(|_| known);
            one.first.error + later.unwrap_or(0.0)
        };
        let warning = format!(
            "there is no path: none was found at the time where the bend that holds the product puts \
             the rate. The rate is the first pass from the trace on a grid. The bends \
             that the product holds have the energies of the engines there, and all other vibrations \
             are harmonic. {}",
            later.map_or(NO_LATER_WORDS, |later| later_words(&later))
        );
        let mut channels = row.channels;
        for (channel, (log, count, one)) in channels.iter_mut().flatten().zip(&counted) {
            channel.rate_per_s = Some(count * exp_certified(*log));
            channel.ln_error = one.ok().map(whole);
            channel.refusal = None;
            channel.action = None;
            channel.product_time_fraction = None;
            channel.harmonic_ratio_to_exact = None;
        }
        let row = GoldenRecord {
            status: "approximate",
            rate_per_s: Some(rate),
            ln_rate: Some(ln_certified(rate)),
            ln_rate_error: Some(found.iter().map(|one| whole(one)).fold(0.0, f64::max)),
            ratio_to_classical: row.classical_rate_per_s.map(|classical| rate / classical),
            all_passes: Some(AllPassesRecord {
                first_pass_ln_error: all.grid_ln_error,
                ..all
            }),
            gradients: Some(cost.gradients),
            hessians: Some(cost.hessians),
            warning: joined([warning].into_iter().chain(self.almost_linear.clone())),
            refusal: None,
            channels,
            integral_over_leading: None,
            correlation_return: None,
            harmonic_ratio_to_exact: None,
            noise_bar: None,
            action: None,
            product_time_fraction: None,
            newton_steps: None,
            reach: None,
            ..row
        };
        (row, true)
    }
}

/// Why the later passes have no number where the rate of the row is that of the instanton.
pub(super) fn without_a_path() -> NoResult {
    refused(
        "no path was found at the time where the bend that holds the product puts the rate, so the \
         rate of the row is not the first pass that the later ones belong to",
    )
}

/// What the warning says where the later passes have no value.
pub(super) const NO_LATER_WORDS: &str = "The rate has the first pass only, and ln_rate_error is \
    the error of this pass. The later ones can make the true rate larger or smaller, and by how \
    much is not known here";

/// What the warning of a molecule that comes back says when its later passes are on a grid.
pub(super) fn later_words(later: &[&Later]) -> &'static str {
    if !later.iter().all(|one| one.has_a_number()) {
        "rate_per_s has the first pass only. all_passes says why the later ones have no number, \
         and ln_rate_error has what they can change"
    } else if later.iter().all(|one| one.settled) {
        "rate_per_s has the first pass only. all_passes.rate_per_s has the later ones too, and \
         its factor multiplies rate_per_s, not the instanton"
    } else {
        "It never leaves the reactant for good, so it has a rate only with a bath or with a \
         second way out of the product. rate_per_s is the first pass, and all_passes.rate_per_s \
         what is left after the time all_passes.window_fs"
    }
}

/// Logarithm of a first pass as a rate per second.
fn per_second(first: &FirstPass, coupling: f64) -> f64 {
    first.log + 2.0 * ln_certified(coupling.abs()) - ln_certified(AU_TIME_S)
}

fn sum_of_passes(counted: &[Counted], coupling: f64) -> AllPassesRecord {
    let nothing = AllPassesRecord {
        rate_per_s: None,
        factor_of_row_rate: None,
        ln_error: None,
        settled: None,
        first_pass_fs: None,
        window_fs: None,
        first_pass_ln_error: None,
        grid_first_pass_per_s: None,
        grid_ln_error: None,
        refusal: None,
    };
    let found: Result<Vec<&AllPasses>, &NoResult> = counted.iter().map(|(.., one)| *one).collect();
    let found = match found {
        Ok(found) => found,
        Err(refusal) => {
            return AllPassesRecord {
                refusal: Some(refusal.refusal()),
                ..nothing
            }
        }
    };
    let firsts = found.iter().zip(counted);
    let firsts =
        firsts.map(|(one, (_, count, _))| count * exp_certified(per_second(&one.first, coupling)));
    let own = AllPassesRecord {
        grid_first_pass_per_s: Some(exact_sum_f64(&firsts.collect::<Vec<_>>())),
        grid_ln_error: Some(found.iter().map(|one| one.first.error).fold(0.0, f64::max)),
        ..nothing
    };
    let found: Result<Vec<&Later>, &NoResult> =
        found.iter().map(|one| one.later.as_ref()).collect();
    let found = match found {
        Ok(found) => found,
        Err(refusal) => {
            return AllPassesRecord {
                refusal: Some(refusal.refusal()),
                ..own
            }
        }
    };
    let largest = |of: fn(&Later) -> f64| found.iter().map(|one| of(one)).fold(0.0, f64::max);
    let own = AllPassesRecord {
        settled: Some(found.iter().all(|one| one.settled)),
        first_pass_fs: Some(largest(|one| one.first_pass)),
        ..own
    };
    let error = largest(|one| one.error);
    if !found.iter().all(|one| one.has_a_number()) {
        let reason = format!(
            "the later passes change the logarithm of the rate by an amount with an error of \
             {error:.2}. There is a number up to {LARGEST_ERROR:.2}, a factor of 2"
        );
        return AllPassesRecord {
            refusal: Some(refused(reason).refusal()),
            ..own
        };
    }
    let rates: Vec<f64> = counted
        .iter()
        .map(|(log, count, _)| count * exp_certified(*log))
        .collect();
    let factors: Vec<f64> = found.iter().map(|one| exp_certified(one.log)).collect();
    let all = exact_dot_f64(&rates, &factors);
    AllPassesRecord {
        rate_per_s: Some(all),
        factor_of_row_rate: Some(all / exact_sum_f64(&rates)),
        ln_error: Some(error),
        window_fs: Some(WINDOWS[PRINTED]),
        ..own
    }
}

impl Channel<'_> {
    /// The integral over the time with every later pass, for a product of the engines that is
    /// held along a downward bend without a force. `None` where the product is no such one, and
    /// a refusal where no number can be given.
    pub(super) fn all_passes(
        &self,
        beta: f64,
        cost: &mut Cost,
    ) -> Option<Result<AllPasses, NoResult>> {
        let engines = self.molecule.engines.as_ref()?;
        let product = &self.internal[1];
        let n = product.gradient.len();
        let (curvatures, columns) = linalg::eigh(&product.hessian, n).ok()?;
        let downward: Vec<Vec<f64>> = (0..n)
            .filter(|k| curvatures[*k] < 0.0)
            .map(|k| columns.iter().skip(k).step_by(n).copied().collect())
            .collect();
        if downward.is_empty() {
            return None;
        }
        let masses = coordinate_masses(&self.molecule.masses_amu);
        if !engines.product_holds(&self.molecule.crossing, &masses, cost) {
            return None;
        }
        Some(self.over_the_grid(engines, downward, beta, cost))
    }

    fn over_the_grid(
        &self,
        engines: &Engines,
        downward: Vec<Vec<f64>>,
        beta: f64,
        cost: &mut Cost,
    ) -> Result<AllPasses, NoResult> {
        let states = States {
            channel: self,
            engines,
            groups: Groups::new(&self.internal, downward)?,
            calls: Cell::new(0),
        };
        let found = states.all_passes(beta);
        cost.gradients += states.calls.get();
        cost.hessians += 2;
        found
    }
}

/// The integrals of one calculation of the trace.
struct Passes {
    /// As [`FirstPass::log`].
    first: f64,
    /// Those of [`WINDOWS`] over the first pass.
    logs: Vec<Option<f64>>,
    /// The same with the energies of [`DETUNED`].
    shifted: Vec<Vec<Option<f64>>>,
    /// As [`Windows::levels`] and [`Windows::width`].
    levels: Option<f64>,
    width: f64,
}

/// The trace of one calculation.
struct Trace {
    levels: BendLevels,
    correlation: Correlation,
    rotation: FreeRotation,
    /// See [`DETUNED`].
    detuned: f64,
    /// The time where it is smallest, and the logarithm of its leading order there.
    time: f64,
    leading: f64,
    /// As [`FirstPass::log`].
    first: f64,
}

impl Trace {
    /// The integral with the windows of [`WINDOWS`], over the leading order.
    fn integral(&self) -> Result<Passes, NoResult> {
        let trace = |times: [c64; 2]| self.levels.trace(times);
        let windows = WINDOWS.map(|length| length * PER_FEMTOSECOND);
        let steps = (self.detuned / DETUNED_STEP).ceil() as i32;
        let shifts: Vec<f64> = (-steps..=steps)
            .filter(|step| *step != 0)
            .map(|step| f64::from(step) * self.detuned / f64::from(steps))
            .collect();
        let found = self
            .correlation
            .log_windows(self.time, &self.rotation, &windows, &shifts, &trace)
            .ok_or_else(|| refused("the integral over the time has too many steps"))?;
        let over_the_first = |logs: Vec<Option<f64>>| -> Vec<Option<f64>> {
            let logs = logs.into_iter();
            logs.map(|log| Some(log? - self.leading)).collect()
        };
        Ok(Passes {
            first: self.first,
            logs: over_the_first(found.logs),
            shifted: found.shifted.into_iter().map(over_the_first).collect(),
            levels: found.levels,
            width: found.width,
        })
    }
}

/// The states of the engines around the crossing, in the two groups of vibrations.
struct States<'a> {
    channel: &'a Channel<'a>,
    engines: &'a Engines,
    groups: Groups,
    calls: Cell<usize>,
}

/// Both states, or the first refusal.
fn both<T>(of: impl Fn(usize) -> Result<T, NoResult>) -> Result<[T; 2], NoResult> {
    Ok([of(0)?, of(1)?])
}

impl States<'_> {
    fn all_passes(&self, beta: f64) -> Result<AllPasses, NoResult> {
        let bottoms = both(|state| {
            let (_, _, hessian) = along(self.channel.internal[state].parts(), &self.groups.others);
            let (bottom, energy) = self.other_bottom(state, &hessian)?;
            let place = combined(&self.groups.others, &bottom);
            let hessian = self.other_hessian(state, &place)?;
            Ok((at_the_crossing(energy, &bottom, hessian), place))
        })?;
        let (states, ceiling) = self.states(&bottoms, 1.0, beta)?;
        let value = |reactant: usize, product: usize, quality| {
            let parts = [&states[reactant][0], &states[product][1]];
            self.trace(parts, ceiling, quality, beta)?.integral()
        };
        let full = value(0, 0, Quality::Full)?;
        let moved = [
            value(0, 1, Quality::Full)?,
            value(1, 0, Quality::Full)?,
            value(1, 1, Quality::Full)?,
        ];
        let [one, other, at_wells] = &moved;
        let away = |log: f64| (log - at_wells.first).abs();
        let less = [Quality::Coarse, Quality::LowerDegree];
        let less = both(|k| Ok((value(0, 0, less[k])?, value(1, 1, less[k])?.first)))?;
        // The levels above the ceiling count most at the first pass.
        let missing = {
            let ([_, wells], ceiling) = self.states(&bottoms, HIGHER, beta)?;
            away(
                self.trace(wells.each_ref(), ceiling, Quality::Full, beta)?
                    .first,
            )
        };
        let numerical = self.groups.left_out + missing;
        let first = FirstPass {
            log: at_wells.first,
            error: exact_sum_f64(&[
                numerical,
                away(less[0].1),
                away(less[1].1),
                (away(one.first) + away(other.first)).max(away(full.first)),
            ])
            .max(ANHARMONIC),
        };
        let less = less.each_ref().map(|(one, _)| one);
        let mut later = Self::later(&full, less, &moved, numerical);
        if let (3, Ok(later)) = (self.channel.molecule.masses_amu.len(), &mut later) {
            later.error = later.error.max(FEW_LEVELS);
        }
        Ok(AllPasses { first, later })
    }

    /// Both states at the crossing and at their wells, and the highest energy of their levels.
    /// `higher` multiplies this energy.
    fn states(
        &self,
        bottoms: &[(Surface, Vec<f64>); 2],
        higher: f64,
        beta: f64,
    ) -> Result<([[Part; 2]; 2], f64), NoResult> {
        let Groups { bends, others, .. } = &self.groups;
        let internal = &self.channel.internal;
        let whole = Correlation::new(internal.each_ref().map(Quadratic::parts), beta)?;
        let limit = limit(&whole, beta).ok_or_else(|| {
            refused("the harmonic surfaces have no stable path at any time on the product")
        })?;
        let thermal = thermal_ceiling(limit, beta);
        let origin = vec![0.0; internal[0].gradient.len()];
        let grids = both(|state| {
            let (_, _, within) = along(internal[state].parts(), bends);
            let (curvatures, columns) = linalg::eigh(&within, bends.len())?;
            let zero_point = curvatures.iter().map(|k| k.abs().sqrt()).sum::<f64>();
            let ceiling = higher * (thermal + 0.5 * zero_point);
            let axis = |k: usize| columns.iter().skip(k).step_by(bends.len());
            let axes = (0..curvatures.len()).map(|k| axis(k).copied().collect());
            let found = BendSurface::new(axes.collect(), ceiling, |bend| {
                self.bend(state, &origin, bend)
            })?;
            let found = found.ok_or_else(|| {
                refused(format!(
                    "the {} does not hold the molecule along its bend up to {:.0} kcal/mol",
                    ["reactant", "product"][state],
                    ceiling / KCAL_MOL
                ))
            })?;
            Ok((found, ceiling))
        })?;
        let crossed = both(|state| {
            let surface = along(internal[state].parts(), others);
            let bottom = quadratic_bottom(&surface.1, &surface.2);
            Ok(Part {
                place: bottom.map_or(origin.clone(), |bottom| combined(others, &bottom)),
                bends: grids[state].0.clone(),
                others: surface,
            })
        })?;
        let wells = both(|state| {
            let (surface, place) = &bottoms[state];
            let (grid, ceiling) = &grids[state];
            Ok(Part {
                others: surface.clone(),
                bends: grid.moved(*ceiling, |bend| self.bend(state, place, bend))?,
                place: place.clone(),
            })
        })?;
        Ok(([crossed, wells], grids[0].1.max(grids[1].1)))
    }

    /// The integral over the first pass from the calculation at the crossing, with an error from
    /// those with less quality and those at the wells.
    fn later(
        full: &Passes,
        less: [&Passes; 2],
        moved: &[Passes],
        mut numerical: f64,
    ) -> Result<Later, NoResult> {
        let unsettled = || refused("the integral over the time falls below zero");
        let printed = full.logs[PRINTED].ok_or_else(unsettled)?;
        for other in less {
            numerical += (other.logs[PRINTED].ok_or_else(unsettled)? - printed).abs();
        }
        let own = plateau(&full.logs).ok_or_else(unsettled)?;
        let mut others = own.clone();
        for shifted in &full.shifted {
            others.extend(plateau(shifted).ok_or_else(unsettled)?);
        }
        for other in moved {
            others.extend(plateau(&other.logs).ok_or_else(unsettled)?);
        }
        let furthest = |logs: &[f64]| {
            let changes = logs.iter().map(|log| (log - printed).abs());
            changes.fold(0.0, f64::max)
        };
        let levels = full.levels.ok_or_else(unsettled)?.abs();
        Ok(Later {
            log: printed,
            error: numerical + furthest(&others) + levels,
            settled: furthest(&own) + levels < SETTLED,
            first_pass: FIRST_PASS / (full.width * PER_FEMTOSECOND),
        })
    }

    /// Energy and slopes of a state at a place in the internal coordinates.
    fn at(&self, state: usize, place: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        self.calls.set(self.calls.get() + 1);
        let x = self.channel.geometry(place);
        let (energy, gradient) = self.engines.states[state].borrow_mut().one(&x)?;
        let slope = per_root_mass(&gradient, &self.channel.masses);
        let columns = self.channel.split.internal.columns().into_iter();
        let slopes = columns.map(|column| exact_dot_f64(&column.to_vec(), &slope));
        Ok((energy - self.engines.zero, slopes.collect()))
    }

    /// The same along some directions from a place.
    fn along(
        &self,
        state: usize,
        place: &[f64],
        directions: &[Vec<f64>],
        way: &[f64],
    ) -> Result<(f64, Vec<f64>), SiError> {
        let moved = combined(directions, way);
        let place: Vec<f64> = place.iter().zip(moved).map(|(a, b)| a + b).collect();
        let (energy, slopes) = self.at(state, &place)?;
        Ok((
            energy,
            directions
                .iter()
                .map(|d| exact_dot_f64(d, &slopes))
                .collect(),
        ))
    }

    fn bend(&self, state: usize, place: &[f64], bend: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        self.along(state, place, &self.groups.bends, bend)
    }

    /// The Hessian in the other vibrations.
    fn other_hessian(&self, state: usize, place: &[f64]) -> Result<Vec<f64>, SiError> {
        let Channel { split, masses, .. } = self.channel;
        let x = self.channel.geometry(place);
        let mut engine = self.engines.states[state].borrow_mut();
        let hessian = engine.checked_hessian(&x, FOUR_CALL_STEP_BOHR)?;
        let hessian = row_major(&split.reduce(&mass_weighted(&hessian, masses)?));
        let flat = vec![0.0; place.len()];
        Ok(along((0.0, &flat, &hessian), &self.groups.others).2)
    }

    /// The trace of two states with its first pass at the time where it is smallest.
    fn trace(
        &self,
        parts: [&Part; 2],
        ceiling: f64,
        quality: Quality,
        beta: f64,
    ) -> Result<Trace, NoResult> {
        let levels = BendLevels::new(&parts.map(|part| part.bends.clone()), ceiling, quality)?
            .ok_or_else(|| refused("the bend reaches too far for a grid"))?;
        let surfaces = parts.map(|part| (part.others.0, &part.others.1[..], &part.others.2[..]));
        let correlation = Correlation::new(surfaces, beta)?;
        let bent = |s: f64| levels.log_trace([beta - s, s]);
        let start = self.channel.fixed_correlation(beta);
        let start = start.map_or(0.5 * beta, |(_, time)| time);
        let leading = || {
            let from = [start, 0.1 * beta, 0.5 * beta, 0.9 * beta];
            let from = from
                .into_iter()
                .find(|s| correlation.log_start(*s).is_some())?;
            let time = correlation.smallest(from, bent)?;
            let curvature =
                correlation.curvature(time)? + correlation.bend(time, |s| Some(bent(s)))?;
            let size = correlation.log_start(time)? + bent(time);
            (curvature > 0.0).then(|| (time, size + 0.5 * ln_certified(2.0 * PI / curvature)))
        };
        let (time, leading) = leading().ok_or_else(|| {
            refused("the trace of the vibrations has no smallest value between its singularities")
        })?;
        let mut places = parts.map(|part| part.place.clone());
        let bottom = combined(&self.groups.bends, &levels.bottom);
        for (value, part) in places[1].iter_mut().zip(bottom) {
            *value += part;
        }
        let rotation = self.channel.rotation_between(places);
        let rotation = rotation.ok_or_else(|| refused("a state has no moments of inertia"))?;
        let quanta = both(|state| {
            let (_, slopes, hessian) = &parts[state].others;
            let curvatures = linalg::eigvalsh_values(hessian, slopes.len())?;
            Ok(curvatures.iter().map(|k| k.abs().sqrt()).sum::<f64>())
        })?;
        let vibrations = log_vibrations(&parts[0].others, beta).ok_or_else(|| {
            refused("the reactant has no lowest point in the vibrations besides the bend")
        })?;
        let reactant = levels.log_trace([beta, 0.0]) + vibrations;
        Ok(Trace {
            first: leading - reactant + rotation.log_over_reactant(beta, time),
            levels,
            correlation,
            rotation,
            detuned: DETUNED * quanta.into_iter().fold(0.0, f64::max),
            time,
            leading,
        })
    }

    /// The lowest point of a state in the other vibrations next to the crossing and its energy,
    /// by the method of Broyden, Fletcher, Goldfarb and Shanno.
    fn other_bottom(&self, state: usize, hessian: &[f64]) -> Result<(Vec<f64>, f64), NoResult> {
        let others = &self.groups.others;
        let n = others.len();
        let origin = vec![0.0; others[0].len()];
        let look = |x: &[f64]| self.along(state, &origin, others, x);
        let (curvatures, columns) = linalg::eigh(hessian, n)?;
        let mut stiffness: Vec<f64> = (0..n * n)
            .map(|cell| {
                let part = |k: usize| columns[cell / n * n + k] * columns[cell % n * n + k];
                (0..n).map(|k| part(k) * curvatures[k].abs()).sum()
            })
            .collect();
        let mut place = vec![0.0; n];
        let (mut energy, mut slope) = look(&place)?;
        for _ in 0..MOST_STEPS {
            if blue_norm2(&slope) < FLAT {
                return Ok((place, energy));
            }
            let step = linalg::solve(&stiffness, n, &slope)?;
            let mut scale = -(LONGEST_STEP / blue_norm2(&step)).min(1.0);
            let fall = exact_dot_f64(&step, &slope);
            let (next, value, pull) = loop {
                let next: Vec<f64> = place
                    .iter()
                    .zip(&step)
                    .map(|(x, d)| x + scale * d)
                    .collect();
                let (value, pull) = look(&next)?;
                if value <= energy + 1e-4 * scale * fall || scale.abs() < 1e-3 {
                    break (next, value, pull);
                }
                scale *= 0.5;
            };
            let moved: Vec<f64> = next.iter().zip(&place).map(|(a, b)| a - b).collect();
            let change: Vec<f64> = pull.iter().zip(&slope).map(|(a, b)| a - b).collect();
            let curved = exact_dot_f64(&moved, &change);
            if curved > 0.0 {
                let bent: Vec<f64> = stiffness
                    .chunks_exact(n)
                    .map(|row| exact_dot_f64(row, &moved))
                    .collect();
                let size = exact_dot_f64(&moved, &bent);
                for (cell, value) in stiffness.iter_mut().enumerate() {
                    let (i, j) = (cell / n, cell % n);
                    *value += change[i] * change[j] / curved - bent[i] * bent[j] / size;
                }
            }
            (place, energy, slope) = (next, value, pull);
        }
        Err(refused(
            "a state has no lowest point in the vibrations besides its bend, so the size of their \
             higher orders is not known",
        ))
    }
}

/// The integrals from the first plateau to the longest window. `None` if one of them is not known.
fn plateau(logs: &[Option<f64>]) -> Option<Vec<f64>> {
    let steady = |pair: &[Option<f64>]| match pair {
        [Some(one), Some(next)] => (next - one).abs() < PLATEAU,
        _ => false,
    };
    let first = logs.windows(2).position(steady).unwrap_or(logs.len() - 2);
    logs[first..].iter().copied().collect()
}

/// The lowest point of a surface to second order, if it has one.
fn quadratic_bottom(gradient: &[f64], hessian: &[f64]) -> Option<Vec<f64>> {
    let surface = Quadratic {
        energy: 0.0,
        gradient: gradient.to_vec(),
        hessian: hessian.to_vec(),
    };
    Some(surface.bottom()?.0)
}

/// Logarithm of the partition function of harmonic vibrations with this surface.
fn log_vibrations((energy, gradient, hessian): &Surface, beta: f64) -> Option<f64> {
    let bottom = quadratic_bottom(gradient, hessian)?;
    let lowest = energy + 0.5 * exact_dot_f64(gradient, &bottom);
    let curvatures = linalg::eigvalsh_values(hessian, bottom.len()).ok()?;
    let one = |curvature: &f64| {
        let quantum = beta * curvature.sqrt();
        0.5 * quantum + ln_certified(1.0 - exp_certified(-quantum))
    };
    Some(-beta * lowest - curvatures.iter().map(one).sum::<f64>())
}

/// The surface with this Hessian and this lowest point, from the crossing.
fn at_the_crossing(energy: f64, bottom: &[f64], hessian: Vec<f64>) -> Surface {
    let rows = hessian.chunks_exact(bottom.len());
    let gradient: Vec<f64> = rows.map(|row| -exact_dot_f64(row, bottom)).collect();
    let height = -0.5 * exact_dot_f64(&gradient, bottom);
    (energy + height, gradient, hessian)
}
