//! The levels of the reactant with the coupling to all orders.
//!
//! With the coupling a level of the reactant decays. It is a solution of both states together,
//! ```text
//! (z - H) psi = 0,
//! ```
//! whose wave only leaves behind the line, so `z` is complex and `-2 Im z` is the rate at which the
//! level empties. The turned axis makes this wave die out, so `z` is an eigenvalue on the same grid as
//! for the golden rule.
//!
//! Inverse iteration finds all levels together. Each pass solves `(z_k - H) u_k = psi_k` for every
//! level `k`, and the best combinations of all `psi` and `u` start the next one. The rate comes from
//! the flux of `u_k` through the line, because the imaginary part of `z` would lose a rate below the
//! rounding error of the energy.
//!
//! Two solutions can share one level of the reactant, and a level can be split into several ones. So
//! every solution stays once it is known, also one of the product. What all of them leave of the levels
//! without the coupling starts the search for the others, see [`Both::without_known`]. It goes on until
//! all levels are found or no pass is left.
//!
//! A level that empties within one vibration is none any more. It counts with one crossing in a
//! vibration, and all of that is in the error. So does a level that was not found, see [`lost_level`].

use std::f64::consts::PI;
use std::fmt;

use faer::{c64, Mat, MatRef, Side};
use rayon::prelude::*;
use rgsafemath_core::{blue_norm2, exp_certified, expm1_certified, ln_certified};
use serde::Serialize;

use super::{
    back, no_rate, real_times, solve, Grid, ReactantLevels, SiError, Slice, WaveRate, FINER, LAST,
};

/// Passes of a wave after which the change of its level goes into the error as it is. This is chosen:
/// in the test models a level settles in 2 to 8 passes, and most of them in 2 to 5. A wave that is no
/// solution by then gives way to what the solutions leave of the levels, and from there a wave has no
/// limit of its own.
///
/// All searches together have as many for each level of the reactant until they find one more, see
/// [`Passes`].
const MOST_PASSES: usize = 8;
/// Change of a rate in a pass, over the rate, after which its level is done. A solution of the
/// equations has its rate to this part of the largest one that a level can have.
const DONE: f64 = 1e-4;
/// Square of the part of a wave that the others do not have, below which it adds nothing to them.
const NOTHING_NEW: f64 = 1e-10;
/// A level with the coupling.
#[derive(Clone, Copy, Debug)]
pub(super) struct Decaying {
    /// Above the minimum of the reactant.
    pub energy: f64,
    /// At which it empties, in atomic units.
    pub rate: f64,
    /// What is not known of the rate: its change in the last pass, or all of it.
    pub change: f64,
    /// How far the flux is from `-2 Im z`, which is the same rate for a solution.
    apart: f64,
    /// How much of a level it is. A level that was lost can have parts with several energies.
    share: f64,
    /// How much of all levels it is when a level that is in several solutions counts in each of them.
    mixed: f64,
    /// It was not found, so that it may also be elsewhere.
    is_lost: bool,
}

impl Decaying {
    /// A level that empties in each of the `crossings`. Nothing is known of its rate.
    fn of_one_crossing(energy: f64, crossings: f64) -> Self {
        Self {
            energy,
            rate: crossings,
            change: crossings,
            apart: 0.0,
            share: 1.0,
            mixed: 1.0,
            is_lost: false,
        }
    }

    /// This level, or one crossing where it empties within a vibration.
    fn at_most(self, crossings: f64) -> Self {
        match self.rate < crossings {
            true => self,
            false => Self::of_one_crossing(self.energy, crossings),
        }
    }

    fn is_done(&self) -> bool {
        self.change <= DONE * self.rate.abs()
    }
}

/// The levels of a run and what it has not found.
#[derive(Clone, Debug)]
pub(super) struct Found {
    levels: Vec<Decaying>,
    /// Of each level that was lost the part that is in no known solution.
    lost: Vec<f64>,
}

/// The levels of the reactant that were not found. All that they can add to the rate is in its error.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct LevelsNotFound {
    pub count: usize,
    /// The largest part of one of them that is in no known solution. One is all of it.
    pub largest_part: f64,
    pub reason: &'static str,
}

impl LevelsNotFound {
    const RAN_OUT: &'static str =
        "the search has used up its 8 passes for each level without another one";

    /// Of the run with most of them.
    fn new(runs: &[Found; 3]) -> Option<Self> {
        let all = runs.iter().filter(|run| !run.lost.is_empty());
        let most = all.max_by_key(|run| run.lost.len())?;
        Some(Self {
            count: most.lost.len(),
            largest_part: most.lost.iter().copied().fold(0.0, f64::max).min(1.0),
            reason: Self::RAN_OUT,
        })
    }
}

impl fmt::Display for LevelsNotFound {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { count, reason, .. } = self;
        let part = 100.0 * self.largest_part;
        write!(
            f,
            "{count} of the levels of the reactant were not found, up to {part:.0} % of one of them, \
             because {reason}"
        )
    }
}

/// The levels with one coupling from the three runs, which hold for all temperatures up to the
/// hottest.
#[derive(Clone, Debug)]
pub(in crate::golden_workflow) struct AllOrders {
    pub(super) runs: [Found; 3],
    pub(super) hottest: f64,
    /// Crossings of a vibration in a unit of time.
    pub(super) crossings: f64,
}

impl AllOrders {
    pub fn rate(&self, beta: f64) -> WaveRate {
        let logs = (self.runs.each_ref()).map(|run| mean(&run.levels, beta, LAST / self.hottest));
        let [main, step, end] = logs;
        let change = (step.0 - main.0) / (1.0 - FINER.powi(-4));
        let largest = |of: &dyn Fn(&[Decaying]) -> f64| {
            let runs = self.runs.iter().map(|run| of(&run.levels));
            // `f64::max` would drop what is no number.
            runs.fold(0.0, |most, own| if own <= most { most } else { own })
        };
        WaveRate {
            log: main.0 + change,
            step: change.abs(),
            end: (end.0 - main.0).abs(),
            top: main.1,
            next_order: 0.0,
            passes: largest(&|run| not_known(run, beta)),
            once: largest(&|run| -ln_certified(1.0 - part(run, beta, |own| self.again(own)))),
            shared: largest(&|run| between(run, beta)),
            not_found: LevelsNotFound::new(&self.runs),
        }
    }

    /// The part of the rate of a level that has left within a vibration and is counted again in the
    /// same one.
    fn again(&self, level: &Decaying) -> f64 {
        let empties = level.rate / self.crossings;
        level.rate + self.crossings * expm1_certified(-empties)
    }
}

/// How much the `run` has of each level at this temperature, next to the lowest one.
fn weights(run: &[Decaying], beta: f64) -> impl Iterator<Item = f64> + '_ {
    let lowest = run[0].energy;
    run.iter()
        .map(move |own| own.share * exp_certified(-beta * (own.energy - lowest)))
}

/// `ln k`, and the part of it from the levels in the last `within` of the energy. A level in a well
/// without a way to the product can come out with a rate below zero, whose size is in this part too.
fn mean(run: &[Decaying], beta: f64, within: f64) -> (f64, f64) {
    let highest = (run.iter().rev().find(|own| own.share > 0.0)).map_or(0.0, |own| own.energy);
    let parts = weights(run, beta).zip(run);
    let rate: f64 = parts.map(|(weight, own)| weight * own.rate).sum();
    let high = part(run, beta, |own| {
        match own.energy > highest - within || own.rate < 0.0 {
            true => own.rate.abs(),
            false => 0.0,
        }
    });
    (ln_certified(rate / weights(run, beta).sum::<f64>()), high)
}

/// By how much `ln k` changes when a level that is in several solutions counts in each of them.
///
/// A level that is shared with one of the product empties with two rates, and the one with the larger
/// part counts for it. Where both parts are almost equal this is a choice. With the squared shares
/// `p_k`, `p_k^2` is the chance that the level goes into the solution `k` and is found as the level
/// there. So its mean rate is that of all solutions with the weights `p_k^2` over their sum. At a weak
/// coupling it is the rate of the level alone, and for two equal parts it is the mean of both.
fn between(run: &[Decaying], beta: f64) -> f64 {
    let mixed: Vec<Decaying> = (run.iter())
        .map(|own| Decaying {
            share: own.mixed,
            ..*own
        })
        .collect();
    (mean(&mixed, beta, 0.0).0 - mean(run, beta, 0.0).0).abs()
}

/// What is not known of `ln k`, from the changes of the rates and the levels that were lost.
///
/// The known levels have the flux `f` and the partition function `z`. The others add at most `a` and
/// `b`. So the rate is between `f / (z + b)` and `(f + a) / z`, and next to `(f + a) / (z + b)` of the
/// row this is the larger one of `ln((f + a) / f)` and `ln((z + b) / z)`. A small part of a lost level
/// can lie lower than `b` says, so the error is the sum of both.
fn not_known(run: &[Decaying], beta: f64) -> f64 {
    let lost = weights(run, beta).zip(run).filter(|(_, own)| own.is_lost);
    let lost = lost.map(|own| own.0).sum::<f64>() / weights(run, beta).sum::<f64>();
    let flux = part(run, beta, |own| own.change);
    -ln_certified(1.0 - flux) - ln_certified(1.0 - lost)
}

/// `of` the levels over their rate, in the thermal mean.
fn part(run: &[Decaying], beta: f64, of: impl Fn(&Decaying) -> f64) -> f64 {
    let sum = |of: &dyn Fn(&Decaying) -> f64| -> f64 {
        let parts = weights(run, beta).zip(run);
        parts.map(|(weight, own)| weight * of(own)).sum()
    };
    sum(&of) / sum(&|own| own.rate)
}

/// Both states together on the slices of a grid.
pub(super) struct Both<'a> {
    grid: &'a Grid,
    /// Of the vibrations of both states with the coupling between them, in front of the line.
    energies: Vec<Vec<f64>>,
    /// Overlaps with the next slice. The last one is with the product behind the line.
    to_next: Vec<Mat<f64>>,
    /// First place of each slice in a wave, and the length of a wave at the end.
    starts: Vec<usize>,
    /// The levels of the reactant without the coupling, with a column for each.
    levels: Mat<c64>,
    bare: Vec<f64>,
    /// Of each of these levels the root of the mean square of the coupling over it.
    couplings: Vec<f64>,
    /// Crossings of a vibration in a unit of time.
    crossings: f64,
}

/// The passes that the searches of a run still have.
///
/// They have `each` for every one of the `m` levels that the reactant has without the coupling up to
/// the highest energy that the rate needs. They have all of them again when more levels in this range
/// are found than ever before, see [`Both::in_range`]. A level that is found for the second time does
/// not count, and neither does one above the range. Of the solutions at most `m` are levels, so a run
/// ends after at most `each m (m + 1)` passes.
struct Passes {
    all: usize,
    left: usize,
    /// The most levels that were found at a time.
    most: usize,
}

impl Passes {
    fn new(each: usize, levels: usize) -> Self {
        let all = each * levels;
        Self {
            all,
            left: all,
            most: 0,
        }
    }

    /// Takes one pass for each of the `waves`, for the first ones only when there are not enough.
    fn take(&mut self, waves: &mut Vec<usize>) {
        waves.truncate(self.left);
        self.left -= waves.len();
    }

    fn have_found(&mut self, levels: usize) {
        if levels > self.most {
            (self.most, self.left) = (levels, self.all);
        }
    }
}

/// What a pass starts from, with a column of `waves` for each level.
struct Start {
    energies: Vec<c64>,
    waves: Mat<c64>,
    found: Vec<Option<Decaying>>,
    /// Passes that each wave has had.
    passes: Vec<usize>,
    /// Those that are levels of the reactant.
    levels: Vec<usize>,
    /// Whether the waves that are no solution yet come from [`Both::without_known`], and not from the
    /// levels without the coupling.
    is_further: bool,
}

/// The waves of one pass, scaled to the size one.
struct Pass {
    /// Whose waves they are.
    levels: Vec<usize>,
    /// The size that each one had.
    sizes: Vec<f64>,
    rates: Vec<f64>,
}

/// Solutions among some waves, with a column for the parts of each one. `(psi|psi)` is one.
struct Combined {
    energies: Vec<c64>,
    parts: Mat<c64>,
    /// `<solution|solution>`, which is one only for a real wave.
    sizes: Vec<f64>,
    /// `|<wave|solution>|^2` over the sizes of both, with a row for each wave. It is at most one.
    likeness: Mat<f64>,
}

impl<'a> Both<'a> {
    /// With the coupling of the file times `factor`.
    pub fn new(
        grid: &'a Grid,
        levels: &ReactantLevels,
        factor: f64,
        crossings: f64,
    ) -> Result<Self, SiError> {
        let front = grid.places.len();
        let together: Vec<(Vec<f64>, Mat<f64>)> = (0..front)
            .into_par_iter()
            .map(|i| grid.together(i, factor))
            .collect::<Result<_, _>>()?;
        let of_product = |i: usize| together[i].1.as_ref().subrows(0, grid.product[i].len());
        let of_reactant = |i: usize| {
            let first = grid.product[i].len();
            let own = together[i].1.as_ref();
            own.subrows(first, grid.reactant[i].len())
        };
        let to_next = (0..front).into_par_iter().map(|i| {
            if i + 1 == front {
                return of_product(i).transpose() * &grid.of_product[i];
            }
            let product = &grid.of_product[i] * of_product(i + 1);
            let reactant = &grid.of_reactant[i] * of_reactant(i + 1);
            of_product(i).transpose() * product + of_reactant(i).transpose() * reactant
        });
        let to_next = to_next.collect();

        let behind = grid.product[front..].iter().map(Slice::len);
        let counts = together.iter().map(|own| own.0.len()).chain(behind);
        let mut starts = vec![0];
        for count in counts {
            starts.push(starts[starts.len() - 1] + count);
        }
        let within = grid.within(levels.top);
        let parts: Vec<(Mat<f64>, Mat<f64>)> = (within.clone().into_par_iter())
            .map(|i| {
                let own = grid.on_slice(i, levels);
                let coupled = grid.couplings[i].as_ref() * &own;
                (of_reactant(i).transpose() * &own, coupled)
            })
            .collect();
        let couplings = (0..levels.energies.len()).map(|n| {
            let squares = parts.iter().map(|(own, coupled)| {
                let [own, coupled] = [own, coupled].map(|part| part.col(n).squared_norm_l2());
                [own, coupled]
            });
            let [own, coupled] =
                squares.fold([0.0; 2], |sum, own| [sum[0] + own[0], sum[1] + own[1]]);
            factor.abs() * (coupled / own).sqrt()
        });
        let couplings = couplings.collect();
        let mut waves = Mat::zeros(starts[starts.len() - 1], levels.energies.len());
        for (i, (part, _)) in within.zip(&parts) {
            for n in 0..part.ncols() {
                for k in 0..part.nrows() {
                    waves[(starts[i] + k, n)] = c64::new(part[(k, n)], 0.0);
                }
            }
        }
        Ok(Self {
            grid,
            energies: together.into_iter().map(|own| own.0).collect(),
            to_next,
            starts,
            levels: waves,
            bare: levels.energies.clone(),
            couplings,
            crossings,
        })
    }

    /// As many levels as the reactant has without the coupling, by their energy.
    pub fn decaying(&self) -> Result<Found, SiError> {
        self.search(&mut Passes::new(MOST_PASSES, self.bare.len()))
    }

    fn search(&self, passes: &mut Passes) -> Result<Found, SiError> {
        let mut start = self.without_coupling();
        while passes.left > 0 {
            let mut left = self.left(&start);
            passes.take(&mut left);
            if left.is_empty() {
                if start.levels.len() == self.bare.len() {
                    break;
                }
                start = self.without_known(&start)?;
                continue;
            }
            let solved: Vec<(Vec<c64>, f64)> = (left.par_iter())
                .map(|k| {
                    let source: Vec<c64> = start.waves.col(*k).iter().copied().collect();
                    self.solve(start.energies[*k], &source)
                })
                .collect::<Result<_, _>>()?;
            start = self.next(&start, left, &solved)?;
            passes.have_found(self.in_range(&start));
        }
        let (mut levels, lost) = self.with_lost(&start);
        levels.sort_by(|a, b| a.energy.total_cmp(&b.energy));
        Ok(Found { levels, lost })
    }

    /// All levels of the reactant alone.
    fn without_coupling(&self) -> Start {
        let m = self.bare.len();
        Start {
            energies: self.bare.iter().map(|own| c64::new(*own, 0.0)).collect(),
            waves: self.levels.clone(),
            found: vec![None; m],
            passes: vec![0; m],
            levels: Vec::new(),
            is_further: false,
        }
    }

    /// How many levels of the `start` are in the range of the levels without the coupling. The coupling
    /// moves the nearest level by no more than the root of its mean square, so the range ends there.
    fn in_range(&self, start: &Start) -> usize {
        let ends = self.bare.iter().zip(&self.couplings);
        let end = (ends.map(|(bare, moved)| bare + moved)).fold(f64::NEG_INFINITY, f64::max);
        let levels = start.levels.iter();
        levels.filter(|k| start.energies[**k].re <= end).count()
    }

    /// The waves that need another pass. A solution that is no level of the reactant needs none.
    fn left(&self, start: &Start) -> Vec<usize> {
        let is_left = |k: &usize| match start.found[*k] {
            Some(own) if self.is_solution(&own) => !own.is_done() && start.levels.contains(k),
            _ => true,
        };
        let all = 0..start.energies.len();
        let may_go_on = |k: &usize| start.is_further || start.passes[*k] < MOST_PASSES;
        all.filter(|k| may_go_on(k) && is_left(k)).collect()
    }

    /// The solutions among the waves of the `start`.
    fn known(&self, start: &Start) -> Vec<usize> {
        let is_known = |k: &usize| start.found[*k].is_some_and(|own| self.is_solution(&own));
        (0..start.energies.len()).filter(is_known).collect()
    }

    /// The solutions of the `start`, and for each level that is not among them a wave from what these
    /// solutions leave of the levels without the coupling. A pass cannot go back from there to a
    /// solution that is known.
    ///
    /// The overlaps of what is left are `sum s s^T` over the solutions that are not known, with the
    /// shares `s` of the levels in each. So the largest singular values belong to those with most of
    /// the lost levels. The small ones are of no use, as rounding decides where a search from there goes.
    fn without_known(&self, start: &Start) -> Result<Start, SiError> {
        let m = self.bare.len();
        let mut start = start.only(self.known(start));
        let shares = self.products(&self.levels, &start.waves);
        let rest = &self.levels - &start.waves * shares.transpose();
        let energies = Mat::from_fn(m, m, |i, j| {
            let known = start.energies.iter().enumerate();
            let known: c64 = (known.map(|(k, z)| shares[(i, k)] * *z * shares[(j, k)])).sum();
            match i == j {
                true => self.bare[i] - known,
                false => -known,
            }
        });
        let overlaps = self.products(&rest, &rest);
        let parts = (overlaps.svd())
            .map_err(|_| no_rate("what is left of the levels with the coupling was not found"))?;
        let largest = parts.V().subcols(0, m - start.levels.len());
        let within = |own: &Mat<c64>| largest.transpose() * (own * largest);
        let waves = &rest * largest;
        let combined = combine(&waves, &within(&overlaps), &within(&energies))?;
        let (waves, first) = (&waves * &combined.parts, start.waves.ncols());
        let all = first + waves.ncols();
        start.waves = Mat::from_fn(waves.nrows(), all, |i, k| match k < first {
            true => start.waves[(i, k)],
            false => waves[(i, k - first)],
        });
        start.energies.extend(combined.energies);
        start.found.resize(all, None);
        start.passes.resize(all, 0);
        start.is_further = true;
        Ok(start)
    }

    fn is_solution(&self, own: &Decaying) -> bool {
        own.apart <= DONE * self.crossings
    }

    /// The levels that were found, where one that empties within a vibration counts with one crossing,
    /// and what the ones that were lost can add. Then of each lost one the part that is nowhere.
    fn with_lost(&self, start: &Start) -> (Vec<Decaying>, Vec<f64>) {
        let shares = self.products(&self.levels, &start.waves);
        let mut pairs: Vec<(f64, usize, usize)> = (start.levels.iter())
            .flat_map(|k| (0..self.bare.len()).map(move |n| (n, *k)))
            .map(|(n, k)| (shares[(n, k)].norm(), n, k))
            .collect();
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut is_there = vec![false; self.bare.len()];
        let mut is_used = vec![false; start.energies.len()];
        for (_, n, k) in pairs {
            if !is_there[n] && !is_used[k] {
                (is_there[n], is_used[k]) = (true, true);
            }
        }
        let known = self.known(start);
        let lost = (0..self.bare.len()).filter(|n| !is_there[*n]).map(|n| {
            let parts = known
                .iter()
                .filter_map(|k| Some((shares[(n, *k)], start.found[*k]?)));
            lost_level(self.bare[n], self.couplings[n], self.crossings, parts)
        });
        let lost: Vec<Vec<Decaying>> = lost.collect();
        let rest = lost.iter().map(|own| own[own.len() - 1].share).collect();
        // The solutions that are no level have no share, and count only where the levels are mixed.
        let mut mixed = vec![0.0; start.energies.len()];
        for n in (0..self.bare.len()).filter(|n| is_there[*n]) {
            let squares = known
                .iter()
                .map(|k| (*k, shares[(n, *k)].norm_sqr().powi(2)));
            let sum: f64 = squares.clone().map(|own| own.1).sum();
            squares.for_each(|(k, own)| mixed[k] += own / sum);
        }
        let found = known.iter().filter_map(|k| {
            let own = start.found[*k]?.at_most(self.crossings);
            let share = f64::from(start.levels.contains(k));
            Some(Decaying {
                share,
                mixed: mixed[*k],
                ..own
            })
        });
        (found.chain(lost.into_iter().flatten()).collect(), rest)
    }

    /// `(a|b)` of all columns, without complex conjugation.
    fn products(&self, a: &Mat<c64>, b: &Mat<c64>) -> Mat<c64> {
        let mut weighted = b.clone();
        let front = self.energies.len();
        for (i, places) in self.starts.windows(2).enumerate() {
            let square = match i.checked_sub(front) {
                None => c64::new(self.grid.step, 0.0),
                Some(k) => self.grid.behind[k].square * self.grid.step,
            };
            for k in 0..b.ncols() {
                let own = weighted
                    .col_mut(k)
                    .subrows_mut(places[0], places[1] - places[0]);
                own.iter_mut().for_each(|own| *own *= square);
            }
        }
        a.transpose() * weighted
    }

    /// The start of the next pass from the waves and rates that this one has `solved` for the levels
    /// `left`.
    fn next(
        &self,
        start: &Start,
        left: Vec<usize>,
        solved: &[(Vec<c64>, f64)],
    ) -> Result<Start, SiError> {
        let m = start.energies.len();
        let size =
            |wave: &Vec<c64>| blue_norm2(&wave.iter().map(|own| own.norm()).collect::<Vec<_>>());
        let pass = Pass {
            levels: left,
            sizes: solved.iter().map(|own| size(&own.0)).collect(),
            rates: solved.iter().map(|own| own.1).collect(),
        };
        let waves = Mat::from_fn(self.levels.nrows(), m + solved.len(), |i, k| match k < m {
            true => start.waves[(i, k)],
            false => solved[k - m].0[i] / pass.sizes[k - m],
        });
        let overlaps = self.products(&waves, &waves);
        let combined = combine(&waves, &overlaps, &pass.energies(start, &overlaps))?;
        let shares = self.products(&self.levels, &waves) * &combined.parts;
        let of_waves = pass.levels_of(start, &overlaps, &combined.likeness);
        let found = |k: usize| of_waves[k];
        // Every solution stays, also one of the product, because the others are found beside it. Next
        // to them each level that is left has one place.
        let (known, others): (Vec<usize>, Vec<usize>) = (0..combined.energies.len())
            .partition(|k| found(*k).is_some_and(|(_, (_, own))| self.is_solution(&own)));
        let levels = of_the_reactant(&shares, &known);
        let lost = self.bare.len() - levels.len();
        let first = known.len();
        let others = match start.is_further {
            true => {
                let is_new = |k: &usize| found(*k).is_some_and(|(wave, _)| wave >= m);
                let new = known.iter().copied().filter(is_new);
                let shifts = pass.levels.iter().map(|k| start.energies[*k]);
                combined.nearest(shifts, &others, new)
            }
            false => combined.most_in(&shares, others, lost),
        };
        let levels = (0..first).filter(|k| levels.contains(&known[*k])).collect();
        let mut kept = known;
        kept.extend(others);
        let parts = Mat::from_fn(waves.ncols(), kept.len(), |j, k| {
            combined.parts[(j, kept[k])]
        });
        let oldest = pass.levels.iter().map(|k| start.passes[*k]).max();
        let mut next = Start {
            energies: kept.iter().map(|k| combined.energies[*k]).collect(),
            waves: &waves * &parts,
            found: vec![None; kept.len()],
            passes: vec![oldest.unwrap_or(0) + 1; kept.len()],
            levels,
            is_further: start.is_further,
        };
        for (k, own) in kept.iter().enumerate() {
            let Some((nearest, (energy, found))) = found(*own) else {
                continue;
            };
            next.found[k] = Some(found);
            next.passes[k] = match nearest.checked_sub(m) {
                Some(own) => start.passes[pass.levels[own]] + 1,
                None => start.passes[nearest],
            };
            if found.is_done() {
                let scale = c64::new(1.0, 0.0) / overlaps[(nearest, nearest)].sqrt();
                let own = waves.col(nearest).iter();
                let to = next.waves.col_mut(k).iter_mut();
                to.zip(own).for_each(|(to, own)| *to = own * scale);
                next.energies[k] = energy;
            }
        }
        Ok(next)
    }

    /// `(z - H)^-1 source` with an outgoing wave, and the rate at which it empties.
    fn solve(&self, z: c64, source: &[c64]) -> Result<(Vec<c64>, f64), SiError> {
        let grid = self.grid;
        let front = self.energies.len();
        let slices = self.starts.len() - 1;
        let of = |i: usize| &source[self.starts[i]..self.starts[i + 1]];
        // Each slice from the next one: a matrix and, in the last column, a constant.
        let mut steps: Vec<Mat<c64>> = Vec::with_capacity(slices);
        let mut inverses: Vec<Mat<c64>> = Vec::with_capacity(slices);
        for i in 0..slices {
            let n = self.starts[i + 1] - self.starts[i];
            let inverse = self.inverse(i, z);
            // `12 (1 - T)^-1 - 10` of Numerov's formula, and its source.
            let mut matrix = Mat::from_fn(n, n, |a, b| match (a == b, inverse.ncols()) {
                (true, 1) => inverse[(a, 0)] * 12.0 - 10.0,
                (false, 1) => c64::new(0.0, 0.0),
                (true, _) => inverse[(a, b)] * 12.0 - 10.0,
                (false, _) => inverse[(a, b)] * 12.0,
            });
            let twice = -2.0 * grid.twelfth * self.square(i);
            let own: Vec<c64> = of(i).iter().map(|own| own * twice * 12.0).collect();
            let mut right = apply(&inverse, &own);
            if let Some(before) = steps.last() {
                let back = real_times(self.after(i - 1).transpose(), before.as_ref());
                for b in 0..n {
                    for a in 0..n {
                        matrix[(a, b)] -= back[(a, b)];
                    }
                }
                let constant = right.iter_mut().enumerate();
                constant.for_each(|(a, own)| *own += back[(a, n)]);
            }
            let next = (i + 1 < slices).then(|| self.after(i));
            let after = next.map_or(0, |next| next.ncols());
            let right = Mat::from_fn(n, after + 1, |a, b| match next {
                Some(next) if b < after => c64::new(next[(a, b)], 0.0),
                _ => right[a],
            });
            inverses.push(inverse);
            steps.push(solve(&matrix, right));
        }

        let mut wave = vec![c64::new(0.0, 0.0); source.len()];
        // Numerov's variable without the source, and with it at both sides of the line.
        let mut variable: Option<Vec<c64>> = None;
        let mut beside: Vec<Vec<c64>> = Vec::new();
        for i in (0..slices).rev() {
            let own = back(steps[i].as_ref(), variable.as_deref());
            let twice = 2.0 * grid.twelfth * self.square(i);
            let parts = own.iter().zip(of(i));
            let whole: Vec<c64> = parts.map(|(own, source)| own + source * twice).collect();
            let psi = apply(&inverses[i], &whole);
            wave[self.starts[i]..self.starts[i + 1]].copy_from_slice(&psi);
            if i == front || i + 1 == front {
                beside.push(whole);
            }
            variable = Some(own);
        }
        let [behind, before] = [&beside[0], &beside[1]];
        let behind = Mat::from_fn(behind.len(), 1, |a, _| behind[a]);
        let next = real_times(self.after(front - 1), behind.as_ref());
        let flux = before.iter().zip(next.col(0).iter());
        let flux: f64 = flux.map(|(own, next)| (own.conj() * next).im).sum();
        let inside = wave[..self.starts[front]].iter().map(|own| own.norm_sqr());
        let rate = flux / (grid.step * grid.step * inside.sum::<f64>());
        if !rate.is_finite() {
            return Err(no_rate("the flux of an outgoing wave is no number"));
        }
        Ok((wave, rate))
    }

    /// `(dz/du)^2` of the axis in slice `i`.
    fn square(&self, i: usize) -> c64 {
        match i.checked_sub(self.energies.len()) {
            None => c64::new(1.0, 0.0),
            Some(k) => self.grid.behind[k].square,
        }
    }

    /// `(1 - T)^-1` of Numerov's formula in slice `i`, in front of the line only its diagonal.
    fn inverse(&self, i: usize, z: c64) -> Mat<c64> {
        let twelfth = self.grid.twelfth;
        match i.checked_sub(self.energies.len()) {
            None => Mat::from_fn(self.energies[i].len(), 1, |k, _| {
                let weight = (z - self.energies[i][k]) * 2.0 * twelfth + 1.0;
                c64::new(1.0, 0.0) / weight
            }),
            Some(k) => {
                let own = self.grid.behind[k].weight(z, twelfth);
                let one = Mat::identity(own.nrows(), own.nrows());
                solve(&own, one)
            }
        }
    }

    /// Overlap of slice `i` with the next one.
    fn after(&self, i: usize) -> MatRef<'_, f64> {
        match self.to_next.get(i) {
            Some(own) => own.as_ref(),
            None => self.grid.of_product[i].as_ref(),
        }
    }
}

impl Start {
    /// The waves at `places` without the others.
    fn only(&self, places: Vec<usize>) -> Self {
        let is_level = |k: &usize| self.levels.contains(&places[*k]);
        Self {
            energies: places.iter().map(|k| self.energies[*k]).collect(),
            waves: Mat::from_fn(self.waves.nrows(), places.len(), |i, k| {
                self.waves[(i, places[k])]
            }),
            found: places.iter().map(|k| self.found[*k]).collect(),
            passes: places.iter().map(|k| self.passes[*k]).collect(),
            levels: (0..places.len()).filter(is_level).collect(),
            is_further: self.is_further,
        }
    }
}

impl Combined {
    /// At most `count` of the solutions `of` these, those with the largest part in the reactant, from
    /// their `shares` of its levels. A combination that solves nothing can have a large share too, but
    /// it is larger still.
    fn most_in(&self, shares: &Mat<c64>, mut of: Vec<usize>, count: usize) -> Vec<usize> {
        let within = |k: usize| {
            let own = shares.col(k).iter().map(|own| own.norm_sqr());
            own.sum::<f64>() / self.sizes[k]
        };
        of.sort_by(|a, b| within(*b).total_cmp(&within(*a)));
        of.truncate(count);
        of
    }

    /// Of the `others` the one that comes from each of the `shifts`. A pass makes the solution next to
    /// its shift larger than all others, so this is the combination with the nearest energy. A wave
    /// whose nearest one is among the `new` solutions has reached its end.
    fn nearest(
        &self,
        shifts: impl Iterator<Item = c64>,
        others: &[usize],
        new: impl Iterator<Item = usize>,
    ) -> Vec<usize> {
        let mut of: Vec<usize> = others.iter().copied().chain(new).collect();
        let nearest = shifts.filter_map(|shift| {
            let away = |k: &usize| (self.energies[*k] - shift).norm();
            let own = (0..of.len()).min_by(|a, b| away(&of[*a]).total_cmp(&away(&of[*b])))?;
            Some(of.swap_remove(own))
        });
        nearest.filter(|own| others.contains(own)).collect()
    }
}

impl Pass {
    /// `(psi|H|psi)` between the waves of the `start` and then those of this pass. It uses
    /// `H psi_k = z_k psi_k` among the first ones, and `H u_k = z_k u_k - psi_k`.
    fn energies(&self, start: &Start, overlaps: &Mat<c64>) -> Mat<c64> {
        let m = start.energies.len();
        let applied = |j: usize, k: usize| {
            let level = self.levels[k - m];
            start.energies[level] * overlaps[(j, k)] - overlaps[(j, level)] / self.sizes[k - m]
        };
        let n = overlaps.nrows();
        Mat::from_fn(n, n, |j, k| match (j < m, k < m) {
            (true, true) => (start.energies[j] + start.energies[k]) * overlaps[(j, k)] * 0.5,
            (true, false) => applied(j, k),
            (false, true) => applied(k, j),
            (false, false) => (applied(j, k) + applied(k, j)) * 0.5,
        })
    }

    /// For each solution the wave that it mostly is, with the energy and the level of this wave. A wave
    /// that has used up its passes before it was a solution has none.
    fn levels_of(
        &self,
        start: &Start,
        overlaps: &Mat<c64>,
        likeness: &Mat<f64>,
    ) -> Vec<Option<(usize, (c64, Decaying))>> {
        let is_wave = |j: usize| match start.found.get(j) {
            Some(before) => before.is_some() && !self.levels.contains(&j),
            None => true,
        };
        let waves = mostly(likeness, is_wave).into_iter();
        let level = |j: usize| (j, self.found(start, overlaps, j));
        waves.map(|wave| wave.map(level)).collect()
    }

    /// The energy and the level of the wave `j`, which is one of this pass or was done before.
    fn found(&self, start: &Start, overlaps: &Mat<c64>, j: usize) -> (c64, Decaying) {
        let m = start.energies.len();
        if let Some(done) = start.found.get(j).copied().flatten() {
            return (start.energies[j], done);
        }
        let (own, level) = (j - m, self.levels[j - m]);
        let moved = overlaps[(j, level)] / overlaps[(j, j)] / self.sizes[own];
        let energy = start.energies[level] - moved;
        let rate = self.rates[own];
        let before = start.found[level].map(|own| own.rate);
        let level = Decaying {
            energy: energy.re,
            rate,
            change: (rate - before.unwrap_or(0.0)).abs(),
            apart: (rate + 2.0 * energy.im).abs(),
            share: 1.0,
            mixed: 1.0,
            is_lost: false,
        };
        (energy, level)
    }
}

/// What a level that was lost can add to the rate, and all of it is error. The level has the energy
/// `bare` without the coupling and the shares of the `parts` in the solutions that are known. The last
/// entry is the part that is in no known solution.
///
/// The squared shares of a level sum up to one over all solutions, so the part of it in a known one
/// has the energy and the rate of this one. The rest empties at most in each of the `crossings`.
/// With the coupling `V` the level `phi` has `(H - bare) phi = V phi`. This has the size `coupling`, so
/// `H` has a level at most that far from `bare`, and the rest counts at the lowest one that is possible.
/// Two equal levels of both states do move by all of it. This is no proof, as a small part of the
/// rest can still be in a lower solution.
fn lost_level(
    bare: f64,
    coupling: f64,
    crossings: f64,
    parts: impl Iterator<Item = (c64, Decaying)>,
) -> Vec<Decaying> {
    let mut rest = c64::new(1.0, 0.0);
    let mut all = Vec::new();
    for (share, own) in parts {
        let part = share * share;
        rest -= part;
        let own = own.at_most(crossings);
        all.push(Decaying {
            change: own.rate.abs(),
            share: part.norm(),
            mixed: part.norm(),
            is_lost: true,
            ..own
        });
    }
    all.push(Decaying {
        share: rest.norm(),
        mixed: rest.norm(),
        is_lost: true,
        ..Decaying::of_one_crossing(bare - coupling, crossings)
    });
    all
}

/// Those of the solutions `known` that are levels of the reactant, from their `shares` of the ones
/// without the coupling. Of several solutions that share one level, the one with most of it counts.
///
/// The squared shares of a level sum up to one over all solutions. What the known ones leave of it is
/// the most that an unknown one can have. A known solution with less than that may be one of the
/// product, and the level is not found.
fn of_the_reactant(shares: &Mat<c64>, known: &[usize]) -> Vec<usize> {
    let squares = |own: &[c64]| own.iter().map(|own| own.norm_sqr()).sum::<f64>();
    let product = |a: &[c64], b: &[c64]| -> c64 {
        let parts = a.iter().zip(b);
        parts.map(|(a, b)| a.conj() * b).sum()
    };
    let all: Vec<Vec<c64>> = (known.iter())
        .map(|k| shares.col(*k).iter().copied().collect())
        .collect();
    let left_of = |level: &[c64]| {
        let parts = all.iter().map(|own| {
            let other: c64 = own.iter().zip(level).map(|(own, level)| own * level).sum();
            product(level, own) * other
        });
        (squares(level) - parts.sum::<c64>()).norm() / squares(level)
    };
    let mut left: Vec<(usize, Vec<c64>)> = known.iter().copied().zip(all.clone()).collect();
    let mut levels = Vec::new();
    while let Some(most) = (0..left.len()).max_by(|a, b| {
        let [a, b] = [a, b].map(|own| squares(&left[*own].1));
        a.total_cmp(&b)
    }) {
        let (level, counted) = left.swap_remove(most);
        let size = squares(&counted);
        // Also where the size is no number.
        let is_found = size > NOTHING_NEW && size >= left_of(&counted);
        if !is_found || levels.len() == shares.nrows() {
            continue;
        }
        for (_, other) in &mut left {
            let common = product(&counted, other) / size;
            (other.iter_mut().zip(&counted)).for_each(|(other, own)| *other -= common * own);
        }
        levels.push(level);
    }
    levels
}

/// The solutions among the `waves` with these `overlaps` and `(psi|H|psi)`.
fn combine(
    waves: &Mat<c64>,
    overlaps: &Mat<c64>,
    energies: &Mat<c64>,
) -> Result<Combined, SiError> {
    let failed = || no_rate("the levels with the coupling were not found");
    let sizes = waves.adjoint() * waves;
    let n = sizes.nrows();
    let scale: Vec<f64> = (0..n).map(|k| 1.0 / sizes[(k, k)].re.sqrt()).collect();
    let sizes = Mat::from_fn(n, n, |j, k| sizes[(j, k)] * scale[j] * scale[k]);
    let parts = sizes
        .self_adjoint_eigen(Side::Lower)
        .map_err(|_| failed())?;
    let (squares, vectors) = (parts.S().column_vector(), parts.U());
    let is_old = |k: &usize| squares[*k].re < NOTHING_NEW;
    let first = (0..n).filter(is_old).count();
    let independent = Mat::from_fn(n, n - first, |j, k| {
        vectors[(j, k + first)] * scale[j] / squares[k + first].re.sqrt()
    });
    let within = |own: &Mat<c64>| independent.transpose() * (own * &independent);
    let overlaps = within(overlaps);
    let found = solve(&overlaps, within(energies))
        .eigen()
        .map_err(|_| failed())?;
    let mut parts = &independent * found.U();
    for k in 0..parts.ncols() {
        let own = found.U().col(k);
        let scale = c64::new(1.0, 0.0) / (own.transpose() * (&overlaps * own)).sqrt();
        parts.col_mut(k).iter_mut().for_each(|own| *own *= scale);
    }
    let across = waves.adjoint() * (waves * &parts);
    let size = |k: usize| {
        let own = parts.col(k).iter().zip(across.col(k).iter());
        own.map(|(part, own)| (part.conj() * own).re).sum::<f64>()
    };
    let sizes: Vec<f64> = (0..parts.ncols()).map(size).collect();
    let likeness = Mat::from_fn(n, parts.ncols(), |j, k| {
        across[(j, k)].norm_sqr() * scale[j].powi(2) / sizes[k]
    });
    Ok(Combined {
        energies: found.S().column_vector().iter().copied().collect(),
        parts,
        sizes,
        likeness,
    })
}

/// For each solution the wave that it mostly is, of those that count. No wave is taken twice.
fn mostly(likeness: &Mat<f64>, is_wave: impl Fn(usize) -> bool) -> Vec<Option<usize>> {
    let mut wave_of = vec![None; likeness.ncols()];
    for j in (0..likeness.nrows()).filter(|j| is_wave(*j)) {
        let alike = |k: &usize| likeness[(j, *k)];
        let most = (0..likeness.ncols()).max_by(|a, b| alike(a).total_cmp(&alike(b)));
        let Some(most) = most.filter(|k| alike(k) > 0.5) else {
            continue;
        };
        if wave_of[most].is_none_or(|own: usize| likeness[(own, most)] < alike(&most)) {
            wave_of[most] = Some(j);
        }
    }
    wave_of
}

/// A matrix or, from one column, a diagonal times a vector.
fn apply(matrix: &Mat<c64>, vector: &[c64]) -> Vec<c64> {
    if matrix.ncols() == 1 {
        let diagonal = matrix.col(0).iter();
        return diagonal.zip(vector).map(|(a, b)| a * b).collect();
    }
    let mut product = vec![c64::new(0.0, 0.0); vector.len()];
    for (k, own) in vector.iter().enumerate() {
        let column = matrix.col(k).iter();
        (product.iter_mut().zip(column)).for_each(|(sum, entry)| *sum += entry * own);
    }
    product
}

/// Crossings in a unit of time of the slowest vibration of the reactant.
pub(super) fn crossings(frequencies: &[f64]) -> f64 {
    frequencies.iter().copied().fold(f64::INFINITY, f64::min) / (2.0 * PI)
}

impl Grid {
    /// The energies and the vibrations of both states in slice `i`, those of the product first.
    fn together(&self, i: usize, factor: f64) -> Result<(Vec<f64>, Mat<f64>), SiError> {
        let (product, reactant) = (&self.product[i], &self.reactant[i]);
        let first = product.len();
        let n = first + reactant.len();
        let matrix = Mat::from_fn(n, n, |a, b| match (a < first, b < first) {
            (true, true) if a == b => product.energies[a],
            (false, false) if a == b => reactant.energies[a - first],
            (true, false) => factor * self.couplings[i][(a, b - first)],
            (false, true) => factor * self.couplings[i][(b, a - first)],
            _ => 0.0,
        });
        let found = matrix
            .self_adjoint_eigen(Side::Lower)
            .map_err(|_| no_rate("the vibrations of a slice were not found"))?;
        let energies = found.S().column_vector().iter().copied().collect();
        Ok((energies, found.U().to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Waves, ALL_ORDERS};
    use super::*;
    use crate::diabatic_states::Polynomial;
    use crate::golden_workflow::any_coupling::JoinedRecord;

    fn rate(levels: [Vec<[f64; 2]>; 3]) -> WaveRate {
        let runs = levels.map(|levels| {
            let level = |[rate, change]: [f64; 2]| Decaying {
                energy: 0.0,
                rate,
                change,
                apart: 0.0,
                share: 1.0,
                mixed: 1.0,
                is_lost: false,
            };
            Found {
                levels: levels.into_iter().map(level).collect(),
                lost: Vec::new(),
            }
        });
        let orders = AllOrders {
            runs,
            hottest: 1.0,
            crossings: 0.1,
        };
        orders.rate(1.0)
    }

    /// The sum over the levels and the particles that cross once in a vibration have two rates, and the
    /// error holds both.
    #[test]
    fn a_wide_level_has_both_rates_in_its_error() {
        let wide = rate([(); 3].map(|()| vec![[0.05, 0.0]]));
        assert!((wide.log - 0.05_f64.ln()).abs() < 1e-12);
        let once = 0.1 * (1.0 - (-0.5_f64).exp());
        assert!((wide.once - (0.05 / once).ln()).abs() < 1e-12);
        assert!(wide.log_error() >= wide.once);
    }

    /// A level that one run has lost is in the error with the most that it can have.
    #[test]
    fn a_level_that_was_not_found_is_all_error() {
        let known = vec![[0.02, 0.0]];
        let lost = vec![[0.02, 0.0], [0.1, 0.1]];
        let rate = rate([known.clone(), known, lost]);
        let away = (0.06_f64 / 0.02).ln();
        assert!(rate.log_error() > away && rate.passes > 0.8, "{rate:?}");
    }

    /// A row names the run that has lost most levels.
    #[test]
    fn levels_that_were_not_found_are_named_with_the_reason() {
        let of = |lost: [&[f64]; 3]| {
            LevelsNotFound::new(&lost.map(|lost| Found {
                levels: Vec::new(),
                lost: lost.to_vec(),
            }))
        };
        assert_eq!(of([&[], &[], &[]]), None);
        let most = of([&[0.2, 0.7], &[0.9], &[]]).unwrap();
        assert_eq!((most.count, most.largest_part), (2, 0.7));
        assert!(most.reason.contains(&format!(" {MOST_PASSES} passes")));
    }

    /// Each further level gives all passes again. One that is found for the second time does not, so the
    /// run ends also when the searches lose levels and find them again.
    #[test]
    fn only_a_further_level_gives_the_passes_again() {
        let (each, levels) = (MOST_PASSES, 5);
        let mut passes = Passes::new(each, levels);
        let mut used_by = |found: &[usize]| {
            let mut used = 0;
            for levels in found.iter().cycle() {
                let mut waves = vec![0, 1, 2];
                passes.take(&mut waves);
                if waves.is_empty() {
                    break;
                }
                used += waves.len();
                passes.have_found(*levels);
            }
            used
        };
        assert_eq!(used_by(&[2, 1, 2, 0]), 3 + each * levels);
        let mut passes = Passes::new(each, levels);
        let mut used = 0;
        for found in 1..=levels {
            used += passes.left;
            passes.take(&mut vec![0; passes.left]);
            passes.have_found(found);
        }
        used += passes.left;
        assert_eq!(used, each * levels * (levels + 1));
    }

    /// A polynomial of two coordinates from its coefficients and their powers.
    fn surface(terms: &[(f64, [i32; 2])]) -> Polynomial {
        let own = terms.iter().map(|(own, [x, y])| {
            let powers = [(0, *x), (1, *y)].into_iter().filter(|own| own.1 > 0);
            (*own, powers.collect::<Vec<_>>())
        });
        Polynomial::of_terms(&own.collect::<Vec<_>>())
    }

    /// Some of the 30 levels are broad, and narrow ones of the product lie between them. Another rounding
    /// of the levels without the coupling finds the same ones, in each of the three runs.
    #[test]
    fn the_rounding_does_not_decide_which_levels_are_found() {
        let frequency = 0.005;
        let mass: f64 = 1_822.888_486;
        // The coordinates are in units of `1 / sqrt(mass frequency)`, and the energies in `frequency`.
        let scaled = |terms: &[(f64, [i32; 2])]| {
            let scale = |power: i32| frequency * (mass * frequency).sqrt().powi(power);
            let own = terms
                .iter()
                .map(|(own, [x, y])| (own * scale(x + y), [*x, *y]));
            surface(&own.collect::<Vec<_>>())
        };
        let waves = Waves {
            reactant: &scaled(&[(0.5, [2, 0]), (4.5, [0, 2])]),
            product: &scaled(&[(22.0, [0, 0]), (-3.5, [1, 0]), (4.5, [0, 2])]),
            coupling: &scaled(&[(2.5, [0, 0]), (3.66, [0, 2])]),
            masses: &[mass; 2],
            minimum: &[0.0, 0.0],
            frequencies: &[frequency, 3.0 * frequency],
            others: Vec::new(),
        };
        let way = waves.way_out().unwrap();
        let (beta, crossings) = (2.4825 / frequency, crossings(waves.frequencies));
        let runs = waves.three_runs(&way, beta, ALL_ORDERS, |grid, levels| {
            let mut logs = Vec::new();
            for rounding in [0.0, 1e-13] {
                let mut both = Both::new(grid, levels, 1.0, crossings)?;
                for k in 0..both.levels.ncols() {
                    let own = both.levels.col_mut(k).iter_mut().enumerate();
                    own.for_each(|(i, own)| *own *= 1.0 + rounding * (i % 7) as f64);
                }
                let found = both.decaying()?;
                assert_eq!((both.bare.len(), found.lost.len()), (30, 0));
                logs.push(mean(&found.levels, beta, 0.0).0);
            }
            assert!((logs[1] - logs[0]).abs() < 1e-5, "{logs:?}");
            Ok(())
        });
        runs.unwrap();
    }

    /// Between levels of the product the search does not find all levels with the passes that it has
    /// here. It ends, says so, and the error has what the lost levels can add.
    #[test]
    fn a_search_that_finds_no_further_level_ends_with_the_reason() {
        let masses = [4.433_784_541_059_452, 1.343_805_460_748_359_6].map(|own| own * 1822.888486);
        let [x2, x4, y2, xy] = [0.265_179_546, 0.016_626_852, 0.030_133_576, 0.064_220_191];
        let reactant = surface(&[(x2, [2, 0]), (x4, [4, 0]), (y2, [0, 2]), (xy, [1, 1])]);
        let product = surface(&[
            (0.035_626_930, [0, 0]),
            (-0.105_761_541, [1, 0]),
            (0.050_930_738, [2, 0]),
            (-0.006_510_247, [3, 0]),
            (y2, [0, 2]),
            (0.010_969_239, [1, 1]),
            (-0.005_353_713, [0, 1]),
            (0.002_965_589, [2, 2]),
        ]);
        let coupling = surface(&[(0.005_344_944, [0, 0])]);
        let (along, across) = (2.0 * x2 / masses[0], 2.0 * y2 / masses[1]);
        let (middle, half) = (0.5 * (along + across), 0.5 * (along - across));
        let split = f64::hypot(half, xy / (masses[0] * masses[1]).sqrt());
        let frequencies = [middle - split, middle + split].map(f64::sqrt);
        let waves = Waves {
            reactant: &reactant,
            product: &product,
            coupling: &coupling,
            masses: &masses,
            minimum: &[0.0, 0.0],
            frequencies: &frequencies,
            others: Vec::new(),
        };
        let way = waves.way_out().unwrap();
        let (beta, crossings) = (1.0 / (200.0 * 3.166_811_563e-6), crossings(&frequencies));
        let runs = waves.three_runs(&way, beta, ALL_ORDERS, |grid, levels| {
            let both = Both::new(grid, levels, 1.0, crossings)?;
            let mut passes = Passes::new(1, both.bare.len());
            let found = both.search(&mut passes)?;
            assert_eq!(passes.left, 0);
            assert!(passes.most < both.bare.len() && !found.lost.is_empty());
            Ok(found)
        });
        let orders = AllOrders {
            runs: runs.unwrap(),
            hottest: beta,
            crossings,
        };
        let rate = orders.rate(beta);
        assert_eq!(rate.not_found.unwrap().reason, LevelsNotFound::RAN_OUT);
        // The rate with all levels, from the separate program.
        let away = rate.log - (18.398 + 2.418_884_326_509e-17_f64.ln());
        assert!(away.abs() < rate.log_error(), "{away} {rate:?}");

        // The warning names them, in a row with this rate and in one that keeps its own rate.
        for (step, method) in [(0.0, Some("outgoing-waves")), (10.0, Some("joined"))] {
            let small = WaveRate {
                passes: 0.1,
                step,
                ..rate
            };
            let own = (small.log + ln_certified(beta)) / std::f64::consts::LN_10;
            let mut row = JoinedRecord {
                temperature_k: 200.0,
                status: "ok",
                rate_method: Some("joined"),
                log10_reduced_rate: Some(own),
                log10_error: Some(0.4),
                ..JoinedRecord::default()
            };
            row.take_all_orders(&Ok(small));
            assert_eq!((row.status, row.rate_method), ("ok", method));
            let warning = row.warning.unwrap();
            assert!(warning.contains("were not found"), "{warning}");
        }
    }

    /// The first wave has used up its passes and is no solution, but one of the combinations is mostly
    /// this wave. It has no level, and the wave of this pass has one.
    #[test]
    fn a_wave_without_a_pass_left_has_no_level() {
        let one = |j: usize, k: usize| f64::from(u8::from(j == k));
        let start = Start {
            energies: vec![c64::new(0.01, 0.0), c64::new(0.02, 0.0)],
            waves: Mat::zeros(3, 2),
            found: vec![None; 2],
            passes: vec![MOST_PASSES, 1],
            levels: Vec::new(),
            is_further: false,
        };
        let pass = Pass {
            levels: vec![1],
            sizes: vec![1e3],
            rates: vec![1e-4],
        };
        let overlaps = Mat::from_fn(3, 3, |j, k| c64::new(one(j, k), 0.0));
        let likeness = Mat::from_fn(3, 2, |j, k| one(j, 2 * k));
        let levels = pass.levels_of(&start, &overlaps, &likeness);
        assert!(levels[0].is_none());
        let (wave, (energy, level)) = levels[1].unwrap();
        assert_eq!((wave, energy.re, level.rate), (2, 0.02, 1e-4));
    }

    /// A level in two solutions with equal parts counts with the rate of one, and the error holds the
    /// mean of both. A solution that has hardly anything of the level changes nothing.
    #[test]
    fn a_level_in_two_solutions_has_both_rates_in_its_error() {
        let level = |rate: f64, share: f64, mixed: f64| Decaying {
            share,
            mixed,
            ..Decaying::of_one_crossing(0.0, rate)
        };
        let equal = [level(0.01, 1.0, 0.5), level(0.03, 0.0, 0.5)];
        assert!((between(&equal, 1.0) - 2.0_f64.ln()).abs() < 1e-12);
        let alone = [level(0.01, 1.0, 1.0 - 1e-9), level(0.03, 0.0, 1e-9)];
        assert!(between(&alone, 1.0) < 1e-8);
    }

    fn levels_in(shares: [[c64; 4]; 2]) -> Vec<usize> {
        of_the_reactant(&Mat::from_fn(2, 4, |n, k| shares[n][k]), &[0, 1, 2, 3])
    }

    /// The first solution is a level, the next two share one, and the last one is of the product.
    #[test]
    fn a_level_counts_once_and_one_of_the_product_does_not() {
        let [whole, half] = [c64::new(0.95, 0.0), c64::new(0.7, 0.0)];
        let [small, none] = [c64::new(0.1, 0.0), c64::new(0.0, 0.0)];
        let other_half = c64::new(0.67, 0.1);
        let shares = [
            [whole, small, small * 0.5, small],
            [none, half, other_half, small * 2.0],
        ];
        assert_eq!(levels_in(shares), [0, 1]);
    }

    /// The second level is in a solution that is not known, as the known ones have little of it. In
    /// five equal parts, of which one is not known, it is a level.
    #[test]
    fn a_solution_of_the_product_does_not_stand_for_a_level_that_was_not_found() {
        let [whole, small, none] = [0.99, 0.2, 0.0].map(|own| c64::new(own, 0.0));
        let part = c64::new(0.2_f64.sqrt(), 0.0);
        let lost = [[whole, none, none, none], [none, small, small, small]];
        assert_eq!(levels_in(lost), [0]);
        let split = [[none; 4], [part, part, part, part * 1.01]];
        assert_eq!(levels_in(split), [3]);
    }

    /// Two levels of the reactant and one of the product that repel each other, by all of the coupling
    /// where they are equal. Whichever solution is lost, the error holds the rate with all of them.
    #[test]
    fn the_error_holds_the_rate_with_the_level_that_was_lost() {
        let (bare, width, crossings) = ([0.01, 0.02], 1e-4, 1e-3);
        let of_product = [
            (0.02, 0.005),
            (0.021, 0.005),
            (0.019, 0.001),
            (0.03, 0.01),
            (0.001, 1e-4),
        ];
        for (product, coupling) in of_product {
            let half = 0.5 * (product - bare[1]);
            let turn = 0.5 * f64::atan2(coupling, half);
            let level = |energy: f64, in_product: f64| Decaying {
                energy,
                rate: width * in_product * in_product,
                change: 0.0,
                apart: 0.0,
                share: 1.0,
                mixed: 1.0,
                is_lost: false,
            };
            let middle = bare[1] + half;
            let split = f64::hypot(half, coupling);
            let solutions = [
                (turn.cos(), level(middle - split, turn.sin())),
                (turn.sin(), level(middle + split, turn.cos())),
            ];
            let first = level(bare[0], 1e-3);
            // The one with most of the level is the reactant's. Both can be where they have it in half.
            let most = solutions.iter().filter(|(share, _)| share * share > 0.49);
            let exact: Vec<[Decaying; 2]> = most.map(|(_, own)| [first, *own]).collect();
            let lowest = bare[1] - coupling - 1e-15;
            assert!(exact.iter().all(|own| own[1].energy >= lowest));
            for beta in [300.0, 1000.0, 3000.0] {
                for known in [&solutions[..0], &solutions[..1], &solutions[1..]] {
                    let parts = (known.iter()).map(|(share, own)| (c64::new(*share, 0.0), *own));
                    let lost = lost_level(bare[1], coupling, crossings, parts);
                    let run = [vec![first], lost].concat();
                    let away = mean(&run, beta, 0.0).0;
                    let error = not_known(&run, beta);
                    for exact in exact.iter().map(|own| mean(own, beta, 0.0).0) {
                        assert!((away - exact).abs() <= error, "{product} {beta} {exact}");
                    }
                }
            }
        }
    }

    /// The first solution is the first wave, and a combination that solves nothing is like none.
    #[test]
    fn a_solution_is_the_wave_that_it_mostly_is() {
        let likeness = [[1.0, 0.4, 0.2], [0.1, 0.3, 0.9], [0.7, 0.4, 0.95]];
        let likeness = Mat::from_fn(3, 3, |j, k| likeness[j][k]);
        assert_eq!(mostly(&likeness, |_| true), [Some(0), None, Some(2)]);
        assert_eq!(mostly(&likeness, |j| j < 2), [Some(0), None, Some(1)]);
    }
}
