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
//! A level that empties within one vibration is none any more. It counts with one crossing in a
//! vibration, and all of that is in the error.

use std::f64::consts::PI;

use faer::{c64, Mat, MatRef, Side};
use rayon::prelude::*;
use rgsafemath_core::{blue_norm2, exp_certified, expm1_certified, ln_certified};

use super::{
    back, no_rate, real_times, solve, Grid, ReactantLevels, SiError, Slice, WaveRate, Widths,
    FINER, LAST,
};

/// Passes after which the change of a level goes into the error as it is.
const MOST_PASSES: usize = 8;
/// Change of a rate in a pass, over the rate, after which its level is done. A solution of the
/// equations has its rate to this part of the largest one that a level can have.
const DONE: f64 = 1e-4;
/// Square of the part of a wave that the others do not have, below which it adds nothing to them.
const NOTHING_NEW: f64 = 1e-10;
/// Least part of a level of the reactant in a solution that counts as one. Two solutions that share a
/// level have a half of it each, less what a strong coupling puts into the product.
const LEAST_PART: f64 = 0.25;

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
}

impl Decaying {
    fn is_done(&self) -> bool {
        self.change <= DONE * self.rate.abs()
    }
}

/// The levels with one coupling from the three runs, which hold for all temperatures up to the
/// hottest.
#[derive(Clone, Debug)]
pub(in crate::golden_workflow) struct AllOrders {
    pub(super) runs: [Vec<Decaying>; 3],
    pub(super) hottest: f64,
    /// Crossings of a vibration in a unit of time.
    pub(super) crossings: f64,
}

impl AllOrders {
    pub fn rate(&self, beta: f64) -> WaveRate {
        let logs = self.runs.each_ref().map(|run| {
            let widths = Widths {
                levels: run.iter().map(|own| own.energy).collect(),
                rates: run.iter().map(|own| own.rate).collect(),
                next_orders: Vec::new(),
            };
            widths.rate(beta, LAST / self.hottest)
        });
        let [main, step, end] = logs;
        let change = (step.0 - main.0) / (1.0 - FINER.powi(-4));
        let largest = |of: &dyn Fn(&[Decaying]) -> f64| {
            let runs = self.runs.iter().map(|run| of(run));
            // `f64::max` would drop what is no number.
            runs.fold(0.0, |most, own| if own <= most { most } else { own })
        };
        WaveRate {
            log: main.0 + change,
            step: change.abs(),
            end: (end.0 - main.0).abs(),
            top: main.1,
            next_order: 0.0,
            passes: largest(&|run| part(run, beta, |own| own.change)),
            once: largest(&|run| -ln_certified(1.0 - part(run, beta, |own| self.again(own)))),
        }
    }

    /// The part of the rate of a level that has left within a vibration and is counted again in the
    /// same one.
    fn again(&self, level: &Decaying) -> f64 {
        let empties = level.rate / self.crossings;
        level.rate + self.crossings * expm1_certified(-empties)
    }
}

/// `of` the levels over their rate, in the thermal mean.
fn part(run: &[Decaying], beta: f64, of: impl Fn(&Decaying) -> f64) -> f64 {
    let weight = |own: &Decaying| exp_certified(-beta * (own.energy - run[0].energy));
    let sum: f64 = run.iter().map(|own| weight(own) * of(own)).sum();
    sum / run.iter().map(|own| weight(own) * own.rate).sum::<f64>()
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
    /// Crossings of a vibration in a unit of time.
    crossings: f64,
}

/// What a pass starts from, with a column of `waves` for each level.
struct Start {
    energies: Vec<c64>,
    waves: Mat<c64>,
    found: Vec<Option<Decaying>>,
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
        let parts: Vec<Mat<f64>> = (within.clone().into_par_iter())
            .map(|i| of_reactant(i).transpose() * grid.on_slice(i, levels))
            .collect();
        let mut waves = Mat::zeros(starts[starts.len() - 1], levels.energies.len());
        for (i, part) in within.zip(&parts) {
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
            crossings,
        })
    }

    /// As many levels as the reactant has without the coupling, by their energy.
    pub fn decaying(&self) -> Result<Vec<Decaying>, SiError> {
        let mut start = Start {
            energies: self.bare.iter().map(|own| c64::new(*own, 0.0)).collect(),
            waves: self.levels.clone(),
            found: vec![None; self.bare.len()],
        };
        for _ in 0..MOST_PASSES {
            let is_left = |k: &usize| !start.found[*k].is_some_and(|own| own.is_done());
            let left: Vec<usize> = (0..self.bare.len()).filter(is_left).collect();
            let is_level = |k: &usize| self.is_level(start.energies[*k]);
            let is_new = start.found.iter().all(Option::is_none);
            if !is_new && !left.iter().any(is_level) {
                break;
            }
            let solved: Vec<(Vec<c64>, f64)> = (left.par_iter())
                .map(|k| {
                    let source: Vec<c64> = start.waves.col(*k).iter().copied().collect();
                    self.solve(start.energies[*k], &source)
                })
                .collect::<Result<_, _>>()?;
            start = self.next(&start, left, &solved)?;
        }
        let mut levels = self.with_dissolved(&start);
        levels.sort_by(|a, b| a.energy.total_cmp(&b.energy));
        Ok(levels)
    }

    /// Whether it lives longer than a vibration.
    fn is_level(&self, energy: c64) -> bool {
        -2.0 * energy.im < self.crossings
    }

    fn is_solution(&self, own: &Decaying) -> bool {
        own.apart <= DONE * self.crossings
    }

    /// The levels that were found, and for the others those of the reactant without the coupling that
    /// are least in them. What is still no solution after all passes is no level.
    fn with_dissolved(&self, start: &Start) -> Vec<Decaying> {
        let is_found = |k: &usize| {
            let is_solution = start.found[*k].is_some_and(|own| self.is_solution(&own));
            self.is_level(start.energies[*k]) && is_solution
        };
        let shares = self.products(&self.levels, &start.waves);
        let found = of_the_reactant(&shares, (0..self.bare.len()).filter(is_found).collect());
        let mut pairs: Vec<(f64, usize, usize)> = (found.iter())
            .flat_map(|k| (0..self.bare.len()).map(move |n| (n, *k)))
            .map(|(n, k)| (shares[(n, k)].norm(), n, k))
            .collect();
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut is_there = vec![false; self.bare.len()];
        let mut is_used = vec![false; self.bare.len()];
        for (_, n, k) in pairs {
            if !is_there[n] && !is_used[k] {
                (is_there[n], is_used[k]) = (true, true);
            }
        }
        let dissolved = self.bare.iter().zip(&is_there);
        let dissolved = dissolved.filter(|(_, is_there)| !**is_there);
        let dissolved = dissolved.map(|(energy, _)| Decaying {
            energy: *energy,
            rate: self.crossings,
            change: self.crossings,
            apart: 0.0,
        });
        let found = found.iter().filter_map(|k| start.found[*k]);
        found.chain(dissolved).collect()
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
        let m = self.bare.len();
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
        let is_wave = |j: usize| j >= m || !pass.levels.contains(&j);
        let wave_of = mostly(&combined.likeness, is_wave);
        let found = |k: usize| wave_of[k].map(|j| (j, pass.found(start, &overlaps, j)));
        let is_level = |k: &usize| self.is_level(combined.energies[*k]);
        let is_known = |k: &usize| {
            is_level(k) && found(*k).is_some_and(|(_, (_, own))| self.is_solution(&own))
        };
        // A level that was found keeps its place, and one that shares it with a level of the product
        // takes no second one. The other places are for what is most in the reactant for its size. A
        // combination that solves nothing can have a large share too, but it is larger still.
        let all = 0..combined.energies.len();
        let mut kept = of_the_reactant(&shares, all.clone().filter(is_known).collect());
        let within = |k: usize| {
            let own = shares.col(k).iter().map(|own| own.norm_sqr());
            own.sum::<f64>() / combined.sizes[k]
        };
        let mut others: Vec<(bool, f64, usize)> = all
            .filter(|k| !kept.contains(k))
            .map(|k| (is_level(&k), within(k), k))
            .collect();
        others.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.total_cmp(&a.1)));
        let left = m.saturating_sub(kept.len());
        kept.extend(others.iter().take(left).map(|own| own.2));
        if kept.len() < m {
            return Err(no_rate("the levels with the coupling are not independent"));
        }
        let parts = Mat::from_fn(waves.ncols(), m, |j, k| combined.parts[(j, kept[k])]);
        let mut next = Start {
            energies: kept.iter().map(|k| combined.energies[*k]).collect(),
            waves: &waves * &parts,
            found: vec![None; m],
        };
        for (k, own) in kept.iter().enumerate() {
            let Some((nearest, (energy, found))) = found(*own) else {
                continue;
            };
            next.found[k] = Some(found);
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
        };
        (energy, level)
    }
}

/// Those of the solutions `found` that are levels of the reactant, from their `shares` of the ones
/// without the coupling. A level of a well in the product has almost no share. Of two solutions that
/// share one level, the one with more of it counts.
fn of_the_reactant(shares: &Mat<c64>, found: Vec<usize>) -> Vec<usize> {
    let squares = |own: &[c64]| own.iter().map(|own| own.norm_sqr()).sum::<f64>();
    let mut left: Vec<(usize, Vec<c64>)> = (found.into_iter())
        .map(|k| (k, shares.col(k).iter().copied().collect()))
        .collect();
    let mut levels = Vec::new();
    loop {
        let most = (0..left.len()).max_by(|a, b| {
            let [a, b] = [a, b].map(|own| squares(&left[*own].1));
            a.total_cmp(&b)
        });
        let Some(most) = most.filter(|own| squares(&left[*own].1) >= LEAST_PART) else {
            return levels;
        };
        let (level, counted) = left.swap_remove(most);
        let size = squares(&counted);
        for (_, other) in &mut left {
            let common: c64 = (counted.iter().zip(&*other))
                .map(|(own, other)| own.conj() * other)
                .sum();
            let common = common / size;
            (other.iter_mut().zip(&counted)).for_each(|(other, own)| *other -= common * own);
        }
        levels.push(level);
    }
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
    use super::*;

    fn rate(levels: [Vec<[f64; 2]>; 3]) -> WaveRate {
        let runs = levels.map(|levels| {
            let level = |[rate, change]: [f64; 2]| Decaying {
                energy: 0.0,
                rate,
                change,
                apart: 0.0,
            };
            levels.into_iter().map(level).collect()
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
    /// The first solution is a level, the next two share one, and the last one is of the product.
    #[test]
    fn a_level_counts_once_and_one_of_the_product_does_not() {
        let [whole, half] = [c64::new(0.95, 0.0), c64::new(0.7, 0.0)];
        let shares = [
            [
                whole,
                c64::new(0.1, 0.0),
                c64::new(0.0, 0.1),
                c64::new(0.1, 0.0),
            ],
            [
                c64::new(0.0, 0.0),
                half,
                half * c64::new(0.0, 0.9),
                c64::new(0.0, 0.2),
            ],
        ];
        let shares = Mat::from_fn(2, 4, |n, k| shares[n][k]);
        assert_eq!(of_the_reactant(&shares, vec![0, 1, 2, 3]), [0, 1]);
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
