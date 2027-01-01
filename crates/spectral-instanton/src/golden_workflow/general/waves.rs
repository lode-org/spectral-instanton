//! The correlation function of two states from waves on a grid in one or two directions.
//!
//! `C(s + i t)` is a sum over the levels of the reactant. The wave of a level moves on the
//! product for half of the complex time, and its square is the share of this level. The levels
//! come from a small grid at the reactant. The waves need the shorter steps of the product, since
//! they move fast where it has fallen far.

use std::f64::consts::PI;
use std::sync::Arc;

use faer::{c64, Mat, Side};
use rayon::prelude::*;
use rustfft::{Fft, FftPlanner};

use super::quadratic::failed;
use crate::error::SiError;

/// Most points of the grid for the levels of the reactant.
const MOST_OWN: usize = 1400;
/// Step of that grid over the longest one that holds its waves.
const OWN_SPACING: f64 = 0.62;
/// Most points of the grid of the waves.
const MOST_POINTS: f64 = 4e5;
/// Energies of the product farther below the crossing than this are left out in imaginary time,
/// over `1 / s`, and those farther above it than twice of this at all times. A lower cut above
/// makes a plateau on which waves stay, as if the molecule came back.
const FAR: f64 = 14.0;
/// Share of the function in the levels of the reactant that are left out.
const LEFT_OUT: f64 = 0.02;
/// The levels of the small grid run in imaginary time on the fine one for this part of the
/// thermal time, which gives them their tails.
const SMOOTHED: f64 = 0.1;
/// Share of the integral that may be open when the waves are stopped.
const OPEN: f64 = 0.01;

/// Energies of both states at all pairs of two coordinates, the second one first.
type Energies<'a> = dyn Fn(&[f64], &[f64]) -> [Vec<f64>; 2] + 'a;

/// Energies of both states on a region, with what the grid needs to know of it.
pub(super) struct Region<'a> {
    pub energies: &'a Energies<'a>,
    /// Ends of the grid for the reactant and of the one for the waves. An end without a width
    /// has no second direction.
    pub own: [[f64; 2]; 2],
    pub ends: [[f64; 2]; 2],
    /// Energy of the crossing, lowest one of a wave, and the one below which the reactant counts.
    pub hop: f64,
    pub low: f64,
    pub top: f64,
    pub beta: f64,
    /// Time on the product next to which the function is smallest.
    pub start: f64,
}

/// A correlation function over its first value, at times that are `step` apart.
pub(super) struct Decay {
    pub time: f64,
    pub step: f64,
    pub values: Vec<c64>,
    /// Largest size of each value after the last one.
    pub left: f64,
}

/// When the times end.
#[derive(Clone, Copy)]
pub(super) struct Until {
    /// Step of the time over the width of the decay, and most steps.
    pub step: f64,
    pub most: usize,
    /// Width of the window of energies, and after how many widths of it half of it ends.
    pub window: f64,
    pub end: f64,
}

/// An even grid.
struct Axis {
    from: f64,
    step: f64,
    count: usize,
}

impl Axis {
    /// The shortest axis with a length that is quick to transform, for steps of at most `step`.
    fn over([from, to]: [f64; 2], step: f64) -> Self {
        if to <= from {
            return Self {
                from,
                step,
                count: 1,
            };
        }
        let mut count = ((to - from) / step).ceil() as usize + 1;
        while [2, 3, 5].iter().fold(count, |mut left, factor| {
            while left.is_multiple_of(*factor) {
                left /= factor;
            }
            left
        }) != 1
        {
            count += 1;
        }
        Self { from, step, count }
    }

    fn points(&self) -> Vec<f64> {
        let point = |k: usize| self.from + k as f64 * self.step;
        (0..self.count).map(point).collect()
    }

    /// Kinetic energy of each frequency, for the mass one.
    fn kinetic(&self) -> Vec<f64> {
        let unit = 2.0 * PI / (self.count as f64 * self.step);
        let frequency = |k: usize| k.min(self.count - k) as f64 * unit;
        (0..self.count)
            .map(|k| 0.5 * frequency(k).powi(2))
            .collect()
    }

    /// Values of the functions around `points`, which are `step` apart, at the points here.
    fn carried(&self, points: &[f64], step: f64) -> Mat<f64> {
        let own = self.points();
        Mat::from_fn(own.len(), points.len(), |a, i| {
            let apart = PI * (own[a] - points[i]) / step;
            if apart.abs() < 1e-9 {
                1.0
            } else {
                apart.sin() / apart
            }
        })
    }
}

/// A step of the motion: half of the potential, all of the kinetic energy, half of the potential.
struct Motion<'a> {
    grid: &'a Waves,
    potential: Vec<c64>,
    kinetic: [Vec<c64>; 2],
}

/// Transforms of one side.
struct Turn {
    there: Arc<dyn Fft<f64>>,
    back: Arc<dyn Fft<f64>>,
}

/// The grid of the waves.
struct Waves {
    rows: Axis,
    columns: Axis,
    turns: [Turn; 2],
}

/// Room for the transforms of one wave.
struct Room {
    turned: Vec<c64>,
    scratch: Vec<c64>,
}

impl Waves {
    fn new(rows: Axis, columns: Axis) -> Self {
        let mut planner = FftPlanner::new();
        let turns = [rows.count, columns.count].map(|count| Turn {
            there: planner.plan_fft_forward(count),
            back: planner.plan_fft_inverse(count),
        });
        Self {
            rows,
            columns,
            turns,
        }
    }

    fn len(&self) -> usize {
        self.rows.count * self.columns.count
    }

    fn room(&self) -> Room {
        let zero = c64::new(0.0, 0.0);
        let sizes = self
            .turns
            .iter()
            .flat_map(|turn| [&turn.there, &turn.back].map(|fft| fft.get_inplace_scratch_len()));
        Room {
            turned: vec![zero; self.len()],
            scratch: vec![zero; sizes.max().unwrap_or(0)],
        }
    }

    /// The motion for the complex time `time` on `energies` with the loss `loss` in real time.
    fn motion(&self, energies: &[f64], loss: Option<&[f64]>, time: c64) -> Motion<'_> {
        let part = |k: usize| {
            let loss = loss.map_or(0.0, |loss| loss[k] * time.im);
            (-0.5 * (time * energies[k] + loss)).exp()
        };
        let scale = 1.0 / self.len() as f64;
        let of = |axis: &Axis, scale: f64| -> Vec<c64> {
            let energies = axis.kinetic().into_iter();
            energies.map(|e| (-time * e).exp() * scale).collect()
        };
        Motion {
            grid: self,
            potential: (0..self.len()).map(part).collect(),
            kinetic: [of(&self.rows, scale), of(&self.columns, 1.0)],
        }
    }
}

/// Writes the `rows` rows of `from` as the columns of `to`.
fn transpose(from: &[c64], to: &mut [c64], rows: usize) {
    const BLOCK: usize = 16;
    let columns = from.len() / rows;
    for a in (0..rows).step_by(BLOCK) {
        for b in (0..columns).step_by(BLOCK) {
            for i in a..(a + BLOCK).min(rows) {
                for j in b..(b + BLOCK).min(columns) {
                    to[j * rows + i] = from[i * columns + j];
                }
            }
        }
    }
}

impl Motion<'_> {
    fn step(&self, wave: &mut [c64], room: &mut Room) {
        let [rows, columns] = &self.grid.turns;
        let (count, across) = (self.grid.rows.count, self.grid.columns.count);
        let multiply = |wave: &mut [c64]| {
            for (value, part) in wave.iter_mut().zip(&self.potential) {
                *value *= part;
            }
        };
        multiply(wave);
        columns.there.process_with_scratch(wave, &mut room.scratch);
        transpose(wave, &mut room.turned, count);
        let turned = &mut room.turned;
        rows.there.process_with_scratch(turned, &mut room.scratch);
        for (line, other) in turned.chunks_mut(count).zip(&self.kinetic[1]) {
            for (value, own) in line.iter_mut().zip(&self.kinetic[0]) {
                *value *= own * other;
            }
        }
        rows.back.process_with_scratch(turned, &mut room.scratch);
        transpose(turned, wave, across);
        columns.back.process_with_scratch(wave, &mut room.scratch);
        multiply(wave);
    }
}

/// The function from its smallest value next to the start on. The waves have `1 / spacing`
/// times the points that the fastest one needs at least.
pub(super) fn correlation(region: &Region, spacing: f64, until: Until) -> Result<Decay, SiError> {
    let heat = 1.0 / region.beta;
    let fastest = 2.0 * (region.hop + 9.0 * heat + 0.004 - region.low);
    let step = spacing * PI / fastest.sqrt();
    let [rows, columns] = region.ends.map(|ends| Axis::over(ends, step));
    if (rows.count * columns.count) as f64 > MOST_POINTS {
        return Err(failed("waves on a grid of this size"));
    }
    let grid = Waves::new(rows, columns);
    let [reactant, product] = (region.energies)(&grid.rows.points(), &grid.columns.points());
    let (levels, mut waves) = own_levels(region, &grid)?;

    // In imaginary time a deep level of the product grows by many orders of magnitude, and so
    // does the smallest error that looks like it. The level itself has no part in the function.
    let lowest = levels[0];
    let far = (FAR / region.start.max(1e-3 * region.beta)).min(1.0);
    let bounded = |energies: &[f64], low: f64, high: f64| -> Vec<f64> {
        let bounded = energies.iter().map(|e| e.clamp(low, high) - lowest);
        bounded.collect()
    };
    let high = region.top.max(region.hop + 2.0 * far);
    let own = bounded(&reactant, f64::MIN, high + 20.0 * heat);
    let real = bounded(&product, f64::MIN, high);
    let lifted = bounded(&product, region.hop - far, high);

    let smoothing = SMOOTHED * region.beta;
    let count = (smoothing / 1.5).ceil();
    let motion = grid.motion(&own, None, c64::new(smoothing / count, 0.0));
    evolve(&motion, &mut waves, count as usize, |_, _| ());
    for (wave, level) in waves.iter_mut().zip(&levels) {
        let back = (smoothing * (level - lowest)).exp();
        wave.iter_mut().for_each(|value| *value *= back);
    }

    // Where the function is smallest on the real axis.
    let reach = 0.15 * region.beta;
    let last = (region.start + reach).min(0.97 * region.beta);
    let count = (last / 4.0).ceil().clamp(40.0, 400.0) as usize;
    let apart = last / count as f64;
    let imaginary = grid.motion(&lifted, None, c64::new(0.5 * apart, 0.0));
    let mut moved = waves.clone();
    let weight = |time: f64, k: usize| ((time - region.beta) * (levels[k] - lowest)).exp();
    let norms = evolve(&imaginary, &mut moved, count, |_, wave| norm(wave));
    let shares = |j: usize| -> Vec<f64> {
        let time = (j + 1) as f64 * apart;
        let norms = norms.iter().enumerate();
        norms.map(|(k, norms)| norms[j] * weight(time, k)).collect()
    };
    let logs: Vec<f64> = (0..count)
        .map(|j| shares(j).iter().sum::<f64>().ln())
        .collect();
    let first = ((region.start - reach) / apart).max(0.0) as usize;
    let at = (first..count)
        .min_by(|a, b| logs[*a].total_cmp(&logs[*b]))
        .ok_or_else(|| failed("the correlation function on a grid"))?
        .clamp(1, count - 2);
    let bend = logs[at - 1] + logs[at + 1] - 2.0 * logs[at];
    if !bend.is_finite() {
        return Err(failed("the correlation function on a grid"));
    }
    let bend = bend.max(1e-12);
    let to = (0.5 * (logs[at - 1] - logs[at + 1]) / bend).clamp(-1.0, 1.0);
    let time = ((at + 1) as f64 + to) * apart;
    let width = bend.sqrt() / apart;

    let shares = shares(at);
    let mut kept: Vec<usize> = (0..levels.len()).collect();
    kept.sort_by(|a, b| shares[*b].total_cmp(&shares[*a]));
    let whole: f64 = shares.iter().sum();
    let mut sum = 0.0;
    kept.retain(|k| {
        let counts = sum < (1.0 - LEFT_OUT) * whole;
        sum += shares[*k];
        counts
    });
    let mut waves: Vec<Vec<c64>> = kept
        .iter()
        .map(|k| std::mem::take(&mut waves[*k]))
        .collect();
    let imaginary = grid.motion(&lifted, None, c64::new(0.5 * time / count as f64, 0.0));
    evolve(&imaginary, &mut waves, count, |_, _| ());
    let weights: Vec<f64> = kept.iter().map(|k| weight(time, *k)).collect();
    let first: f64 = waves
        .iter()
        .zip(&weights)
        .map(|(wave, weight)| norm(wave) * weight)
        .sum();

    // The waves move for half of each step.
    let step = until.step / width;
    let quickest = 1.0 / (region.hop - region.low + 20.0 * heat);
    let parts = (0.5 * step / quickest).ceil().max(1.0);
    let loss = loss(region, &grid, &reactant, &product);
    let moving = grid.motion(&real, Some(&loss), c64::new(0.0, 0.5 * step / parts));
    let end = 2.0 * until.end / until.window / step;
    let count = end.min(until.most as f64) as usize + 2;
    let mut values = vec![c64::new(1.0, 0.0)];
    let mut left = 1.0;
    let in_window = |k: usize| (-0.5 * (until.window * k as f64 * step).powi(2)).exp();
    let mut rooms: Vec<Room> = waves.iter().map(|_| grid.room()).collect();
    while values.len() < count {
        let k = values.len();
        let parts_of_all: Vec<(c64, f64)> = waves
            .par_iter_mut()
            .zip(&mut rooms)
            .map(|(wave, room)| {
                for _ in 0..parts as usize {
                    moving.step(wave, room);
                }
                let square = wave.iter().fold(c64::new(0.0, 0.0), |sum, v| sum + v * v);
                (square, norm(wave))
            })
            .collect();
        let mut value = c64::new(0.0, 0.0);
        left = 0.0;
        for ((square, size), (weight, level)) in parts_of_all.iter().zip(weights.iter().zip(&kept))
        {
            let turned = c64::new(0.0, k as f64 * step * (levels[*level] - lowest)).exp();
            value += turned * *square * (weight / first);
            left += size * weight / first;
        }
        values.push(value);
        // What is left of the waves bounds all later values.
        let rest = left * (k..count).map(in_window).sum::<f64>();
        if rest * until.step < OPEN {
            break;
        }
    }
    if values.len() == count {
        left = 0.0;
    }
    if values.iter().any(|value| !value.re.is_finite()) {
        return Err(failed("the correlation function on a grid"));
    }
    Ok(Decay {
        time,
        step,
        values,
        left,
    })
}

fn norm(wave: &[c64]) -> f64 {
    wave.iter().map(|value| value.norm_sqr()).sum()
}

/// Takes `count` steps with each wave, and returns what `seen` finds after each of them.
fn evolve<T: Send>(
    motion: &Motion,
    waves: &mut [Vec<c64>],
    count: usize,
    seen: impl Fn(usize, &[c64]) -> T + Sync,
) -> Vec<Vec<T>> {
    waves
        .par_iter_mut()
        .map(|wave| {
            let mut room = motion.grid.room();
            let steps = 0..count;
            steps
                .map(|k| {
                    motion.step(wave, &mut room);
                    seen(k, wave)
                })
                .collect()
        })
        .collect()
}

/// Levels of the reactant that heat reaches, and their waves on the grid.
fn own_levels(region: &Region, grid: &Waves) -> Result<(Vec<f64>, Vec<Vec<c64>>), SiError> {
    let heat = 1.0 / region.beta;
    let rough = region.own.map(|[from, to]| {
        let count = if to > from { 60 } else { 1 };
        let step = (to - from) / 59.0;
        (0..count)
            .map(|k| from + f64::from(k) * step)
            .collect::<Vec<f64>>()
    });
    let [energies, _] = (region.energies)(&rough[0], &rough[1]);
    let low = energies.iter().copied().fold(region.hop, f64::min);
    let fastest = 2.0 * (region.hop + 13.0 * heat + 0.004 - low);
    let mut step = OWN_SPACING * PI / fastest.sqrt();
    let (x, z, taken, energies) = loop {
        let [x, z] = region.own.map(|[from, to]| {
            let count = ((to - from) / step).ceil() as usize + 1;
            (0..count)
                .map(|k| from + k as f64 * step)
                .collect::<Vec<f64>>()
        });
        let [energies, _] = (region.energies)(&x, &z);
        let taken: Vec<usize> = (0..energies.len())
            .filter(|k| energies[*k] < region.top)
            .collect();
        if taken.len() <= MOST_OWN {
            break (x, z, taken, energies);
        }
        step *= (taken.len() as f64 / MOST_OWN as f64).sqrt().max(1.02);
    };
    if taken.len() < 3 {
        return Err(failed("the levels on a grid"));
    }
    let place = |k: usize| (taken[k] / z.len(), taken[k] % z.len());
    let matrix = Mat::from_fn(taken.len(), taken.len(), |a, b| {
        let ((i, j), (k, l)) = (place(a), place(b));
        let along = if j == l { kinetic(i, k, step) } else { 0.0 };
        let across = if i == k && z.len() > 1 {
            kinetic(j, l, step)
        } else {
            0.0
        };
        let energy = if a == b { energies[taken[a]] } else { 0.0 };
        along + across + energy
    });
    let eigen = matrix
        .self_adjoint_eigen(Side::Lower)
        .map_err(|_| failed("the levels on a grid"))?;
    let lowest = eigen.S()[0];
    let kept = (0..taken.len())
        .take_while(|k| (eigen.S()[*k] - lowest) * region.beta < 18.0)
        .count();
    let levels = (0..kept).map(|k| eigen.S()[k]).collect();

    let along = grid.rows.carried(&x, step);
    let across = if z.len() > 1 {
        grid.columns.carried(&z, step)
    } else {
        Mat::from_fn(1, 1, |_, _| 1.0)
    };
    let waves = (0..kept).into_par_iter().map(|k| {
        let mut state = Mat::<f64>::zeros(x.len(), z.len());
        for a in 0..taken.len() {
            state[place(a)] = eigen.U()[(a, k)];
        }
        let state = &along * state * across.transpose();
        let (rows, columns) = (grid.rows.count, grid.columns.count);
        (0..rows * columns)
            .map(|k| c64::new(state[(k / columns, k % columns)], 0.0))
            .collect()
    });
    Ok((levels, waves.collect()))
}

/// What takes away the waves of a molecule that leaves the grid.
fn loss(region: &Region, grid: &Waves, reactant: &[f64], product: &[f64]) -> Vec<f64> {
    const STRENGTH: f64 = 6.0;
    let heat = 1.0 / region.beta;
    let (x, z) = (grid.rows.points(), grid.columns.points());
    let columns = z.len();
    let place = |k: usize| (x[k / columns], z[k % columns]);
    let at_end = |k: usize| {
        let (i, j) = (k / columns, k % columns);
        i == 0 || i + 1 == x.len() || (columns > 1 && (j == 0 || j + 1 == columns))
    };
    let rim: Vec<(f64, f64)> = (0..product.len())
        .filter(|k| at_end(*k) && product[*k] < region.hop + 5.0 * heat)
        .map(place)
        .collect();
    let extent = (x[x.len() - 1] - x[0]).max(z[columns - 1] - z[0]);
    let width = (5.0 * grid.rows.step).max(0.12 * extent);
    let speed = (2.0 * (region.hop - region.low).max(heat)).sqrt();
    let part = |k: usize| {
        if reactant[k] < region.hop + 3.0 * heat {
            return 0.0;
        }
        let (a, b) = place(k);
        let apart = rim.iter().map(|(x, z)| (x - a).hypot(z - b));
        let apart = apart.fold(f64::INFINITY, f64::min);
        STRENGTH * speed / width * (1.0 - apart / width).max(0.0).powi(2)
    };
    (0..product.len()).map(part).collect()
}

/// Kinetic energy between two points of an even grid, for the mass one.
fn kinetic(i: usize, j: usize, step: f64) -> f64 {
    let apart = i.abs_diff(j);
    let part = if apart == 0 {
        PI * PI / 3.0
    } else {
        let sign = if apart.is_multiple_of(2) { 2.0 } else { -2.0 };
        sign / (apart * apart) as f64
    };
    part / (2.0 * step * step)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BETA: f64 = 631.0;
    const UNTIL: Until = Until {
        step: 0.12,
        most: 1500,
        window: 1.0 / 627.5,
        end: 3.6,
    };

    /// A harmonic reactant, and a product along the first direction.
    fn found(
        product: impl Fn(f64) -> f64,
        low: f64,
        second: bool,
        spacing: f64,
        start: f64,
    ) -> Decay {
        let frequency: f64 = 0.007;
        let well = |x: f64| 0.5 * (frequency * x).powi(2);
        let hop = well(12.0);
        let energies = |x: &[f64], z: &[f64]| {
            let all = || x.iter().flat_map(|x| z.iter().map(move |z| (*x, *z)));
            [
                all().map(|(x, z)| well(x) + well(z)).collect(),
                all().map(|(x, z)| hop + product(x) + well(z)).collect(),
            ]
        };
        let top = hop + 16.0 / BETA + 0.008;
        let wide = (2.0 * top).sqrt() / frequency + 5.0;
        let across = if second { [-wide, wide] } else { [0.0; 2] };
        let region = Region {
            energies: &energies,
            own: [[-wide, wide], across],
            ends: [[-wide, 180.0], across],
            hop,
            low: hop + low,
            top,
            beta: BETA,
            start: start * BETA,
        };
        correlation(&region, spacing, UNTIL).unwrap()
    }

    fn late(decay: &Decay, from: usize) -> f64 {
        let sizes = decay.values[from..].iter().map(|value| value.norm());
        sizes.sum::<f64>() * UNTIL.step
    }

    #[test]
    fn a_product_that_falls_far_does_not_come_back() {
        let falls = |x: f64| -0.4 * (1.0 - (-(x - 12.0) / 60.0).exp());
        for second in [false, true] {
            let found = found(falls, -0.4, second, 0.75, 0.05);
            assert!(late(&found, 50) < 0.03, "{}", late(&found, 50));
        }
    }

    /// A direction in which both states are the same changes nothing.
    #[test]
    fn a_wall_sends_the_molecule_back() {
        let wall = |x: f64| -1.5e-3 * (x - 12.0) + 0.5 * (0.02 * (x - 60.0).max(0.0)).powi(2);
        let [line, plane, fine] = [(false, 0.75), (true, 0.75), (false, 0.375)]
            .map(|(s, h)| found(wall, -0.08, s, h, 0.3));
        assert!(late(&line, 50) > 1.0, "{}", late(&line, 50));
        for other in [plane, fine] {
            assert!((other.time - line.time).abs() < 1.0);
            let mut apart = line.values.iter().zip(&other.values);
            assert!(apart.all(|(a, b)| (a - b).norm() < 0.08));
        }
    }

    /// Two equal wells with a shift have a known function.
    #[test]
    fn it_has_the_function_of_two_harmonic_states() {
        let (frequency, shift) = (0.007, 24.0);
        let decay = found(
            |x| 0.5 * frequency * frequency * ((x - shift).powi(2) - 144.0),
            -0.5 * (0.007_f64 * 12.0).powi(2),
            false,
            0.75,
            0.45,
        );
        let action = |time: c64| {
            let left = c64::new(BETA, 0.0) - time;
            let half = 0.5 * frequency;
            let part =
                (time * half).sinh() * (left * half).sinh() / (0.5 * BETA * frequency).sinh();
            -part * frequency * shift * shift
        };
        assert!((decay.time - 0.5 * BETA).abs() < 0.16 * BETA);
        let first = action(c64::new(decay.time, 0.0));
        for (k, value) in decay.values.iter().enumerate().take(60) {
            let time = c64::new(decay.time, k as f64 * decay.step);
            let exact = (action(time) - first).exp();
            assert!((value - exact).norm() < 0.04, "{k}: {value} and {exact}");
        }
    }
}
