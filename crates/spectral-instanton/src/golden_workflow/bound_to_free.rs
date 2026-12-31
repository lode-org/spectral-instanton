//! Exact golden-rule rate of one coordinate from a bound state to one that is open on one
//! side.
//!
//! With the levels `E_n` and the functions `phi_n` of the reactant and the function `psi_E` of
//! the product at the energy `E`, normalized to `<psi_E | psi_E'> = delta(E - E')`,
//! ```text
//! k Z = 2 pi / hbar sum_n exp(-beta E_n) |<psi_E_n | Delta | phi_n>|^2,
//! Z = sum_n exp(-beta E_n).
//! ```
//! The coupling is taken at every geometry and not only at the hop. The levels come from a grid
//! of sinc functions, and the small ends of the functions from Numerov steps, because an eigenvector
//! has them only to rounding. The product is integrated from its closed side by the same rule, and
//! its amplitude is read where it moves like a classical particle.
//!
//! Everything is in atomic units.

use std::f64::consts::PI;
use std::ops::Range;

use rgsafemath_core::{exact_sum_f64, exp_certified, ln_certified};

use crate::diabatic_states::Surface;
use crate::error::SiError;
use crate::linalg;

/// Energies above the crossing that always count, in `k_B T`.
const HIGHEST_LEVEL: f64 = 40.0;
/// Largest part of the rate that the levels above the highest one can have.
const LEFT_OUT: f64 = 1e-5;
/// `int |p| dx` behind a turning point where a function has decayed.
const DECAYED: f64 = 40.0;
/// Share of the largest wave number of the grid that the product of both functions reaches.
const BANDWIDTH: f64 = 0.7;
/// Largest phase of a function in one Numerov step on the wider of the two grids. The finer grid has
/// shorter steps too, and the product is followed further there, so that the difference of the two
/// rates has these errors as well.
const PHASE_STEP: f64 = 0.04;
/// Largest relative change of the wave number on its own length where the amplitude is read.
/// The first correction is taken along, so the error is about the square.
const SMOOTH: f64 = 1e-4;
const MOST_POINTS: usize = 2_000;
const MOST_STEPS: usize = 20_000_000;
/// Least error of the functions of the reactant, relative to their norm.
const ROUNDING: f64 = 1e-15;
/// Probability of a level in a well below which the well does not have it.
const TAIL: f64 = 0.1;
/// A function of the reactant is integrated from the wall up to this part of its largest value. An
/// eigenvector has the same absolute error everywhere, and a rate of deep tunnelling comes from the
/// parts that are smaller than this error.
const FROM_THE_WALL: f64 = 0.3;
/// Largest estimated error of `ln k`.
const LARGEST_ERROR: f64 = 0.01;

/// The two states, their coupling and the mass.
pub(super) struct BoundToFree<'a> {
    pub reactant: &'a dyn Surface,
    pub product: &'a dyn Surface,
    pub coupling: &'a dyn Surface,
    pub mass: f64,
    /// Lowest and highest coordinate of a minimum of the reactant.
    pub minima: [f64; 2],
    /// Energy of the highest crossing.
    pub crossing: f64,
    /// Region in which the product is taken as it is. It goes on as its tangents outside, and
    /// everywhere as it is with `None`.
    pub product_within: Option<[f64; 2]>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ExactRate {
    pub log_rate: f64,
    /// Estimated error of `log_rate`.
    pub error: f64,
}

/// Points `first + i step`.
pub(super) struct Grid {
    pub first: f64,
    pub step: f64,
    pub points: usize,
}

impl BoundToFree<'_> {
    /// `ln k`, or why there is none: the product is bound or open on both sides, or the rate is
    /// zero to rounding.
    pub fn log_rate(&self, beta: f64) -> Result<ExactRate, SiError> {
        // On a line only the part up to the walls counts, and `wall` checks it.
        let bound = (self.reactant.leading())
            .is_some_and(|(degree, leading)| degree > 0 && degree % 2 == 0 && leading > 0.0);
        if self.product_within.is_none() && !bound {
            return Err(SiError::value(
                "the exact rate needs a reactant that is bound on both sides",
            ));
        }
        let open = match self.product_within {
            None => self.open_side()?,
            Some([first, last]) => {
                let [below, above] = [first, last].map(|end| self.product.along(end)[1]);
                if !(below * above > 0.0) {
                    return Err(SiError::value(
                        "the exact rate needs a product that is closed on one side",
                    ));
                }
                -below.signum()
            }
        };
        let highest = self.highest(beta);
        let (coarse, highest) = self.with_width(beta, open, 1.0, highest)?;
        let (fine, _) = self.with_width(beta, open, 1.25, highest)?;
        let error = (fine.log_rate - coarse.log_rate).abs() + fine.error;
        if !(error < LARGEST_ERROR) {
            return Err(SiError::runtime(format!(
                "the exact rate has an estimated error of {error:.1e}, and at most {LARGEST_ERROR} \
                 is accepted. A rate of deep tunnelling is lost in the rounding errors"
            )));
        }
        Ok(ExactRate { error, ..fine })
    }

    /// `ln Z` of each part of the reactant between the `tops`, which are in ascending order.
    ///
    /// A level counts in a part by the square of its probability there, so that the tail of a low
    /// level from another part does not count.
    pub fn log_partitions(&self, tops: &[f64], beta: f64) -> Result<Vec<f64>, SiError> {
        let highest = self.highest(beta);
        let grid = self.grid(highest, 1.0)?;
        let n = grid.points;
        let (levels, functions) = levels(self.reactant, self.mass, &grid)?;
        let part: Vec<usize> = (0..n)
            .map(|i| tops.partition_point(|top| *top < grid.at(i)))
            .collect();
        let mut own = vec![Vec::new(); tops.len() + 1];
        let mut with_tails = own.clone();
        for (level, energy) in levels.iter().enumerate() {
            if *energy > highest {
                break;
            }
            let mut within = vec![0.0; tops.len() + 1];
            for (part, value) in part.iter().zip(functions.iter().skip(level).step_by(n)) {
                within[*part] += value * value;
            }
            let weight = exp_certified(-beta * (energy - levels[0]));
            let add = |sums: &mut [Vec<f64>], least: f64| {
                let square = |own: &f64| if *own < least { 0.0 } else { own * own };
                let squares: Vec<f64> = within.iter().map(square).collect();
                let all = exact_sum_f64(&squares);
                for (sum, square) in sums.iter_mut().zip(squares) {
                    sum.push(weight * square / all);
                }
            };
            add(&mut own, TAIL);
            add(&mut with_tails, 0.0);
        }
        // The tail of a level from a far deeper well is not a level of this one, and its weight can
        // be larger than those of all that are. A well without any level has only tails.
        let sums = own.into_iter().zip(with_tails).map(|(own, with_tails)| {
            let has_levels = own.iter().any(|part| *part > 0.0);
            if has_levels {
                own
            } else {
                with_tails
            }
        });
        let log = |sum: &Vec<f64>| ln_certified(exact_sum_f64(sum)) - beta * levels[0];
        Ok(sums.map(|sum| log(&sum)).collect())
    }

    /// Energy up to which the levels always count.
    fn highest(&self, beta: f64) -> f64 {
        let bottoms = self.minima.map(|x| self.reactant.energy(&[x]));
        self.crossing.max(bottoms[0]).max(bottoms[1]) + HIGHEST_LEVEL / beta
    }

    /// The side on which the polynomial of the product falls for ever.
    fn open_side(&self) -> Result<f64, SiError> {
        let (degree, leading) = self.product.leading().unwrap_or_default();
        if degree % 2 == 0 {
            return Err(SiError::value(if degree > 0 && leading > 0.0 {
                "the product is bound in one coordinate. Its levels are separate, and the golden \
                 rule has no rate without a continuum"
            } else {
                "the exact rate needs a product that is closed on one side"
            }));
        }
        Ok(-leading.signum())
    }

    /// Energy of the product and its two derivatives.
    fn product_along(&self, x: f64) -> [f64; 3] {
        let end = self
            .product_within
            .map_or(x, |[first, last]| x.clamp(first, last));
        let [value, slope, curvature] = self.product.along(end);
        if x == end {
            [value, slope, curvature]
        } else {
            [value + slope * (x - end), slope, 0.0]
        }
    }

    fn product_energy(&self, x: f64) -> f64 {
        match self.product_within {
            None => self.product.energy(&[x]),
            Some([first, last]) if (first..=last).contains(&x) => self.product.energy(&[x]),
            Some(_) => self.product_along(x)[0],
        }
    }

    /// Size of the momentum at `energy` on a surface with the energy `surface`.
    fn momentum(&self, surface: f64, energy: f64) -> f64 {
        (2.0 * self.mass * (surface - energy).abs()).sqrt()
    }

    /// Where the functions of the reactant up to `energy` have decayed on the side `sign`.
    fn wall(&self, energy: f64, sign: f64) -> Result<f64, SiError> {
        let minimum = self.minima[usize::from(sign > 0.0)];
        let reactant = |x: f64| self.reactant.energy(&[x]);
        let step = 0.01 / self.momentum(reactant(minimum), energy);
        let (mut x, mut decay) = (minimum, 0.0);
        while decay < DECAYED {
            // The step grows with the distance, since a well can be far wider than its waves.
            let step = step.max(1e-3 * (x - minimum).abs());
            x += sign * step;
            decay = if reactant(x) > energy {
                decay + step * self.momentum(reactant(x), energy)
            } else {
                0.0
            };
            if !reactant(x).is_finite() {
                return Err(SiError::value(
                    "the exact rate needs a reactant that is bound on both sides",
                ));
            }
        }
        Ok(x)
    }

    fn grid(&self, highest: f64, finer: f64) -> Result<Grid, SiError> {
        let (first, last) = (self.wall(highest, -1.0)?, self.wall(highest, 1.0)?);
        let samples = 2_000;
        let reactant = |x: f64| self.reactant.energy(&[x]);
        let fastest = |state: &dyn Fn(f64) -> f64| {
            (0..=samples)
                .map(|i| first + (last - first) * i as f64 / samples as f64)
                .filter(|x| reactant(*x) < highest && state(*x) < highest)
                .map(|x| self.momentum(state(x), highest))
                .fold(0.0, f64::max)
        };
        let fastest = fastest(&reactant) + fastest(&|x| self.product_energy(x));
        let step = 2.0 * PI * BANDWIDTH / (finer * fastest);
        let points = ((last - first) / step).ceil() + 1.0;
        if !(points <= MOST_POINTS as f64) {
            return Err(SiError::value(format!(
                "the exact rate needs {points:.0} points of a grid, and at most {MOST_POINTS} are \
                 taken"
            )));
        }
        Ok(Grid {
            first,
            step,
            points: points as usize,
        })
    }

    /// A function of the reactant with its two tails integrated from the walls, the points between
    /// them, and the error of the function there: the largest one that the tails had.
    fn with_tails(
        &self,
        grid: &Grid,
        energy: f64,
        mut function: Vec<f64>,
        finer: f64,
    ) -> (Vec<f64>, Range<usize>, f64) {
        let n = grid.points;
        let largest = function
            .iter()
            .fold(0.0, |most: f64, value| most.max(value.abs()));
        let is_large = |value: &f64| value.abs() > FROM_THE_WALL * largest;
        let inner = function.iter().position(is_large).unwrap_or(0)
            ..function
                .iter()
                .rposition(is_large)
                .map_or(n, |last| last + 1);
        let gap = |x: f64| 2.0 * self.mass * (self.reactant.energy(&[x]) - energy);
        let last = grid.at(n - 1);
        let mut error = ROUNDING;
        for (edge, sign, points) in [(grid.first, 1.0, inner.start), (last, -1.0, n - inner.end)] {
            let place = |point: f64| edge + sign * point * grid.step;
            let fastest = (0..=points).map(|i| gap(place(i as f64)).abs().sqrt());
            let fastest = fastest.fold(0.0, f64::max);
            let parts = (grid.step * fastest * finer / PHASE_STEP).ceil().max(4.0) as usize;
            let factor = (grid.step / parts as f64).powi(2) / 12.0;
            let curve = |i: usize| factor * gap(place(i as f64 / parts as f64));
            let mut values = vec![0.0; points + 1];
            let mut wave = [0.0, 1e-200];
            let mut curves = [curve(0), curve(1)];
            for i in 1..=points * parts {
                if i % parts == 0 {
                    values[i / parts] = wave[1];
                }
                let next = curve(i + 1);
                let value = (2.0 * wave[1] * (1.0 + 5.0 * curves[1]) - wave[0] * (1.0 - curves[0]))
                    / (1.0 - next);
                wave = [wave[1], value];
                curves = [curves[1], next];
                if value.abs() > 1e200 {
                    wave = wave.map(|value| value * 1e-200);
                    values.iter_mut().for_each(|value| *value *= 1e-200);
                }
            }
            let at = |i: usize| if sign > 0.0 { i } else { n - 1 - i };
            let scale = function[at(points)] / values[points];
            if points > 0 && scale.is_finite() {
                for (i, value) in values.iter().enumerate() {
                    let before = std::mem::replace(&mut function[at(i)], value * scale);
                    error = error.max((before - value * scale).abs());
                }
            }
        }
        (function, inner, error)
    }

    /// The product at `energy` on the points of the grid, normalized in energy.
    fn product_wave(
        &self,
        grid: &Grid,
        energy: f64,
        open: f64,
        finer: f64,
    ) -> Result<Vec<f64>, SiError> {
        let n = grid.points;
        let edges = [grid.first, grid.at(n - 1)];
        let (closed_edge, open_edge) = if open > 0.0 {
            (edges[0], edges[1])
        } else {
            (edges[1], edges[0])
        };
        let gap = |x: f64| 2.0 * self.mass * (self.product_energy(x) - energy);
        let within = (0..n)
            .map(|i| (-gap(grid.at(i))).max(0.0).sqrt())
            .fold(1.0 / (grid.step * n as f64), f64::max);
        // Before the last turn of the product it can hold a wave that looks free.
        let turn = match self.product_within {
            None => self.product.last_turn(open).unwrap_or(open_edge),
            Some([first, last]) => [first, last][usize::from(open > 0.0)],
        };
        let free = open * (open * open_edge).max(open * turn);
        let (end, outside) =
            self.fastest_outside(energy, [open_edge, free], open * grid.step, finer)?;
        let fastest = within.max(outside);
        let parts = (grid.step * fastest * finer / PHASE_STEP).ceil().max(4.0) as usize;
        let step = open * grid.step / parts as f64;
        if !((end - closed_edge) / step < MOST_STEPS as f64) {
            return Err(never_free());
        }
        let (mut before, mut decay) = (0_usize, 0.0);
        while decay < DECAYED {
            before += 1;
            let inside = gap(closed_edge - before as f64 * step).max(0.0).sqrt();
            decay = if inside > 0.0 {
                decay + step.abs() * inside
            } else {
                0.0
            };
            if before > MOST_STEPS {
                return Err(SiError::value("the product does not close on one side"));
            }
        }
        let place = |i: usize| closed_edge + (i as f64 - before as f64) * step;
        let mut wave = vec![0.0; n];
        let factor = step * step / 12.0;
        let mut last = [0.0, 1e-200];
        let mut curves = [gap(place(0)), gap(place(1))];
        for i in 1..MOST_STEPS {
            let x = place(i + 1);
            let curve = gap(x);
            let next = (2.0 * last[1] * (1.0 + 5.0 * factor * curves[1])
                - last[0] * (1.0 - factor * curves[0]))
                / (1.0 - factor * curve);
            if i >= before && (i - before) % parts == 0 {
                let point = (i - before) / parts;
                if point < n {
                    wave[if open > 0.0 { point } else { n - 1 - point }] = last[1];
                }
            }
            let outside = (place(i) - free) * open > 0.0;
            if outside {
                let slope = (next - last[0]) / (2.0 * step)
                    - step / 12.0 * (curve * next - curves[0] * last[0]);
                if let Some(amplitude) = self.amplitude(energy, place(i), last[1], slope, finer) {
                    let scale = (2.0 * self.mass / PI).sqrt() / amplitude;
                    wave.iter_mut().for_each(|value| *value *= scale);
                    return Ok(wave);
                }
            }
            last = [last[1], next];
            curves = [curves[1], curve];
            if next.abs() > 1e200 {
                last = last.map(|value| value * 1e-200);
                wave.iter_mut().for_each(|value| *value *= 1e-200);
            }
        }
        Err(never_free())
    }

    /// Where the product at `energy` moves like a free particle, not before `free`, and its largest
    /// wave number between `edge` and there. Behind a barrier the product can fall far below the well
    /// of the reactant.
    fn fastest_outside(
        &self,
        energy: f64,
        [edge, free]: [f64; 2],
        step: f64,
        finer: f64,
    ) -> Result<(f64, f64), SiError> {
        let (mut x, mut fastest) = (edge, 0.0_f64);
        while (free - x) * step > 0.0 || self.free_wave(energy, x, finer).is_none() {
            x += step + 1e-3 * (x - edge);
            let square = 2.0 * self.mass * (energy - self.product_energy(x));
            if !square.is_finite() {
                return Err(never_free());
            }
            fastest = fastest.max(square.max(0.0).sqrt());
        }
        Ok((x, fastest))
    }

    /// Square of the wave number of the product with its two derivatives, or `None` where it still
    /// changes too fast.
    fn free_wave(&self, energy: f64, x: f64, finer: f64) -> Option<[f64; 3]> {
        let [value, first, second] = self.product_along(x);
        let square = 2.0 * self.mass * (energy - value);
        let [first, second] = [first, second].map(|part| -2.0 * self.mass * part);
        let smooth = second.abs() / square.powi(2) + first * first / square.powi(3);
        (square > 0.0 && smooth * finer * finer < SMOOTH).then_some([square, first, second])
    }

    /// `A` of the wave `A w sin(int w^-2 dx)` with the value `wave` and the slope `slope`, or
    /// `None` where the wave number still changes too fast.
    fn amplitude(&self, energy: f64, x: f64, wave: f64, slope: f64, finer: f64) -> Option<f64> {
        let [square, first, second] = self.free_wave(energy, x, finer)?;
        let number = (square - second / (4.0 * square)
            + 5.0 * first * first / (16.0 * square * square))
            .sqrt();
        let width = number.sqrt().recip();
        let widening = -0.5 * width / number * first / (2.0 * number);
        Some((wave / width).hypot(width * slope - widening * wave))
    }

    /// Behind a barrier above the crossing the higher levels can carry the rate. So the sum goes on
    /// until the levels above it cannot count, or the grid for them has too many points. It starts at
    /// `highest`, and the energy where it ends comes with the rate.
    fn with_width(
        &self,
        beta: f64,
        open: f64,
        finer: f64,
        mut highest: f64,
    ) -> Result<(ExactRate, f64), SiError> {
        loop {
            let (rate, enough) = self.up_to(highest, beta, open, finer)?;
            if enough <= highest {
                return Ok((rate, highest));
            }
            highest = enough;
        }
    }

    /// The rate from the levels up to `highest`, and the energy up to which they are needed.
    fn up_to(
        &self,
        highest: f64,
        beta: f64,
        open: f64,
        finer: f64,
    ) -> Result<(ExactRate, f64), SiError> {
        let grid = self.grid(highest, finer)?;
        let n = grid.points;
        let (levels, functions) = levels(self.reactant, self.mass, &grid)?;
        let couplings: Vec<f64> = (0..n)
            .map(|i| self.coupling.energy(&[grid.at(i)]))
            .collect();
        let (mut flux, mut rounding, mut partition) = (vec![], vec![], vec![]);
        for (level, energy) in levels.iter().enumerate() {
            if *energy > highest {
                break;
            }
            let weight = exp_certified(-beta * (energy - levels[0]));
            partition.push(weight);
            let wave = self.product_wave(&grid, *energy, open, finer)?;
            let coupled = wave
                .iter()
                .zip(&couplings)
                .map(|(wave, coupling)| wave * coupling);
            let coupled: Vec<f64> = coupled.map(|value| value * grid.step.sqrt()).collect();
            let function = functions.iter().skip(level).step_by(n).copied().collect();
            let (function, inner, error) = self.with_tails(&grid, *energy, function, finer);
            let parts = coupled
                .iter()
                .zip(&function)
                .map(|(wave, function)| wave * function);
            let overlap = exact_sum_f64(&parts.collect::<Vec<_>>());
            let squares: Vec<f64> = coupled[inner].iter().map(|value| value * value).collect();
            let noise = error * exact_sum_f64(&squares).sqrt();
            flux.push(weight * overlap * overlap);
            rounding.push(weight * noise * (2.0 * overlap.abs() + noise));
        }
        let [flux, rounding, partition] =
            [flux, rounding, partition].map(|parts| exact_sum_f64(&parts));
        if !(flux > 0.0 && partition > 0.0) {
            return Err(SiError::runtime("the exact rate is zero to rounding"));
        }
        // What is less than the rounding error of the sum does not count either.
        let known = (flux - rounding).max(rounding);
        let most = self.largest_square(&grid, &couplings, highest, beta) * partition;
        let left = ln_certified(most) - ln_certified(known) - ln_certified(LEFT_OUT);
        let enough = levels[0] + left / beta;
        let left_out = LEFT_OUT * exp_certified(beta * (enough - highest).min(0.0));
        let rate = ExactRate {
            log_rate: ln_certified(2.0 * PI) + ln_certified(flux) - ln_certified(partition),
            error: rounding / flux + left_out,
        };
        Ok((rate, enough))
    }

    /// Bound of `|<psi_E | Delta | phi_n>|^2`, the norm of `Delta psi_E` on the grid. The product
    /// moves there like a classical particle that no barrier holds back.
    fn largest_square(&self, grid: &Grid, couplings: &[f64], energy: f64, beta: f64) -> f64 {
        let parts = couplings.iter().enumerate().map(|(i, coupling)| {
            let below = energy - self.product_energy(grid.at(i));
            // The wave is finite where the particle turns.
            let momentum = (2.0 * self.mass * below.max(1.0 / beta)).sqrt();
            match below > 0.0 {
                true => coupling * coupling * 2.0 * self.mass / (PI * momentum) * grid.step,
                false => 0.0,
            }
        });
        exact_sum_f64(&parts.collect::<Vec<_>>())
    }
}

fn never_free() -> SiError {
    SiError::value("the product does not become a free particle on its open side")
}

/// Levels of a state, and its functions as the columns of a row-major matrix.
pub(super) fn levels(
    state: &dyn Surface,
    mass: f64,
    grid: &Grid,
) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    let n = grid.points;
    let unit = 1.0 / (2.0 * mass * grid.step * grid.step);
    let mut hamiltonian = vec![0.0; n * n];
    for (i, row) in hamiltonian.chunks_exact_mut(n).enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            let apart = i.abs_diff(j);
            *value = match apart {
                0 => unit * PI * PI / 3.0 + state.energy(&[grid.at(i)]),
                _ => {
                    let sign = if apart % 2 == 0 { 2.0 } else { -2.0 };
                    sign * unit / (apart * apart) as f64
                }
            };
        }
    }
    linalg::eigh(&hamiltonian, n)
}

impl Grid {
    pub fn at(&self, i: usize) -> f64 {
        self.first + i as f64 * self.step
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diabatic_states::Polynomial;

    fn polynomial(coefficients: &[f64]) -> Polynomial {
        Polynomial::in_one_coordinate(coefficients)
    }

    const MASS: f64 = 1836.0;
    /// `beta` and `ln k`.
    const REFERENCE: [(f64, f64); 2] = [
        (500.0, -21.673_667_359_693_42),
        (1500.0, -22.040_290_347_826_53),
    ];

    /// The overlaps of Hermite functions with an Airy function, in 30 digits by mpmath.
    #[test]
    fn a_harmonic_state_and_a_line_have_their_known_rate() {
        for (sign, slope) in [(1.0, -0.06), (-1.0, 0.06)] {
            let (reactant, product) = (polynomial(&[0.0, 0.0, 0.17]), polynomial(&[0.0575, slope]));
            let coupling = polynomial(&[2e-4, sign * 1e-4]);
            let model = BoundToFree {
                reactant: &reactant,
                product: &product,
                coupling: &coupling,
                mass: MASS,
                minima: [0.0; 2],
                crossing: 0.035,
                product_within: None,
            };
            for (beta, expected) in REFERENCE {
                let got = model.log_rate(beta).unwrap();
                assert!(
                    (got.log_rate - expected).abs() < 1e-6,
                    "{sign} {beta}: {} is not {expected}",
                    got.log_rate
                );
                // Tunnelling at the lower temperature leaves less above the rounding errors.
                assert!(got.error < 1e-3, "{beta}: {:e}", got.error);
            }
        }
    }

    /// A product with a well next to the crossing and a barrier behind it, of 356 and 84 `k_B T`. Up
    /// to 40 `k_B T` above the crossing the sum is 5.9 and 1.5 times too small. The expected values
    /// are from Hermite functions and a power series for the product.
    #[test]
    fn levels_far_above_the_crossing_count_behind_a_barrier() {
        let coupling = polynomial(&[1e-5]);
        for (mass, curvature, product, crossing, expected) in [
            (
                2.0141,
                0.004_060_922_358_081_197,
                [
                    0.083_213_227_889_564_77,
                    -0.171_528_193_844_477_65,
                    0.054_365_350_095_121_334,
                    0.018_231_399_858_783_987,
                ],
                1.493_732_683_560_070_8,
                -75.714_316,
            ),
            (
                1.007_192_7,
                0.015_645_313_585_108_296,
                [
                    0.005_328_720_091_660_881_5,
                    -0.034_396_971_455_816_82,
                    0.052_918_458_650_517_46,
                    0.018_294_025_837_611_87,
                ],
                0.515_062_157_921_214_3,
                -78.841_676,
            ),
        ] {
            let (reactant, product) = (polynomial(&[0.0, 0.0, curvature]), polynomial(&product));
            let model = BoundToFree {
                reactant: &reactant,
                product: &product,
                coupling: &coupling,
                mass: mass * 1822.888_486_209,
                minima: [0.0; 2],
                crossing: reactant.energy(&[crossing]),
                product_within: None,
            };
            let got = model.log_rate(600.001_947_223_142_3).unwrap();
            assert!((got.log_rate - expected).abs() < 1e-3, "{got:?} {expected}");
        }
    }

    /// Behind the barrier the product falls far below the reactant, and its steps have to be short
    /// there too. A heavy atom has a wave in the well of the product that already looks free. The
    /// values are from Numerov steps of 0.04 along both functions, up to where the wave number changes
    /// by less than 5e-4 on its own length.
    #[test]
    fn a_level_below_the_barrier_of_the_product_has_its_known_rate() {
        let coupling = polynomial(&[1e-5]);
        for (mass, reactant, product, crossing, beta, expected) in [
            (
                2_551.806_236_1,
                [
                    0.0,
                    0.0,
                    0.097_109_049_962_881_78,
                    0.0,
                    0.020_268_821_792_537_976,
                ],
                [
                    0.115_642_568_068_292_43,
                    -0.243_494_359_678_049_05,
                    0.234_151_092_791_765_96,
                    -0.065_428_896_466_601_06,
                ],
                0.612_662_674_078_447_9,
                1_578.875_124,
                -73.401_529_5,
            ),
            (
                182_288.85,
                [0.0, 0.0, 0.007_58, 0.0, 0.0],
                [0.0348, -0.0667, 0.023_345, -0.006_67 / 3.0],
                0.599_505_071_053_086_1,
                3_157.750_248,
                -40.616_978,
            ),
        ] {
            let (reactant, product) = (polynomial(&reactant), polynomial(&product));
            let model = BoundToFree {
                reactant: &reactant,
                product: &product,
                coupling: &coupling,
                mass,
                minima: [0.0; 2],
                crossing: reactant.energy(&[crossing]),
                product_within: None,
            };
            let got = model.log_rate(beta).unwrap();
            let away = (got.log_rate - expected).abs();
            assert!(away < 1e-5 && got.error < 1e-4, "{got:?} {expected}");
        }
    }

    /// These rates come from parts of the functions of the reactant that are far below the rounding
    /// error of an eigenvector. The values are from Hermite and Airy functions in 50 digits and, for
    /// the reactant with several wells, from Numerov steps in 45 digits.
    #[test]
    fn a_rate_of_deep_tunnelling_has_its_known_value() {
        let harmonic = [0.0, 0.0, 0.17];
        let wells = [
            0.0,
            0.023_087_132_750_626_44,
            0.001_178_496_449_922_119,
            -0.014_481_364_596_665_288,
            -0.001_476_791_251_180_198_3,
            0.003_403_944_515_029_451_7,
            0.000_797_743_685_634_787_7,
        ];
        let line = [0.096_842_499_115_845_87, -0.069_991_799_309_201_26];
        let hydrogen = 1.007_192_7 * 1822.888_486;
        let [near, far] = [-0.852_457_721_235_544_4, -3.0];
        for (reactant, product, coupling, mass, minima, crossing, beta, expected) in [
            (
                &harmonic[..],
                [0.1, -0.02],
                2e-4,
                MASS,
                [0.0; 2],
                0.0858,
                1500.0,
                -107.670_584_38,
            ),
            (
                &wells,
                line,
                4e-4,
                hydrogen,
                [far, near],
                0.012_173,
                1_400.474_344,
                -65.034_071_7,
            ),
            (
                &wells,
                line,
                4e-4,
                hydrogen,
                [far, near],
                0.012_173,
                1_697.631_910,
                -71.134_727_6,
            ),
        ] {
            let model = BoundToFree {
                reactant: &polynomial(reactant),
                product: &polynomial(&product),
                coupling: &polynomial(&[coupling]),
                mass,
                minima,
                crossing,
                product_within: None,
            };
            let got = model.log_rate(beta).unwrap();
            let away = (got.log_rate - expected).abs();
            assert!(away <= got.error, "{got:?} is not {expected}");
        }
    }

    /// The product far from the reactant only has to be a continuum.
    #[test]
    fn the_product_outside_the_reactant_does_not_change_the_rate() {
        let (reactant, coupling) = (polynomial(&[0.0, 0.0, 0.17]), polynomial(&[2e-4]));
        let line = polynomial(&[0.0575, -0.06]);
        // Bound far away, at 6 bohr.
        let bound = polynomial(&[0.0575, -0.06, 0.0, 0.0, 6.9e-5]);
        let model = |product, product_within| BoundToFree {
            reactant: &reactant,
            product,
            coupling: &coupling,
            mass: MASS,
            minima: [0.0; 2],
            crossing: 0.035,
            product_within,
        };
        let expected = model(&line, None).log_rate(1000.0).unwrap().log_rate;
        assert!(model(&bound, None).log_rate(1000.0).is_err());
        for (product, close) in [(&line, 1e-9), (&bound, 1e-2)] {
            let got = model(product, Some([-1.0, 1.5])).log_rate(1000.0).unwrap();
            assert!((got.log_rate - expected).abs() < close, "{}", got.log_rate);
        }
    }

    #[test]
    fn a_state_without_a_continuum_has_no_exact_rate() {
        let (well, line) = (polynomial(&[0.0, 0.0, 0.1]), polynomial(&[0.05, -0.06]));
        let one = polynomial(&[1e-4]);
        let model = |reactant, product| BoundToFree {
            reactant,
            product,
            coupling: &one,
            mass: MASS,
            minima: [0.0; 2],
            crossing: 0.03,
            product_within: None,
        };
        let refusal = |model: BoundToFree<'_>| model.log_rate(1000.0).unwrap_err().to_string();
        assert!(refusal(model(&well, &well)).contains("continuum"));
        assert!(refusal(model(&well, &one)).contains("closed on one side"));
        assert!(refusal(model(&line, &line)).contains("bound on both sides"));
    }
}
