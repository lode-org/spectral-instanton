//! The path of one crossing between two quadratic surfaces.
//!
//! The path with the time `beta - s` on the reactant and `s` on the product changes the
//! surface where the momenta of both parts are the same. For quadratic surfaces this is a linear
//! equation for the point of the hop, `S(s) x = f(s)`. The path is stationary in `s` too when
//! the surfaces cross at `x`.
//!
//! There can be many such paths when the surfaces cross more than once. The one of a crossing
//! comes from the crossing point at a high temperature, and is followed from there to the
//! temperature of the rate. It can go behind a singularity of `C(s)`, where the integral over the
//! time belongs to another path.

use faer::c64;
use rgsafemath_core::{cos_certified, cosh_certified, exp_certified, ln_certified, repro_dot};

use super::{Correlation, Propagator};
use crate::error::SiError;
use crate::linalg::{eigvalsh_values, solve};

/// `omega beta` of the fastest vibration at the temperature from which a path is followed.
const HOT: f64 = 0.1;
/// First and largest step of `ln beta`, and the smallest one before a path ends.
const STEPS: [f64; 3] = [0.1, 0.2, 1e-6];
/// Largest differences of a path from its extrapolation, in the time as a part of `beta` and in
/// the hop as a part of its distance. A larger one can be another path.
const NEAR: [f64; 2] = [0.02, 0.05];
/// Newton steps at the first temperature and at the later ones.
const NEWTON: [usize; 2] = [25, 6];

/// `S` and `f` in the vibrations of the reactant, and their derivatives by `s`.
struct Balance {
    sums: Vec<f64>,
    force: Vec<f64>,
    sums_by_time: Vec<f64>,
    force_by_time: Vec<f64>,
}

/// A hop in the vibrations of the reactant and the time on the product as a part of `beta`.
struct Point {
    hop: Vec<f64>,
    share: f64,
    /// Sign of the determinant of the equations. It changes where two paths merge.
    positive: bool,
}

impl Correlation {
    /// Time on the product and hopping point, in the coordinates of the surfaces, of the path of
    /// the crossing at the origin. `share` is the part of the time on the product at a high
    /// temperature, where the path is the one of two lines. `None` when no path comes from there.
    pub fn path_from(&self, share: f64) -> Option<(f64, Vec<f64>)> {
        let path = self.follow(share)?;
        Some((path.share * self.beta, self.place(&path.hop)))
    }

    /// A point in the vibrations of the reactant, in the coordinates of the surfaces.
    pub(super) fn place(&self, point: &[f64]) -> Vec<f64> {
        let rows = self.directions.chunks_exact(point.len());
        rows.map(|row| repro_dot(row, point)).collect()
    }

    /// The path from the crossing at a high temperature, at the temperature of the rate. `None`
    /// when the origin is not next to the lowest crossing around it, or when the path merges with
    /// another one on the way.
    fn follow(&self, share: f64) -> Option<Point> {
        let frequencies = self.states.iter().flat_map(|state| &state.frequencies);
        let fastest = frequencies.map(|w| w.re + w.im).fold(0.0, f64::max);
        let n = self.states[0].slopes.len();
        let mut beta = self.beta.min(HOT / fastest);
        let hop = vec![0.0; n];
        let start = Point {
            hop,
            share,
            positive: true,
        };
        let mut last = self.newton(beta, start, NEWTON[0])?;
        if !self.is_lowest_crossing(beta, &last) {
            return None;
        }
        let mut slope = (vec![0.0; n], 0.0);
        let mut step = STEPS[0];
        while beta < self.beta {
            let left = ln_certified(self.beta / beta);
            let (here, next) = if step < left {
                (step, beta * exp_certified(step))
            } else {
                (left, self.beta)
            };
            let ahead = |x: &[f64]| -> Vec<f64> {
                let pairs = x.iter().zip(&slope.0);
                pairs.map(|(x, slope)| x + slope * here).collect()
            };
            let guess = Point {
                hop: ahead(&last.hop),
                share: last.share + slope.1 * here,
                positive: last.positive,
            };
            let (guessed, share) = (guess.hop.clone(), guess.share);
            let found = self.newton(next, guess, NEWTON[1]).filter(|found| {
                found.positive == last.positive
                    && !self.went_through_infinity([(beta, &last), (next, found)])
                    && (found.share - share).abs() <= NEAR[0]
                    && apart(&found.hop, &guessed) <= NEAR[1] * (1.0 + size(&last.hop))
            });
            let Some(found) = found else {
                step = 0.5 * here;
                if step < STEPS[2] {
                    return None;
                }
                continue;
            };
            let moved = found.hop.iter().zip(&last.hop);
            slope = (
                moved.map(|(new, old)| (new - old) / here).collect(),
                (found.share - last.share) / here,
            );
            last = found;
            beta = next;
            step = (1.6 * here).min(STEPS[1]);
        }
        Some(last)
    }

    /// Whether the turning point of a path was at infinity between two temperatures. Along a
    /// vibration that bends down it is as far from the top as the hop, divided by the cosine of
    /// half the turn. The hop can stay where it is while the cosine changes its sign, and then
    /// the second path is another one. Both change it together where the hop passes the top.
    fn went_through_infinity(&self, ends: [(f64, &Point); 2]) -> bool {
        let signs = ends.map(|(beta, point)| {
            let times = [(1.0 - point.share) * beta, point.share * beta];
            let places = [point.hop.clone(), self.to_product(&point.hop)];
            let states = self.states.iter().zip(times).zip(places);
            let signs = states.flat_map(|((modes, time), places)| {
                let modes = modes.frequencies.iter().zip(&modes.slopes).zip(places);
                let falling = modes.filter(|((w, _), _)| w.im != 0.0);
                falling.map(move |((w, slope), x)| {
                    let turn = cos_certified(0.5 * w.im * time);
                    [turn > 0.0, slope + (*w * *w).re * x < 0.0]
                })
            });
            signs.collect::<Vec<[bool; 2]>>()
        });
        let mut both = signs[0].iter().zip(&signs[1]);
        both.any(|(old, new)| old[0] != new[0] && old[1] == new[1])
    }

    /// Whether the action rises in every direction of the hop in which the surfaces stay crossed.
    /// At a high temperature this is a minimum of the energy on the seam, and it stays so as long
    /// as the path does not merge with another one.
    fn is_lowest_crossing(&self, beta: f64, at: &Point) -> bool {
        let n = at.hop.len();
        let sums = self.balance(beta, at.share * beta).sums;
        let slope = self.gap_and_slope(&at.hop).1;
        let mut bordered = Vec::with_capacity((n + 1) * (n + 1));
        for (row, slope) in sums.chunks_exact(n).zip(&slope) {
            bordered.extend_from_slice(row);
            bordered.push(*slope);
        }
        bordered.extend_from_slice(&slope);
        bordered.push(0.0);
        let negative = |values: Vec<f64>| values.iter().filter(|value| **value < 0.0).count();
        eigvalsh_values(&bordered, n + 1).is_ok_and(|values| negative(values) == 1)
    }

    /// Newton iteration for the hop and the time together. At a fixed time the hop has no solution
    /// at a singularity of `S`, and a path goes through it.
    fn newton(&self, beta: f64, start: Point, most: usize) -> Option<Point> {
        let Point {
            mut hop, mut share, ..
        } = start;
        let n = hop.len();
        for _ in 0..most {
            let balance = self.balance(beta, share * beta);
            let (gap, slope) = self.gap_and_slope(&hop);
            let mut matrix = Vec::with_capacity((n + 1) * (n + 1));
            let mut right = Vec::with_capacity(n + 1);
            for i in 0..n {
                let row = i * n..(i + 1) * n;
                let of = |matrix: &[f64]| repro_dot(&matrix[row.clone()], &hop);
                matrix.extend_from_slice(&balance.sums[row.clone()]);
                matrix.push(beta * (of(&balance.sums_by_time) - balance.force_by_time[i]));
                right.push(balance.force[i] - of(&balance.sums));
            }
            matrix.extend_from_slice(&slope);
            matrix.push(0.0);
            right.push(-gap);
            let (step, positive) = solve_with_sign(matrix, right)?;
            let (change, along) = step.split_at(n);
            for (x, change) in hop.iter_mut().zip(change) {
                *x += change;
            }
            share += along[0];
            if size(change) < 1e-9 * (1.0 + size(&hop)) && along[0].abs() < 1e-10 {
                return Some(Point {
                    hop,
                    share,
                    positive,
                });
            }
        }
        None
    }

    fn balance(&self, beta: f64, s: f64) -> Balance {
        let n = self.states[0].slopes.len();
        let mut balance = Balance {
            sums: vec![0.0; n * n],
            force: vec![0.0; n],
            sums_by_time: vec![0.0; n * n],
            force_by_time: vec![0.0; n],
        };
        for (state, (time, sign)) in [(beta - s, -1.0), (s, 1.0)].into_iter().enumerate() {
            let modes = &self.states[state];
            for (k, (w, slope)) in modes.frequencies.iter().zip(&modes.slopes).enumerate() {
                let mode = Propagator::new(*w, c64::new(time, 0.0));
                let by_time = sign * 0.5 / cosh(*w, 0.5 * time).powi(2);
                let share = |i: usize| match state {
                    0 => f64::from(u8::from(i == k)),
                    _ => self.turn[i * n + k],
                };
                for i in 0..n {
                    balance.force[i] -= mode.pull.re * slope * share(i);
                    balance.force_by_time[i] -= by_time * slope * share(i);
                    for j in 0..n {
                        let both = share(i) * share(j);
                        balance.sums[i * n + j] += mode.tanh.re * both;
                        balance.sums_by_time[i * n + j] += by_time * (*w * *w).re * both;
                    }
                }
            }
        }
        balance
    }

    /// The point where the path at the product time `s` changes from one surface to the other,
    /// in the vibrations of the reactant.
    pub(super) fn hop(&self, s: f64) -> Result<Vec<f64>, SiError> {
        let Balance { sums, force, .. } = self.balance(self.beta, s);
        solve(&sums, force.len(), &force)
    }

    /// Energy of the product minus that of the reactant at a point in the vibrations of the
    /// reactant.
    pub(super) fn gap(&self, point: &[f64]) -> f64 {
        self.gap_and_slope(point).0
    }

    fn gap_and_slope(&self, point: &[f64]) -> (f64, Vec<f64>) {
        let n = point.len();
        let of = |state: usize, places: &[f64]| {
            let modes = &self.states[state];
            let linear = repro_dot(&modes.slopes, places);
            let bends = modes.frequencies.iter().zip(places);
            let bend: Vec<f64> = bends.map(|(w, x)| (*w * *w).re * x).collect();
            let energy = modes.energy + linear + 0.5 * repro_dot(&bend, places);
            let slope: Vec<f64> = modes.slopes.iter().zip(&bend).map(|(g, b)| g + b).collect();
            (energy, slope)
        };
        let (reactant, own) = of(0, point);
        let (product, other) = of(1, &self.to_product(point));
        let slope = (0..n)
            .map(|i| repro_dot(&self.turn[i * n..(i + 1) * n], &other) - own[i])
            .collect();
        (product - reactant, slope)
    }

    /// A point in the vibrations of the product.
    fn to_product(&self, point: &[f64]) -> Vec<f64> {
        let n = point.len();
        (0..n)
            .map(|k| (0..n).map(|i| self.turn[i * n + k] * point[i]).sum())
            .collect()
    }
}

fn cosh(w: c64, t: f64) -> f64 {
    if w.im == 0.0 {
        cosh_certified(w.re * t)
    } else {
        cos_certified(w.im * t)
    }
}

fn size(x: &[f64]) -> f64 {
    repro_dot(x, x).sqrt()
}

fn apart(a: &[f64], b: &[f64]) -> f64 {
    let step: Vec<f64> = a.iter().zip(b).map(|(a, b)| a - b).collect();
    size(&step)
}

/// Solution of `a x = b` for a row-major `a`, and whether its determinant is positive.
fn solve_with_sign(mut a: Vec<f64>, mut b: Vec<f64>) -> Option<(Vec<f64>, bool)> {
    let n = b.len();
    let mut positive = true;
    for k in 0..n {
        let largest = |i: &usize, j: &usize| a[i * n + k].abs().total_cmp(&a[j * n + k].abs());
        let pivot = (k..n).max_by(largest)?;
        if pivot != k {
            for j in 0..n {
                a.swap(k * n + j, pivot * n + j);
            }
            b.swap(k, pivot);
            positive = !positive;
        }
        let top = a[k * n + k];
        if !top.is_finite() || top == 0.0 {
            return None;
        }
        positive ^= top < 0.0;
        for i in k + 1..n {
            let part = a[i * n + k] / top;
            for j in k + 1..n {
                a[i * n + j] -= part * a[k * n + j];
            }
            b[i] -= part * b[k];
        }
    }
    for k in (0..n).rev() {
        let known: f64 = (k + 1..n).map(|j| a[k * n + j] * b[j]).sum();
        b[k] = (b[k] - known) / a[k * n + k];
    }
    b.iter().all(|x| x.is_finite()).then_some((b, positive))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;

    /// Slope and row-major Hessian of a surface with two coordinates.
    type Surface = ([f64; 2], [f64; 4]);

    fn correlation([reactant, product]: &[Surface; 2], beta: f64) -> Correlation {
        let surfaces = [reactant, product].map(|(slope, hessian)| (0.0, &slope[..], &hessian[..]));
        Correlation::new(surfaces, beta).unwrap()
    }

    /// The surfaces cross at the hop, and the action does not change with the time and the hop.
    /// The path of the crossing can go behind the singularity of a product that bends down.
    #[test]
    fn a_path_belongs_to_the_crossing_that_it_comes_from() {
        let bound = ([3.0, 0.1], [1.0, 0.2, 0.2, 0.5]);
        for (product, beta, converges) in [
            (([-1.0, 0.3], [1.3, -0.1, -0.1, 0.8]), 3.0, true),
            (([-1.0, 0.3], [-1.0, 0.1, 0.1, 2.0]), 6.0, false),
        ] {
            let correlation = correlation(&[bound, product], beta);
            let path = correlation.follow(0.75).unwrap();
            let time = path.share * beta;
            assert!(correlation.gap(&path.hop).abs() < 1e-9);
            assert!(apart(&correlation.hop(time).unwrap(), &path.hop) < 1e-9);
            assert_eq!(correlation.log_start(time).is_some(), converges);
        }
    }

    /// Both ways round last at most half a period of the direction that bends down. The hop of
    /// this path does not move with the temperature, so only its turning points show the end.
    #[test]
    fn a_path_ends_where_its_turning_points_are_at_infinity() {
        let hessian = [-1.0, 0.0, 0.0, 1.0];
        let surfaces = [([1.0, 0.0], hessian), ([-1.0, 0.0], hessian)];
        assert!(correlation(&surfaces, 1.9 * PI).path_from(0.5).is_some());
        assert!(correlation(&surfaces, 2.1 * PI).path_from(0.5).is_none());
    }

    /// The crossing point is the lowest one around it while the seam bends up. Otherwise no
    /// instanton comes from there.
    #[test]
    fn a_saddle_of_the_seam_is_not_the_start_of_a_path() {
        for (across, followed) in [(1.0, true), (-3.0, false)] {
            let surfaces = [
                ([1.0, 0.0], [1.0, 0.0, 0.0, 1.0]),
                ([-1.0, 0.0], [1.0, 0.0, 0.0, across]),
            ];
            assert_eq!(correlation(&surfaces, 1.0).follow(0.5).is_some(), followed);
        }
    }
}
