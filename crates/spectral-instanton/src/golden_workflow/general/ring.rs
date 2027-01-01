//! Closed paths between two quadratic surfaces.
//!
//! A path has beads on the reactant for the time `beta - z` and on the product for the time
//! `z`. Between two quadratic surfaces the weight of all paths is one Gaussian function, whose
//! integral is the correlation function `C0(z)`. This module has that function, and it draws
//! paths from it. At a complex time the paths are complex too: each direction of the Gaussian
//! is turned until its phase is gone, except for those that would go too far away from the
//! real surfaces. These stay on real paths and keep their phase.

use std::f64::consts::PI;

use faer::linalg::solvers::DenseSolveCore;
use faer::prelude::Solve;
use faer::{c64, Col, Mat, Side};

use super::quadratic::{failed, Coordinate, Quadratic, Turns};
use crate::error::SiError;

/// Beads for the correlation function alone. The propagator is exact for any number of them.
pub(super) const FEW: [usize; 2] = [6, 6];
/// Smallest over middle decay of the Gaussian that a common turn has to leave.
const DECAY: f64 = 0.15;
/// Shares of the whole turn that are tried.
const SHARES: [f64; 8] = [0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0];
/// Most of the phase that may stay in the paths, as the logarithm of what it takes away.
const MOST_PHASE: f64 = 2.5;
const FREE_PHASE: f64 = 0.2;

/// One or two quadratic surfaces around which the paths are drawn. One is the reactant alone.
#[derive(Clone, Debug)]
pub(super) struct Shape {
    pub states: Vec<Quadratic>,
    pub turns: Option<Turns>,
    pub beta: f64,
}

/// The exponent `x A x / 2 + L x + constant` of the Gaussian, across the turns.
struct Form {
    matrix: Mat<c64>,
    linear: Col<c64>,
    constant: c64,
    /// Unit vectors that turn the whole path, one in each column.
    turned: Mat<f64>,
    beads: usize,
}

impl Form {
    /// The logarithm of the integral, for the determinant `log_determinant` and the solution
    /// `middle` of `A x = -L`. The volume of the turns is not in it.
    fn log_integral(&self, log_determinant: c64, middle: &Col<c64>) -> c64 {
        let turns = self.turned.ncols() as f64;
        let free = self.linear.nrows() as f64 - turns;
        let pull = (0..middle.nrows()).fold(ZERO, |sum, k| sum + self.linear[k] * middle[k]);
        let turned = 0.5 * turns * (self.beads as f64).ln();
        c64::new(0.5 * free * (2.0 * PI).ln() + turned, 0.0)
            - (log_determinant + pull) * 0.5
            - self.constant
    }

    fn real(&self) -> (Mat<f64>, Col<f64>) {
        let size = self.linear.nrows();
        (
            Mat::from_fn(size, size, |i, j| self.matrix[(i, j)].re),
            Col::from_fn(size, |k| self.linear[k].re),
        )
    }
}

const ZERO: c64 = c64::new(0.0, 0.0);

impl Shape {
    pub fn dimension(&self) -> usize {
        self.states[0].gradient.nrows()
    }

    /// Steps of the time on both surfaces.
    fn steps(&self, beads: [usize; 2], time: c64) -> [c64; 2] {
        let whole = c64::new(self.beta, 0.0) - time;
        [whole / beads[0] as f64, time / beads[1].max(1) as f64]
    }

    fn form(&self, beads: [usize; 2], time: c64) -> Form {
        let d = self.dimension();
        let all = beads[0] + beads[1];
        let mut matrix = Mat::<c64>::zeros(all * d, all * d);
        let mut linear = Col::<c64>::zeros(all * d);
        let mut constant = ZERO;
        let mut first = 0;
        for ((state, count), step) in self.states.iter().zip(beads).zip(self.steps(beads, time)) {
            let step = state.step(step);
            constant += step.constant * count as f64;
            for bead in first..first + count {
                let (from, to) = (bead * d, (bead + 1) % all * d);
                for j in 0..d {
                    linear[from + j] += step.linear[j];
                    linear[to + j] += step.linear[j];
                    for i in 0..d {
                        let (own, mixed) = (step.own[(i, j)], step.mixed[(i, j)]);
                        for (row, column, entry) in [
                            (from, from, own),
                            (to, to, own),
                            (from, to, -mixed),
                            (to, from, -mixed),
                        ] {
                            let at = &mut matrix[(row + i, column + j)];
                            *at += entry;
                        }
                    }
                }
            }
            first += count;
        }
        let turned = self.turns.as_ref().map_or_else(
            || Mat::zeros(all * d, 0),
            |turns| {
                Mat::from_fn(all * d, turns.count(), |i, k| {
                    turns.directions[(k, i % d)] / (all as f64).sqrt()
                })
            },
        );
        let mut form = Form {
            matrix,
            linear,
            constant,
            turned,
            beads: all,
        };
        form.keep_from_turning();
        form
    }

    /// Logarithm of `C0` at a complex time. Its imaginary part is known up to `pi`.
    fn log_at(&self, beads: [usize; 2], time: c64) -> c64 {
        let form = self.form(beads, time);
        let lu = form.matrix.partial_piv_lu();
        let mut log_determinant = (0..form.linear.nrows())
            .map(|k| lu.U()[(k, k)].ln())
            .fold(ZERO, |sum, part| sum + part);
        if odd(lu.P().arrays().0) {
            log_determinant.im += PI;
        }
        let middle = -lu.solve(&form.linear);
        form.log_integral(log_determinant, &middle)
    }

    /// Logarithm of `C0` with some beads over that with others. It is zero for surfaces that a
    /// turn of the molecule does not change, and small for fitted ones.
    pub fn log_ratio(&self, beads: [usize; 2], other: [usize; 2], time: c64) -> c64 {
        let mut ratio = self.log_at(beads, time) - self.log_at(other, time);
        ratio.im -= PI * (ratio.im / PI).round();
        ratio
    }

    /// Logarithm of `C0` at a real time. None where the integral does not exist.
    fn log_at_real(&self, beads: [usize; 2], time: f64) -> Option<f64> {
        let form = self.form(beads, c64::new(time, 0.0));
        let (matrix, linear) = form.real();
        let factor = matrix.llt(Side::Lower).ok()?;
        let diagonal = factor.L().diagonal().column_vector();
        let log_determinant = 2.0 * diagonal.iter().map(|part| part.ln()).sum::<f64>();
        let middle = factor.solve(&linear);
        let middle = Col::from_fn(middle.nrows(), |k| c64::new(-middle[k], 0.0));
        let log = form
            .log_integral(c64::new(log_determinant, 0.0), &middle)
            .re;
        log.is_finite().then_some(log)
    }

    /// Logarithm of `C0` at a real time where the path on both surfaces has a weight.
    pub fn log_start(&self, time: f64) -> Option<f64> {
        (time > 0.0 && time < self.beta)
            .then(|| self.log_at_real(FEW, time))
            .flatten()
    }

    /// Whether the weight of the paths at a real time is finite.
    pub fn is_finite(&self, beads: [usize; 2], time: f64) -> bool {
        self.log_at_real(beads, time).is_some()
    }

    /// The time next to `start` at which `C0` is smallest, and the width of its decay.
    /// None where there is no smallest value between 0 and `beta`.
    pub fn smallest(&self, start: f64) -> Option<(f64, f64)> {
        let beta = self.beta;
        let (mut time, mut best) = (start, self.log_start(start)?);
        let mut step = 0.01 * beta;
        while step > 1e-4 * beta {
            let lower = [time + step, time - step]
                .into_iter()
                .find_map(|time| Some((time, self.log_start(time).filter(|v| *v < best - 1e-13)?)));
            step = if let Some((lower, value)) = lower {
                (time, best) = (lower, value);
                (1.6 * step).min(0.08 * beta)
            } else {
                step / 3.0
            };
        }
        let step = (1e-3 * beta).min(0.4 * time.min(beta - time));
        let [up, down] = [step, -step].map(|step| self.log_start(time + step));
        let bend = (up? + down? - 2.0 * best) / (step * step);
        (bend > 0.0).then(|| (time, bend.sqrt()))
    }

    /// The time next to `start` at which there is a value.
    pub fn time_near(&self, start: f64) -> Option<f64> {
        let mut times: Vec<f64> = [0.01, 0.03, 0.06, 0.97, 0.99]
            .into_iter()
            .chain((2..19).map(|k| 0.05 * f64::from(k)))
            .map(|share| share * self.beta)
            .chain([start])
            .collect();
        times.sort_by(|a, b| (a - start).abs().total_cmp(&(b - start).abs()));
        times
            .into_iter()
            .find(|time| self.log_start(*time).is_some())
    }

    /// Logarithm of `C0` over its value at the real time `time`, at times apart by `step / width`.
    pub fn along(&self, time: f64, width: f64, step: f64, count: usize) -> Vec<c64> {
        let mut start = ZERO;
        let mut angles = [0.0; 2];
        let mut out = Vec::with_capacity(count);
        for k in 0..count {
            let time = c64::new(time, k as f64 * step / width);
            let log = self.log_at(FEW, time);
            if k == 0 {
                start = log;
            }
            let mut angle = log.im - start.im;
            if k > 0 {
                // The angle goes on as it did before.
                angle += PI * ((2.0 * angles[1] - angles[0] - angle) / PI).round();
            }
            angles = [angles[1], angle];
            out.push(c64::new((log.re - start.re).min(50.0), angle));
        }
        out
    }

    /// The paths at a real time. None where their weight is no decaying function.
    pub fn paths(&self, beads: [usize; 2], time: f64) -> Result<Option<Paths<f64>>, SiError> {
        let form = self.form(beads, c64::new(time, 0.0));
        let (matrix, linear) = form.real();
        let eigen = matrix
            .self_adjoint_eigen(Side::Lower)
            .map_err(|_| failed("the paths between two quadratic surfaces"))?;
        let values = eigen.S().column_vector();
        if values[0].is_nan() || values[0] <= 0.0 {
            return Ok(None);
        }
        let size = linear.nrows();
        let modes = eigen.U();
        // The symmetric root keeps each number of a walker with its bead.
        let half = Mat::from_fn(size, size, |i, k| modes[(i, k)] * values[k].powf(-0.25));
        let spread = &half * half.transpose();
        let turned = modes.transpose() * &linear;
        let turned = Col::from_fn(size, |k| -turned[k] / values[k]);
        let middle = modes * turned;
        let log_determinant = values.iter().map(|value| value.ln()).sum::<f64>();
        let complex = Col::from_fn(size, |k| c64::new(middle[k], 0.0));
        let log = form
            .log_integral(c64::new(log_determinant, 0.0), &complex)
            .re;
        let steps = self.steps(beads, c64::new(time, 0.0));
        Ok(Some(Paths {
            beads,
            dimension: self.dimension(),
            weights: weights(beads, steps).map(|part| part.iter().map(|w| w.re).collect()),
            moves: without(&form.turned, spread.clone()),
            middle,
            spread,
            log,
            rest: None,
        }))
    }

    /// The paths at a complex time, from the `real` paths of its real part. `size` is the time
    /// over the decay of `C0`. The numbers of a walker mean the same as in `before`.
    pub fn complex_paths(
        &self,
        real: &Paths<f64>,
        time: c64,
        size: f64,
        before: &Mat<c64>,
    ) -> Result<(Paths<c64>, Mat<c64>), SiError> {
        let what = "the paths at a complex time";
        let form = self.form(real.beads, time);
        let all = form.linear.nrows();
        let spread = to_complex(&real.spread);
        let moved = &form.matrix * to_complex_column(&real.middle);
        let pull = &form.linear + moved;
        let quadratic = symmetric(spread.transpose() * &form.matrix * &spread);
        let turn = common_turn(&quadratic).ok_or_else(|| failed(what))?;
        let (spread, quadratic) = match turn {
            None => (spread, quadratic),
            Some(turn) => (
                &spread * &turn,
                symmetric(turn.transpose() * &quadratic * &turn),
            ),
        };

        // Directions along which the form is a sum of (1 + i phase) u u / 2 + slope u.
        let decay = Mat::from_fn(all, all, |i, j| quadratic[(i, j)].re);
        let factor = decay.llt(Side::Lower).map_err(|_| failed(what))?;
        let inverse = {
            let mut inverse = Mat::<f64>::identity(all, all);
            let upper = factor.L().transpose();
            upper.solve_upper_triangular_in_place(inverse.as_mut());
            inverse
        };
        let phases = Mat::from_fn(all, all, |i, j| quadratic[(i, j)].im);
        let phases = inverse.transpose() * phases * &inverse;
        let eigen = phases
            .self_adjoint_eigen(Side::Lower)
            .map_err(|_| failed(what))?;
        let modes = to_complex(&(inverse * eigen.U()));
        let ways = &spread * modes;
        let slopes = ways.transpose() * pull;

        let ways_of: Vec<Way> = (0..all)
            .map(|k| Way::new(eigen.S()[k], slopes[k]))
            .collect();
        let widest: Vec<f64> = (0..all)
            .map(|k| {
                let column: Vec<f64> = ways.col(k).iter().map(|part| part.norm_sqr()).collect();
                let beads = column.chunks_exact(real.dimension);
                let bead = beads
                    .map(|bead| bead.iter().sum::<f64>())
                    .fold(0.0, f64::max);
                bead.sqrt() * (ways_of[k].middle.im.abs() + ways_of[k].width.im.abs())
            })
            .collect();
        let mut order: Vec<usize> = (0..all).collect();
        order.sort_by(|a, b| widest[*b].total_cmp(&widest[*a]));
        let mut room = (0.5 * size * size).min(MOST_PHASE) + FREE_PHASE;
        let mut stays = vec![false; all];
        for k in order {
            if ways_of[k].loss <= room {
                stays[k] = true;
                room -= ways_of[k].loss;
            }
        }

        let turned = Mat::from_fn(all, all, |i, k| {
            if stays[k] {
                ways[(i, k)]
            } else {
                ways[(i, k)] * ways_of[k].width
            }
        });
        let order = {
            let shared = turned.adjoint() * before;
            let shared = Mat::from_fn(all, all, |i, j| shared[(i, j)].re);
            let svd = shared.svd().map_err(|_| failed(what))?;
            svd.U() * svd.V().transpose()
        };
        let starts = Col::from_fn(all, |k| {
            if stays[k] {
                c64::new(-slopes[k].re, 0.0)
            } else {
                ways_of[k].middle
            }
        });
        let middle = to_complex_column(&real.middle) + &ways * starts;
        let turned = turned * to_complex(&order);
        let staying: Vec<usize> = (0..all).filter(|k| stays[*k]).collect();
        let constant = staying.iter().map(|k| ways_of[*k].log_integral);
        let paths = Paths {
            beads: real.beads,
            dimension: real.dimension,
            weights: weights(real.beads, self.steps(real.beads, time)),
            moves: without(&form.turned, turned.clone()),
            middle,
            spread: Mat::zeros(0, 0),
            log: f64::NAN,
            rest: Some(Rest {
                rows: Mat::from_fn(staying.len(), all, |i, j| order[(staying[i], j)]),
                forms: staying.iter().map(|k| ways_of[*k].form).collect(),
                slopes: staying.iter().map(|k| slopes[*k]).collect(),
                constant: constant.fold(ZERO, |sum, part| sum + part),
            }),
        };
        Ok((paths, turned))
    }
}

/// A direction of the Gaussian with the form `f u u / 2 + slope u`.
struct Way {
    form: c64,
    /// The middle and the width of the turned direction without a phase.
    middle: c64,
    width: c64,
    /// What the direction takes away by its phase where it is not turned.
    loss: f64,
    log_integral: c64,
}

impl Way {
    fn new(phase: f64, slope: c64) -> Self {
        let form = c64::new(1.0, phase);
        let square = slope * slope / form * 0.5;
        Self {
            form,
            middle: -slope / form,
            width: form.sqrt().inv(),
            loss: 0.5 * slope.re * slope.re - square.re + 0.25 * phase.mul_add(phase, 1.0).ln(),
            log_integral: form.ln() * 0.5 - square,
        }
    }
}

/// The paths `middle + moves z` for independent normal numbers `z`.
#[derive(Clone)]
pub(super) struct Paths<T> {
    pub beads: [usize; 2],
    pub dimension: usize,
    /// Weight of each bead in the integral of an energy over the time, the first bead again at
    /// the end.
    pub weights: [Vec<T>; 2],
    middle: Col<T>,
    moves: Mat<T>,
    spread: Mat<f64>,
    /// Logarithm of `C0`, at a real time only and without the volume of the turns.
    pub log: f64,
    rest: Option<Rest>,
}

impl Paths<f64> {
    /// What the numbers of a walker mean, for the first complex time after this real one.
    pub fn meaning(&self) -> Mat<c64> {
        to_complex(&self.spread)
    }
}

/// The part of the weight that the normal numbers do not have.
#[derive(Clone)]
struct Rest {
    rows: Mat<f64>,
    forms: Vec<c64>,
    slopes: Vec<c64>,
    constant: c64,
}

impl<T: Coordinate> Paths<T> {
    pub fn numbers(&self) -> usize {
        self.middle.nrows()
    }

    /// Paths of walkers with their numbers `z` one after the other, in the same order.
    pub fn of(&self, z: &[f64]) -> Mat<T> {
        let numbers = self.numbers();
        let walkers = z.len() / numbers;
        let z = Mat::from_fn(numbers, walkers, |i, j| T::from_real(z[j * numbers + i]));
        let mut out = &self.moves * z;
        for mut column in out.col_iter_mut() {
            column += &self.middle;
        }
        out
    }

    /// The logarithm of the weight that the numbers `z` of each walker leave out.
    pub fn rest(&self, z: &[f64]) -> Option<Vec<c64>> {
        let rest = self.rest.as_ref()?;
        let numbers = self.numbers();
        let z = faer::MatRef::from_column_major_slice(z, numbers, z.len() / numbers);
        let ways = &rest.rows * z;
        let of = |k: usize| {
            let ways = ways.col(k).iter().zip(&rest.forms).zip(&rest.slopes);
            ways.fold(rest.constant, |sum, ((z, form), slope)| {
                let u = z - slope.re;
                sum + c64::new(0.5 * z * z, 0.0) - *form * (0.5 * u * u) - *slope * u
            })
        };
        Some((0..ways.ncols()).map(of).collect())
    }
}

impl Form {
    /// Takes the turns of the whole path out of the form, and gives them the curvature one.
    fn keep_from_turning(&mut self) {
        if self.turned.ncols() == 0 {
            return;
        }
        let turned = to_complex(&self.turned);
        self.matrix = without(
            &self.turned,
            std::mem::replace(&mut self.matrix, Mat::new()),
        );
        let right = &self.matrix * &turned;
        self.matrix -= right * turned.transpose();
        self.matrix += &turned * turned.transpose();
        let along = turned.transpose() * &self.linear;
        self.linear -= &turned * along;
    }
}

/// `matrix` without its part along the columns of `turned`.
fn without<T: Coordinate>(turned: &Mat<f64>, matrix: Mat<T>) -> Mat<T> {
    if turned.ncols() == 0 {
        return matrix;
    }
    let turned = Mat::from_fn(turned.nrows(), turned.ncols(), |i, j| {
        T::from_real(turned[(i, j)])
    });
    let along = turned.transpose() * &matrix;
    matrix - turned * along
}

/// Weights of the trapezoidal rule on both surfaces.
fn weights(beads: [usize; 2], steps: [c64; 2]) -> [Vec<c64>; 2] {
    [0, 1].map(|state| {
        let mut out = vec![steps[state]; beads[state] + 1];
        out[0] *= 0.5;
        out[beads[state]] *= 0.5;
        if beads[state] == 0 {
            out.clear();
        }
        out
    })
}

/// The power `matrix^(-r / 2)` with the smallest `r` after which the form decays along all real
/// directions. `Some(None)` where it does already.
fn common_turn(matrix: &Mat<c64>) -> Option<Option<Mat<c64>>> {
    let size = matrix.nrows();
    let decays = |matrix: &Mat<c64>| {
        let real = Mat::from_fn(size, size, |i, j| {
            0.5 * (matrix[(i, j)].re + matrix[(j, i)].re)
        });
        let values = real.self_adjoint_eigenvalues(Side::Lower);
        values.is_ok_and(|values| values[0] > DECAY * values[size / 2])
    };
    if decays(matrix) {
        return Some(None);
    }
    let eigen = matrix.eigen().ok()?;
    let inverse = eigen.U().partial_piv_lu().inverse();
    let power = |power: f64| {
        let scaled = Mat::from_fn(size, size, |i, k| {
            eigen.U()[(i, k)] * (eigen.S()[k].ln() * power).exp()
        });
        scaled * &inverse
    };
    let share = SHARES[1..]
        .iter()
        .find(|share| decays(&power(1.0 - **share)))
        .unwrap_or(&1.0);
    let turn = power(-0.5 * share);
    let finite = turn.col_iter().all(|column| {
        column
            .iter()
            .all(|part| part.re.is_finite() && part.im.is_finite())
    });
    finite.then_some(Some(turn))
}

fn symmetric(matrix: Mat<c64>) -> Mat<c64> {
    Mat::from_fn(matrix.nrows(), matrix.ncols(), |i, j| {
        (matrix[(i, j)] + matrix[(j, i)]) * 0.5
    })
}

fn to_complex(matrix: &Mat<f64>) -> Mat<c64> {
    Mat::from_fn(matrix.nrows(), matrix.ncols(), |i, j| {
        c64::new(matrix[(i, j)], 0.0)
    })
}

fn to_complex_column(column: &Col<f64>) -> Col<c64> {
    Col::from_fn(column.nrows(), |k| c64::new(column[k], 0.0))
}

/// Whether an order of numbers is an odd number of exchanges.
fn odd(order: &[usize]) -> bool {
    let mut seen = vec![false; order.len()];
    let mut exchanges = 0;
    for start in 0..order.len() {
        let mut at = start;
        while !seen[at] {
            seen[at] = true;
            at = order[at];
            exchanges += usize::from(at != start);
        }
    }
    exchanges % 2 == 1
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// Two coordinates with other frequencies and directions on each surface, and the values of
    /// an independent program with an integral over a fine grid. The second product is unstable.
    pub fn pair(scale: f64, product: [f64; 4], beta: f64) -> Shape {
        let state = |slope: [f64; 2], curvature: [f64; 4]| {
            let curvature = Mat::from_fn(2, 2, |i, j| curvature[2 * i + j]);
            let slope = Col::from_fn(2, |k| scale * slope[k]);
            Quadratic::new(1.5 * scale, slope, curvature).unwrap()
        };
        Shape {
            states: vec![
                state([1.0, 0.4], [1.0, 0.2, 0.2, 0.5]),
                state([-1.2, 0.3], product),
            ],
            turns: None,
            beta,
        }
    }

    pub const BOUND: [f64; 4] = [1.3, -0.1, -0.1, 0.8];
    pub const UNSTABLE: [f64; 4] = [-0.3, 0.1, 0.1, 0.7];

    #[test]
    fn a_pair_has_the_values_of_a_fine_grid() {
        let bound = pair(8.0, BOUND, 3.0);
        let (time, _) = bound.smallest(1.5).unwrap();
        assert!((time - 1.383_833_863_082).abs() < 1e-3, "{time}");
        let log = bound.log_start(1.383_833_863_082).unwrap();
        assert!((log + 4.840_038_648_866).abs() < 1e-9, "{log}");

        let unstable = pair(2.0, UNSTABLE, 4.0);
        for time in [0.98, 1.181, 1.38] {
            let logs = unstable.along(time, 10.0, 0.5, 400);
            let ends = 0.5 * (logs[0].exp().re + logs[399].exp().re);
            let sum = logs.iter().map(|log| log.exp().re).sum::<f64>() - ends;
            let integral = unstable.log_start(time).unwrap() + (0.1 * sum).ln();
            assert!((integral + 11.063_069).abs() < 1e-4, "{time}: {integral}");
        }
    }

    /// The propagator is exact, so the number of beads does not matter.
    #[test]
    fn beads_do_not_change_a_pair() {
        let pair = pair(2.0, UNSTABLE, 4.0);
        for time in [c64::new(1.2, 0.0), c64::new(1.2, 0.7)] {
            let ratio = pair.log_ratio([8, 4], [3, 9], time);
            assert!(ratio.norm() < 1e-10, "{ratio}");
        }
    }

    /// The numbers of a walker and what they leave out have the integral of the form.
    #[test]
    fn complex_paths_have_the_weight_of_the_form() {
        let pair = pair(2.0, UNSTABLE, 4.0);
        let (start, width) = pair.smallest(1.2).unwrap();
        let beads = [4, 4];
        let real = pair.paths(beads, start).unwrap().unwrap();
        let mut meaning = real.meaning();
        for node in [0.5, 1.5, 3.0] {
            let time = c64::new(start, node / width);
            let (paths, next) = pair.complex_paths(&real, time, node, &meaning).unwrap();
            meaning = next;
            let form = pair.form(beads, time);
            let log = pair.log_at(beads, time);
            let numbers = paths.numbers();
            for walker in 0..5 {
                let z: Vec<f64> = (0..numbers)
                    .map(|k| ((3 * walker + 7 * k) as f64).sin())
                    .collect();
                let x = paths.of(&z);
                let x = x.col(0);
                let pull = 0.5 * (x.transpose() * &form.matrix * x) + x.transpose() * &form.linear;
                let square = z.iter().map(|z| z * z).sum::<f64>();
                // exp(-S0) / C0 dx = exp(rest - z z / 2) (2 pi)^(-n / 2) dz
                let volume = paths.moves.partial_piv_lu();
                let volume = (0..numbers).fold(ZERO, |sum, k| sum + volume.U()[(k, k)].ln());
                let whole = -pull - form.constant - log
                    + volume
                    + 0.5 * numbers as f64 * (2.0 * PI).ln()
                    + 0.5 * square;
                let rest = paths.rest(&z).unwrap()[0];
                let apart = whole - rest;
                let angle = apart.im - PI * (apart.im / PI).round();
                assert!(
                    apart.re.abs() < 1e-8 && angle.abs() < 1e-8,
                    "{node}: {apart}"
                );
            }
        }
    }
}
