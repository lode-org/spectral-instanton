//! Mean-field ring-polymer instanton of two diabatic states without its paths that never hop:
//! Zarotiadis and Richardson, "Nonadiabatic ImF instanton rate theory",
//! [`arXiv:2506.20852`](https://arxiv.org/abs/2506.20852).
//!
//! The electronic states are traced out of the partition function of a ring of `N` beads:
//! `Z = tr(M_1 ... M_N)` with `M = exp(-beta_N V)` at each bead. The part with one state on all
//! beads is no transition and is subtracted, which gives the golden rule at a weak coupling.
//! The rate follows from the imaginary part of the partition function around the saddle of
//! this ring, `k = 2 Im Z / (beta hbar Z_R)`.
//!
//! The difference of the two traces is small for a weak coupling. It is the corner of one
//! product of the matrices `[[M0, M - M0], [0, M]]`, whose entries come from sums of positive
//! terms. No digits are lost.
//!
//! The path goes there and back, so the Hessian splits in an even and an odd half. The even
//! one has the unstable mode, and the odd one that of the shift in imaginary time.

use std::ops::AddAssign;

use rgsafemath_core::{exact_dot_f64, exact_sum_f64, ln_certified};

use crate::error::SiError;
use crate::linalg;
use crate::lower_adiabatic::{Local, Side, TwoStates};
use crate::spectral::PI;

/// Beads of the first ring. Each following one has twice as many.
const BEADS: usize = 32;
/// Largest number of coordinates of the ring, which bounds the time of a row.
const LARGEST_RING: usize = 4096;
/// Accepted change of `ln k` between two rings, before the extrapolation.
const SETTLED: f64 = 0.03;
/// Newton steps, their largest length over the extent of the path, and the distance from the
/// stationary path as an action over `hbar`.
const STEPS: usize = 80;
const LONGEST: f64 = 0.3;
const AT_REST: f64 = 1e-15;
/// Coupling over `k_B T` from which the path is followed when the direct search fails, and the
/// ratio of two couplings on the way.
const FOLLOW_FROM: f64 = 0.1;
const FOLLOW_STEP: f64 = 1.5;
/// Beads of a ring at rest, for the crossover.
const RESTING: usize = 128;
/// Orders of the functions of the electronic matrix.
const ORDERS: usize = 4;

type Matrix = [f64; 16];

/// `ln k` in atomic units.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MeanFieldRate {
    pub ln_rate: f64,
    /// Estimated error by the number of beads. That of the theory is not in it.
    pub error: f64,
}

/// Two states with their coupling multiplied by `factor`.
pub(crate) struct MeanField<'a, S> {
    pub states: &'a S,
    pub factor: f64,
}

/// The golden-rule path, from which the search starts.
pub(crate) struct Start<'a> {
    pub hop: &'a [f64],
    /// Times from the hop and coordinates on either state.
    pub sides: &'a [Side; 2],
}

/// `f_0 = cosh x` and `f_n = (d f_(n-1) / dx) / x` at `x^2 = square`, all from positive terms.
fn functions(square: f64, count: usize) -> Vec<f64> {
    let half = 0.5 * square;
    let mut first = 1.0;
    (0..count)
        .map(|n| {
            if n > 1 {
                first /= (2 * n - 1) as f64;
            }
            let (mut term, mut sum, mut m) = (first, first, 0.0);
            while term > 1e-18 * sum {
                m += 1.0;
                term *= half / (m * (2.0 * (m + n as f64) - 1.0));
                sum += term;
            }
            sum
        })
        .collect()
}

/// The matrix of one bead and its derivatives by `a = beta_N (V0 - V1) / 2` and by
/// `d = beta_N D`, in the order value, a, d, aa, ad, dd. The mean of the states is left out.
fn bead(a: f64, d: f64) -> [Matrix; 6] {
    let square = d * d;
    let most = ORDERS + 60;
    let at = functions(a * a, most);
    // Change of each function from `a^2` to `a^2 + d^2`.
    let change: [f64; ORDERS] = std::array::from_fn(|n| {
        let (mut weight, mut sum) = (1.0, 0.0);
        for (k, value) in at.iter().enumerate().skip(n + 1) {
            weight *= 0.5 * square / (k - n) as f64;
            sum += weight * value;
            if weight * value <= 1e-18 * sum {
                break;
            }
        }
        sum
    });
    let f: [f64; ORDERS] = std::array::from_fn(|n| at[n] + change[n]);
    let mut out = [[0.0; 16]; 6];
    for (state, sign) in [1.0, -1.0].into_iter().enumerate() {
        let b = sign * a;
        let single = [
            rgsafemath_core::exp_certified(-b),
            -sign * rgsafemath_core::exp_certified(-b),
            0.0,
            rgsafemath_core::exp_certified(-b),
            0.0,
            0.0,
        ];
        let hops = [
            change[0] - b * change[1],
            sign * (b * change[1] - change[1] - b * b * change[2]),
            d * f[1] - b * d * f[2],
            change[1] + b * b * change[2] - 3.0 * b * change[2] - b.powi(3) * change[3],
            sign * (b * d * f[2] - d * f[2] - b * b * d * f[3]),
            f[1] + square * f[2] - b * (f[2] + square * f[3]),
        ];
        let between = [
            d * f[1],
            a * d * f[2],
            f[1] + square * f[2],
            d * f[2] + a * a * d * f[3],
            a * f[2] + a * square * f[3],
            3.0 * d * f[2] + d.powi(3) * f[3],
        ];
        for k in 0..6 {
            out[k][5 * state] = single[k];
            out[k][5 * state + 2] = hops[k];
            out[k][5 * state + 10] = single[k] + hops[k];
            let other = 1 - state;
            out[k][4 * state + other + 2] = between[k];
            out[k][4 * (state + 2) + other + 2] = between[k];
        }
    }
    out
}

fn times(a: &Matrix, b: &Matrix) -> Matrix {
    let mut out = [0.0; 16];
    for i in 0..4 {
        for k in 0..4 {
            for j in 0..4 {
                out[4 * i + j] += a[4 * i + k] * b[4 * k + j];
            }
        }
    }
    out
}

fn trace(a: &Matrix, b: &Matrix) -> f64 {
    let sum = |i: usize| (0..4).map(|k| a[4 * i + k] * b[4 * k + i]).sum::<f64>();
    (0..4).map(sum).sum()
}

/// The matrix over its largest entry, whose logarithm is added to `size`.
fn normalized(mut matrix: Matrix, size: &mut f64) -> Matrix {
    let largest = matrix.iter().fold(0.0, |most: f64, v| most.max(v.abs()));
    matrix.iter_mut().for_each(|v| *v /= largest);
    size.add_assign(rgsafemath_core::ln_certified(largest));
    matrix
}

/// `ln` of the trace over the states without the paths that never hop, with its derivatives.
struct Trace {
    ln: f64,
    /// By `a` and `d` of each bead.
    slopes: Vec<[f64; 2]>,
    /// By those of two beads, for the first `rows` beads as the first one.
    bends: Vec<[[f64; 2]; 2]>,
}

fn electronic(a: &[f64], d: &[f64], rows: usize) -> Trace {
    let n = a.len();
    let beads: Vec<[Matrix; 6]> = a.iter().zip(d).map(|(a, d)| bead(*a, *d)).collect();
    let mut corner = [0.0; 16];
    (corner[8], corner[13]) = (1.0, 1.0);
    let mut one = [0.0; 16];
    (0..4).for_each(|k| one[5 * k] = 1.0);
    // Products of the beads before and after each one, with the logarithm of their size.
    let mut before = vec![(corner, 0.0)];
    for bead in &beads {
        let (last, mut size) = before[before.len() - 1];
        let next = normalized(times(&last, &bead[0]), &mut size);
        before.push((next, size));
    }
    let mut after = vec![(one, 0.0)];
    for bead in beads.iter().rev() {
        let (last, mut size) = after[after.len() - 1];
        let next = normalized(times(&bead[0], &last), &mut size);
        after.push((next, size));
    }
    after.reverse();
    let ln = rgsafemath_core::ln_certified(trace(&before[n].0, &one)) + before[n].1;
    let mut slopes = Vec::with_capacity(n);
    let mut bends = vec![[[0.0; 2]; 2]; rows * n];
    for i in 0..n {
        let around = times(&after[i + 1].0, &before[i].0);
        let size = rgsafemath_core::exp_certified(after[i + 1].1 + before[i].1 - ln);
        let of = |k: usize| size * trace(&beads[i][k], &around);
        slopes.push([of(1), of(2)]);
        if i >= rows {
            continue;
        }
        bends[i * n + i] = [[of(3), of(4)], [of(4), of(5)]];
        for p in 0..2 {
            let mut size = before[i].1 - ln;
            let mut chain = normalized(times(&before[i].0, &beads[i][p + 1]), &mut size);
            for j in i + 1..n {
                let closed = times(&after[j + 1].0, &chain);
                let scale = rgsafemath_core::exp_certified(size + after[j + 1].1);
                for q in 0..2 {
                    let value = scale * trace(&beads[j][q + 1], &closed);
                    bends[i * n + j][p][q] = value;
                    if j < rows {
                        bends[j * n + i][q][p] = value;
                    }
                }
                chain = normalized(times(&chain, &beads[j][0]), &mut size);
            }
        }
    }
    for i in 0..rows {
        for j in 0..n {
            for p in 0..2 {
                for q in 0..2 {
                    bends[i * n + j][p][q] -= slopes[i][p] * slopes[j][q];
                }
            }
        }
    }
    Trace { ln, slopes, bends }
}

/// The states at one bead in mass-weighted coordinates.
struct Point {
    mean: Local,
    /// Half of the gap `V0 - V1`, and the coupling.
    parts: [Local; 2],
}

/// A ring with the potential energy `beta_N U` of its beads and springs.
struct Ring {
    action: f64,
    gradient: Vec<f64>,
    /// Second derivatives between the first `rows` beads and all of them.
    blocks: Vec<f64>,
}

/// The stationary ring in the two halves of its Hessian.
struct Stationary {
    /// Half of the beads, from the turning point on the reactant to that on the product.
    half: Vec<f64>,
    ln_rate: f64,
}

impl<S: TwoStates> MeanField<'_, S> {
    fn point(&self, y: &[f64]) -> Point {
        let masses = self.states.masses();
        let d = masses.len();
        let roots: Vec<f64> = masses.iter().map(|mass| mass.sqrt()).collect();
        let x: Vec<f64> = y.iter().zip(&roots).map(|(y, root)| y / root).collect();
        let [a, b] = [0, 1].map(|which| self.states.state(which, &x));
        let coupling = self.states.coupling(&x);
        let mix = |of: &dyn Fn(f64, f64, f64) -> f64| Local {
            energy: of(a.energy, b.energy, coupling.energy),
            gradient: (0..d)
                .map(|k| of(a.gradient[k], b.gradient[k], coupling.gradient[k]) / roots[k])
                .collect(),
            hessian: (0..d * d)
                .map(|k| {
                    let value = of(a.hessian[k], b.hessian[k], coupling.hessian[k]);
                    value / (roots[k / d] * roots[k % d])
                })
                .collect(),
        };
        Point {
            mean: mix(&|a, b, _| 0.5 * (a + b)),
            parts: [
                mix(&|a, b, _| 0.5 * (a - b)),
                mix(&|_, _, c| self.factor * c),
            ],
        }
    }

    /// The ring of all beads `y`, with the second derivatives of the first `rows` of them.
    fn ring(&self, y: &[f64], beta: f64, rows: usize) -> Result<Ring, SiError> {
        let dim = self.states.masses().len();
        let n = y.len() / dim;
        let step = beta / n as f64;
        let spring = 1.0 / step;
        let points: Vec<Point> = y.chunks_exact(dim).map(|y| self.point(y)).collect();
        let part = |which: usize| -> Vec<f64> {
            let energies = points.iter().map(|point| point.parts[which].energy);
            energies.map(|energy| step * energy).collect()
        };
        let trace = electronic(&part(0), &part(1), rows);
        if !(trace.ln.is_finite()
            && trace
                .bends
                .iter()
                .flatten()
                .flatten()
                .all(|v| v.is_finite()))
        {
            return Err(SiError::runtime(
                "the trace over the electronic states is not finite",
            ));
        }
        let at = |i: usize, k: usize| y[i * dim + k];
        let mut energies = vec![-trace.ln];
        let mut gradient = vec![0.0; n * dim];
        let mut blocks = vec![0.0; rows * dim * n * dim];
        for (i, point) in points.iter().enumerate() {
            let (last, next) = ((i + n - 1) % n, (i + 1) % n);
            let slopes = &trace.slopes[i];
            energies.push(step * point.mean.energy);
            for k in 0..dim {
                let back = at(i, k) - at(last, k);
                energies.push(0.5 * spring * back * back);
                gradient[i * dim + k] = exact_sum_f64(&[
                    spring * back,
                    spring * (at(i, k) - at(next, k)),
                    step * point.mean.gradient[k],
                    -step * slopes[0] * point.parts[0].gradient[k],
                    -step * slopes[1] * point.parts[1].gradient[k],
                ]);
            }
            if i >= rows {
                continue;
            }
            for k in 0..dim {
                let row = &mut blocks[(i * dim + k) * n * dim..][..n * dim];
                for (j, other) in points.iter().enumerate() {
                    let bend = &trace.bends[i * n + j];
                    let own = [0, 1].map(|q| {
                        let [a, d] = [0, 1].map(|p| point.parts[p].gradient[k] * bend[p][q]);
                        -step * step * (a + d)
                    });
                    for l in 0..dim {
                        row[j * dim + l] += own[0] * other.parts[0].gradient[l]
                            + own[1] * other.parts[1].gradient[l];
                    }
                }
                for l in 0..dim {
                    let cell = k * dim + l;
                    row[i * dim + l] += step
                        * (point.mean.hessian[cell]
                            - slopes[0] * point.parts[0].hessian[cell]
                            - slopes[1] * point.parts[1].hessian[cell]);
                }
                row[i * dim + k] += 2.0 * spring;
                row[last * dim + k] -= spring;
                row[next * dim + k] -= spring;
            }
        }
        Ok(Ring {
            action: exact_sum_f64(&energies),
            gradient,
            blocks,
        })
    }

    /// The stationary ring next to one that goes there and back, from half of its beads.
    fn stationary(&self, start: &[f64], beta: f64) -> Result<Stationary, SiError> {
        let dim = self.states.masses().len();
        let size = start.len();
        let (rows, n) = (size / dim, 2 * size / dim);
        let whole = |half: &[f64]| -> Vec<f64> {
            let back = half.rchunks_exact(dim).flatten();
            half.iter().chain(back).copied().collect()
        };
        let mirrored = |i: usize| (n - 1 - i / dim) * dim + i % dim;
        let mut half = start.to_vec();
        for _ in 0..STEPS {
            let y = whole(&half);
            let ring = self.ring(&y, beta, rows)?;
            let sector = |sign: f64| -> Vec<f64> {
                let row = ring.blocks.chunks_exact(n * dim);
                row.flat_map(|row| (0..size).map(move |j| row[j] + sign * row[mirrored(j)]))
                    .collect()
            };
            let (curvatures, modes) = linalg::eigh(&sector(1.0), size)?;
            let mut forces = vec![0.0; size];
            for (row, slope) in modes.chunks_exact(size).zip(&ring.gradient) {
                forces
                    .iter_mut()
                    .zip(row)
                    .for_each(|(f, m)| *f -= m * slope);
            }
            let mut distance = 0.0;
            for (k, (force, curvature)) in forces.iter_mut().zip(&curvatures).enumerate() {
                let up = if k == 0 { -1.0 } else { 1.0 };
                let length = up * *force / curvature.abs();
                distance += (*force * length).abs();
                *force = length;
            }
            let step: Vec<f64> = modes
                .chunks_exact(size)
                .map(|row| exact_dot_f64(row, &forces))
                .collect();
            let square = |values: &[f64]| values.iter().map(|v| v * v).sum::<f64>();
            let extent = (0..dim).map(|k| {
                let own: Vec<f64> = half.iter().skip(k).step_by(dim).copied().collect();
                let mean = own.iter().sum::<f64>() / rows as f64;
                own.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
            });
            let extent = extent.sum::<f64>().sqrt();
            if !(distance.is_finite() && extent > 0.0) {
                break;
            }
            if distance > AT_REST {
                let share = (LONGEST * extent / square(&step).sqrt()).min(1.0);
                half.iter_mut()
                    .zip(&step)
                    .for_each(|(x, s)| *x += share * s);
                continue;
            }
            let (odd, _) = linalg::eigh(&sector(-1.0), size)?;
            let jumps = (0..n * dim).map(|i| y[i] - y[(i + n * dim - dim) % (n * dim)]);
            let jumps = exact_sum_f64(&jumps.map(|jump| jump * jump).collect::<Vec<_>>());
            let shift = odd
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .map_or(0, |(k, _)| k);
            // A ring that has collapsed to a point has no direction in time.
            if shift != 0 || odd[1] <= 0.0 || !(curvatures[0] < 0.0 && curvatures[1] > 0.0) {
                return Err(SiError::value(
                    "the mean-field path has other unstable modes than the one of an instanton",
                ));
            }
            let step = beta / n as f64;
            let logs = curvatures.iter().chain(&odd[1..]);
            let logs = logs.map(|c| -0.5 * ln_certified(step * c.abs()));
            let mut parts: Vec<f64> = logs.collect();
            parts.extend([
                ln_certified(0.5 * n as f64),
                0.5 * ln_certified(jumps / (2.0 * PI * step)),
                -ring.action,
                ln_certified(2.0 / beta),
            ]);
            return Ok(Stationary {
                half,
                ln_rate: exact_sum_f64(&parts),
            });
        }
        Err(SiError::value(
            "the search for the mean-field path did not settle",
        ))
    }

    /// The stationary ring at `beads` beads from the golden-rule path. The path follows the
    /// coupling from a weak one when the direct search fails.
    fn search(&self, start: &[f64], beta: f64, own: f64) -> Result<Stationary, SiError> {
        self.stationary(start, beta).or_else(|error| {
            let mut coupling = FOLLOW_FROM.min(0.5 * own);
            let mut half = start.to_vec();
            while coupling < own {
                let weaker = MeanField {
                    states: self.states,
                    factor: self.factor * coupling / own,
                };
                half = weaker
                    .stationary(&half, beta)
                    .map_err(|_| error.clone())?
                    .half;
                coupling *= FOLLOW_STEP;
            }
            self.stationary(&half, beta).map_err(|_| error)
        })
    }

    /// The rate with the partition function of the reactant without the coupling, whose
    /// minimum has the energy zero and the `frequencies`.
    pub fn rate(
        &self,
        start: &Start<'_>,
        frequencies: &[f64],
        beta: f64,
    ) -> Result<MeanFieldRate, SiError> {
        let dim = self.states.masses().len();
        let mut beads = BEADS;
        let too_large = |beads: usize| beads * dim > LARGEST_RING;
        if too_large(2 * beads) {
            return Err(SiError::value(format!(
                "the mean-field path has at least {} beads, too many for {dim} coordinates",
                2 * beads
            )));
        }
        let own = beta * self.factor * self.states.coupling(start.hop).energy.abs();
        let partition = |beads: usize| {
            let step = beta / beads as f64;
            let part = |w: &f64| {
                let half = beads as f64 * rgsafemath_core::asinh_certified(0.5 * step * w);
                half + rgsafemath_core::ln1p_certified(-rgsafemath_core::exp_certified(-2.0 * half))
            };
            exact_sum_f64(&frequencies.iter().map(part).collect::<Vec<_>>())
        };
        let mut ring = self.search(&self.golden(start, beads, beta), beta, own)?;
        let mut coarse = ring.ln_rate + partition(beads);
        loop {
            beads *= 2;
            ring = self.stationary(&refined(&ring.half, dim), beta)?;
            let fine = ring.ln_rate + partition(beads);
            let change = fine - coarse;
            if change.abs() <= SETTLED {
                return Ok(MeanFieldRate {
                    // The error falls with the square of the number of beads.
                    ln_rate: fine + change / 3.0,
                    error: change.abs() / 3.0,
                });
            }
            if too_large(2 * beads) {
                return Err(SiError::value(format!(
                    "the mean-field rate still changes by {:.0} % at {beads} beads",
                    100.0 * rgsafemath_core::expm1_certified(change).abs()
                )));
            }
            coarse = fine;
        }
    }

    /// Half of the beads on the golden-rule path in mass-weighted coordinates.
    fn golden(&self, start: &Start<'_>, beads: usize, beta: f64) -> Vec<f64> {
        let masses = self.states.masses();
        let ends = start.sides.each_ref().map(|side| {
            let last = side.last().map_or(0.0, |(time, _)| time.abs());
            last.max(f64::MIN_POSITIVE)
        });
        let whole = ends[0] + ends[1];
        let mut out = Vec::with_capacity(beads / 2 * masses.len());
        for i in 0..beads / 2 {
            let time = (i as f64 + 0.5) * beta / beads as f64 * (2.0 * whole / beta);
            let (side, time) = if time < ends[0] {
                (&start.sides[0], ends[0] - time)
            } else {
                (&start.sides[1], time - ends[0])
            };
            let mut near = (0.0, start.hop);
            let mut point = side.last().map_or(start.hop, |(_, x)| x).to_vec();
            for (next, x) in side {
                let next = next.abs();
                if next >= time {
                    let share = (time - near.0) / (next - near.0).max(f64::MIN_POSITIVE);
                    point = (near.1.iter().zip(x))
                        .map(|(a, b)| a + share * (b - a))
                        .collect();
                    break;
                }
                near = (next, x);
            }
            out.extend(point.iter().zip(masses).map(|(x, mass)| x * mass.sqrt()));
        }
        out
    }

    /// `beta / beta_c` with the temperature where the ring collapses to a point.
    pub fn crossover_ratio(&self, crossing: &[f64], beta: f64) -> Result<f64, SiError> {
        let below = |beta: f64| {
            self.resting_mode(crossing, beta)
                .map(|curvature| curvature < 0.0)
        };
        let missing =
            || SiError::value("the mean-field crossover is not within a factor of 100 of beta");
        let here = below(beta)?;
        let factor = if here { 1.0 / 1.25 } else { 1.25 };
        let (mut near, mut far) = (beta, beta * factor);
        while below(far)? == here {
            (near, far) = (far, far * factor);
            if !(0.01..=100.0).contains(&(far / beta)) {
                return Err(missing());
            }
        }
        for _ in 0..30 {
            let middle = 0.5 * (near + far);
            if below(middle)? == here {
                near = middle;
            } else {
                far = middle;
            }
        }
        Ok(beta / (0.5 * (near + far)))
    }

    /// Curvature of the first vibration of a ring that rests at the top of its barrier.
    fn resting_mode(&self, crossing: &[f64], beta: f64) -> Result<f64, SiError> {
        let masses = self.states.masses();
        let dim = masses.len();
        let mut y: Vec<f64> = (crossing.iter().zip(masses))
            .map(|(x, mass)| x * mass.sqrt())
            .collect();
        for _ in 0..STEPS {
            let ring = self.ring(&y.repeat(RESTING), beta, 1)?;
            let wave = |order: usize| -> Vec<f64> {
                let phase = |j: usize| {
                    rgsafemath_core::cos_certified(2.0 * PI * (order * j) as f64 / RESTING as f64)
                };
                let cell = |row: usize, column: usize| {
                    let all = (0..RESTING)
                        .map(|j| phase(j) * ring.blocks[row * RESTING * dim + j * dim + column]);
                    exact_sum_f64(&all.collect::<Vec<_>>())
                };
                (0..dim * dim).map(|k| cell(k / dim, k % dim)).collect()
            };
            let (curvatures, modes) = linalg::eigh(&wave(0), dim)?;
            let mut distance = 0.0;
            for (k, curvature) in curvatures.iter().enumerate() {
                let mode: Vec<f64> = modes.iter().skip(k).step_by(dim).copied().collect();
                let force = -exact_dot_f64(&mode, &ring.gradient[..dim]);
                let up = if k == 0 { -1.0 } else { 1.0 };
                let length = up * force / curvature.abs();
                distance += RESTING as f64 * (force * length).abs();
                y.iter_mut().zip(&mode).for_each(|(y, m)| *y += length * m);
            }
            if distance <= AT_REST {
                if curvatures[0] >= 0.0 {
                    break;
                }
                return Ok(linalg::eigh(&wave(1), dim)?.0[0]);
            }
        }
        Err(SiError::value("the mean-field barrier has no top"))
    }
}

/// Twice as many beads on the same half of a path.
fn refined(half: &[f64], dim: usize) -> Vec<f64> {
    let rows = half.len() / dim;
    let at = |i: usize, k: usize| half[i * dim + k];
    let mut out = Vec::with_capacity(2 * half.len());
    for i in 0..rows {
        // The beads beyond an end are the mirror images of those before it.
        for near in [i.saturating_sub(1), (i + 1).min(rows - 1)] {
            out.extend((0..dim).map(|k| 0.75 * at(i, k) + 0.25 * at(near, k)));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `ln tr(prod exp(-V)) - ...` by plain matrix products, for a coupling that is not weak.
    fn plain(a: &[f64], d: &[f64]) -> f64 {
        let mut product = [1.0, 0.0, 0.0, 1.0];
        for (a, d) in a.iter().zip(d) {
            let r = a.hypot(*d);
            let (c, s) = (r.cosh(), r.sinh() / r);
            let m = [c - a * s, d * s, d * s, c + a * s];
            let [p, q, u, v] = product;
            product = [
                p * m[0] + q * m[2],
                p * m[1] + q * m[3],
                u * m[0] + v * m[2],
                u * m[1] + v * m[3],
            ];
        }
        let sum: f64 = a.iter().sum();
        (product[0] + product[3] - 2.0 * sum.cosh()).ln()
    }

    #[test]
    fn the_trace_and_its_derivatives_are_those_of_the_matrix_product() {
        let a = [0.4, -0.3, 1.7, 0.02, -0.9, 0.0];
        let d = [0.5, 0.3, 0.9, 0.7, 0.2, 0.4];
        let trace = electronic(&a, &d, 6);
        assert!((trace.ln - plain(&a, &d)).abs() < 1e-13);
        let step = 1e-5;
        for i in 0..6 {
            for p in 0..2 {
                let moved = |shift: f64| {
                    let mut both = [a, d];
                    both[p][i] += shift;
                    electronic(&both[0], &both[1], 0)
                };
                let (up, down) = (moved(step), moved(-step));
                let slope = (up.ln - down.ln) / (2.0 * step);
                assert!((slope - trace.slopes[i][p]).abs() < 1e-9, "{i} {p}");
                for j in 0..6 {
                    for q in 0..2 {
                        let bend = (up.slopes[j][q] - down.slopes[j][q]) / (2.0 * step);
                        let own = trace.bends[6 * i + j][p][q];
                        assert!((bend - own).abs() < 1e-8, "{i} {p} {j} {q}: {bend} {own}");
                    }
                }
            }
        }
    }

    /// Two coordinates with different masses, and a coupling that depends on one of them.
    struct Wells;

    impl TwoStates for Wells {
        fn masses(&self) -> &[f64] {
            &[1.0, 2.0]
        }

        fn state(&self, which: usize, x: &[f64]) -> Local {
            let side = if which == 0 { 3.0 } else { -3.0 };
            let [a, b] = [x[0] + side, x[1] + 0.1 * side];
            Local {
                energy: 0.5 * a * a + b * b + 0.05 * b.powi(4),
                gradient: vec![a, 2.0 * b + 0.2 * b.powi(3)],
                hessian: vec![1.0, 0.0, 0.0, 2.0 + 0.6 * b * b],
            }
        }

        fn coupling(&self, x: &[f64]) -> Local {
            Local {
                energy: 1.0 + 0.2 * x[1],
                gradient: vec![0.0, 0.2],
                hessian: vec![0.0; 4],
            }
        }
    }

    #[test]
    fn the_derivatives_of_the_ring_are_those_of_its_action() {
        let theory = MeanField {
            states: &Wells,
            factor: 0.7,
        };
        let y = [-1.9, 0.3, -0.4, 0.2, 0.8, -0.1, 2.1, -0.5];
        let ring = theory.ring(&y, 3.0, 4).unwrap();
        let step = 1e-5;
        for i in 0..8 {
            let moved = |shift: f64| {
                let mut y = y;
                y[i] += shift;
                theory.ring(&y, 3.0, 0).unwrap()
            };
            let (up, down) = (moved(step), moved(-step));
            let slope = (up.action - down.action) / (2.0 * step);
            assert!((slope - ring.gradient[i]).abs() < 1e-8, "{i}");
            for j in 0..8 {
                let bend = (up.gradient[j] - down.gradient[j]) / (2.0 * step);
                assert!((bend - ring.blocks[8 * i + j]).abs() < 1e-8, "{i} {j}");
            }
        }
    }

    /// Two hops are left at a vanishing coupling, and the trace grows with its square.
    #[test]
    fn a_tiny_coupling_loses_no_digits() {
        let a = [0.4, -0.3, 1.7, 0.02, -0.9, 0.0];
        let at = |d: f64| electronic(&a, &[d; 6], 6);
        let (tiny, small) = (at(1e-9), at(1e-6));
        assert!((small.ln - tiny.ln - 2.0 * 1e3f64.ln()).abs() < 1e-11);
        for (tiny, small) in tiny.slopes.iter().zip(&small.slopes) {
            assert!((tiny[0] - small[0]).abs() < 1e-11);
        }
        let growth: f64 = small.slopes.iter().map(|slope| 1e-6 * slope[1]).sum();
        assert!((growth - 2.0).abs() < 1e-11);
    }
}
