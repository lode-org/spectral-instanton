//! The stationary paths between two quadratic surfaces.
//!
//! The path with the time `beta - s` on the reactant and `s` on the product changes the
//! surface where the momenta of both parts are the same. For quadratic surfaces this is a linear
//! equation for the point of the hop, `S(s) x = f(s)`. The path is stationary in `s` too when
//! the surfaces cross at `x`. No search along a discrete path is needed, and all paths are zeros
//! of one function of `s`.
//!
//! There can be many of them. In the normal regime the instanton of a crossing is the one that
//! comes from the crossing point at a high temperature. It is followed from there to the
//! temperature of the rate. When the product bends down it can go behind a singularity of
//! `C(s)`, where `S` has a negative eigenvalue, and is then a path over the top of that barrier.
//! In the inverted regime, and where no path comes from a high temperature, the instanton is the
//! path in the interval in which the trace converges. The action has no other zero there.

use faer::c64;
use rgsafemath_core::{exact_dot_f64, exp_certified};

use super::{bisect, Correlation, Propagator, HALVINGS, INNER_TIMES, SLOW};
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

/// First step from a time at which the trace converges to the path, as a part of `beta`, and most
/// steps, of which each is twice as long as the one before.
const FIRST_STEP: f64 = 0.01;
const OUTWARD_STEPS: usize = 40;

/// Times in one `beta` at which the gap at the hop is looked at for other paths.
const TIMES: usize = 256;
/// Further steps on each side, each longer by `GROWTH`. They end at 16 `beta`, where the forces of
/// the two surfaces differ by a sixteenth.
const FURTHER: usize = 71;
const GROWTH: f64 = 1.03;
/// Largest gap of a path in units of `k_B T`, and the smallest distance between two of them as a
/// part of `beta`.
const CLOSED: f64 = 1e-3;
const APART: f64 = 1e-4;

/// A path with the same energy on both surfaces at its hop, in the coordinates of the surfaces.
pub(in super::super) struct QuadraticPath {
    /// Time on the product.
    pub time: f64,
    pub hop: Vec<f64>,
    /// The hop in the vibrations of the reactant and in those of the product.
    own: [Vec<f64>; 2],
    /// Whether it comes from the crossing at a high temperature.
    pub followed: bool,
}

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
    /// The instanton of the crossing at the origin. `share` is the part of the time on the
    /// product at a high temperature, where the path is the one of two lines.
    pub fn path(&self, share: f64) -> Result<QuadraticPath, SiError> {
        let normal = (0.0..=1.0).contains(&share);
        if let Some(point) = normal.then(|| self.follow(share)).flatten() {
            return Ok(self.whole(point.share * self.beta, point.hop, true));
        }
        self.convergent_path()
    }

    /// A time on the product at which the trace converges.
    pub(super) fn inside(&self) -> Option<f64> {
        // The interval contains a time close to zero or to the whole one, unless both states bend
        // down.
        let small = (1..=HALVINGS).map(|k| 0.5_f64.powi(k));
        let beside = small.flat_map(|part| [part, 1.0 - part, -part, 1.0 + part]);
        let between = (1..INNER_TIMES).map(|k| f64::from(k) / f64::from(INNER_TIMES));
        let mut times = beside.chain(between).map(|part| part * self.beta);
        times.find(|s| self.log_start(*s).is_some())
    }

    /// The path that the integral over the real time belongs to. The refusal says why it does not
    /// exist.
    pub fn convergent_path(&self) -> Result<QuadraticPath, SiError> {
        let converges = |s: f64| self.log_start(s).is_some();
        let inside = self.inside().ok_or_else(|| {
            SiError::runtime(
                "the harmonic surfaces have no instanton at this temperature: both bend down, and \
                 the trace over them diverges at every time",
            )
        })?;
        // The slope of the action with `s` is the gap between the surfaces at the hopping point.
        // The logarithm of `C` is convex at every scale of the action, so the gap falls, and its
        // sign tells on which side the path is.
        let gap = |s: f64| self.hop(s).map(|hop| self.gap(&hop));
        let side = 1.0_f64.copysign(gap(inside)?);
        let mut near = inside;
        let mut step = side * FIRST_STEP * self.beta;
        for _ in 0..OUTWARD_STEPS {
            let mut far = near + step;
            let ends = !converges(far);
            if ends {
                far = bisect(near, far, converges);
            }
            // Far outside the sums of stiff vibrations vanish to rounding.
            let Ok(left) = gap(far) else {
                step *= 0.5;
                continue;
            };
            if left * side <= 0.0 {
                let time = bisect(near, far, |s| gap(s).is_ok_and(|gap| gap * side > 0.0));
                return Ok(self.whole(time, self.hop(time)?, false));
            }
            // At an end where only the fluctuations are singular the action is finite, and the gap
            // can keep its sign up to there.
            if ends {
                return Err(SiError::runtime(format!(
                    "the harmonic surfaces have no instanton at this temperature: the trace over \
                     them diverges from a product time of {:.3} thermal times on, and until there \
                     the energies at the hop differ by at least {:.2} k_B T",
                    far / self.beta,
                    left.abs() * self.beta
                )));
            }
            near = far;
            step *= 2.0;
        }
        Err(SiError::runtime(format!(
            "the harmonic surfaces have no instanton at this temperature: the energies at the hop \
             do not meet up to a product time of {:.3} thermal times",
            near / self.beta
        )))
    }

    /// What the other crossings of these surfaces have in the integral over the time, over the part
    /// of the path at `s`. `None` where the part of this path is not known.
    ///
    /// Each lowest point of the seam has its own instanton. That of one crossing has the time where
    /// the trace converges, and the others are behind its ends. In the cold there are more times at
    /// which the gap is closed, and only those that come from a crossing count.
    pub fn other_paths(&self, s: f64) -> Option<f64> {
        let own = self.log_leading(s)?;
        let beta = self.hot();
        let start = |share: f64| -> Option<Point> {
            let Balance { sums, force, .. } = self.balance(beta, share * beta);
            let (hop, positive) = solve_with_sign(sums, force)?;
            Some(Point {
                hop,
                share,
                positive,
            })
        };
        let gap = |share: f64| start(share).map_or(f64::NAN, |at| self.gap(&at.hop));
        let shares = Self::between_singularities(|share| start(share).map(|at| at.positive));
        let gaps: Vec<f64> = shares.iter().map(|share| gap(*share)).collect();
        let changes = (1..shares.len()).filter(|k| gaps[k - 1] * gaps[*k] <= 0.0);
        let parts = changes.filter_map(|k| {
            let side = gaps[k - 1];
            let found = bisect(shares[k - 1], shares[k], |share| gap(share) * side > 0.0);
            // The gap is infinite where it changes its sign at a singularity.
            let start = start(found).filter(|at| self.gap(&at.hop).abs() * beta < CLOSED)?;
            let time = self.follow_from(beta, start)?.share * self.beta;
            ((time - s).abs() > APART * self.beta).then(|| self.log_leading(time))?
        });
        Some(parts.map(|log| exp_certified(log - own)).sum())
    }

    /// Times from -15 to 16 as parts of the whole one, with one on each side of every singularity,
    /// where the sign of the determinant changes. The gap is infinite there and has the same sign
    /// on both sides, so a path on each side is not seen from further away.
    fn between_singularities(positive: impl Fn(f64) -> Option<bool>) -> Vec<f64> {
        let far = (1..=FURTHER as i32).map(|k| 2.0 * GROWTH.powi(k));
        let near = (0..=3 * TIMES).map(|k| k as f64 / TIMES as f64 - 1.0);
        let before = far.clone().rev().map(|share| 1.0 - share);
        let mut shares: Vec<f64> = Vec::new();
        let mut last = None;
        for to in before.chain(near).chain(far) {
            let next = positive(to);
            if let Some(from) = shares.last().copied().filter(|_| next != last) {
                let before = bisect(from, to, |share| positive(share) == last);
                shares.push(before);
                shares.push(before + 2.0 * (to - from) * 0.5_f64.powi(HALVINGS));
            }
            shares.push(to);
            last = next;
        }
        shares
    }

    /// The temperature from which a path is followed.
    fn hot(&self) -> f64 {
        let frequencies = self.states.iter().flat_map(|state| &state.frequencies);
        let fastest = frequencies.map(|w| w.re + w.im).fold(0.0, f64::max);
        self.beta.min(HOT / fastest)
    }

    /// The path from the crossing at a high temperature, at the temperature of the rate. `None`
    /// when the origin is not next to the lowest crossing around it, or when the path merges with
    /// another one on the way.
    fn follow(&self, share: f64) -> Option<Point> {
        let start = Point {
            hop: vec![0.0; self.states[0].slopes.len()],
            share,
            positive: true,
        };
        self.follow_from(self.hot(), start)
    }

    /// The same for the crossing next to `start` at `beta`.
    fn follow_from(&self, mut beta: f64, start: Point) -> Option<Point> {
        let n = start.hop.len();
        let mut last = self.newton(beta, start, NEWTON[0])?;
        if !self.is_lowest_crossing(beta, &last) {
            return None;
        }
        let mut slope = (vec![0.0; n], 0.0);
        let mut step = STEPS[0];
        while beta < self.beta {
            let left = (self.beta / beta).ln();
            let (here, next) = if step < left {
                (step, beta * step.exp())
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
                    let turn = (0.5 * w.im * time).cos();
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
                let of = |matrix: &[f64]| exact_dot_f64(&matrix[row.clone()], &hop);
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
    fn hop(&self, s: f64) -> Result<Vec<f64>, SiError> {
        let Balance { sums, force, .. } = self.balance(self.beta, s);
        solve(&sums, force.len(), &force)
    }

    /// Energy of the product minus that of the reactant at a point in the vibrations of the
    /// reactant.
    fn gap(&self, point: &[f64]) -> f64 {
        self.gap_and_slope(point).0
    }

    fn gap_and_slope(&self, point: &[f64]) -> (f64, Vec<f64>) {
        let n = point.len();
        let of = |state: usize, places: &[f64]| {
            let modes = &self.states[state];
            let linear = exact_dot_f64(&modes.slopes, places);
            let bends = modes.frequencies.iter().zip(places);
            let bend: Vec<f64> = bends.map(|(w, x)| (*w * *w).re * x).collect();
            let energy = modes.energy + linear + 0.5 * exact_dot_f64(&bend, places);
            let slope: Vec<f64> = modes.slopes.iter().zip(&bend).map(|(g, b)| g + b).collect();
            (energy, slope)
        };
        let (reactant, own) = of(0, point);
        let (product, other) = of(1, &self.to_product(point));
        let slope = (0..n)
            .map(|i| exact_dot_f64(&self.turn[i * n..(i + 1) * n], &other) - own[i])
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

    fn whole(&self, time: f64, hop: Vec<f64>, followed: bool) -> QuadraticPath {
        QuadraticPath {
            time,
            hop: self.coordinates(0, &hop),
            own: [hop.clone(), self.to_product(&hop)],
            followed,
        }
    }

    /// A vector in the vibrations of a state, in the coordinates of the surfaces.
    fn coordinates(&self, state: usize, vector: &[f64]) -> Vec<f64> {
        let n = vector.len();
        let turned = |rows: &[f64], vector: &[f64]| -> Vec<f64> {
            let rows = rows.chunks_exact(n);
            rows.map(|row| exact_dot_f64(row, vector)).collect()
        };
        match state {
            0 => turned(&self.directions, vector),
            _ => turned(&self.directions, &turned(&self.turn, vector)),
        }
    }

    /// The point of `path` on a surface at a part of the way in time from the hop to the turning
    /// point, and its derivative by that part.
    pub fn along(&self, path: &QuadraticPath, state: usize, part: f64) -> [Vec<f64>; 2] {
        let half = 0.5 * [self.beta - path.time, path.time][state].abs();
        let modes = &self.states[state];
        let left = (1.0 - part) * half;
        let ends = path.own[state].iter().zip(&modes.slopes);
        let (mut places, mut slopes) = (Vec::new(), Vec::new());
        for ((end, pull), w) in ends.zip(&modes.frequencies) {
            let [value, slope, fallen, speed] = fall(*w, half, left);
            places.push(end * value + pull * fallen);
            slopes.push(-half * (end * slope + pull * speed));
        }
        [places, slopes].map(|vector| self.coordinates(state, &vector))
    }
}

fn cosh(w: c64, t: f64) -> f64 {
    if w.im == 0.0 {
        (w.re * t).cosh()
    } else {
        (w.im * t).cos()
    }
}

/// `c = cosh(w t) / cosh(w half)` at the time `t` from the turning point, its derivative by `t`,
/// `(c - 1) / w^2`, and the derivative of this. A path that starts at `x` with the slope `g` is
/// at `x c + g (c - 1) / w^2`.
fn fall(w: c64, half: f64, t: f64) -> [f64; 4] {
    let (size, square) = (w.re + w.im, (w * w).re);
    // The last two without a difference, where the direction is almost flat.
    let flat = |c: f64| {
        let part = |t: f64| if size * t == 0.0 { t } else { t * ratio(w, t) };
        let [sum, difference] = [0.5 * (half + t), 0.5 * (half - t)].map(part);
        [-2.0 * sum * difference / c, part(t) / c]
    };
    let c = cosh(w, half);
    if size * half < SLOW {
        let [fallen, speed] = flat(c);
        return [cosh(w, t) / c, square * speed, fallen, speed];
    }
    let (value, slope) = if w.im == 0.0 {
        let (rise, fall) = ((size * (t - half)).exp(), (-size * (t + half)).exp());
        let scale = 1.0 + (-2.0 * size * half).exp();
        ((rise + fall) / scale, size * (rise - fall) / scale)
    } else {
        ((size * t).cos() / c, -size * (size * t).sin() / c)
    };
    [value, slope, (value - 1.0) / square, slope / square]
}

/// `sinh(w t) / (w t)`.
fn ratio(w: c64, t: f64) -> f64 {
    let y = (w.re + w.im) * t;
    if w.im == 0.0 {
        y.sinh() / y
    } else {
        y.sin() / y
    }
}

fn size(x: &[f64]) -> f64 {
    exact_dot_f64(x, x).sqrt()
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

    /// A path has one momentum on both sides of the hop, no gap there, and no momentum at its
    /// turning points.
    #[test]
    fn a_path_is_smooth_at_its_hop_and_ends_at_rest() {
        let bound = [1.0, 0.2, 0.2, 0.5];
        let down = [-1.0, 0.1, 0.1, 2.0];
        for (product, share, beta, followed) in [
            (([-1.0, 0.3], [1.3, -0.1, -0.1, 0.8]), 0.75, 3.0, true),
            // Behind the singularity of a product that bends down.
            (([-1.0, 0.3], down), 0.75, 6.0, true),
            // In the inverted regime, with a negative time on the product.
            (([4.5, 0.3], [1.3, -0.1, -0.1, 0.8]), -2.0, 3.0, false),
        ] {
            let correlation = correlation(&[([3.0, 0.1], bound), product], beta);
            let path = correlation.path(share).unwrap();
            assert_eq!(path.followed, followed);
            assert_eq!(path.time < 0.0, !followed);
            assert_eq!(
                correlation.log_start(path.time).is_some(),
                product.1 != down
            );
            assert!(correlation.gap(&path.own[0]).abs() < 1e-6);
            let times = [beta - path.time, path.time];
            let speed = [0, 1].map(|state| {
                let [hop, slope] = correlation.along(&path, state, 0.0);
                assert!(apart(&hop, &path.hop) < 1e-9);
                assert!(size(&correlation.along(&path, state, 1.0)[1]) < 1e-9);
                slope.iter().map(|x| x / times[state]).collect::<Vec<_>>()
            });
            let sum: Vec<f64> = speed[0].iter().zip(&speed[1]).map(|(a, b)| a + b).collect();
            assert!(size(&sum) < 1e-6 * size(&speed[0]), "{speed:?}");
        }
    }

    /// Both ways round last at most half a period of the direction that bends down. The hop of
    /// this path does not move with the temperature, so only its turning points show the end.
    #[test]
    fn a_path_ends_where_its_turning_points_are_at_infinity() {
        let hessian = [-1.0, 0.0, 0.0, 1.0];
        let surfaces = [([1.0, 0.0], hessian), ([-1.0, 0.0], hessian)];
        assert!(correlation(&surfaces, 1.9 * PI).path(0.5).unwrap().followed);
        assert!(correlation(&surfaces, 2.1 * PI).path(0.5).is_err());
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

    /// The surfaces cross on two lines, and at a high temperature the shares of the two in the rate
    /// are those of the energy of the reactant there. In the first pair both paths are next to the
    /// singularity between them.
    #[test]
    fn the_other_crossing_has_the_share_of_its_energy() {
        const BETA: f64 = 0.01;
        for second in [-6.2, -5.9, -30.0] {
            let bend = 1.0 + 24.0 / second;
            let surfaces = [
                ([3.0, 0.0], [1.0, 0.0, 0.0, 1.0]),
                ([-9.0, 0.0], [bend, 0.0, 0.0, 1.0]),
            ];
            let correlation = correlation(&surfaces, BETA);
            let path = correlation.path(0.25).unwrap();
            assert!(size(&path.hop) < 1e-3);
            let energy = 3.0 * second + 0.5 * second * second;
            let share = correlation.other_paths(path.time).unwrap();
            assert!(
                (share.ln() + BETA * energy).abs() < 0.01,
                "{share} {energy}"
            );
        }
    }
}
