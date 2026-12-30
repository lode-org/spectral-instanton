//! What strong bends do to a rate that a harmonic bend leaves out.
//!
//! A barrier can get thinner with the fourth power of a bend. The curvature of the bend
//! then stays as it is along the orbit, and [`super::straight`] finds nothing soft. Here
//! the path of an orbit is displaced along the bend, and the transmission through the
//! barrier on it is read from its energies alone. With `z` the bend and `κ(z)` the rate
//! of the barrier at `z` over that without tunnelling,
//!
//! ```text
//! M = ln <κ(z)/κ(0)> - ln <e^{cu}>,   u = β k z²/2,
//! ```
//!
//! where the mean is over the bends at the top of the barrier, `k` is the curvature of the
//! bend and `c` the slope of `ln κ` at `u = 0`. The second term is the harmonic part, which
//! every rate has already.
//!
//! The other modes follow the bend, one Newton step at each. No orbit is solved for a bent
//! molecule, so `M` is a size and not a correction.

use super::{SolvedOrbit, FAMILY};
use crate::bend::is_pair;
use crate::cbe::SaddleModes;
use crate::chirped_hill::symmetric_eigh;
use crate::cold::{cold_ln_kappa_with_unstable_pair, ColdOptions, ColdSystem};
use crate::error::SiError;
use crate::pes::Pes;
use crate::step_error::Orbit;
use ndarray::{Array1, Array2, Axis};
use std::f64::consts::PI;

/// Points of the path, from one end of the orbit to the other.
const STATIONS: usize = 15;
/// `u` of the first bend at the crossover temperature.
const FIRST: f64 = 0.03;
/// The bends over the first one. The first two give the slope `c`.
const BENDS: [f64; 18] = [
    1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 17.0, 20.0, 24.0, 29.0, 35.0, 42.0, 50.0, 60.0,
    72.0,
];
/// The integral ends where the integrand is this part of its largest value.
const LAST: f64 = 2.0e-3;
/// Two opposite bends, so that the third harmonic of the direction drops out.
const SIDES: [f64; 2] = [1.0, -1.0];
/// Orbits that can give the path, by `β/β_c`. The first one is for the coldest row.
const PATHS: [f64; 3] = [1.0 + FAMILY[1], 1.0 + FAMILY[0], 1.0 + FAMILY[2]];
/// Curvature over that of the bend from which on a mode follows the bend.
const STIFF: f64 = 2.0;
/// Longest step of the other modes over the bend.
const FARTHEST: f64 = 0.25;
/// Step for the curvatures along the path, in mass-weighted coordinates.
const STEP: f64 = 0.5;
/// Points of an integral over the path or over the energies.
const FINE: usize = 400;

/// The energies on the path of an orbit that is displaced along the bend.
#[derive(Clone, Debug)]
pub(crate) struct StrongBends {
    beta_c: f64,
    /// Curvature of the bend at the saddle, in atomic units of a squared frequency.
    curvature: f64,
    bend: Vec<f64>,
    /// The other modes of the saddle, in mass-weighted coordinates. The path moves in
    /// them and the bent molecule relaxes in them.
    others: Vec<Vec<f64>>,
    root: Vec<f64>,
    path: Vec<Vec<f64>>,
    /// Lengths along the path, in mass-weighted coordinates.
    along: Vec<f64>,
    straight: Vec<f64>,
    /// Gradients of the straight path along `others`.
    pulls: Vec<Array1<f64>>,
    /// Inverse curvatures in `others` across each point of the path.
    gives: Vec<Array2<f64>>,
    /// How far each point has moved along `others` at the last bend, for both sides.
    moved: [Vec<Array1<f64>>; 2],
    /// Energies at each of [`BENDS`] so far, for both sides.
    bent: Vec<[Vec<f64>; 2]>,
}

/// The barrier on one path.
struct Barrier {
    top: f64,
    frequency: f64,
    /// Slope of the action over the energy at the ends.
    fall: f64,
    /// Energies in ascending order, and the transmission there.
    flux: Vec<[f64; 2]>,
}

/// A cubic spline, natural at both ends or with a slope of zero at the first one.
struct Spline<'x> {
    x: &'x [f64],
    y: Vec<f64>,
    second: Vec<f64>,
}

impl<'x> Spline<'x> {
    fn new(x: &'x [f64], y: Vec<f64>, even: bool) -> Self {
        let n = x.len();
        let h: Vec<f64> = x.windows(2).map(|pair| pair[1] - pair[0]).collect();
        let slope: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / h[i]).collect();
        // Forward elimination of the tridiagonal equations, then back.
        let (mut upper, mut second) = (vec![0.0; n], vec![0.0; n]);
        if even {
            (upper[0], second[0]) = (0.5, 3.0 * slope[0] / h[0]);
        }
        for i in 1..n - 1 {
            let pivot = 2.0 * (h[i - 1] + h[i]) - h[i - 1] * upper[i - 1];
            upper[i] = h[i] / pivot;
            second[i] = (6.0 * (slope[i] - slope[i - 1]) - h[i - 1] * second[i - 1]) / pivot;
        }
        for i in (0..n - 1).rev() {
            second[i] -= upper[i] * second[i + 1];
        }
        Self { x, y, second }
    }

    /// The value and the second derivative.
    fn at(&self, x: f64) -> [f64; 2] {
        let i = self
            .x
            .partition_point(|at| *at <= x)
            .clamp(1, self.x.len() - 1)
            - 1;
        let h = self.x[i + 1] - self.x[i];
        let b = (x - self.x[i]) / h;
        let a = 1.0 - b;
        let mix = |v: &[f64], a: f64, b: f64| a * v[i] + b * v[i + 1];
        let bend = mix(&self.second, a * (a * a - 1.0), b * (b * b - 1.0)) * h * h / 6.0;
        [mix(&self.y, a, b) + bend, mix(&self.second, a, b)]
    }
}

impl StrongBends {
    /// Lowest temperature over that of the crossover for which the path is long enough.
    /// Colder rows integrate over the bend along their own orbit.
    pub(crate) const COLDEST: f64 = PATHS[0];

    /// `None` where the saddle has no pair of equal vibrations that can be a bend. `known`
    /// are orbits that are solved already.
    pub(crate) fn new<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        saddle: &SaddleModes,
        beta_c: f64,
        known: &[SolvedOrbit],
        options: &impl Fn() -> ColdOptions<'static>,
    ) -> Result<Option<Self>, SiError> {
        let mut order: Vec<usize> = (0..saddle.values.len()).collect();
        order.sort_by(|&a, &b| saddle.values[a].total_cmp(&saddle.values[b]));
        let values: Vec<f64> = order.iter().map(|&at| saddle.values[at]).collect();
        let Some(pair) = (1..values.len()).find(|&i| values[i] > 0.0 && is_pair(&values, i)) else {
            return Ok(None);
        };
        let curvature = 0.5 * (values[pair] + values[pair + 1]);
        let others = (0..values.len())
            .filter(|&i| i != pair && i != pair + 1)
            .map(|i| saddle.vectors[order[i]].clone())
            .collect();
        let mut refused = None;
        let mut found = None;
        for ratio in PATHS {
            if let Some(path) = known.iter().find(|path| path.ratio == ratio) {
                found = Some(path.orbit.clone());
                break;
            }
            let mut orbit = None;
            let solved = cold_ln_kappa_with_unstable_pair(
                pes,
                system,
                ratio * beta_c,
                options(),
                |coeff, k_count, map| {
                    orbit = Some(Orbit::new(coeff, k_count, map));
                    Ok(())
                },
            );
            match solved {
                Ok(_) => {
                    found = orbit;
                    break;
                }
                Err(error) => refused = refused.or(Some(error)),
            }
        }
        let Some(orbit) = found else {
            return Err(refused.unwrap_or_else(|| SiError::runtime("no orbit gives a path")));
        };
        let root: Vec<f64> = system.masses.iter().map(|m| m.sqrt()).collect();
        let (along, path) = stations(&orbit, &root)?;
        let mut own = Self {
            beta_c,
            curvature,
            bend: saddle.vectors[order[pair]].clone(),
            others,
            root,
            path,
            along,
            straight: Vec::new(),
            pulls: Vec::new(),
            gives: Vec::new(),
            moved: Default::default(),
            bent: Vec::new(),
        };
        let rest = vec![Array1::zeros(own.others.len()); STATIONS];
        let (energies, pulls) = own.at(pes, 0.0, &rest)?;
        (own.straight, own.pulls) = (energies, pulls);
        // The path of a colder orbit cuts the corner, so its barrier is thinner than that
        // of the saddle. Its lengths are stretched to the frequency there.
        let top = Barrier::new(&own.along, &own.straight, 0.0)?;
        let stretch = top.frequency * beta_c / (2.0 * PI);
        own.along.iter_mut().for_each(|s| *s *= stretch);
        own.gives = own.gives(pes)?;
        own.moved = [rest.clone(), rest];
        Ok(Some(own))
    }

    /// Energies and the gradients along `others` with the path displaced by `bend` and each
    /// point by its part of `moved`.
    fn at<P: Pes>(
        &self,
        pes: &mut P,
        bend: f64,
        moved: &[Array1<f64>],
    ) -> Result<(Vec<f64>, Vec<Array1<f64>>), SiError> {
        let d = self.root.len();
        let mut xs = Vec::with_capacity(STATIONS * d);
        for (y, moved) in self.path.iter().zip(moved) {
            for i in 0..d {
                let relaxed: f64 = (self.others.iter().zip(moved))
                    .map(|(v, by)| v[i] * by)
                    .sum();
                xs.push((y[i] + bend * self.bend[i] + relaxed) / self.root[i]);
            }
        }
        let got = pes.evaluate(&xs, STATIONS, d, 1);
        let gradient = (got.gradient.as_ref())
            .filter(|g| g.iter().chain(&got.energy).all(|v| v.is_finite()))
            .ok_or_else(|| SiError::runtime("the surface has no energy on the bent path"))?;
        let pulls = (gradient.chunks_exact(d))
            .map(|g| {
                (self.others.iter())
                    .map(|mode| (0..d).map(|i| mode[i] * g[i] / self.root[i]).sum())
                    .collect()
            })
            .collect();
        Ok((got.energy, pulls))
    }

    /// The inverse of the curvatures in `others` at each point of the straight path. It
    /// leaves out the direction of the path.
    fn gives<P: Pes>(&self, pes: &mut P) -> Result<Vec<Array2<f64>>, SiError> {
        let n = self.others.len();
        let mut curvatures = vec![Array2::<f64>::zeros((n, n)); STATIONS];
        for mode in 0..n {
            let mut step = Array1::zeros(n);
            step[mode] = STEP;
            let (_, pulls) = self.at(pes, 0.0, &vec![step; STATIONS])?;
            for ((curvature, there), here) in curvatures.iter_mut().zip(&pulls).zip(&self.pulls) {
                curvature.row_mut(mode).assign(&((there - here) / STEP));
            }
        }
        (curvatures.iter().enumerate())
            .map(|(at, curvature)| {
                let (from, to) = (at.saturating_sub(1), (at + 1).min(STATIONS - 1));
                let mut along: Array1<f64> = (self.others.iter())
                    .map(|mode| {
                        (mode.iter().zip(&self.path[to]).zip(&self.path[from]))
                            .map(|((v, to), from)| v * (to - from))
                            .sum()
                    })
                    .collect();
                along /= along.dot(&along).sqrt().max(1.0e-300);
                let across = Array2::eye(n)
                    - along
                        .view()
                        .insert_axis(Axis(1))
                        .dot(&along.view().insert_axis(Axis(0)));
                let symmetric = 0.5 * (curvature + &curvature.t());
                let (values, vectors) = symmetric_eigh(across.dot(&symmetric).dot(&across).view())
                    .map_err(|error| SiError::runtime(error.to_string()))?;
                let inverse = values.mapv(|value| {
                    if value > STIFF * self.curvature {
                        1.0 / value
                    } else {
                        0.0
                    }
                });
                let give = (&vectors * &inverse).dot(&vectors.t());
                Ok(across.dot(&give).dot(&across))
            })
            .collect()
    }

    /// The energies at the bend number `which`, with the other modes relaxed. Each bend
    /// starts from the one before and takes one Newton step.
    fn bent<P: Pes>(&mut self, pes: &mut P, which: usize) -> Result<&[Vec<f64>; 2], SiError> {
        while self.bent.len() <= which {
            let now = self.bent.len();
            let bend = BENDS[now] * (2.0 * FIRST / self.beta_c / self.curvature).sqrt();
            // The other modes follow with the square of the bend.
            let more = if now == 0 {
                0.0
            } else {
                (BENDS[now] / BENDS[now - 1]).powi(2)
            };
            let mut sides: [Vec<f64>; 2] = Default::default();
            for (which, side) in SIDES.into_iter().enumerate() {
                let mut moved: Vec<Array1<f64>> =
                    self.moved[which].iter().map(|moved| moved * more).collect();
                let (energies, pulls) = self.at(pes, side * bend, &moved)?;
                for (at, energy) in energies.into_iter().enumerate() {
                    let left = &pulls[at] - &self.pulls[at];
                    let step = self.gives[at].dot(&left);
                    // Far from the path the curvatures there can send a point anywhere. Then it
                    // stays, and its energy is one of a molecule that is not quite relaxed.
                    let trusted = step.dot(&step).sqrt() <= FARTHEST * bend;
                    let part = if trusted { 1.0 } else { 0.0 };
                    // The orbit is no path of least energy, so its own pull stays out.
                    let own = self.pulls[at].dot(&moved[at]);
                    let freed = part * 0.5 * step.dot(&left);
                    sides[which].push(energy - own - freed);
                    moved[at].scaled_add(-part, &step);
                }
                self.moved[which] = moved;
            }
            self.bent.push(sides);
        }
        Ok(&self.bent[which])
    }

    /// `M` at `beta`. It is infinite where the harmonic bend has no rate or the strongest
    /// bends take over.
    pub(crate) fn missing<P: Pes>(&mut self, pes: &mut P, beta: f64) -> Result<f64, SiError> {
        let along = self.along.clone();
        let straight = Barrier::new(&along, &self.straight, 0.0)?;
        let (top, ln_kappa) = (straight.top, straight.ln_kappa(beta));
        let scale = FIRST * beta / self.beta_c;
        // u, density over the straight one, ln of the change of κ
        let mut bends = vec![[0.0, 0.0, 0.0]];
        let mut largest = 0.0_f64;
        loop {
            let which = bends.len() - 1;
            if which == BENDS.len() {
                return Ok(f64::INFINITY);
            }
            let mut sums = [0.0; 2];
            for energies in self.bent(pes, which)? {
                let bent = Barrier::new(&along, energies, straight.fall)?;
                let density = (-beta * (bent.top - top)).exp();
                sums[0] += 0.5 * density;
                sums[1] += 0.5 * density * (bent.ln_kappa(beta) - ln_kappa).exp();
            }
            let u = scale * BENDS[which].powi(2);
            if !(sums[1].is_finite() && sums[0] > 0.0) {
                return Ok(f64::INFINITY);
            }
            bends.push([u, sums[0].ln(), (sums[1] / sums[0]).ln()]);
            let part = u * sums[0].max(sums[1]);
            largest = largest.max(part);
            if u > 1.0 && part < LAST * largest {
                break;
            }
        }
        let slope = |i: usize| bends[i][2] / bends[i][0];
        let far = bends[2][0] / bends[1][0];
        let c = (far * slope(1) - slope(2)) / (far - 1.0);
        if c >= 1.0 {
            return Ok(f64::INFINITY);
        }
        // Even in the bend, so the splines are in it and not in its square.
        let at: Vec<f64> = bends.iter().map(|[u, ..]| u.sqrt()).collect();
        let spline =
            |which: usize| Spline::new(&at, bends.iter().map(|b| b[which]).collect(), true);
        let (density, change) = (spline(1), spline(2));
        let end = at[at.len() - 1];
        let (mut full, mut harmonic) = (0.0, 0.0);
        for i in 0..FINE {
            let r = end * (i as f64 + 0.5) / FINE as f64;
            let weight = r * density.at(r)[0].exp();
            full += weight * change.at(r)[0].exp();
            harmonic += weight * (c * r * r).exp();
        }
        Ok((full / harmonic).ln())
    }
}

/// Points at equal distances along the orbit from one end to the other.
fn stations(orbit: &Orbit, root: &[f64]) -> Result<(Vec<f64>, Vec<Vec<f64>>), SiError> {
    let mut points = Vec::with_capacity(FINE + 1);
    for i in 0..=FINE {
        let x = orbit.at(PI * i as f64 / FINE as f64)?;
        points.push(x.iter().zip(root).map(|(x, r)| x * r).collect::<Vec<_>>());
    }
    let mut length = vec![0.0];
    for pair in points.windows(2) {
        let step: f64 = (pair[0].iter().zip(&pair[1]))
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        length.push(length[length.len() - 1] + step.sqrt());
    }
    let whole = length[FINE];
    if whole.is_nan() || whole <= 0.0 {
        return Err(SiError::runtime("the orbit does not move"));
    }
    let along: Vec<f64> = (0..STATIONS)
        .map(|i| whole * i as f64 / (STATIONS - 1) as f64)
        .collect();
    let path = (along.iter())
        .map(|at| {
            let next = length.partition_point(|s| s < at).clamp(1, FINE);
            let part = (at - length[next - 1]) / (length[next] - length[next - 1]).max(1.0e-300);
            (points[next - 1].iter().zip(&points[next]))
                .map(|(a, b)| a + part * (b - a))
                .collect()
        })
        .collect();
    Ok((along, path))
}

impl Barrier {
    fn new(along: &[f64], energies: &[f64], slowest: f64) -> Result<Self, SiError> {
        let spline = Spline::new(along, energies.to_vec(), false);
        let whole = along[along.len() - 1];
        let step = whole / FINE as f64;
        let fine: Vec<f64> = (0..=FINE).map(|i| spline.at(i as f64 * step)[0]).collect();
        let peak = (0..=FINE)
            .max_by(|&a, &b| fine[a].total_cmp(&fine[b]))
            .unwrap_or(0);
        let top = fine[peak];
        let low = fine[0].max(fine[FINE]);
        let bent = spline.at(peak as f64 * step)[1];
        if !(top > low && bent < 0.0) {
            return Err(SiError::runtime("the bent path has no barrier"));
        }
        let action = |energy: f64| -> f64 {
            2.0 * step
                * fine
                    .iter()
                    .map(|v| (2.0 * (v - energy).max(0.0)).sqrt())
                    .sum::<f64>()
        };
        let height = top - low;
        let through = |theta: f64| 1.0 / (1.0 + theta.min(600.0).exp());
        const STEPS: usize = 80;
        let mut inside: Vec<[f64; 2]> = (0..=STEPS)
            .map(|i| {
                let energy = low + height * i as f64 / STEPS as f64;
                [energy, action(energy)]
            })
            .collect();
        // Below its ends the action goes on as a line. The path of a bent molecule goes on
        // where the bend matters less and less, so there it falls no slower than that of
        // the straight one. Its slope at the ends alone can fall slower than the Boltzmann
        // factor grows.
        let lead = STEPS / 8;
        let fall = (inside[lead][1] - inside[0][1]) / (inside[lead][0] - inside[0][0]);
        let fall = fall.min(slowest);
        let mut flux: Vec<[f64; 2]> = (1..=2 * STEPS)
            .rev()
            .map(|i| {
                let below = 2.0 * height * i as f64 / (2 * STEPS) as f64;
                [low - below, through(inside[0][1] - fall * below)]
            })
            .collect();
        for point in &mut inside {
            point[1] = through(point[1]);
        }
        flux.append(&mut inside);
        let frequency = (-bent).sqrt();
        let pace = 2.0 * PI / frequency;
        flux.extend((1..=4 * STEPS).map(|i| {
            let above = 1.5 * height * i as f64 / (4 * STEPS) as f64;
            [top + above, through(-pace * above)]
        }));
        Ok(Self {
            top,
            frequency,
            fall,
            flux,
        })
    }

    /// `ln κ` of the barrier over the rate without tunnelling.
    fn ln_kappa(&self, beta: f64) -> f64 {
        let weigh = |[energy, part]: [f64; 2]| part * (-beta * (energy - self.top)).exp();
        let sum: f64 = (self.flux.windows(2))
            .map(|pair| 0.5 * (pair[1][0] - pair[0][0]) * (weigh(pair[0]) + weigh(pair[1])))
            .sum();
        let last = self.flux[self.flux.len() - 1];
        (beta * sum + weigh(last)).ln()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_spline_follows_an_even_function() {
        let x: Vec<f64> = (0..15).map(|i| 0.2 * f64::from(i)).collect();
        let spline = Spline::new(&x, x.iter().map(|x| x.cos()).collect(), true);
        for at in [0.05, 0.33, 1.1, 1.97] {
            let [value, second] = spline.at(at);
            assert!((value - at.cos()).abs() < 1.0e-4, "{at}: {value}");
            assert!((second + at.cos()).abs() < 1.0e-2, "{at}: {second}");
        }
    }

    /// `D/cosh²(as)` has the action `2π√2(√D - √E)/a`. Its lowest energies are below the
    /// ends of the path.
    #[test]
    fn a_barrier_has_its_uniform_rate_with_energies_below_its_ends() {
        let (height, a, beta) = (0.015_f64, 0.02_f64, 1300.0_f64);
        let out = 1.5 / a;
        let along: Vec<f64> = (0..STATIONS)
            .map(|i| 2.0 * out * i as f64 / (STATIONS - 1) as f64)
            .collect();
        let energies: Vec<f64> = (along.iter())
            .map(|s| height / (a * (s - out)).cosh().powi(2))
            .collect();
        let barrier = Barrier::new(&along, &energies, 0.0).expect("a barrier");
        assert!((barrier.frequency / (a * (2.0 * height).sqrt()) - 1.0).abs() < 0.02);
        let steps = 4000;
        let step = 3.0 * height / f64::from(steps);
        let exact: f64 = (0..steps)
            .map(|i| step * (f64::from(i) + 0.5))
            .map(|energy| {
                let action = 2.0 * PI * 2.0_f64.sqrt() * (height.sqrt() - energy.sqrt()) / a;
                beta * step * (-beta * (energy - height)).exp() / (1.0 + action.exp())
            })
            .sum();
        let found = barrier.ln_kappa(beta);
        assert!((found - exact.ln()).abs() < 0.03, "{found} {}", exact.ln());
    }
}
