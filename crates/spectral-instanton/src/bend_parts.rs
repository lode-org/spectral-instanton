//! How far two bends of the saddle can move a cold rate that has them harmonic.
//!
//! On the orbit of the rate each bend is `½ w² q² + c q⁴`, and the free energy of all
//! other modes changes by `a q²` along it. Both are measured at a few places of the
//! orbit, without a walk along the path. The sum over the states of the two bends along
//! the orbit then gives the parts of `c` and of `a` in `ln κ`. These are for the bar and
//! not for the rate: every sign counts by itself, so no two parts cancel.

use crate::bend::dot;
use crate::cbe::SaddleModes;
use crate::cold::ColdSystem;
use crate::error::SiError;
use crate::linalg::{eigh, orthonormal_complement};
use crate::orbit_motions::{Curvature, Motion};
use crate::pes::Pes;
use crate::step_error::Orbit;
use rayon::prelude::*;
use std::collections::btree_map::{BTreeMap, Entry};
use std::f64::consts::PI;

/// Hartree per cm⁻¹.
const WAVENUMBER: f64 = 1.0 / 219_474.631_363_2;
/// Points on the half orbit between which the bends are followed. An odd number for each
/// place puts that in the middle of its part, so the result does not depend on which end
/// of the orbit comes first.
const BEADS: usize = 28;
/// Places on the half orbit where the bends are measured.
const PLACES: usize = 4;
/// Modes below this do not relax along the bend, and count with this frequency.
const SLOW_MODE: f64 = 150.0 * WAVENUMBER;
/// Part of the two bends that a step along the orbit has to keep, and the least part
/// between two neighbouring points.
const KEPT: f64 = 0.8;
const LEAST_KEPT: f64 = 0.6;
/// Part of a displaced bend that the two modes taken for the bends have to hold. With less
/// the change of the other modes along it is that of another pair.
const STILL_THE_BEND: f64 = 0.5;
/// Steps that bring the stiff modes to rest, and the energy in `1/β` that may be left.
const RELAXATIONS: usize = 30;
const AT_REST: f64 = 1e-3;
/// Time slices of half a period, and the functions of each bend.
const HALF: usize = 32;
const LEVELS: usize = 20;
/// A negative quartic term does not hold the bend. This part of it, with the other sign,
/// gives its first order.
const FIRST_ORDER: f64 = 0.05;
/// Time slices of the period for the harmonic states of a bend.
const TURNS: usize = 400;
/// Most in `ln κ` by which the harmonic states of the bends, from the places above, may
/// differ from those in the determinant of the rate.
const APART: f64 = 1.0;
/// Most and fewest intervals of the half orbit between the second derivatives that take
/// this determinant apart. They double until it is that of the rate, and the bends stay,
/// to within [`SETTLED`] in `ln κ`.
const FINEST: usize = 128;
const COARSEST: usize = 4;
const SETTLED: f64 = 0.1;

/// Sizes in `ln κ`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BendParts {
    /// Of the quartic terms of the two bends.
    pub quartic: f64,
    /// Of the change of all other modes along them.
    pub beside: f64,
}

/// The two bends of the saddle.
pub(crate) struct Bends {
    /// Their places among the modes of the saddle.
    pub modes: [usize; 2],
    /// Whether symmetry makes them equal, so that one shows both.
    pub equal: bool,
}

/// The parts of the two bends for the rate of `orbit`, whose fluctuations have the factor
/// `log_determinant` in `ln κ`. An error where the bends cannot be followed along the orbit,
/// and where the orbit is unstable against one of them: the harmonic rate then has no states
/// that these could be compared with. The same holds where the bends have other harmonic
/// states in the rate than here, as where they turn against the whole molecule on the way.
pub(crate) fn bend_parts<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    orbit: &Orbit,
    log_determinant: f64,
    saddle: &SaddleModes,
    bends: &Bends,
) -> Result<BendParts, SiError> {
    let roots: Vec<f64> = system.masses.iter().map(|mass| mass.sqrt()).collect();
    let weighted = |x: &[f64]| -> Vec<f64> { x.iter().zip(&roots).map(|(x, r)| x * r).collect() };
    let points = (0..BEADS)
        .map(|j| Ok(weighted(&orbit.at(PI * (j as f64 + 0.5) / BEADS as f64)?)))
        .collect::<Result<Vec<_>, SiError>>()?;
    let start = weighted(system.x_ts);
    let away = |j: usize| distance(&points[j], &start);
    let rank = rigid_motions(&start, &roots, None)?.len();
    let mean = 0.5 * bends.modes.iter().map(|&k| saddle.values[k]).sum::<f64>();
    let mut along = AlongOrbit {
        pes,
        beta,
        rank,
        reach: mean.powf(-0.25),
        equal: bends.equal,
        both_ways: rank == 6,
        roots,
        points: &points,
    };
    let at = [0, 1, 2, 3].map(|k| (2 * k + 1) * BEADS / (2 * PLACES));
    let nearest = |of: &[usize]| {
        (0..of.len())
            .min_by(|&i, &j| away(of[i]).total_cmp(&away(of[j])))
            .unwrap_or(0)
    };
    let every: Vec<usize> = (0..BEADS).collect();
    let (first, middle) = (every[nearest(&every)], nearest(&at));
    let pair = bends.modes.map(|k| saddle.vectors[k].clone());
    let (near, bends_near) = along.measure(first, at[middle], &pair)?;
    let mut places = vec![(near, bends_near.clone())];
    for way in [
        at[middle + 1..].to_vec(),
        at[..middle].iter().rev().copied().collect(),
    ] {
        let (mut from, mut pair) = (at[middle], bends_near.clone());
        for to in way {
            let place;
            (place, pair) = along.measure(from, to, &pair)?;
            places.push((place, pair.clone()));
            from = to;
        }
    }
    places.sort_by(|a, b| a.0.angle.total_cmp(&b.0.angle));
    let (places, pairs): (Vec<Place>, Vec<Pair>) = places.into_iter().unzip();
    let here = harmonic_states(&places, beta)?;
    let parts = parts_of(&places, beta, bends.equal)?;
    let rate = along.states_in_the_rate(orbit, log_determinant, [&pairs[0], &pairs[PLACES - 1]])?;
    let apart = most_apart(here, rate);
    eprintln!(
        "bends around the orbit: {:.4} and {:.4} from {PLACES} places, {:.4} and {:.4} in the rate, apart {apart:.4}",
        here[0], here[1], rate[0], rate[1],
    );
    if apart <= APART {
        return Ok(parts);
    }
    Err(SiError::runtime(format!(
        "the harmonic states of the bends differ by {apart:.1} in ln kappa between the rate and \
         the places where the bends were measured"
    )))
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    (a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f64>()).sqrt()
}

type Pair = [Vec<f64>; 2];

/// The two bends at one place of the orbit.
#[derive(Clone, Debug)]
struct Place {
    /// `2πτ/β`
    angle: f64,
    square: [f64; 2],
    /// From the whole and from half the displacement.
    quartic: [[f64; 2]; 2],
    /// Of `q₁² q₂²`.
    mixed: f64,
    beside: [f64; 2],
}

struct AlongOrbit<'a, P: Pes> {
    pes: &'a mut P,
    beta: f64,
    roots: Vec<f64>,
    points: &'a [Vec<f64>],
    /// Rigid motions of the molecule at the saddle. A linear molecule has five also
    /// where it is bent, because its turn about the axis is one of the two bends.
    rank: usize,
    /// Displacement along the bends.
    reach: f64,
    equal: bool,
    /// The two ways along a bend of a linear molecule are the same.
    both_ways: bool,
}

/// The modes across the orbit and, first, which two of them are the bends.
struct Across {
    values: Vec<f64>,
    vectors: Vec<Vec<f64>>,
    bends: [usize; 2],
    /// Part of the former bends in them.
    kept: f64,
}

impl Across {
    /// Refuse where the displacement mixed the bends with other modes.
    fn still_the_bends(&self) -> Result<(), SiError> {
        if self.kept > STILL_THE_BEND {
            return Ok(());
        }
        Err(SiError::runtime(
            "the two bends of the saddle mix with other modes where they are displaced",
        ))
    }

    fn pair(&self) -> Pair {
        self.bends.map(|k| self.vectors[k].clone())
    }

    fn others(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.values.len()).filter(|k| !self.bends.contains(k))
    }

    /// Free energy of the other modes.
    fn free_energy(&self, beta: f64) -> f64 {
        self.others()
            .map(|k| {
                let mode = self.values[k].max(SLOW_MODE.powi(2)).sqrt();
                0.5 * mode + (-(-beta * mode).exp_m1()).ln() / beta
            })
            .sum()
    }
}

/// Energy and force where the stiff modes are at rest.
struct AtRest {
    y: Vec<f64>,
    energy: f64,
    force: Vec<f64>,
}

impl<P: Pes> AlongOrbit<'_, P> {
    fn plain(&self, y: &[f64]) -> Vec<f64> {
        y.iter().zip(&self.roots).map(|(y, r)| y / r).collect()
    }

    fn force(&mut self, y: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let (energy, gradient) = self.pes.settled(&self.plain(y))?;
        Ok((energy, self.plain(&gradient)))
    }

    /// The direction of the orbit at the point `j`.
    fn tangent(&self, j: usize) -> Vec<f64> {
        let (before, after) = (
            &self.points[j.saturating_sub(1)],
            &self.points[(j + 1).min(BEADS - 1)],
        );
        after.iter().zip(before).map(|(a, b)| a - b).collect()
    }

    /// Second derivatives at `y` among the directions `free`.
    fn among(&mut self, y: &[f64], free: &[Vec<f64>]) -> Result<Vec<f64>, SiError> {
        let n = free.len();
        let x = self.plain(y);
        let whole = self.pes.whole_hessian(&x)?;
        let mut inner = vec![0.0; n * n];
        for (k, v) in free.iter().enumerate() {
            let v = self.plain(v);
            let product = match &whole {
                Some(whole) => (whole.chunks_exact(x.len()).map(|row| dot(row, &v))).collect(),
                None => self.pes.product(&x, &v)?,
            };
            let product = self.plain(&product);
            for (i, u) in free.iter().enumerate() {
                let half = 0.5 * dot(u, &product);
                inner[i * n + k] += half;
                inner[k * n + i] += half;
            }
        }
        Ok(inner)
    }

    /// All second derivatives at `y`. Those along the rigid motions follow from the force.
    fn curvature(&mut self, y: &[f64]) -> Result<Vec<f64>, SiError> {
        let d = y.len();
        let (_, gradient) = self.force(y)?;
        let [rigid, turned] = rigid_motions_of(y, &self.roots, &gradient, Some(self.rank))?;
        let columns: Vec<f64> = (0..d)
            .flat_map(|i| rigid.iter().map(move |q| q[i]))
            .collect();
        let rest = orthonormal_complement(&columns, d, rigid.len())?;
        let n = d - rigid.len();
        let free: Vec<Vec<f64>> = (0..n)
            .map(|k| rest.iter().skip(k).step_by(n).copied().collect())
            .collect();
        let inner = self.among(y, &free)?;
        let mut out = vec![0.0; d * d];
        let mut add = |size: f64, a: &[f64], b: &[f64]| {
            for (row, a) in out.chunks_exact_mut(d).zip(a) {
                row.iter_mut()
                    .zip(b)
                    .for_each(|(out, b)| *out += size * a * b);
            }
        };
        for (i, u) in free.iter().enumerate() {
            for (k, v) in free.iter().enumerate() {
                add(inner[i * n + k], u, v);
            }
        }
        for (i, q) in rigid.iter().enumerate() {
            add(1.0, q, &turned[i]);
            add(1.0, &turned[i], q);
            for (k, other) in rigid.iter().enumerate() {
                add(
                    -0.5 * (dot(q, &turned[k]) + dot(other, &turned[i])),
                    q,
                    other,
                );
            }
        }
        Ok(out)
    }

    /// What both bends add to `ln κ` in the determinant of the rate, whose factor is
    /// `log_determinant`. `pairs` are the bends near the two turning points of `orbit`.
    fn states_in_the_rate(
        &mut self,
        orbit: &Orbit,
        log_determinant: f64,
        pairs: [&Pair; 2],
    ) -> Result<[f64; 2], SiError> {
        let mut known: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
        let place = |j: usize, roots: &[f64]| -> Result<Vec<f64>, SiError> {
            let x = orbit.at(PI * j as f64 / FINEST as f64)?;
            Ok(x.iter().zip(roots).map(|(x, r)| x * r).collect())
        };
        let ends = [place(0, &self.roots)?, place(FINEST, &self.roots)?];
        let mut before: Option<Result<[f64; 2], SiError>> = None;
        let mut intervals = COARSEST;
        while intervals <= FINEST {
            for j in (0..=FINEST).step_by(FINEST / intervals) {
                if let Entry::Vacant(new) = known.entry(j) {
                    new.insert(self.curvature(&place(j, &self.roots)?)?);
                }
            }
            let places: Vec<&[f64]> = known.values().map(|place| &place[..]).collect();
            let curvature = Curvature::through(&places, self.roots.len(), self.beta);
            let whole = curvature.log_factor(self.rank + 1)?;
            let now = self.states_around(&curvature.motions()?, &ends, pairs);
            if (whole - log_determinant).abs() <= SETTLED {
                match (&before, now) {
                    (Some(Ok(before)), Ok(now)) if most_apart(*before, now) <= SETTLED => {
                        return Ok(now);
                    }
                    (Some(Err(_)), Err(error)) => return Err(error),
                    (_, now) => before = Some(now),
                }
            } else {
                before = Some(now);
            }
            intervals *= 2;
        }
        Err(SiError::runtime(format!(
            "second derivatives at {} places of the orbit do not give the determinant of the \
             rate, so its harmonic states of the bends are not known",
            FINEST + 1
        )))
    }

    /// What the two of `motions` that are the bends `pairs` at both `ends` add to `ln κ`.
    fn states_around(
        &self,
        motions: &[Motion],
        ends: &[Vec<f64>; 2],
        pairs: [&Pair; 2],
    ) -> Result<[f64; 2], SiError> {
        let mut found = [[0; 2]; 2];
        for end in 0..2 {
            let rigid = rigid_motions(&ends[end], &self.roots, Some(self.rank))?;
            let held = |motion: &Motion| {
                let mut x = motion.ends[end].clone();
                let whole = dot(&x, &x);
                for q in &rigid {
                    let part = dot(q, &x);
                    x.iter_mut().zip(q).for_each(|(x, q)| *x -= part * q);
                }
                let left = dot(&x, &x);
                if left > 1e-6 * whole {
                    pairs[end].iter().map(|b| dot(b, &x).powi(2)).sum::<f64>() / left
                } else {
                    0.0
                }
            };
            let mut order: Vec<(f64, usize)> = (motions.iter().enumerate())
                .map(|(k, motion)| (held(motion), k))
                .collect();
            order.sort_by(|a, b| b.0.total_cmp(&a.0));
            if order[0].0 + order[1].0 <= 2.0 * STILL_THE_BEND {
                return Err(SiError::runtime(
                    "no two motions around the orbit are the bends of the saddle",
                ));
            }
            found[end] = [order[0].1.min(order[1].1), order[0].1.max(order[1].1)];
        }
        if found[0] != found[1] {
            return Err(SiError::runtime(
                "the bends of the saddle are other motions at the two ends of the orbit",
            ));
        }
        let traces = found[0].map(|k| motions[k].half_trace);
        if traces.iter().any(|trace| trace[0] <= 1.0) {
            return Err(unstable());
        }
        Ok(traces.map(|[re, im]| states_of(re, im)))
    }

    /// The modes at `y` without the rigid motions and `tangent`. The bends are the two
    /// that hold most of `held`.
    fn across(&mut self, y: &[f64], tangent: &[f64], held: &Pair) -> Result<Across, SiError> {
        let d = y.len();
        let mut out = rigid_motions(y, &self.roots, Some(self.rank))?;
        let length = dot(tangent, tangent).sqrt();
        if length > 1e-6 {
            out.push(tangent.iter().map(|t| t / length).collect());
        }
        let n = d - out.len();
        let columns: Vec<f64> = (0..d).flat_map(|i| out.iter().map(move |q| q[i])).collect();
        let rest = orthonormal_complement(&columns, d, out.len())?;
        let free: Vec<Vec<f64>> = (0..n)
            .map(|k| rest.iter().skip(k).step_by(n).copied().collect())
            .collect();
        let (values, inside) = eigh(&self.among(y, &free)?, n)?;
        let vectors: Vec<Vec<f64>> = (0..n)
            .map(|k| {
                (0..d)
                    .map(|i| (0..n).map(|j| rest[i * n + j] * inside[j * n + k]).sum())
                    .collect()
            })
            .collect();
        let part = |k: usize, i: usize| dot(&vectors[k], &held[i]).powi(2);
        let both = |k: usize| part(k, 0) + part(k, 1);
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| both(b).total_cmp(&both(a)));
        let [mut a, mut b] = [order[0], order[1]];
        if part(a, 0) + part(b, 1) < part(a, 1) + part(b, 0) {
            (a, b) = (b, a);
        }
        let kept = 0.5 * (both(a) + both(b));
        Ok(Across {
            values,
            vectors,
            bends: [a, b],
            kept,
        })
    }

    /// The modes at the point `to`, with the bends that are `pair` at the point `from`.
    /// Points between the two are looked at where the bends turn too far.
    fn follow(&mut self, from: usize, to: usize, pair: &Pair) -> Result<Across, SiError> {
        let (y, tangent) = (&self.points[to], self.tangent(to));
        let found = self.across(y, &tangent, pair)?;
        if from == to || found.kept >= KEPT {
            return Ok(found);
        }
        if from.abs_diff(to) < 2 {
            return if found.kept < LEAST_KEPT {
                Err(SiError::runtime(
                    "the two bends of the saddle cannot be followed along the orbit",
                ))
            } else {
                Ok(found)
            };
        }
        let middle = from.midpoint(to);
        let pair = self.follow(from, middle, pair)?.pair();
        self.follow(middle, to, &pair)
    }

    /// Bring the modes `stiff` to rest from `y`. `rest` is the force on the orbit, which
    /// does not count. The energy is without what the last step would still take.
    fn relax(
        &mut self,
        mut y: Vec<f64>,
        stiff: &[(f64, &[f64])],
        rest: &[f64],
    ) -> Result<AtRest, SiError> {
        let n = stiff.len();
        let along = |force: &[f64]| -> Vec<f64> {
            let change: Vec<f64> = force.iter().zip(rest).map(|(f, r)| f - r).collect();
            stiff.iter().map(|(_, mode)| dot(mode, &change)).collect()
        };
        // The inverse of the second derivatives, which the forces correct.
        let mut inverse = vec![0.0; n * n];
        for (k, (square, _)) in stiff.iter().enumerate() {
            inverse[k * n + k] = 1.0 / square;
        }
        let image = |inverse: &[f64], v: &[f64]| -> Vec<f64> {
            inverse.chunks_exact(n).map(|row| dot(row, v)).collect()
        };
        let (mut energy, mut force) = self.force(&y)?;
        let mut push = along(&force);
        for _ in 0..RELAXATIONS {
            if 0.5 * dot(&push, &image(&inverse, &push)) < AT_REST / self.beta {
                break;
            }
            let step: Vec<f64> = image(&inverse, &push).iter().map(|v| -v).collect();
            for ((_, mode), by) in stiff.iter().zip(&step) {
                y.iter_mut().zip(*mode).for_each(|(y, m)| *y += by * m);
            }
            (energy, force) = self.force(&y)?;
            let next = along(&force);
            let change: Vec<f64> = next.iter().zip(&push).map(|(a, b)| a - b).collect();
            push = next;
            let curve = dot(&step, &change);
            let harmonic: f64 = stiff.iter().zip(&step).map(|((w, _), d)| w * d * d).sum();
            if curve <= 1e-3 * harmonic {
                continue;
            }
            let moved = image(&inverse, &change);
            let whole = (1.0 + dot(&change, &moved) / curve) / curve;
            for i in 0..n {
                for j in 0..n {
                    inverse[i * n + j] += whole * step[i] * step[j]
                        - (moved[i] * step[j] + step[i] * moved[j]) / curve;
                }
            }
        }
        energy -= 0.5 * dot(&push, &image(&inverse, &push));
        Ok(AtRest { y, energy, force })
    }

    /// The bends at the point `to`, followed from `pair` at the point `from`.
    fn measure(&mut self, from: usize, to: usize, pair: &Pair) -> Result<(Place, Pair), SiError> {
        let modes = self.follow(from, to, pair)?;
        let points = self.points;
        let (y, tangent) = (&points[to], self.tangent(to));
        let (energy, force) = self.force(y)?;
        let bends = modes.pair();
        let stiff: Vec<(f64, &[f64])> = (modes.others())
            .filter(|&k| modes.values[k] > SLOW_MODE.powi(2))
            .map(|k| (modes.values[k], &modes.vectors[k][..]))
            .collect();
        let square = modes.bends.map(|k| modes.values[k]);
        let at_rest = modes.free_energy(self.beta);
        let ways: &[f64] = if self.both_ways { &[1.0, -1.0] } else { &[1.0] };
        let mut place = Place {
            angle: PI * (to as f64 + 0.5) / BEADS as f64,
            square,
            quartic: [[0.0; 2]; 2],
            mixed: 0.0,
            beside: [0.0; 2],
        };
        let shown = if self.equal { 1 } else { 2 };
        for i in 0..shown {
            for way in ways {
                for (size, quartic) in [1.0, 0.5].into_iter().zip(&mut place.quartic) {
                    let reach = size * self.reach;
                    let moved = (y.iter().zip(&bends[i]))
                        .map(|(y, bend)| y + way * reach * bend)
                        .collect();
                    let there = self.relax(moved, &stiff, &force)?;
                    let rise = there.energy - energy - along(&force, &there.y, y);
                    let pull = way * (dot(&there.force, &bends[i]) - dot(&force, &bends[i]));
                    // The quadratic term is half the force and all of the energy, so it
                    // drops out, and with it the error of the second derivatives.
                    quartic[i] += (0.5 * pull * reach - rise) / reach.powi(4) / ways.len() as f64;
                    if size < 1.0 {
                        continue;
                    }
                    let modes = self.across(&there.y, &tangent, &bends)?;
                    modes.still_the_bends()?;
                    let share = 1.0 / (reach.powi(2) * ways.len() as f64);
                    place.beside[i] += (modes.free_energy(self.beta) - at_rest) * share;
                    let (mut other, mut whole) = (0.0, 0.0);
                    for k in modes.bends {
                        let part = dot(&modes.vectors[k], &bends[1 - i]).powi(2);
                        other += modes.values[k] * part;
                        whole += part;
                    }
                    place.mixed += 0.25 * (other / whole - square[1 - i]) * share;
                }
            }
        }
        if self.equal {
            place.quartic.iter_mut().for_each(|c| c[1] = c[0]);
            place.beside[1] = place.beside[0];
            place.square = [0.5 * (square[0] + square[1]); 2];
        }
        Ok((place, bends))
    }
}

/// Work of the constant `force` from `from` to `to`.
fn along(force: &[f64], to: &[f64], from: &[f64]) -> f64 {
    (force.iter().zip(to).zip(from))
        .map(|((f, to), from)| f * (to - from))
        .sum()
}

/// Orthonormal rigid motions at the mass-weighted `y`: the `rank` that move the atoms
/// most, or all that move them.
fn rigid_motions(y: &[f64], roots: &[f64], rank: Option<usize>) -> Result<Vec<Vec<f64>>, SiError> {
    let [motions, _] = rigid_motions_of(y, roots, y, rank)?;
    Ok(motions)
}

/// [`rigid_motions`], and what each of them does to the mass-weighted `gradient`: it turns
/// with the molecule and stays on a shift.
fn rigid_motions_of(
    y: &[f64],
    roots: &[f64],
    gradient: &[f64],
    rank: Option<usize>,
) -> Result<[Vec<Vec<f64>>; 2], SiError> {
    let whole: f64 = roots.iter().step_by(3).map(|r| r * r).sum();
    let middle = [0, 1, 2].map(|k| {
        let sum: f64 = (y.iter().zip(roots).skip(k).step_by(3))
            .map(|(y, r)| y * r)
            .sum();
        sum / whole
    });
    let d = y.len();
    let mut motions = vec![vec![0.0; d]; 6];
    let mut turned = motions.clone();
    for i in 0..d {
        let (atom, k) = (i / 3, i % 3);
        let at = [0, 1, 2].map(|k| y[3 * atom + k] - middle[k] * roots[3 * atom + k]);
        motions[k][i] = roots[i];
        for (motions, at) in [
            (&mut motions, &at[..]),
            (&mut turned, &gradient[3 * atom..]),
        ] {
            motions[3 + (k + 2) % 3][i] = at[(k + 1) % 3];
            motions[3 + (k + 1) % 3][i] = -at[(k + 2) % 3];
        }
    }
    let gram: Vec<f64> = (0..36)
        .map(|at| dot(&motions[at / 6], &motions[at % 6]))
        .collect();
    let (values, vectors) = eigh(&gram, 6)?;
    let rank = rank.unwrap_or_else(|| values.iter().filter(|v| **v > 1e-8 * values[5]).count());
    let combined = |of: &[Vec<f64>]| -> Vec<Vec<f64>> {
        (6 - rank..6)
            .map(|k| {
                (0..d)
                    .map(|i| {
                        let sum: f64 = (0..6).map(|m| vectors[m * 6 + k] * of[m][i]).sum();
                        sum / values[k].sqrt()
                    })
                    .collect()
            })
            .collect()
    };
    Ok([combined(&motions), combined(&turned)])
}

/// The even series in the angle through one value for each of `angles`.
struct Series {
    c: Vec<f64>,
    range: [f64; 2],
}

impl Series {
    fn through(angles: &[f64], values: &[f64]) -> Result<Self, SiError> {
        let n = angles.len();
        let waves: Vec<f64> = (angles.iter())
            .flat_map(|angle| (0..n).map(move |k| (k as f64 * angle).cos()))
            .collect();
        Ok(Self {
            c: crate::linalg::solve(&waves, n, values)?,
            range: [
                values.iter().copied().fold(f64::INFINITY, f64::min),
                values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            ],
        })
    }

    fn at(&self, angle: f64) -> f64 {
        (self.c.iter().enumerate())
            .map(|(k, c)| c * (k as f64 * angle).cos())
            .sum()
    }

    /// Between the smallest and the largest value.
    fn held_at(&self, angle: f64) -> f64 {
        self.at(angle).clamp(self.range[0], self.range[1])
    }
}

/// The two bends in one time slice.
#[derive(Clone, Copy, Debug)]
struct Slice {
    square: [f64; 2],
    quartic: [f64; 2],
    mixed: f64,
}

/// `size` where it has the sign of `sign`, and zero elsewhere.
fn only(size: f64, sign: f64) -> f64 {
    (sign * size).max(0.0)
}

fn parts_of(places: &[Place], beta: f64, equal: bool) -> Result<BendParts, SiError> {
    let angles: Vec<f64> = places.iter().map(|place| place.angle).collect();
    let series = |of: &dyn Fn(&Place) -> f64| {
        Series::through(&angles, &places.iter().map(of).collect::<Vec<f64>>())
    };
    let squares = [series(&|p| p.square[0])?, series(&|p| p.square[1])?];
    let beside = [series(&|p| p.beside[0])?, series(&|p| p.beside[1])?];
    let middles: Vec<f64> = (0..HALF)
        .map(|i| PI * (i as f64 + 0.5) / HALF as f64)
        .collect();
    let dt = 0.5 * beta / HALF as f64;
    let still: Vec<Slice> = (middles.iter())
        .map(|&angle| Slice {
            square: squares.each_ref().map(|square| square.at(angle)),
            quartic: [0.0; 2],
            mixed: 0.0,
        })
        .collect();
    let change: Vec<[f64; 2]> = (middles.iter())
        .map(|&angle| beside.each_ref().map(|beside| beside.held_at(angle)))
        .collect();
    let harmonic = ln_trace(dt, &still)?;
    let mut most = BendParts {
        quartic: 0.0,
        beside: 0.0,
    };
    for size in 0..2 {
        let fourth = [
            series(&|p| p.quartic[size][0])?,
            series(&|p| p.quartic[size][1])?,
        ];
        let mixed = series(&|p| {
            if equal {
                2.0 * p.quartic[size][0]
            } else {
                p.mixed
            }
        })?;
        let bent = |sign: f64, part: f64| -> Vec<Slice> {
            (still.iter().zip(&middles))
                .map(|(slice, &angle)| Slice {
                    quartic: (fourth.each_ref()).map(|c| part * only(c.held_at(angle), sign)),
                    mixed: part * only(mixed.held_at(angle), sign),
                    ..*slice
                })
                .collect()
        };
        let up = bent(1.0, 1.0);
        let states = ln_trace(dt, &up)?;
        let mut quartic = (harmonic - states).abs();
        if fourth.iter().any(|c| c.range[0] < 0.0) {
            let down = ln_trace(dt, &bent(-1.0, FIRST_ORDER))?;
            quartic += (harmonic - down).abs() / FIRST_ORDER;
        }
        let mut other = 0.0;
        for sign in [1.0, -1.0] {
            if !change.iter().flatten().any(|a| sign * a > 0.0) {
                continue;
            }
            let moved: Vec<Slice> = (up.iter().zip(&change))
                .map(|(slice, change)| Slice {
                    square: [0, 1].map(|i| slice.square[i] + 2.0 * sign * only(change[i], sign)),
                    ..*slice
                })
                .collect();
            other += (states - ln_trace(dt, &moved)?).abs();
        }
        most.quartic = most.quartic.max(quartic);
        most.beside = most.beside.max(other);
    }
    Ok(most)
}

fn unstable() -> SiError {
    SiError::runtime(
        "the orbit is unstable against the bends, so nothing harmonic is there to compare their \
         states with",
    )
}

/// Largest difference between two pairs of bends: of the two together, and of each one in the
/// order of size, so that no two differences cancel.
fn most_apart(a: [f64; 2], b: [f64; 2]) -> f64 {
    let order = |[a, b]: [f64; 2]| [a.min(b), a.max(b)];
    let (a, b) = (order(a), order(b));
    let (one, other) = (a[0] - b[0], a[1] - b[1]);
    one.abs().max(other.abs()).max((one + other).abs())
}

/// What a harmonic motion with this half trace, real and imaginary part, adds to `ln κ`.
fn states_of(re: f64, im: f64) -> f64 {
    -0.5 * (2.0 * (re - 1.0)).hypot(2.0 * im).ln()
}

/// What the harmonic states of both bends add to `ln κ`, with their frequencies at `places`.
fn harmonic_states(places: &[Place], beta: f64) -> Result<[f64; 2], SiError> {
    let angles: Vec<f64> = places.iter().map(|place| place.angle).collect();
    let mut states = [0.0; 2];
    for (i, states) in states.iter_mut().enumerate() {
        let squares: Vec<f64> = places.iter().map(|place| place.square[i]).collect();
        let trace = half_trace(&Series::through(&angles, &squares)?, beta);
        if trace <= 1.0 {
            return Err(unstable());
        }
        *states = states_of(trace, 0.0);
    }
    Ok(states)
}

/// Half the trace of what a harmonic bend of this squared frequency does in one turn of the
/// closed orbit. Above 1 the orbit is stable against it.
fn half_trace(square: &Series, beta: f64) -> f64 {
    let dt = beta / TURNS as f64;
    let mut whole = [1.0, 0.0, 0.0, 1.0];
    for i in 0..TURNS {
        let square = square.at(2.0 * PI * (i as f64 + 0.5) / TURNS as f64);
        let turn = dt * square.abs().sqrt();
        let (even, odd) = if square > 0.0 {
            (turn.cosh(), turn.sinh())
        } else {
            (turn.cos(), turn.sin())
        };
        let (short, long) = if turn > 0.0 {
            (odd * dt / turn, square.signum() * odd * turn / dt)
        } else {
            (dt, 0.0)
        };
        whole = [
            even * whole[0] + short * whole[2],
            even * whole[1] + short * whole[3],
            long * whole[0] + even * whole[2],
            long * whole[1] + even * whole[3],
        ];
    }
    0.5 * (whole[0] + whole[3])
}

/// Matrices of one bend among the functions of one parity, in the units of `scale`.
struct Functions {
    n: usize,
    kinetic: Vec<f64>,
    square: Vec<f64>,
    fourth: Vec<f64>,
}

impl Functions {
    fn new(scale: f64, parity: usize) -> Self {
        // One more function than is kept makes the fourth power exact.
        let (n, more) = (LEVELS / 2, LEVELS / 2 + 1);
        let of = |sign: f64, unit: f64| -> Vec<f64> {
            let mut matrix = vec![0.0; more * more];
            for i in 0..more {
                let level = (2 * i + parity) as f64;
                matrix[i * more + i] = (2.0 * level + 1.0) * unit;
                if i + 1 < more {
                    let beside = sign * ((level + 1.0) * (level + 2.0)).sqrt() * unit;
                    matrix[i * more + i + 1] = beside;
                    matrix[(i + 1) * more + i] = beside;
                }
            }
            matrix
        };
        let square = of(1.0, 0.5 / scale);
        let kept = |matrix: &[f64]| -> Vec<f64> {
            (0..n * n)
                .map(|at| matrix[at / n * more + at % n])
                .collect()
        };
        let fourth: Vec<f64> = (0..more * more)
            .map(|at| {
                dot(
                    &square[at / more * more..][..more],
                    &square[at % more * more..][..more],
                )
            })
            .collect();
        Self {
            n,
            kinetic: kept(&of(-1.0, 0.25 * scale)),
            square: kept(&square),
            fourth: kept(&fourth),
        }
    }
}

/// `ln` of the trace over the states of the two bends, on a closed orbit whose second half
/// mirrors `half`.
fn ln_trace(dt: f64, half: &[Slice]) -> Result<f64, SiError> {
    let scale = [0, 1].map(|i| {
        let square = (half.iter()).fold(1e-9_f64, |top, slice| top.max(slice.square[i].abs()));
        let fourth = (half.iter()).fold(0.0_f64, |top, slice| top.max(slice.quartic[i]));
        (square + 0.5 * (12.0 * fourth).powf(2.0 / 3.0)).sqrt()
    });
    let sums = (0..4_usize)
        .into_par_iter()
        .map(|parity| {
            let one = Functions::new(scale[0], parity / 2);
            let two = Functions::new(scale[1], parity % 2);
            ln_square_of_product(dt, half, &one, &two)
        })
        .collect::<Result<Vec<f64>, SiError>>()?;
    let top = sums.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let ln = top + sums.iter().map(|sum| (sum - top).exp()).sum::<f64>().ln();
    if ln.is_finite() {
        Ok(ln)
    } else {
        Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("states of the two bends along the orbit"),
        })
    }
}

/// `ln Tr P Pᵀ` of the product `P` of the propagators of all slices.
fn ln_square_of_product(
    dt: f64,
    half: &[Slice],
    one: &Functions,
    two: &Functions,
) -> Result<f64, SiError> {
    let (m, n) = (one.n, one.n * two.n);
    let mut product: Vec<f64> = (0..n * n)
        .map(|at| if at % (n + 1) == 0 { 1.0 } else { 0.0 })
        .collect();
    let mut ln_size = 0.0;
    for slice in half {
        let mut energy = vec![0.0; n * n];
        for (at, energy) in energy.iter_mut().enumerate() {
            let (row, column) = (at / n, at % n);
            let first = row / two.n * m + column / two.n;
            let second = row % two.n * two.n + column % two.n;
            *energy = slice.mixed * one.square[first] * two.square[second];
            if row % two.n == column % two.n {
                *energy += one.kinetic[first]
                    + 0.5 * slice.square[0] * one.square[first]
                    + slice.quartic[0] * one.fourth[first];
            }
            if row / two.n == column / two.n {
                *energy += two.kinetic[second]
                    + 0.5 * slice.square[1] * two.square[second]
                    + slice.quartic[1] * two.fourth[second];
            }
        }
        let (values, vectors) = eigh(&energy, n)?;
        let lowest = values[0];
        let mut spread = vec![0.0; n * n];
        for (vector, spread) in vectors.chunks_exact(n).zip(spread.chunks_exact_mut(n)) {
            for ((s, v), value) in spread.iter_mut().zip(vector).zip(&values) {
                *s = v * (-dt * (value - lowest)).exp();
            }
        }
        product = times(&times(&product, &spread, n), &transposed(&vectors, n), n);
        let size = dot(&product, &product).sqrt();
        product.iter_mut().for_each(|value| *value /= size);
        ln_size += size.ln() - dt * lowest;
    }
    Ok(2.0 * ln_size + dot(&product, &product).ln())
}

fn times(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for (row, out) in a.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
        for (entry, b) in row.iter().zip(b.chunks_exact(n)) {
            out.iter_mut().zip(b).for_each(|(out, b)| *out += entry * b);
        }
    }
    out
}

fn transposed(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n).map(|at| a[at % n * n + at / n]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bend_states::{ln_by_states, Slice as Radial};
    use crate::chirp::ChirpMap;
    use crate::pes::{DirectionalProduct, PesDeriv};

    fn place(angle: f64, square: f64, quartic: f64, beside: f64) -> Place {
        Place {
            angle,
            square: [square; 2],
            quartic: [[quartic; 2]; 2],
            mixed: 2.0 * quartic,
            beside: [beside; 2],
        }
    }

    fn places(of: impl Fn(f64) -> Place) -> Vec<Place> {
        (0..PLACES)
            .map(|k| of(PI * (k as f64 + 0.5) / PLACES as f64))
            .collect()
    }

    #[test]
    fn the_parts_are_those_of_the_states_in_polar_coordinates() {
        // A bend of 700 cm^-1 that softens to the ends, at 180 K.
        let (beta, w) = (1754.0, 3.2e-3);
        let square = |angle: f64| w * w * (0.7 - 0.3 * (2.0 * angle).cos());
        let quartic = |angle: f64| 2e-9 * (1.0 + 0.5 * angle.cos());
        let a = 3e-7;
        let found = places(|angle| place(angle, square(angle), quartic(angle), a));
        let parts = parts_of(&found, beta, true).expect("the parts");
        let ln = |c: f64, a: f64| {
            let half: Vec<Radial> = (0..HALF)
                .map(|i| {
                    let angle = PI * (i as f64 + 0.5) / HALF as f64;
                    Radial {
                        square: square(angle) + 2.0 * a,
                        quartic: c * quartic(angle),
                    }
                })
                .collect();
            ln_by_states(0.5 * beta / HALF as f64, &half).expect("the states")
        };
        let own = ln(0.0, 0.0) - ln(1.0, 0.0);
        let beside = ln(1.0, 0.0) - ln(1.0, a);
        assert!(own > 0.1 && beside > 0.1, "{own} {beside}");
        // The two sums hold the steep ends of the orbit within their functions.
        assert!((parts.quartic - own).abs() < 0.01, "{parts:?} for {own}");
        assert!(
            (parts.beside - beside).abs() < 0.01,
            "{parts:?} for {beside}"
        );
    }

    #[test]
    fn no_two_parts_cancel() {
        let (beta, w) = (1754.0, 3.2e-3_f64);
        let of = |quartic: [f64; 2], beside: [f64; 2]| {
            let found: Vec<Place> = (places(|angle| place(angle, w * w, 0.0, 0.0)).into_iter())
                .map(|place| Place {
                    quartic: [quartic; 2],
                    beside,
                    mixed: 0.0,
                    ..place
                })
                .collect();
            parts_of(&found, beta, false).expect("the parts")
        };
        let (c, a) = (1e-10, 1e-7);
        let [up, down] = [1.0, -1.0].map(|sign| of([sign * c, 0.0], [sign * a, 0.0]));
        let both = of([c, -c], [a, -a]);
        assert!(up.quartic > 0.01 && down.quartic > 0.01, "{up:?} {down:?}");
        assert!((both.quartic - up.quartic - down.quartic).abs() < 1e-3);
        assert!((both.beside - up.beside - down.beside).abs() < 1e-2);
    }

    #[test]
    fn an_orbit_that_is_unstable_against_a_bend_has_no_parts() {
        let found = places(|angle| place(angle, 1e-7, 1e-10, 0.0));
        assert!(harmonic_states(&found, 1754.0).is_ok());
        let found = places(|angle| place(angle, -1e-7, 1e-10, 0.0));
        let refusal = harmonic_states(&found, 1754.0).expect_err("no states");
        assert!(refusal.to_string().contains("unstable"), "{refusal}");
    }

    #[test]
    fn differences_between_two_pairs_of_bends_do_not_cancel() {
        let apart = |a, b| (1e3 * most_apart(a, b)).round() / 1e3;
        assert_eq!(apart([-1.31, -1.31], [-0.1, -0.1]), 2.42);
        assert_eq!(apart([-1.0, -2.0], [-2.0, -1.0]), 0.0);
        assert_eq!(apart([-1.5, -1.5], [-2.3, -0.7]), 0.8);
        assert_eq!(apart([-1.0, -2.0], [-1.7, -2.6]), 1.3);
    }

    #[test]
    fn a_displaced_bend_that_is_half_another_mode_is_refused() {
        let of = |kept: f64| Across {
            values: vec![1.0; 2],
            vectors: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
            bends: [0, 1],
            kept,
        };
        assert!(of(0.51).still_the_bends().is_ok());
        for kept in [0.5, 0.39, f64::NAN] {
            let refusal = of(kept).still_the_bends().expect_err("no bend");
            assert!(refusal.to_string().contains("displaced"), "{refusal}");
        }
    }

    /// Three atoms on a line with springs between neighbours and a bend that stretches them.
    struct Springs;

    impl Springs {
        fn energy(x: &[f64]) -> f64 {
            let to = |atom: usize| [0, 1, 2].map(|k| x[3 * atom + k] - x[3 + k]);
            let (u, v) = (to(0), to(2));
            let (r, s) = (dot(&u, &u).sqrt(), dot(&v, &v).sqrt());
            let bend = 1.0 + dot(&u, &v) / (r * s);
            0.1 * (r - 2.0).powi(2)
                + 0.1 * (s - 2.0).powi(2)
                + bend * (0.02 - 0.02 * (r + s - 4.0))
                + 0.05 * bend * ((r - 2.0).powi(2) + (s - 2.0).powi(2))
                + 0.05 * bend * bend
        }
    }

    impl Pes for Springs {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, _: u8) -> PesDeriv {
            let slope = |x: &[f64], i: usize| {
                let moved = |by: f64| {
                    let mut x = x.to_vec();
                    x[i] += by;
                    Self::energy(&x)
                };
                let h = 2e-3;
                (8.0 * (moved(h) - moved(-h)) - moved(2.0 * h) + moved(-2.0 * h)) / (12.0 * h)
            };
            let each = || xs.chunks_exact(d);
            assert_eq!(each().len(), n);
            PesDeriv {
                energy: each().map(Self::energy).collect(),
                gradient: Some(
                    each()
                        .flat_map(|x| (0..d).map(move |i| slope(x, i)))
                        .collect(),
                ),
                hessian: None,
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let h = 1e-3 / dot(v, v).sqrt();
            let mut force = |by: f64| {
                let moved: Vec<f64> = x.iter().zip(v).map(|(x, v)| x + by * v).collect();
                self.evaluate(&moved, 1, x.len(), 1).gradient.expect("one")
            };
            let (up, down) = (force(h), force(-h));
            let value = (up.iter().zip(&down))
                .map(|(up, down)| (up - down) / (2.0 * h))
                .collect();
            Ok(DirectionalProduct::quadratic(value, 1, 0.0))
        }
    }

    /// The factor of the determinant for a rate of [`Springs`].
    fn determinant(x_ts: &[f64], masses: &[f64], orbit: &Orbit) -> f64 {
        let roots: Vec<f64> = masses.iter().map(|mass| mass.sqrt()).collect();
        let weighted =
            |x: &[f64]| -> Vec<f64> { x.iter().zip(&roots).map(|(x, r)| x * r).collect() };
        let rank = rigid_motions(&weighted(x_ts), &roots, None)
            .expect("the motions")
            .len();
        let mut along = AlongOrbit {
            pes: &mut Springs,
            beta: 1500.0,
            rank,
            reach: 1.0,
            equal: true,
            both_ways: false,
            roots: roots.clone(),
            points: &[],
        };
        let places: Vec<Vec<f64>> = (0..=FINEST)
            .map(|j| {
                let x = orbit.at(PI * j as f64 / FINEST as f64).expect("a place");
                along.curvature(&weighted(&x)).expect("the derivatives")
            })
            .collect();
        let places: Vec<&[f64]> = places.iter().map(|place| &place[..]).collect();
        Curvature::through(&places, roots.len(), along.beta)
            .log_factor(rank + 1)
            .expect("the determinant")
    }

    #[test]
    fn a_turned_molecule_and_two_bends_apart_give_the_same_parts() {
        let masses = [1.0, 12.0, 1.0].map(|mass| [mass * 1822.9; 3]).concat();
        let parts = |axis: [f64; 3], equal: bool| {
            let along =
                |z: [f64; 3]| -> Vec<f64> { z.iter().flat_map(|z| axis.map(|a| a * z)).collect() };
            let x_ts = along([-2.0, 0.0, 2.0]);
            let system = ColdSystem {
                masses: &masses,
                x_ts: &x_ts,
                e_ts: 0.0,
                molecule: true,
                periodic: false,
            };
            let saddle = crate::cbe::saddle_modes(
                &mut Springs,
                &x_ts,
                &masses,
                crate::cold::system_motion(&system).expect("a molecule"),
            )
            .expect("the modes");
            let mut order: Vec<usize> = (0..saddle.values.len()).collect();
            order.sort_by(|&a, &b| saddle.values[a].total_cmp(&saddle.values[b]));
            let bends = Bends {
                modes: [order[0], order[1]],
                equal,
            };
            let coeff = [x_ts.clone(), along([0.0; 3])].concat();
            let orbit = Orbit::new(&coeff, 2, ChirpMap::plain(1.0).expect("map"));
            let determinant = determinant(&x_ts, &masses, &orbit);
            let parts = |determinant: f64| {
                bend_parts(
                    &mut Springs,
                    &system,
                    1500.0,
                    &orbit,
                    determinant,
                    &saddle,
                    &bends,
                )
            };
            let refusal = parts(determinant + 0.5).expect_err("another rate");
            assert!(refusal.to_string().contains("determinant"), "{refusal}");
            parts(determinant).expect("the parts")
        };
        let one = parts([0.0, 0.0, 1.0], true);
        assert!(one.quartic > 0.05 && one.beside > 0.01, "{one:?}");
        for (axis, equal) in [([0.6, 0.0, 0.8], true), ([0.0, 0.0, 1.0], false)] {
            let other = parts(axis, equal);
            let near = |a: f64, b: f64| (a - b).abs() < 0.03 * a;
            assert!(near(one.quartic, other.quartic), "{one:?} {other:?}");
            assert!(near(one.beside, other.beside), "{one:?} {other:?}");
        }
    }
}
