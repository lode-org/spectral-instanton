//! What a soft motion of the saddle does to a plain rate.
//!
//! The rate over an orbit takes every vibration across it as harmonic. A motion much
//! softer than the others moves the atoms far at little cost, and the frequencies of
//! the stiff vibrations change on the way. Their zero-point energy is then a potential
//! for the soft motion, and the harmonic rate has it at one place only.
//!
//! 1. [`Valley::follow`] goes from the saddle along the soft motion to both sides, with
//!    every other motion relaxed, up to the first ridge or to an energy that no
//!    temperature of the run reaches.
//! 2. [`Valley::change`] moves its points to a few places of the orbit. The energy there,
//!    with one Newton step of the other motions, and the free energy of the vibrations
//!    across the soft motion and the path are averaged over the places. Each counts from
//!    its value at rest at the same place, which the harmonic rate has already.
//! 3. The quantum sum over the one coordinate that is left is compared with that of a
//!    harmonic mode that has the mean curvature of the soft motion along the orbit.
//!
//! [`Quartic`] has the first order of the vibrations that are left out of this.

use std::collections::BTreeSet;
use std::f64::consts::PI;

use crate::error::SiError;
use crate::linalg;
use crate::pes::Pes;
use crate::spectral::{projection_basis, ExternalMotion};
use crate::split_pair::{are_equal, is_split_pair};
use crate::step_error::Orbit;

/// A motion is one of its own where the next vibration is this many times as fast.
const APART: f64 = 2.0;
/// Action of a step along the valley, and the longest step in mass-weighted units.
const STEP: f64 = 0.35;
const LONGEST: f64 = 12.0;
const MOST_STEPS: usize = 80;
/// Rounds that relax the other motions at a point, and those with one Hessian.
const ROUNDS: usize = 12;
const SAME_HESSIAN: usize = 3;
/// Size of the last correction over the step where a point is relaxed.
const RELAXED: f64 = 1e-5;
/// Least cosine between two steps.
const TURNED: f64 = 0.5;
/// Energy over `kT`, and in quanta of the soft motion, where the valley ends.
const TOP: f64 = 14.0;
const QUANTA: f64 = 3.0;
/// Every which point of the valley is moved to the orbit.
const EVERY: usize = 2;
/// Places on each side of the orbit.
const PLACES: usize = 3;
/// Change of `ln κ` by which the two sides of an orbit may differ and count as one.
const SAME_SIDE: f64 = 0.01;
/// Least mean curvature along the orbit over that at the saddle.
const SOFTEST: f64 = 1e-3;
/// Cells of the quantum sum.
const CELLS: usize = 240;
/// Half the difference between free and fixed ends that a broken valley may have.
const ENDS: f64 = 0.05;
/// Step along a vibration over its zero-point length, and the longest one.
const MODE_STEP: f64 = 0.12;
const LONGEST_MODE_STEP: f64 = 5.0;

/// A surface in mass-weighted coordinates.
pub(crate) struct Weighted<'a, P: Pes> {
    pes: &'a mut P,
    masses: &'a [f64],
    root: Vec<f64>,
    motion: ExternalMotion,
}

/// Vibrations at a stationary point, the slowest first.
#[derive(Clone, Debug)]
pub(crate) struct Modes {
    pub values: Vec<f64>,
    vectors: Vec<Vec<f64>>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn plus(a: &[f64], scale: f64, b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a + scale * b).collect()
}

/// `v` without its parts along the orthonormal `basis`.
fn without(mut v: Vec<f64>, basis: &[Vec<f64>]) -> Vec<f64> {
    for _ in 0..2 {
        for q in basis {
            let part = dot(&v, q);
            v = plus(&v, -part, q);
        }
    }
    v
}

fn unit(v: Vec<f64>) -> Option<Vec<f64>> {
    let length = dot(&v, &v).sqrt();
    (length.is_finite() && length > 0.0).then(|| v.iter().map(|x| x / length).collect())
}

/// `basis` with the directions of `more` that it does not have.
fn with(mut basis: Vec<Vec<f64>>, more: &[&[f64]]) -> Vec<Vec<f64>> {
    for v in more {
        let left = without(v.to_vec(), &basis);
        if dot(&left, &left) > 1e-12 * dot(v, v) {
            basis.extend(unit(left));
        }
    }
    basis
}

/// Orthonormal directions that complete `basis` in `d` dimensions.
fn complement(basis: &[Vec<f64>], d: usize) -> Vec<Vec<f64>> {
    let mut all = basis.to_vec();
    while all.len() < d {
        // The axis that is least in what is there already leaves the least rounding.
        let share = |i: usize| all.iter().map(|q| q[i] * q[i]).sum::<f64>();
        let axis = (0..d).min_by(|&i, &j| share(i).total_cmp(&share(j)));
        let mut v = vec![0.0; d];
        v[axis.unwrap_or(0)] = 1.0;
        match unit(without(v, &all)) {
            Some(v) => all.push(v),
            None => break,
        }
    }
    all.split_off(basis.len())
}

/// `ln (2 sinh x)`.
fn ln_2sinh(x: f64) -> f64 {
    x + (-(-2.0 * x).exp_m1()).ln()
}

impl<'a, P: Pes> Weighted<'a, P> {
    pub fn new(pes: &'a mut P, masses: &'a [f64], motion: ExternalMotion) -> Self {
        let root = masses.iter().map(|mass| mass.sqrt()).collect();
        Self {
            pes,
            masses,
            root,
            motion,
        }
    }

    pub fn place(&self, x: &[f64]) -> Vec<f64> {
        x.iter().zip(&self.root).map(|(x, root)| x * root).collect()
    }

    fn cartesian(&self, y: &[f64]) -> Vec<f64> {
        y.iter().zip(&self.root).map(|(y, root)| y / root).collect()
    }

    fn point(&mut self, y: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let (energy, slope) = self.pes.settled(&self.cartesian(y))?;
        Ok((energy, self.cartesian(&slope)))
    }

    fn raw_hessian(&mut self, x: &[f64]) -> Result<Vec<f64>, SiError> {
        let d = x.len();
        let raw = match self.pes.whole_hessian(x)? {
            Some(whole) => whole,
            None => {
                let mut directions = vec![0.0; d * d];
                directions.iter_mut().step_by(d + 1).for_each(|v| *v = 1.0);
                self.pes.products(x, &directions, 1, d, d)?
            }
        };
        if raw.len() != d * d {
            return Err(SiError::runtime("the surface returned no whole Hessian"));
        }
        Ok(raw)
    }

    fn hessian(&mut self, y: &[f64]) -> Result<Vec<f64>, SiError> {
        let d = y.len();
        let raw = self.raw_hessian(&self.cartesian(y))?;
        let root = &self.root;
        Ok((0..d * d)
            .map(|at| {
                let (i, j) = (at / d, at % d);
                0.5 * (raw[at] + raw[j * d + i]) / (root[i] * root[j])
            })
            .collect())
    }

    /// Orthonormal translations and rotations at `y`.
    fn external(&self, y: &[f64]) -> Result<Vec<Vec<f64>>, SiError> {
        let (rigid, _, _) = projection_basis(&self.cartesian(y), self.masses, self.motion)?;
        let count = rigid.len() / y.len();
        Ok((0..count)
            .map(|c| rigid.iter().skip(c).step_by(count).copied().collect())
            .collect())
    }

    /// Vibrations at the stationary point `y`.
    pub fn modes(&mut self, y: &[f64]) -> Result<Modes, SiError> {
        let across = complement(&self.external(y)?, y.len());
        let hessian = self.hessian(y)?;
        let (values, parts) = linalg::eigh(&within(&hessian, &across), across.len())?;
        let count = values.len();
        let vectors = (0..count)
            .map(|k| {
                (across.iter().enumerate()).fold(vec![0.0; y.len()], |sum, (i, q)| {
                    plus(&sum, parts[i * count + k], q)
                })
            })
            .collect();
        Ok(Modes { values, vectors })
    }

    /// See [`is_split_pair`].
    pub fn is_split_pair(&mut self, y: &[f64]) -> Result<bool, SiError> {
        let x = self.cartesian(y);
        is_split_pair(&self.raw_hessian(&x)?, &x, self.masses, self.motion)
    }

    /// Relax `y` across the directions `still` and the external motions. `None` where it
    /// does not end.
    fn relax(
        &mut self,
        mut y: Vec<f64>,
        still: &[&[f64]],
        step: f64,
        hessian: &mut Vec<f64>,
    ) -> Result<Option<(f64, Vec<f64>)>, SiError> {
        for round in 0..ROUNDS {
            let (_, slope) = self.point(&y)?;
            if round % SAME_HESSIAN == 0 {
                *hessian = self.hessian(&y)?;
            }
            let held = with(self.external(&y)?, still);
            let across = complement(&held, y.len());
            let slope: Vec<f64> = across.iter().map(|q| dot(q, &slope)).collect();
            let moves = linalg::solve(&within(hessian, &across), across.len(), &slope)?;
            let length = dot(&moves, &moves).sqrt();
            let share = (0.5 * step / length.max(f64::MIN_POSITIVE)).min(1.0);
            for (q, part) in across.iter().zip(&moves) {
                y = plus(&y, -share * part, q);
            }
            if length < RELAXED * step + 1e-9 {
                return Ok(Some((self.point(&y)?.0, y)));
            }
        }
        Ok(None)
    }
}

/// `qᵀ H q` of the directions `basis`.
fn within(hessian: &[f64], basis: &[Vec<f64>]) -> Vec<f64> {
    let images: Vec<Vec<f64>> = basis
        .iter()
        .map(|q| {
            hessian
                .chunks_exact(q.len())
                .map(|row| dot(row, q))
                .collect()
        })
        .collect();
    let mut out = Vec::with_capacity(basis.len() * basis.len());
    for q in basis {
        out.extend(images.iter().map(|image| dot(q, image)));
    }
    out
}

/// A soft motion of a saddle that stands apart from its other vibrations.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Soft {
    /// Place among the vibrations.
    at: usize,
    pub frequency: f64,
    /// Frequency of the next vibration.
    pub next: Option<f64>,
}

/// The softest motions of a saddle that are slower than the barrier.
#[derive(Clone, Debug)]
pub(crate) enum Softest {
    /// The next vibration is much faster.
    Alone(Soft),
    /// The softest first, and what lies less than [`APART`] times above it. A pair of
    /// equal vibrations is not here, because the integral over a bend takes it. Where the
    /// pair is the softest there is nothing here.
    Close(Vec<Soft>),
}

impl Softest {
    pub fn of(values: &[f64]) -> Option<Self> {
        if let Some(soft) = Soft::of(values) {
            return Some(Self::Alone(soft));
        }
        let barrier = values.iter().copied().fold(f64::INFINITY, f64::min);
        let mut bound: Vec<usize> = (0..values.len()).filter(|&k| values[k] > 0.0).collect();
        bound.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
        let sorted: Vec<f64> = bound.iter().map(|&k| values[k]).collect();
        let equal = |i: usize| are_equal(&sorted, i);
        if sorted.is_empty() || equal(0) {
            return None;
        }
        let highest = (APART * APART * sorted[0]).min(-barrier);
        let motions: Vec<Soft> = (0..sorted.len())
            .take_while(|&i| sorted[i] < highest)
            .filter(|&i| !equal(i) && !(i > 0 && equal(i - 1)))
            .map(|i| Soft {
                at: bound[i],
                frequency: sorted[i].sqrt(),
                next: sorted.get(i + 1).map(|value| value.sqrt()),
            })
            .collect();
        (!motions.is_empty()).then_some(Self::Close(motions))
    }

    /// The motions, of which there is at least one.
    pub fn motions(&self) -> &[Soft] {
        match self {
            Self::Alone(soft) => std::slice::from_ref(soft),
            Self::Close(motions) => motions,
        }
    }
}

impl Soft {
    /// The softest of the vibrations with the curvatures `values`, where it is slower
    /// than the barrier and the next one much faster.
    fn of(values: &[f64]) -> Option<Self> {
        let barrier = values.iter().copied().fold(f64::INFINITY, f64::min);
        let mut bound: Vec<usize> = (0..values.len()).filter(|&k| values[k] > 0.0).collect();
        bound.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
        let at = *bound.first()?;
        let frequency = values[at].sqrt();
        let next = bound.get(1).map(|&k| values[k].sqrt());
        let alone = next.is_none_or(|next| next >= APART * frequency);
        (alone && values[at] < -barrier).then_some(Self {
            at,
            frequency,
            next,
        })
    }
}

#[derive(Clone, Debug)]
struct Point {
    /// Length of the valley from the saddle.
    s: f64,
    energy: f64,
    y: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum End {
    Ridge,
    High,
    Broken,
}

/// The way of the soft motion, from one end to the other.
#[derive(Clone, Debug)]
pub(crate) struct Valley {
    points: Vec<Point>,
    /// Place of the saddle among them.
    rest: usize,
    broken: bool,
    mode: Vec<f64>,
    frequency: f64,
    /// Directions of other soft motions that stay at rest and count nowhere.
    held: Vec<Vec<f64>>,
}

/// What the soft motion does to one rate.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Change {
    /// Of `ln κ`.
    pub ln_kappa: f64,
    /// Half the difference between the sums with free and with fixed ends.
    pub ends: f64,
    pub places: usize,
}

/// One place of the orbit.
struct Place {
    shift: Vec<f64>,
    ahead: Vec<f64>,
    /// Energy with the free energy across, and the curvature of the soft motion.
    rest: f64,
    curvature: f64,
}

impl Valley {
    /// Follow `soft` from the saddle `y` with the motions `held` at rest. `beta` is that
    /// of the warmest rate.
    pub fn follow<P: Pes>(
        surface: &mut Weighted<'_, P>,
        y: &[f64],
        modes: &Modes,
        soft: Soft,
        held: &[Soft],
        beta: f64,
    ) -> Result<Self, SiError> {
        let held: Vec<Vec<f64>> = (held.iter())
            .filter(|other| other.at != soft.at)
            .map(|other| modes.vectors[other.at].clone())
            .collect();
        let highest = TOP / beta + QUANTA * soft.frequency;
        let step = (STEP / soft.frequency.sqrt()).min(LONGEST);
        let mode = modes.vectors[soft.at].clone();
        let start = Point {
            s: 0.0,
            energy: 0.0,
            y: y.to_vec(),
        };
        let bottom = surface.point(y)?.0;
        let hessian = surface.hessian(y)?;
        let mut broken = false;
        let mut sides = Vec::new();
        for sign in [-1.0, 1.0] {
            let ahead: Vec<f64> = mode.iter().map(|v| sign * v).collect();
            let mut side = vec![start.clone()];
            let known = hessian.clone();
            let ends = [bottom, highest];
            let end = one_side(surface, &mut side, ahead, step, ends, known, &held)?;
            broken |= end == End::Broken;
            side.iter_mut().for_each(|point| point.s *= sign);
            sides.push(side);
        }
        let right = sides.pop().unwrap_or_default();
        let mut points = sides.pop().unwrap_or_default();
        points.reverse();
        let rest = points.len() - 1;
        points.extend(right.into_iter().skip(1));
        Ok(Self {
            points,
            rest,
            broken,
            mode,
            frequency: soft.frequency,
            held,
        })
    }

    /// Points that are moved to the orbit.
    fn chosen(&self) -> Vec<usize> {
        let last = self.points.len() - 1;
        let right = (self.rest..=last).step_by(EVERY);
        let left = (0..=self.rest).rev().step_by(EVERY);
        let all: BTreeSet<usize> = right.chain(left).chain([0, last]).collect();
        all.into_iter().collect()
    }

    /// Energy with the free energy of the other vibrations, at the point `at` moved to
    /// `place`, and the curvature of the soft motion there.
    fn value<P: Pes>(
        &self,
        surface: &mut Weighted<'_, P>,
        beta: f64,
        at: usize,
        shift: &[f64],
        ahead: &[f64],
    ) -> Result<(f64, f64), SiError> {
        let y = plus(&self.points[at].y, 1.0, shift);
        let next = &self.points[(at + 1).min(self.points.len() - 1)].y;
        let along = plus(next, -1.0, &self.points[at.saturating_sub(1)].y);
        let (energy, slope) = surface.point(&y)?;
        let hessian = surface.hessian(&y)?;
        let still: Vec<&[f64]> = ([&along[..], ahead].into_iter())
            .chain(self.held.iter().map(Vec::as_slice))
            .collect();
        let held = with(surface.external(&y)?, &still);
        let across = complement(&held, y.len());
        let slope: Vec<f64> = across.iter().map(|q| dot(q, &slope)).collect();
        let inner = within(&hessian, &across);
        let moves = linalg::solve(&inner, across.len(), &slope)?;
        let (values, _) = linalg::eigh(&inner, across.len())?;
        if values.iter().any(|value| *value <= 0.0) {
            return Err(SiError::runtime(
                "another vibration has no restoring force beside the orbit",
            ));
        }
        let free: f64 = values
            .iter()
            .map(|value| ln_2sinh(0.5 * beta * value.sqrt()))
            .sum();
        let curvature = within(&hessian, std::slice::from_ref(&self.mode))[0];
        Ok((energy - 0.5 * dot(&slope, &moves) + free / beta, curvature))
    }

    /// Change of the harmonic rate over `orbit` at `beta`.
    pub fn change<P: Pes>(
        &self,
        surface: &mut Weighted<'_, P>,
        beta: f64,
        orbit: &Orbit,
    ) -> Result<Change, SiError> {
        let saddle = &self.points[self.rest].y;
        let mut places = Vec::with_capacity(2 * PLACES);
        for i in 0..2 * PLACES {
            let phi = orbit
                .map
                .forward(PI * (i as f64 + 0.5) / (2 * PLACES) as f64)?;
            let shift = plus(&surface.place(&orbit.at_mapped(phi)), -1.0, saddle);
            let ahead = surface.place(&orbit.derivative_mapped(phi, 1));
            let (rest, curvature) = self.value(surface, beta, self.rest, &shift, &ahead)?;
            places.push(Place {
                shift,
                ahead,
                rest,
                curvature,
            });
        }
        // An orbit between two equal sides has each of its places twice.
        let square = self.frequency * self.frequency;
        let twice = (0..PLACES).all(|i| {
            let (one, other) = (&places[i], &places[2 * PLACES - 1 - i]);
            beta * (one.rest - other.rest).abs() < SAME_SIDE
                && (one.curvature - other.curvature).abs() < SAME_SIDE * square
        });
        if twice {
            places.truncate(PLACES);
        }
        let count = places.len() as f64;
        let mut level = |at: usize| -> Result<f64, SiError> {
            let mut level = 0.0;
            for place in &places {
                let (value, _) = self.value(surface, beta, at, &place.shift, &place.ahead)?;
                level += (value - place.rest) / count;
            }
            Ok(level)
        };
        let chosen = self.chosen();
        let (left, right): (Vec<usize>, Vec<usize>) = (chosen.into_iter())
            .filter(|at| *at != self.rest)
            .partition(|at| *at < self.rest);
        let mut lost = None;
        let mut sides = Vec::with_capacity(2);
        for side in [left.into_iter().rev().collect(), right] {
            let (side, end) = known_part(&side, beta, &mut level);
            lost = lost.or(end);
            sides.push(side);
        }
        sides[0].reverse();
        sides[0].push((self.rest, 0.0));
        let (lengths, levels): (Vec<f64>, Vec<f64>) = (sides.iter().flatten())
            .map(|(at, level)| (self.points[*at].s, *level))
            .unzip();
        if lengths.len() < 3 {
            return Err(lost.unwrap_or_else(|| SiError::runtime("this motion has no way")));
        }
        let mean = places.iter().map(|place| place.curvature).sum::<f64>() / count;
        let frequency = mean.max(SOFTEST * square).sqrt();
        let [free, fixed] = quantum_sums(&lengths, &levels, beta)?;
        let ends = 0.5 * (free - fixed).abs();
        if let Some(error) = lost.filter(|_| 2.0 * ends > ENDS) {
            return Err(error);
        }
        if self.broken && 2.0 * ends > ENDS {
            return Err(SiError::runtime(format!(
                "the way of this motion breaks off, and its end matters: free and fixed ends \
                 differ by {:.2} in ln kappa",
                2.0 * ends
            )));
        }
        let top = free.max(fixed);
        let sum = top + (0.5 * ((free - top).exp() + (fixed - top).exp())).ln();
        let ln_kappa = sum + ln_2sinh(0.5 * beta * frequency);
        if !(ln_kappa.is_finite() && ends.is_finite()) {
            return Err(SiError::runtime("the sum over this motion is not finite"));
        }
        Ok(Change {
            ln_kappa,
            ends,
            places: places.len(),
        })
    }
}

/// The points of one side with their energies, from the saddle outwards, and why it ends
/// early where it does. Far from the saddle a point moved along the orbit can have lost
/// the valley. The side then ends at the highest point before that.
fn known_part(
    side: &[usize],
    beta: f64,
    level: &mut impl FnMut(usize) -> Result<f64, SiError>,
) -> (Vec<(usize, f64)>, Option<SiError>) {
    let mut known: Vec<(usize, f64)> = Vec::with_capacity(side.len());
    for &at in side {
        let error = match level(at) {
            Ok(energy) if beta * energy >= -TOP => {
                known.push((at, energy));
                continue;
            }
            Ok(energy) => SiError::runtime(format!(
                "the energy along this motion falls {:.0} kT below that of the orbit, which is \
                 then no measure of it",
                -beta * energy
            )),
            Err(error) => error,
        };
        let highest = (0..known.len()).max_by(|&i, &j| known[i].1.total_cmp(&known[j].1));
        known.truncate(highest.map_or(0, |highest| highest + 1));
        return (known, Some(error));
    }
    (known, None)
}

/// Add the points in the direction `ahead` to `side`, which begins with the saddle.
/// `bottom` is the energy there and `highest` that above it where the side ends.
fn one_side<P: Pes>(
    surface: &mut Weighted<'_, P>,
    side: &mut Vec<Point>,
    mut ahead: Vec<f64>,
    step: f64,
    [bottom, highest]: [f64; 2],
    mut hessian: Vec<f64>,
    held: &[Vec<f64>],
) -> Result<End, SiError> {
    while side.len() <= MOST_STEPS {
        let last = side.last().cloned();
        let Some(last) = last else { break };
        let guess = plus(&last.y, step, &ahead);
        let still: Vec<&[f64]> = std::iter::once(&ahead[..])
            .chain(held.iter().map(Vec::as_slice))
            .collect();
        let Some((energy, y)) = surface.relax(guess, &still, step, &mut hessian)? else {
            return Ok(End::Broken);
        };
        let moved = without(plus(&y, -1.0, &last.y), &surface.external(&y)?);
        let length = dot(&moved, &moved).sqrt();
        let Some(next) = unit(moved).filter(|next| dot(next, &ahead) >= TURNED) else {
            return Ok(End::Broken);
        };
        ahead = next;
        let energy = energy - bottom;
        side.push(Point {
            s: last.s + length,
            energy,
            y,
        });
        if energy < last.energy - 1e-9 {
            return Ok(cut_at_ridge(side, step));
        }
        if energy > highest {
            return Ok(End::High);
        }
    }
    Ok(End::Broken)
}

/// End a side whose last point lies behind a ridge at its top, that of the parabola
/// through the last three points.
fn cut_at_ridge(side: &mut Vec<Point>, step: f64) -> End {
    let [.., before, near, behind] = &side[..] else {
        // It falls from the saddle on.
        side.truncate(1);
        return End::Broken;
    };
    let (a, b) = (before.s - near.s, behind.s - near.s);
    let (u, v) = (
        (before.energy - near.energy) / a,
        (behind.energy - near.energy) / b,
    );
    let bend = (u - v) / (a - b);
    let slope = u - bend * a;
    let top = if bend < 0.0 { -0.5 * slope / bend } else { 0.0 };
    let (low, high) = if top >= 0.0 {
        (near, behind)
    } else {
        (before, near)
    };
    let share = ((near.s + top - low.s) / (high.s - low.s)).clamp(0.0, 1.0);
    let ridge = Point {
        s: near.s + top,
        energy: near.energy + top * (slope + bend * top),
        y: plus(&low.y, share, &plus(&high.y, -1.0, &low.y)),
    };
    side.pop();
    if top < 0.0 {
        side.pop();
    }
    if (side.last()).is_some_and(|last| ridge.s - last.s > 1e-6 * step) {
        side.push(ridge);
    }
    End::Ridge
}

/// The cubic through all points of `(x, f)` with one third derivative over the first two
/// intervals and over the last two.
struct Spline<'a> {
    x: &'a [f64],
    f: &'a [f64],
    second: Vec<f64>,
}

impl<'a> Spline<'a> {
    fn new(x: &'a [f64], f: &'a [f64]) -> Result<Self, SiError> {
        let n = x.len();
        if n < 4 {
            return Err(SiError::runtime("this motion leaves the saddle at once"));
        }
        let h: Vec<f64> = x.windows(2).map(|pair| pair[1] - pair[0]).collect();
        let mut a = vec![0.0; n * n];
        let mut b = vec![0.0; n];
        for i in 1..n - 1 {
            a[i * n + i - 1] = h[i - 1];
            a[i * n + i] = 2.0 * (h[i - 1] + h[i]);
            a[i * n + i + 1] = h[i];
            b[i] = 6.0 * ((f[i + 1] - f[i]) / h[i] - (f[i] - f[i - 1]) / h[i - 1]);
        }
        for (row, i) in [(0, 0), (n - 1, n - 3)] {
            a[row * n + i] = h[i + 1];
            a[row * n + i + 1] = -(h[i] + h[i + 1]);
            a[row * n + i + 2] = h[i];
        }
        let second = linalg::solve(&a, n, &b)?;
        Ok(Self { x, f, second })
    }

    fn at(&self, x: f64) -> f64 {
        let i = (self.x.partition_point(|&knot| knot <= x)).clamp(1, self.x.len() - 1) - 1;
        let h = self.x[i + 1] - self.x[i];
        let (a, b) = ((self.x[i + 1] - x) / h, (x - self.x[i]) / h);
        a * self.f[i]
            + b * self.f[i + 1]
            + h * h / 6.0
                * ((a * a * a - a) * self.second[i] + (b * b * b - b) * self.second[i + 1])
    }
}

/// `ln` of the quantum sum of a unit mass in the potential through `(x, f)`, with free
/// and with fixed ends.
fn quantum_sums(x: &[f64], f: &[f64], beta: f64) -> Result<[f64; 2], SiError> {
    let potential = Spline::new(x, f)?;
    let (first, last) = (x[0], x[x.len() - 1]);
    let h = (last - first) / CELLS as f64;
    let hop = 0.5 / (h * h);
    let sum = |end: f64| -> Result<f64, SiError> {
        let mut a = vec![0.0; CELLS * CELLS];
        for i in 0..CELLS {
            a[i * CELLS + i] = 2.0 * hop + potential.at(first + (i as f64 + 0.5) * h);
            if i > 0 {
                a[i * CELLS + i - 1] = -hop;
                a[(i - 1) * CELLS + i] = -hop;
            }
        }
        a[0] += end * hop;
        a[CELLS * CELLS - 1] += end * hop;
        let (levels, _) = linalg::eigh(&a, CELLS)?;
        let lowest = levels[0];
        let sum: f64 = levels.iter().map(|e| (-beta * (e - lowest)).exp()).sum();
        Ok(sum.ln() - beta * lowest)
    };
    Ok([sum(-1.0)?, sum(1.0)?])
}

/// Third and fourth derivatives along the vibrations of a stationary point.
#[derive(Clone, Debug)]
pub(crate) struct Quartic {
    /// Frequencies of the vibrations that count, without the unstable one.
    frequencies: Vec<f64>,
    /// `V_ijk` by rows, and `V_iijj`.
    third: Vec<f64>,
    fourth: Vec<f64>,
}

impl Quartic {
    /// Two Hessians for each vibration but the one at `soft`.
    pub fn of<P: Pes>(
        surface: &mut Weighted<'_, P>,
        y: &[f64],
        modes: &Modes,
        soft: Option<Soft>,
    ) -> Result<Self, SiError> {
        let kept: Vec<usize> = (0..modes.values.len())
            .filter(|&k| modes.values[k] > 0.0 && soft.is_none_or(|soft| soft.at != k))
            .collect();
        let vectors: Vec<Vec<f64>> = kept.iter().map(|&k| modes.vectors[k].clone()).collect();
        let frequencies: Vec<f64> = kept.iter().map(|&k| modes.values[k].sqrt()).collect();
        let n = kept.len();
        let (mut slopes, mut fourth) = (Vec::with_capacity(n), vec![0.0; n * n]);
        for (i, (vector, frequency)) in vectors.iter().zip(&frequencies).enumerate() {
            let step = MODE_STEP * (1.0 / frequency.sqrt()).min(LONGEST_MODE_STEP / MODE_STEP);
            let mut at = |sign: f64| -> Result<Vec<f64>, SiError> {
                let hessian = surface.hessian(&plus(y, sign * step, vector))?;
                Ok(within(&hessian, &vectors))
            };
            let (ahead, behind) = (at(1.0)?, at(-1.0)?);
            for j in 0..n {
                let own = modes.values[kept[j]];
                fourth[i * n + j] =
                    (ahead[j * n + j] + behind[j * n + j] - 2.0 * own) / (step * step);
            }
            slopes.push(
                (ahead.iter().zip(&behind))
                    .map(|(a, b)| (a - b) / (2.0 * step))
                    .collect::<Vec<f64>>(),
            );
        }
        let mut third = vec![0.0; n * n * n];
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    third[(i * n + j) * n + k] =
                        (slopes[i][j * n + k] + slopes[j][k * n + i] + slopes[k][i * n + j]) / 3.0;
                }
            }
        }
        let even = (0..n * n).map(|at| 0.5 * (fourth[at] + fourth[at % n * n + at / n]));
        let fourth = even.collect();
        Ok(Self {
            frequencies,
            third,
            fourth,
        })
    }

    /// First order of `ln Z` of these vibrations.
    pub fn first_order(&self, beta: f64) -> f64 {
        let w = &self.frequencies;
        let n = w.len();
        // Mean square of each mode.
        let spread: Vec<f64> = (w.iter())
            .map(|w| 0.5 / (w * (0.5 * beta * w).tanh()))
            .collect();
        let mut sum = 0.0;
        for i in 0..n {
            sum -= beta / 8.0 * spread[i] * dot(&self.fourth[i * n..(i + 1) * n], &spread);
        }
        for (k, own) in w.iter().enumerate() {
            let pull: f64 = (0..n)
                .map(|i| self.third[(i * n + i) * n + k] * spread[i])
                .sum();
            sum += beta / 8.0 * (pull / own).powi(2);
        }
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    let cubic = self.third[(i * n + j) * n + k];
                    sum += beta / 12.0 * cubic * cubic * three(beta, [w[i], w[j], w[k]]);
                }
            }
        }
        sum
    }
}

/// `∫₀^β` of the product of the propagators of three modes with the frequencies `w`.
fn three(beta: f64, w: [f64; 3]) -> f64 {
    let half = |v: f64| 0.5 * beta * v;
    let scale: f64 = w.iter().map(|&v| -v * (-2.0 * half(v)).exp_m1()).product();
    let sum: f64 = [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]]
        .iter()
        .map(|[a, b]| {
            let size = (w[0] + a * w[1] + b * w[2]).abs();
            // `2 sinh(Ωβ/2)/Ω` with the largest exponential taken off.
            let whole = if beta * size < 1e-8 {
                beta
            } else {
                -(-beta * size).exp_m1() / size
            };
            whole * (half(size) - half(w[0] + w[1] + w[2])).exp()
        })
        .sum();
    // Each propagator is `cosh / (2 w sinh)`, and `cosh cosh cosh` is a quarter of the sum.
    0.25 * sum / scale
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pes::PesDeriv;

    /// `-b²x²/2 + V(q) + w(q)² z²/2` with `w = w₀ (1 + c q²)` and unit masses.
    #[derive(Clone, Copy)]
    struct Model {
        barrier: f64,
        soft: f64,
        stiff: f64,
        change: f64,
    }

    impl Model {
        fn at(&self, y: &[f64]) -> (f64, [f64; 3], [f64; 9]) {
            let [x, q, z] = [y[0], y[1], y[2]];
            let w = self.stiff * (1.0 + self.change * q * q);
            let (first, second) = (
                2.0 * self.stiff * self.change * q,
                2.0 * self.stiff * self.change,
            );
            let (b, s) = (self.barrier * self.barrier, self.soft * self.soft);
            (
                0.5 * (-b * x * x + s * q * q + w * w * z * z),
                [-b * x, s * q + w * first * z * z, w * w * z],
                [
                    -b,
                    0.0,
                    0.0,
                    0.0,
                    s + (first * first + w * second) * z * z,
                    2.0 * w * first * z,
                    0.0,
                    2.0 * w * first * z,
                    w * w,
                ],
            )
        }
    }

    impl Pes for Model {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            let (energy, gradient, _) = self.at(xs);
            PesDeriv {
                energy: vec![energy],
                gradient: Some(gradient.to_vec()),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let hessian = self.at(x).2;
            Ok(hessian.chunks_exact(3).map(|row| dot(row, v)).collect())
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    const MODEL: Model = Model {
        barrier: 6e-3,
        soft: 5e-4,
        stiff: 1.4e-2,
        change: 0.0,
    };
    const BETA: f64 = 2000.0;

    fn change(model: Model) -> Change {
        change_with(model, false)
    }

    /// With the stiff vibration at rest where `held`.
    fn change_with(model: Model, held: bool) -> Change {
        let mut pes = model;
        let mut surface = Weighted::new(&mut pes, &[1.0; 3], ExternalMotion::None);
        let modes = surface.modes(&[0.0; 3]).expect("modes");
        let soft = Soft::of(&modes.values).expect("a soft motion");
        assert!((soft.frequency - model.soft).abs() < 1e-9);
        let stiff = [Soft { at: 2, ..soft }];
        let still = if held { &stiff[..] } else { &[] };
        let valley =
            Valley::follow(&mut surface, &[0.0; 3], &modes, soft, still, BETA).expect("a valley");
        assert!(!valley.broken);
        // Along the barrier, which moves nothing else.
        let orbit = Orbit::new(
            &[0.0, 0.0, 0.0, 9.0, 0.0, 0.0],
            2,
            crate::chirp::ChirpMap::plain(0.5 * PI).expect("a map"),
        );
        valley.change(&mut surface, BETA, &orbit).expect("a change")
    }

    #[test]
    fn a_harmonic_motion_changes_nothing() {
        let found = change(MODEL);
        assert!(found.ln_kappa.abs() < 2e-3, "{found:?}");
        assert!(found.ends < 1e-4);
        assert_eq!(found.places, PLACES);
    }

    /// The stiff vibration in its ground state makes the soft one harmonic with the
    /// curvature `s² + 2 c w₀`.
    #[test]
    fn the_zero_point_energy_of_a_stiff_vibration_is_a_potential_for_the_soft_one() {
        for change_of_curvature in [0.5, 3.0, -0.4] {
            let square = MODEL.soft * MODEL.soft;
            let change_of_stiff = change_of_curvature * square / MODEL.stiff;
            let found = change(Model {
                change: change_of_stiff,
                ..MODEL
            });
            let half = |scale: f64| ln_2sinh(0.5 * BETA * MODEL.soft * scale.sqrt());
            let exact = half(1.0) - half(1.0 + change_of_curvature);
            assert!(
                (found.ln_kappa - exact).abs() < 0.02 + 0.02 * exact.abs(),
                "{found:?} {exact}"
            );
        }
    }

    #[test]
    fn only_a_motion_far_from_the_next_one_is_soft() {
        let of = |values: &[f64]| Soft::of(values).map(|soft| soft.at);
        assert_eq!(of(&[-25.0, 1.0, 4.1, 100.0]), Some(1));
        assert_eq!(of(&[-25.0, 1.0, 3.9, 100.0]), None);
        assert_eq!(of(&[-25.0, 1.0, 1.0, 100.0]), None);
        assert_eq!(of(&[-0.9, 1.0, 20.0]), None);
        assert_eq!(of(&[-2.0, 1.0]), Some(1));
        assert_eq!(of(&[-2.0]), None);
    }

    #[test]
    fn a_side_ends_before_the_point_that_lost_the_valley() {
        let levels = [Ok(1.0), Ok(6.0), Ok(4.0), Ok(-20.0), Ok(30.0)];
        let level = |levels: &[Result<f64, SiError>], at: usize| levels[at].clone();
        let (side, lost) = known_part(&[0, 1, 2, 3, 4], 1.0, &mut |at| level(&levels, at));
        assert_eq!(side, [(0, 1.0), (1, 6.0)]);
        assert!(lost.expect("a reason").to_string().contains("20 kT"));
        let levels = [Ok(1.0), Ok(6.0), Err(SiError::runtime("no force"))];
        let (side, lost) = known_part(&[0, 1, 2], 1.0, &mut |at| level(&levels, at));
        assert_eq!((side.len(), lost.is_some()), (2, true));
        let (side, lost) = known_part(&[0, 1], 1.0, &mut |at| level(&levels, at));
        assert_eq!((side.len(), lost.is_some()), (2, false));
    }

    #[test]
    fn a_vibration_at_rest_counts_nowhere() {
        let model = Model {
            change: 3.0 * MODEL.soft * MODEL.soft / MODEL.stiff,
            ..MODEL
        };
        assert!(change_with(model, false).ln_kappa < -0.3);
        assert!(change_with(model, true).ln_kappa.abs() < 2e-3);
    }

    #[test]
    fn vibrations_within_a_factor_of_two_are_close() {
        let of = |values: &[f64]| match Softest::of(values) {
            Some(Softest::Alone(soft)) => (true, vec![soft.at]),
            Some(Softest::Close(motions)) => (false, motions.iter().map(|m| m.at).collect()),
            None => (false, Vec::new()),
        };
        assert_eq!(of(&[-25.0, 1.0, 4.1, 100.0]), (true, vec![1]));
        assert_eq!(of(&[-25.0, 3.9, 1.0, 100.0]), (false, vec![2, 1]));
        assert_eq!(of(&[-25.0, 1.0, 3.9]), (false, vec![1, 2]));
        assert_eq!(of(&[-25.0, 1.0, 2.0, 3.0, 5.0]), (false, vec![1, 2, 3]));
        // The integral over a bend has the pair.
        assert_eq!(of(&[-25.0, 1.0, 1.0, 100.0]), (false, vec![]));
        assert_eq!(of(&[-25.0, 1.0, 1.0, 3.0, 100.0]), (false, vec![]));
        assert_eq!(of(&[-25.0, 1.0, 2.0, 2.0, 100.0]), (false, vec![1]));
        // Faster than the barrier.
        assert_eq!(of(&[-2.0, 1.0, 3.0]), (false, vec![1]));
        assert_eq!(of(&[-0.9, 1.0, 3.0]), (false, vec![]));
    }

    #[test]
    fn a_side_ends_at_the_top_of_its_ridge() {
        let point = |s: f64, energy: f64| Point {
            s,
            energy,
            y: vec![s],
        };
        let hill = |s: f64| s * (3.4 - s);
        for (from, points) in [(0.0, 3), (0.5, 4)] {
            let mut side: Vec<Point> = (0..=points)
                .map(|i| from + f64::from(i))
                .take_while(|s| *s < 3.6)
                .map(|s| point(s, hill(s)))
                .collect();
            while side.len() > 3 && side[side.len() - 2].s > 1.7 {
                side.pop();
            }
            assert_eq!(cut_at_ridge(&mut side, 1.0), End::Ridge);
            let top = side.last().expect("a top");
            assert!((top.s - 1.7).abs() < 1e-12 && (top.y[0] - 1.7).abs() < 1e-12);
            assert!((top.energy - hill(1.7)).abs() < 1e-12);
            assert!(side.windows(2).all(|pair| pair[0].s < pair[1].s));
        }
        let mut falls = vec![point(0.0, 0.0), point(1.0, -1.0)];
        assert_eq!(cut_at_ridge(&mut falls, 1.0), End::Broken);
        assert_eq!(falls.len(), 1);
    }

    #[test]
    fn the_integral_over_three_propagators_is_that_of_a_fine_grid() {
        for (beta, w) in [
            (3.0, [0.7, 1.1, 1.8]),
            (0.2, [0.5, 0.5, 1.0]),
            (9.0, [1.0, 2.0, 2.5]),
        ] {
            let points = 200_000;
            let step = beta / f64::from(points);
            let grid: f64 = (0..points)
                .map(|i| {
                    let tau = 0.5 * beta - (f64::from(i) + 0.5) * step;
                    let one = |v: f64| (v * tau).cosh() / (2.0 * v * (0.5 * beta * v).sinh());
                    w.iter().map(|&v| one(v)).product::<f64>() * step
                })
                .sum();
            let found = three(beta, w);
            assert!((found / grid - 1.0).abs() < 1e-8, "{found} {grid}");
        }
    }

    /// `λq²/2 + c q³/6 + d q⁴/24` has `E₀ = w/2 + d/(32 w²) - 11 c²/(288 w⁴)`.
    #[test]
    fn the_first_order_is_that_of_the_ground_state_in_the_cold() {
        let (w, c, d): (f64, f64, f64) = (0.01, 3e-7, 4e-9);
        let own = Quartic {
            frequencies: vec![w],
            third: vec![c],
            fourth: vec![d],
        };
        let beta = 5000.0;
        let level = d / (32.0 * w * w) - 11.0 * c * c / (288.0 * w.powi(4));
        assert!((own.first_order(beta) / (-beta * level) - 1.0).abs() < 1e-6);
    }
}
