//! The integral over the bend plane from few rings.
//!
//! One ray is followed from the straight ring to where the integrand has fallen.
//! Its rings are close to each other and carry a Hessian from
//! [`Ring::along`], which gives the determinant, the direction of the ray at
//! this ring and the matrix that relaxes the next one. The action and its slope
//! are known at each ring, so the action between them is a cubic polynomial with
//! an error in the fourth power of their distance.
//!
//! Everything else differs from this ray by little and smoothly, and is measured
//! at a few of its radii only: the other directions, a tilted plane and a ring
//! of twice the beads. The differences are interpolated and not the integrands.
//!
//! The directions are equally spaced in `3φ`. The action and its derivative
//! along `φ` at `N` of them give its harmonics in `3φ` up to `N - 1`, without
//! the place of the mirror planes.

use std::f64::consts::PI;
use std::rc::Rc;

use rgmin::continuation::{
    continue_natural, Advance, ContinuationError, Leg, NaturalBranch, NaturalOptions,
};

use super::nodes::Along;
use super::{
    combine, dot, gram, polar, unfinished, BendBar, BendSettings, Frame, Pair, Ring, Steps, Weight,
    LARGEST_REST, NEAR_SPLIT, RICHARDSON, RIGID,
};
use crate::cbe_ring::{Factor, Sector};
use crate::error::SiError;
use crate::linalg;
use crate::pes::Pes;
use crate::quad::{barycentric_weights, gauss_jacobi_rule, lagrange_cardinals};
use crate::step_error::Orbit;
use crate::ColdSystem;

/// Points of the path where the Hessians for a prefactor are measured first.
pub(super) const POINTS: usize = 17;
/// The most of them for Hessians that only steer a ring.
const STEERING: usize = 33;
/// Error of the logarithm of a prefactor beyond which it takes twice the points.
const POINTS_LEFT: f64 = 5e-3;
/// Error of the prefactor over its change with twice the points. This is one for
/// a smooth Hessian and two for one with a kink, whose error halves.
const POINTS_REST: f64 = 2.0;
/// The most sweeps over the beads that one ring takes with the same Hessians.
const SWEEPS: usize = 10;
/// Where a ring is lost, the rings before it stay until the integrand has fallen by
/// this. A wide enough bend turns the relaxed ring into one that rests at the
/// barrier.
const KEPT: f64 = 5.0;
/// Times that the Hessians of a ring are measured again while it relaxes.
const REFRESHES: usize = 3;
/// Times that a ring goes half the way back to the best one before it when the
/// next step has more than doubled. The unstable mode of a wide bend changes so
/// fast with the ring that a Newton step with its own Hessians can be too long.
const HALVINGS: usize = 4;
/// A ring is relaxed when the rest of the action and the next step are below
/// these.
const ACTION_LEFT: f64 = 2.5e-6;
const STEP_LEFT: f64 = 5e-4;
/// Largest step in bohr at which noise can end the search here. What noise leaves
/// of a ring is not measured, so with more of it the integral goes the longer way.
const QUIET: f64 = 1e-5;
/// Modes of a ring that a step looks at one by one, and the least curvature that
/// it takes for them, over that of the slowest free motion of the ring.
const LOWEST: usize = 4;
const SOFTEST: f64 = 0.1;
/// The most steps over the plane to a bent orbit, and what the tolerances of a
/// ring are divided by there.
const BENT_STEPS: usize = 30;
const BENT_TIGHT: f64 = 1e4;
/// A bend in bohr below which these tolerances are divided further.
const BENT_SMALL: f64 = 0.05;
/// The largest last steps: a Cartesian component along the amplitude, and an
/// angle. The Gaussian factor of the orbit is linear in the first and quadratic
/// in the second. With ten times as much of both it moves by up to 0.01 on H + CH4
/// at 50 K when the start is changed in its last digits.
const BENT_LEFT: [f64; 2] = [1e-6, 3e-4];
/// The rings of [`coarse_shift`] have tolerances four times as large.
const ROUGH: f64 = 0.25;
/// Largest Cartesian component between two rings of the first ray.
const APART: f64 = 0.1;
/// The full integral takes this many times as many rings there. The integrand is
/// interpolated between them, and most calls go into the rings of the other rays.
pub(crate) const CLOSER: f64 = 4.0;
/// The most that the logarithm of the prefactor may rise from one ring of the
/// first ray to the next where the integrand counts, and the shortest step that
/// this leads to, over the one that moves an atom by [`APART`]. The prefactor
/// diverges where a second mode of the ring goes soft. A longer step would pass
/// over that place.
const RISE: f64 = 0.3;
const SHORTEST: f64 = 0.1;
/// Radii of the first ray where the other rings are relaxed, as parts of the one
/// where the integrand has fallen by [`WEIGHTY`].
const PARTS: [f64; 4] = [0.3, 0.55, 0.8, 1.0];
const WEIGHTY: f64 = 6.0;
/// The other plane is compared where the integrand has fallen by less than this.
/// Its rings bend further than those of the first one and are lost earlier.
const COMPARED: f64 = 3.0;
/// Angles of the sum over the directions.
const ANGLES: usize = 48;
/// Two orders of the radial sum. The integrand is interpolated there, so they take
/// no calls.
const RADII: [usize; 2] = [32, 48];

/// A ring that is stationary at fixed values along a border.
struct Relaxed {
    y: Vec<f64>,
    action: f64,
    multiplier: Vec<f64>,
    sweeps: usize,
}

/// The matrix of a chord step.
pub(super) struct Chord {
    pub(super) sector: Sector,
    pub(super) factor: Factor,
    /// Soft modes, the part of a step along each that is taken, and what the
    /// matrix makes of the mode along the border.
    soft: Vec<(Vec<f64>, f64, Vec<f64>)>,
}

impl Chord {
    pub(super) fn new(sector: Sector, factor: Factor) -> Self {
        Self {
            sector,
            factor,
            soft: Vec::new(),
        }
    }

    /// Steps toward a ring of Morse index 1.
    ///
    /// The unstable mode of a wide bend is soft, and a ring that has not relaxed
    /// can have it on the other side of zero. A Newton step then leads away. The
    /// lowest mode gets a negative curvature and the others positive ones, all of
    /// them at least `least`.
    fn toward_index_one(mut self, least: f64) -> Result<Self, SiError> {
        let (k, rows) = (self.sector.k, self.sector.m * self.sector.d);
        if k + LOWEST > rows {
            return Ok(self);
        }
        let (values, block) = super::nearest_zero(&self.sector, &self.factor, LOWEST)?;
        for (i, &value) in values.iter().enumerate() {
            let sign = if i == 0 { -1.0 } else { 1.0 };
            if sign * value >= least {
                continue;
            }
            let part = value / (sign * value.abs().max(least));
            let mode: Vec<f64> = block.iter().skip(i).step_by(LOWEST).copied().collect();
            let image = gram(&self.sector.border, k, &self.sector.product(&mode), 1);
            self.soft.push((mode, part, image));
        }
        Ok(self)
    }

    /// The Newton step, the step to take and its multipliers for the right sides
    /// `rhs` and `target`.
    fn step(&self, rhs: &[f64], target: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let (newton, mut multiplier) = self.sector.solve(&self.factor, rhs, target);
        let mut step = newton.clone();
        for (mode, part, image) in &self.soft {
            let change = (part - 1.0) * dot(mode, &newton);
            step.iter_mut()
                .zip(mode)
                .for_each(|(s, m)| *s += change * m);
            multiplier
                .iter_mut()
                .zip(image)
                .for_each(|(l, b)| *l -= change * b);
        }
        (newton, step, multiplier)
    }
}

/// A bent orbit on one ring.
struct Bent {
    y: Vec<f64>,
    action: f64,
    /// The largest derivative of the action along the angle at its amplitude.
    sway: f64,
    /// The second derivative of the action along the amplitude.
    curvature: f64,
}

/// What is held while a ring relaxes: the components of `y - origin` along the
/// `k` columns of `border`.
struct Held<'h> {
    border: &'h [f64],
    k: usize,
    origin: &'h [f64],
    at: Vec<f64>,
}

/// The least-squares combination of the steps `s` at the points `y`, whose
/// weights sum to one (Anderson, J. ACM 12, 1965, doi:10.1145/321296.321305).
fn mixed(points: &[Vec<f64>], steps: &[Vec<f64>]) -> Vec<f64> {
    let last = steps.len() - 1;
    let mut rest = steps[last].clone();
    let mut next: Vec<f64> = points[last].iter().zip(&rest).map(|(y, s)| y + s).collect();
    // Orthogonal changes of the step, each with the change of its image.
    let mut basis: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    for i in (0..last).rev() {
        let mut change: Vec<f64> = (steps[i + 1].iter().zip(&steps[i]))
            .map(|(a, b)| a - b)
            .collect();
        let mut image: Vec<f64> = (points[i + 1].iter().zip(&points[i]).zip(&change))
            .map(|((a, b), c)| a - b + c)
            .collect();
        let whole = dot(&change, &change).sqrt();
        for (q, p) in &basis {
            let part = dot(q, &change);
            change.iter_mut().zip(q).for_each(|(c, q)| *c -= part * q);
            image.iter_mut().zip(p).for_each(|(c, p)| *c -= part * p);
        }
        let norm = dot(&change, &change).sqrt();
        if !(norm > 1e-6 * whole) {
            break;
        }
        change.iter_mut().for_each(|c| *c /= norm);
        image.iter_mut().for_each(|c| *c /= norm);
        let part = dot(&change, &rest);
        rest.iter_mut()
            .zip(&change)
            .for_each(|(r, c)| *r -= part * c);
        next.iter_mut()
            .zip(&image)
            .for_each(|(r, c)| *r -= part * c);
        basis.push((change, image));
    }
    next
}

impl<P: Pes> Ring<'_, P> {
    fn chord(&self, along: &Along, border: &[f64], k: usize) -> Result<Chord, SiError> {
        let mut blocks = along.at_beads(self.n)?;
        self.add_springs(&mut blocks);
        let sector = self.sector(&blocks, -1.0, border, k);
        let factor = sector.factor()?;
        let chord = Chord::new(sector, factor);
        if k == RIGID {
            return Ok(chord);
        }
        chord.toward_index_one(self.softest())
    }

    /// A part of the curvature of the slowest free motion of the ring.
    fn softest(&self) -> f64 {
        SOFTEST * (PI / (self.n as f64 * self.step)).powi(2)
    }

    /// The ring near `y` that is stationary under `held`, or the ring with the
    /// shortest step and this step when those of `chord` do not lead to one.
    /// `halvings` is how often it may go half the way back.
    /// `tight` divides both tolerances.
    fn settle(
        &mut self,
        held: &Held<'_>,
        mut y: Vec<f64>,
        chord: &Chord,
        tight: f64,
        mut halvings: usize,
    ) -> Result<Result<Relaxed, (Vec<f64>, f64)>, SiError> {
        let most = if tight > 1.0 { 2 * SWEEPS } else { SWEEPS };
        let mut best = (y.clone(), f64::INFINITY);
        let (mut points, mut steps): (Vec<Vec<f64>>, Vec<Vec<f64>>) = (Vec::new(), Vec::new());
        let mut before = f64::INFINITY;
        let mut noise = Steps::default();
        for sweep in 1..=most {
            let (action, g) = match self.gradient(&y) {
                Ok(values) => values,
                Err(SiError::NonFinite { .. }) => return Ok(Err(best)),
                Err(error) => return Err(error),
            };
            let shift: Vec<f64> = y.iter().zip(held.origin).map(|(a, b)| b - a).collect();
            let mut target = gram(held.border, held.k, &shift, 1);
            target.iter_mut().zip(&held.at).for_each(|(t, z)| *t += z);
            let rhs: Vec<f64> = g.iter().map(|v| -v).collect();
            let (newton, step, multiplier) = chord.step(&rhs, &target);
            let (whole, largest) = (self.largest(&newton), self.largest(&step));
            if largest < best.1 {
                best = (y.clone(), largest);
            } else if halvings > 0 && largest > 2.0 * best.1 {
                halvings -= 1;
                y = (y.iter().zip(&best.0))
                    .map(|(a, b)| 0.5 * (a + b))
                    .collect();
                (points, steps) = (Vec::new(), Vec::new());
                before = f64::INFINITY;
                continue;
            }
            if !(largest < 1.0) || (sweep > 3 && largest > before && largest > 10.0 * STEP_LEFT) {
                return Ok(Err(best));
            }
            before = largest;
            points.push(std::mem::take(&mut y));
            steps.push(step);
            let here = &points[points.len() - 1];
            y = mixed(&points, &steps);
            let mut taken: Vec<f64> = y.iter().zip(here).map(|(a, b)| a - b).collect();
            let far = self.largest(&taken);
            if far > 0.3 {
                taken.iter_mut().for_each(|v| *v *= 0.3 / far);
                y = here.iter().zip(&taken).map(|(a, b)| a + b).collect();
            }
            // The gradient is that of half the action over the bead time.
            let gain = self.step * (dot(&g, &taken) - dot(&multiplier, &target));
            let small = gain.abs() < ACTION_LEFT / tight && whole.max(far) < STEP_LEFT / tight;
            let quiet = whole.max(far) < QUIET;
            if !quiet {
                noise = Steps::default();
            }
            if small || (quiet && noise.end_in_noise(taken, whole.max(far))) {
                return Ok(Ok(Relaxed {
                    y,
                    action: action + gain,
                    multiplier,
                    sweeps: sweep,
                }));
            }
        }
        Ok(Err(best))
    }

    /// [`Self::settle`] that measures the Hessians at the ring again when the
    /// steps of `chord` do not lead on. `None` when this does not help either.
    fn relaxed(
        &mut self,
        held: &Held<'_>,
        y: Vec<f64>,
        chord: Option<&Chord>,
        tight: f64,
    ) -> Result<Option<Relaxed>, SiError> {
        let mut y = y;
        if let Some(chord) = chord {
            match self.settle(held, y, chord, tight, 0)? {
                Ok(found) => return Ok(Some(found)),
                Err((best, _)) => y = best,
            }
        }
        let mut left = f64::INFINITY;
        for _ in 0..REFRESHES {
            let along = self.along(&y, self.points.min(STEERING), None)?;
            let chord = self.chord(&along, held.border, held.k)?;
            match self.settle(held, y, &chord, tight, HALVINGS)? {
                Ok(found) => return Ok(Some(found)),
                Err((best, step)) if step < 0.5 * left => (y, left) = (best, step),
                Err(_) => break,
            }
        }
        Ok(None)
    }

    /// Stationary ring near `y` with its action, in the orientation of `y`.
    /// `known` are the Hessians of a ring close to it.
    pub(super) fn rest(
        &mut self,
        y: Vec<f64>,
        known: Option<&Along>,
    ) -> Result<(Vec<f64>, f64), SiError> {
        let rigid = super::orthonormal(&self.generators(&y), RIGID)?;
        let held = Held {
            border: &rigid,
            k: RIGID,
            origin: &y,
            at: vec![0.0; RIGID],
        };
        let chord = known
            .map(|along| self.chord(along, &rigid, RIGID))
            .transpose()?;
        let found = self.relaxed(&held, y.clone(), chord.as_ref(), 1e3)?;
        found
            .map(|found| (found.y, found.action))
            .ok_or_else(|| SiError::runtime("the ring polymer did not become stationary"))
    }

    /// The bent orbit of least action near the ring `y`, where the second
    /// derivative of the action along the amplitude is about `curvature`. `sway`
    /// is [`Bent::sway`] of the same orbit on another ring.
    ///
    /// Next to a split both bends are so soft that a Newton step of the whole ring
    /// leads away, and the action changes by as little as 1e-5 with the direction.
    /// With the bend held the ring is stiff. What is left is a search over the
    /// amplitude, and one over the direction, where the slope is a sine of three
    /// times the angle. The mirror planes keep the two apart.
    fn bent(
        &mut self,
        frame: &Frame,
        mut y: Vec<f64>,
        known: &Along,
        curvature: f64,
        mut sway: Option<f64>,
    ) -> Result<Bent, SiError> {
        let k = RIGID + 2;
        let scale = -2.0 * self.step;
        let shift: Vec<f64> = y.iter().zip(&frame.y).map(|(a, b)| a - b).collect();
        let z = gram(&frame.plane, 2, &shift, 1);
        let (mut r, mut angle) = (z[0].hypot(z[1]), z[1].atan2(z[0]));
        let mut chord = self.chord(known, &frame.border, k)?;
        let mut close = sway.is_some();
        // The amplitude, the slope along it and the curvature.
        let mut along: Option<[f64; 3]> = None;
        // The directions, and the slopes over the cube of the amplitude.
        let mut across: Vec<[f64; 2]> = Vec::new();
        for _ in 0..BENT_STEPS {
            let (s, c) = angle.sin_cos();
            let mut at = vec![0.0; RIGID];
            at.extend([r * c, r * s]);
            let held = Held {
                border: &frame.border,
                k,
                origin: &frame.y,
                at,
            };
            // The largest Cartesian component of the ring over the amplitude.
            let size = APART / apart(self, frame, [c, s]);
            // The well is as deep as the fourth power of the bend and its slopes
            // fall with the square of it.
            let tight = BENT_TIGHT * (BENT_SMALL / (r * size)).powi(2).clamp(1.0, 1e2);
            let found = (self.relaxed(&held, y, Some(&chord), tight)?)
                .ok_or_else(|| SiError::runtime("the bent ring did not relax"))?;
            let slope = [0, 1].map(|i| scale * found.multiplier[RIGID + i]);
            let (outward, turn) = (
                slope[0] * c + slope[1] * s,
                r * (slope[1] * c - slope[0] * s),
            );

            let curvature = match along {
                Some([before, slope, _]) if ((r - before) * size).abs() > 1e-3 => {
                    (outward - slope) / (r - before)
                }
                Some([_, _, curvature]) => curvature,
                None => curvature,
            };
            along = Some([r, outward, curvature]);
            let further = (-outward / curvature.abs()).clamp(-0.2 * r, 0.2 * r);

            let here = [angle, turn / r.powi(3)];
            let sine = |other: &[f64; 2]| (3.0 * (other[0] - angle)).sin();
            let other = (across.iter()).max_by(|a, b| sine(a).abs().total_cmp(&sine(b).abs()));
            let turned = match (other, sway) {
                // `turn = A sin(3 (angle - rest))` with `A > 0` through both.
                (Some(other), _) if sine(other).abs() > 0.3 => {
                    let cosine = (3.0 * (other[0] - angle)).cos();
                    let quarter = (other[1] - here[1] * cosine) / sine(other);
                    sway = Some(here[1].hypot(quarter) * r.powi(3));
                    -here[1].atan2(quarter) / 3.0
                }
                (_, Some(sway)) => -(turn / sway).clamp(-1.0, 1.0).asin() / 3.0,
                _ => -(PI / 6.0).copysign(turn),
            };
            across.push(here);

            if further.abs() * size < BENT_LEFT[0] && turned.abs() < BENT_LEFT[1] {
                if let Some(sway) = sway {
                    return Ok(Bent {
                        y: found.y,
                        action: found.action,
                        sway,
                        curvature,
                    });
                }
            }
            if !close && further.abs() * size < 0.1 * APART {
                let hessians = self.along(&found.y, self.points, None)?;
                chord = self.chord(&hessians, &frame.border, k)?;
                close = true;
            }
            r += further;
            angle += turned;
            let (s, c) = angle.sin_cos();
            let moved = [r * c - held.at[RIGID], r * s - held.at[RIGID + 1]];
            let moved = combine(&frame.plane, 2, &moved, 1);
            y = found.y.iter().zip(&moved).map(|(y, m)| y + m).collect();
        }
        Err(SiError::runtime("the bent ring did not become stationary"))
    }

    /// The weight of the ring `y` with the Hessians and the matrix behind it.
    /// The points of the path are doubled until the prefactor stands.
    fn measured(
        &mut self,
        y: &[f64],
        action: f64,
        frame: &Frame,
        held: bool,
    ) -> Result<(Weight, Chord, Along), SiError> {
        let mut known = None;
        loop {
            let along = self.along(y, self.points, known.as_ref())?;
            let (weight, chord) = self.weight_from(y, action, &along, frame, held)?;
            let left = if held {
                POINTS_LEFT / self.tight
            } else {
                POINTS_LEFT
            };
            if !(self.points_error(&weight, y, &along, frame, held)? > left) {
                return Ok((weight, chord, along));
            }
            self.points = 2 * self.points - 1;
            known = Some(along);
        }
    }

    /// Error of the logarithm of the prefactor from the points of `along`.
    ///
    /// Each doubling of the points squares the part of the error that decreases.
    /// This part is read from the Hessians of the last three rules, and the size
    /// from the prefactor of the last two. These can agree by chance, so what the
    /// two before them leave counts too. With a free bend the prefactor rests on an
    /// almost flat turn of the bent ring. A doubling counts for the part alone there
    /// and not for its square.
    fn points_error(
        &self,
        weight: &Weight,
        y: &[f64],
        along: &Along,
        frame: &Frame,
        held: bool,
    ) -> Result<f64, SiError> {
        let Some(coarse) = along.thinned()? else {
            return Ok(0.0);
        };
        let Some(coarsest) = coarse.thinned()? else {
            return Ok(f64::INFINITY);
        };
        let rules = [
            along.at_beads(self.n)?,
            coarse.at_beads(self.n)?,
            coarsest.at_beads(self.n)?,
        ];
        let [last, before] = [0, 1].map(|i| -> f64 {
            let (fine, coarse) = (rules[i].iter().flatten(), rules[i + 1].iter().flatten());
            fine.zip(coarse)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt()
        });
        if !(last > 0.0) {
            return Ok(0.0);
        }
        let part = (last / before).min(1.0);
        let (coarse, _) = self.weight_from(y, 0.0, &coarse, frame, held)?;
        let change = (weight.log_prefactor - coarse.log_prefactor).abs();
        // Too few points can give a ring without a weight.
        let change = match self.weight_from(y, 0.0, &coarsest, frame, held) {
            Ok((coarsest, _)) => {
                change.max(part * (coarse.log_prefactor - coarsest.log_prefactor).abs())
            }
            Err(_) => change,
        };
        Ok(change * if held { part.powi(2) } else { part })
    }

    /// What twice the points of the path add to the logarithm of the prefactor.
    fn with_more_points(
        &mut self,
        y: &[f64],
        along: &Along,
        frame: &Frame,
    ) -> Result<f64, SiError> {
        let Some(count) = along.points() else {
            return Ok(0.0);
        };
        let finer = self.along(y, 2 * count - 1, Some(along))?;
        let [few, more] = [along, &finer].map(|along| self.weight_from(y, 0.0, along, frame, true));
        Ok(more?.0.log_prefactor - few?.0.log_prefactor)
    }

    pub(super) fn weight_from(
        &self,
        y: &[f64],
        action: f64,
        along: &Along,
        frame: &Frame,
        held: bool,
    ) -> Result<(Weight, Chord), SiError> {
        let mut blocks = along.at_beads(self.n)?;
        self.add_springs(&mut blocks);
        self.weight_of(y, action, &blocks, frame, held)
    }
}

/// A relaxed ring on a ray.
#[derive(Clone)]
struct Station {
    r: f64,
    y: Vec<f64>,
    action: f64,
    /// Derivative of the action along the two bends.
    slope: [f64; 2],
    /// Derivative of the ring along the ray, and its Hessians, when measured.
    tangent: Option<Vec<f64>>,
    along: Option<Rc<Along>>,
    log_prefactor: f64,
    sweeps: usize,
}

/// Rings on a ray, oldest first. The first one is the straight ring.
type Trail = Vec<Rc<Station>>;

/// `Σ w y + Σ v y'` at `r` from the last stations of `trail`, beyond them or
/// between the last two.
fn predicted(trail: &[Rc<Station>], r: f64) -> Result<Vec<f64>, SiError> {
    let with_slopes = trail.iter().rev().take(2).all(|s| s.tangent.is_some());
    let used = &trail[trail.len().saturating_sub(if with_slopes { 2 } else { 4 })..];
    let k = used.len();
    let origin = used[k - 1].r;
    let scale = r - origin;
    let size = if with_slopes { 2 * k } else { k };
    // Conditions on the weights: exact for each power of the distance.
    let mut matrix = vec![0.0; size * size];
    for power in 0..size {
        for (i, station) in used.iter().enumerate() {
            let x = (station.r - origin) / scale;
            matrix[power * size + i] = x.powi(power as i32);
            if with_slopes && power > 0 {
                matrix[power * size + k + i] = power as f64 * x.powi(power as i32 - 1);
            }
        }
    }
    let weights = linalg::solve(&matrix, size, &vec![1.0; size])?;
    let mut out = vec![0.0; used[0].y.len()];
    for (i, station) in used.iter().enumerate() {
        out.iter_mut()
            .zip(&station.y)
            .for_each(|(o, y)| *o += weights[i] * y);
        if with_slopes {
            let tangent = station.tangent.iter().flatten();
            let weight = weights[k + i] * scale;
            out.iter_mut()
                .zip(tangent)
                .for_each(|(o, t)| *o += weight * t);
        }
    }
    Ok(out)
}

struct Ray<'r, 'p, P: Pes> {
    ring: &'r mut Ring<'p, P>,
    frame: &'r Frame,
    direction: [f64; 2],
    /// The amplitude that moves an atom by [`APART`].
    unit: f64,
    /// The chord of the last ring.
    chord: Chord,
    /// The rings up to the last one that relaxed.
    reached: Trail,
}

impl<'r, 'p, P: Pes> Ray<'r, 'p, P> {
    fn new(
        ring: &'r mut Ring<'p, P>,
        frame: &'r Frame,
        direction: [f64; 2],
    ) -> Result<(Self, Trail), SiError> {
        let along = frame
            .along
            .as_ref()
            .ok_or_else(|| SiError::runtime("the straight ring has no Hessians"))?;
        let chord = ring.chord(along, &frame.border, RIGID + 2)?;
        let unit = apart(ring, frame, direction);
        let ray = Self {
            ring,
            frame,
            direction,
            unit,
            chord,
            reached: Trail::new(),
        };
        let start = Station {
            r: 0.0,
            y: frame.y.clone(),
            action: frame.centre.action,
            slope: [0.0; 2],
            tangent: Some(ray.tangent()),
            along: None,
            log_prefactor: frame.centre.log_prefactor,
            sweeps: 0,
        };
        Ok((ray, vec![Rc::new(start)]))
    }

    fn tangent(&self) -> Vec<f64> {
        let rows = self.frame.y.len();
        let mut target = [0.0; RIGID + 2];
        target[RIGID..].copy_from_slice(&self.direction);
        let (tangent, _) = (self.chord.sector).solve(&self.chord.factor, &vec![0.0; rows], &target);
        tangent
    }

    fn follow(&mut self, trail: Trail, r: f64) -> Result<Trail, SiError> {
        let at = trail[trail.len() - 1].r;
        // Relative to the amplitude.
        let least = 0.1 * self.unit / at.max(self.unit);
        let options = NaturalOptions::default().with_min_step(least);
        match continue_natural(self, trail, at, &[r], &options) {
            Ok(path) => Ok(path.point),
            Err(ContinuationError::Branch(error)) => Err(error),
            Err(error) => Err(SiError::runtime(format!(
                "the bend was lost at amplitude {at:.3}: {error}"
            ))),
        }
    }

    /// Go on from `station` after a later ring was dropped.
    fn back_to(&mut self, station: &Station) -> Result<(), SiError> {
        let along = station.along.as_deref().or(self.frame.along.as_ref());
        if let Some(along) = along {
            self.chord = (self.ring).chord(along, &self.frame.border, RIGID + 2)?;
        }
        Ok(())
    }

    /// The Hessians, the weight and the tangent of a ring of this ray, and its
    /// chord for the next one.
    fn measure(&mut self, station: &mut Station) -> Result<(), SiError> {
        let (weight, chord, along) =
            (self.ring).measured(&station.y, station.action, self.frame, true)?;
        weight.require_index_one()?;
        self.chord = chord.toward_index_one(self.ring.softest())?;
        station.log_prefactor = weight.log_prefactor;
        station.tangent = Some(self.tangent());
        station.along = Some(Rc::new(along));
        Ok(())
    }
}

impl<P: Pes> NaturalBranch for Ray<'_, '_, P> {
    type Point = Trail;
    type Error = SiError;

    fn advance(&mut self, from: &Trail, leg: &Leg) -> Result<Advance<Trail, SiError>, SiError> {
        let start = predicted(from, leg.to)?;
        let mut at = vec![0.0; RIGID];
        at.extend(self.direction.map(|u| u * leg.to));
        let held = Held {
            border: &self.frame.border,
            k: RIGID + 2,
            origin: &self.frame.y,
            at,
        };
        let mut trail = from.clone();
        let found = (self.ring).relaxed(&held, start, Some(&self.chord), self.ring.tight)?;
        let last = &from[from.len() - 1];
        let found = found.filter(|found| !self.ring.has_jumped(&last.y, &found.y));
        let Some(found) = found else {
            return Ok(Advance::Shorten {
                cause: SiError::runtime("the ring did not relax at a fixed bend amplitude"),
                contraction: None,
            });
        };
        let scale = -2.0 * self.ring.step;
        let mut station = Station {
            r: leg.to,
            y: found.y,
            action: found.action,
            slope: [0, 1].map(|i| scale * found.multiplier[RIGID + i]),
            tangent: None,
            along: None,
            log_prefactor: f64::NAN,
            sweeps: found.sweeps,
        };
        self.measure(&mut station)?;
        trail.push(Rc::new(station));
        self.reached.clone_from(&trail);
        Ok(Advance::Reached {
            point: trail,
            contraction: None,
        })
    }
}

/// Polynomial through `values` at `nodes`, at `x`.
fn through(nodes: &[f64], values: &[f64], x: f64) -> Result<f64, SiError> {
    let weights = barycentric_weights(nodes)?;
    Ok(dot(&lagrange_cardinals(nodes, &weights, x)?, values))
}

/// A quantity known at the stations of a ray, which starts as `r^order`.
struct Curve {
    r: Vec<f64>,
    /// Values over `r^order`.
    scaled: Vec<f64>,
    order: i32,
}

impl Curve {
    fn new(r: &[f64], values: impl IntoIterator<Item = f64>, order: i32) -> Self {
        Self {
            r: r.to_vec(),
            scaled: (values.into_iter().zip(r))
                .map(|(v, r)| v / r.powi(order))
                .collect(),
            order,
        }
    }

    /// From the four stations around `x`. Beyond the last one it goes on as
    /// `r^order`.
    fn at(&self, x: f64) -> Result<f64, SiError> {
        let whole = x;
        let x = x.min(self.r[self.r.len() - 1]);
        let width = self.r.len().min(4);
        let above = self.r.partition_point(|r| *r < x);
        let first = above.saturating_sub(2).min(self.r.len() - width);
        let used = first..first + width;
        Ok(whole.powi(self.order) * through(&self.r[used.clone()], &self.scaled[used], x)?)
    }

    fn without(&self, i: usize) -> Self {
        let mut out = Self {
            r: self.r.clone(),
            scaled: self.scaled.clone(),
            order: self.order,
        };
        out.r.remove(i);
        out.scaled.remove(i);
        out
    }
}

/// The action, its derivative along the angle and the prefactor on the first ray.
struct First {
    r: Vec<f64>,
    action: Vec<f64>,
    slope: Vec<f64>,
    log_prefactor: Curve,
    turn: Curve,
}

impl First {
    /// From every `skip`-th station, counted from the last one.
    fn new(trail: &Trail, frame: &Frame, direction: [f64; 2], skip: usize) -> Self {
        let mut used: Vec<&Station> = trail[1..]
            .iter()
            .rev()
            .step_by(skip)
            .map(Rc::as_ref)
            .collect();
        used.reverse();
        let r: Vec<f64> = used.iter().map(|s| s.r).collect();
        Self {
            action: used
                .iter()
                .map(|s| s.action - frame.centre.action)
                .collect(),
            slope: used.iter().map(|s| dot(&s.slope, &direction)).collect(),
            log_prefactor: Curve::new(
                &r,
                (used.iter()).map(|s| s.log_prefactor - frame.centre.log_prefactor),
                2,
            ),
            turn: Curve::new(&r, used.iter().map(|s| turn(s, direction)), 3),
            r,
        }
    }

    /// The action over the one of the straight ring, from the cubic polynomial
    /// between two stations.
    fn action(&self, x: f64) -> f64 {
        let above = self.r.partition_point(|r| *r < x).min(self.r.len() - 1);
        let (a, sa, da) = match above.checked_sub(1) {
            Some(i) => (self.r[i], self.action[i], self.slope[i]),
            None => (0.0, 0.0, 0.0),
        };
        let (b, sb, db) = (self.r[above], self.action[above], self.slope[above]);
        let h = b - a;
        let t = (x - a) / h;
        let (t2, t3) = (t * t, t * t * t);
        (2.0 * t3 - 3.0 * t2 + 1.0) * sa
            + (t3 - 2.0 * t2 + t) * h * da
            + (3.0 * t2 - 2.0 * t3) * sb
            + (t3 - t2) * h * db
    }
}

/// Derivative of the action along the angle.
fn turn(station: &Station, direction: [f64; 2]) -> f64 {
    station.r * (station.slope[1] * direction[0] - station.slope[0] * direction[1])
}

/// Differences of another direction from the first ray.
struct Side {
    action: Curve,
    turn: Curve,
    log_prefactor: Curve,
}

/// `cos` and `sin` of the direction where `3φ` is `angle`.
fn toward(angle: f64) -> [f64; 2] {
    let (s, c) = (angle / 3.0).sin_cos();
    [c, s]
}

fn log_mean_exp(terms: impl IntoIterator<Item = (f64, f64)>) -> f64 {
    let terms: Vec<(f64, f64)> = terms.into_iter().collect();
    let top = terms.iter().fold(f64::NEG_INFINITY, |a, t| a.max(t.1));
    top + (terms.iter().map(|(w, v)| w * (v - top).exp()).sum::<f64>()).ln()
}

/// The integral over the plane of one ring, with the rings behind it.
struct Swept {
    /// `ln ∫ d²z exp(W)/2π` with `W` zero at the straight ring.
    log_integral: f64,
    trail: Trail,
    first: First,
    /// Stations of `trail` where the other rings are, and their amplitudes.
    picks: Vec<usize>,
    radii: Vec<f64>,
    /// How many of `picks` cannot be left out, and whether one was.
    needed: usize,
    lost: bool,
    sides: Vec<Side>,
    /// Amplitudes and weights of the sum.
    nodes: Vec<(f64, f64)>,
    cut: f64,
    /// The last radius.
    radius: f64,
}

fn radial_rule(order: usize, radius: f64) -> Result<Vec<(f64, f64)>, SiError> {
    let rule = gauss_jacobi_rule(order, 0.0, 1.0)?;
    Ok((rule.nodes.iter().zip(&rule.weights))
        .map(|(x, w)| (0.5 * radius * (1.0 + x), w * (0.5 * radius).powi(2)))
        .collect())
}

/// `3φ` at the terms of the sum over the directions.
fn angles() -> impl Iterator<Item = f64> {
    (0..ANGLES).map(|a| 2.0 * PI * a as f64 / ANGLES as f64)
}

fn sum_over(
    nodes: &[(f64, f64)],
    first: &First,
    sides: &[Side],
    turns: bool,
) -> Result<f64, SiError> {
    let mut terms = Vec::with_capacity(nodes.len() * ANGLES);
    for &(r, w) in nodes {
        let waves = Waves::new(first, sides, r, turns)?;
        terms.extend(angles().map(|angle| (w / ANGLES as f64, waves.at(angle))));
    }
    Ok(log_mean_exp(terms))
}

/// What the integral leaves out beyond the last radius of `trail`, over the whole of
/// it, in the direction where the integrand falls most slowly.
fn beyond(
    trail: &Trail,
    frame: &Frame,
    fall: f64,
    first: &First,
    sides: &[Side],
    log_integral: f64,
) -> Result<f64, SiError> {
    // Where the ring ends the prefactor rises once more, as the fourth root of the
    // distance, so the tail counts twice there.
    let radius = trail[trail.len() - 1].r;
    let ends = height(&trail[trail.len() - 1], frame) > top_of(trail, frame) - fall;
    let step = 0.01 * radius;
    let (end, inside) = (
        Waves::new(first, sides, radius, true)?,
        Waves::new(first, sides, radius - step, true)?,
    );
    // There the integrand can also fall more slowly than before.
    let before = (1..10)
        .filter(|_| ends)
        .map(|tenths| {
            let r = 0.1 * tenths as f64 * radius;
            Ok((r, Waves::new(first, sides, r, true)?))
        })
        .collect::<Result<Vec<_>, SiError>>()?;
    let mut cut = 0.0_f64;
    for angle in angles() {
        let here = radius.ln() + end.at(angle);
        let mut decay = ((radius - step).ln() + inside.at(angle) - here) / step;
        let top = (before.iter())
            .map(|(r, waves)| (*r, r.ln() + waves.at(angle)))
            .max_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((r, top)) = top {
            decay = decay.min((top - here) / (radius - r));
        }
        if !(decay > 0.0) {
            return Err(SiError::runtime(
                "the integrand rises again where it should have fallen",
            ));
        }
        cut = cut.max((here - decay.ln() - log_integral).exp());
    }
    if ends {
        cut *= 2.0;
    }
    if !(cut <= LARGEST_REST) {
        return Err(SiError::runtime(format!(
            "the relaxed ring ends at amplitude {radius:.1}, and up to {cut:.2} of the integral \
             lies beyond"
        )));
    }
    Ok(cut)
}

/// Why there is no [`Swept`] integral.
enum Stop {
    /// A ring was lost beside the first direction, which itself was followed to its
    /// end. It leaves out at most this part of the integral over it.
    Beside {
        cut: f64,
        error: SiError,
    },
    Error(SiError),
}

impl From<SiError> for Stop {
    fn from(error: SiError) -> Self {
        Self::Error(error)
    }
}

fn swept<P: Pes>(
    ring: &mut Ring<'_, P>,
    frame: &Frame,
    settings: &BendSettings,
    closer: f64,
) -> Result<Swept, Stop> {
    let ahead = toward(0.0);
    let trail = first_ray(ring, frame, ahead, settings.fall, closer)?;
    let first = First::new(&trail, frame, ahead, 1);
    let radius = first.r[first.r.len() - 1];
    let mut picks = picked(&trail, frame);
    let needed = compared(&trail, &picks, frame);

    let directions = settings.angular + 1;
    let mut rings = Vec::new();
    let mut lost = false;
    for k in 1..directions {
        let direction = toward(2.0 * PI * k as f64 / directions as f64);
        let beside = match side(ring, frame, &trail, ahead, direction, &picks, needed)? {
            Ok(beside) => beside,
            Err(error) => {
                let nodes = radial_rule(RADII[1], radius)?;
                let integral = sum_over(&nodes, &first, &[], true)?;
                let cut = beyond(&trail, frame, settings.fall, &first, &[], integral)?;
                return Err(Stop::Beside { cut, error });
            }
        };
        lost |= beside.len() < picks.len();
        picks.truncate(beside.len());
        rings.push((direction, beside));
    }
    let radii: Vec<f64> = picks.iter().map(|&i| trail[i].r).collect();
    let sides: Vec<Side> = (rings.iter())
        .map(|(direction, rings)| {
            let curve = |value: &dyn Fn(&Station, [f64; 2]) -> f64| {
                let differences = (rings.iter().zip(&picks))
                    .map(|(s, &i)| value(s, *direction) - value(&trail[i], ahead));
                Curve::new(&radii, differences, 3)
            };
            Side {
                action: curve(&|s, _| s.action),
                turn: curve(&turn),
                log_prefactor: curve(&|s, _| s.log_prefactor),
            }
        })
        .collect();
    let nodes = radial_rule(RADII[1], radius)?;
    let log_integral = sum_over(&nodes, &first, &sides, true)?;

    let cut = beyond(&trail, frame, settings.fall, &first, &sides, log_integral)?;
    Ok(Swept {
        log_integral,
        trail,
        first,
        picks,
        radii,
        needed,
        lost,
        sides,
        nodes,
        cut,
        radius,
    })
}

/// Errors of a [`Swept`] integral.
struct Checked {
    radial: f64,
    angular: f64,
    coordinate: f64,
    /// The error of the prefactor from Hessians between the points of the path.
    points: f64,
    /// The change of the integral over the first ray with twice the beads, at the
    /// same rings.
    doubling: f64,
}

/// `fine` gives the logarithm of the integrand at `swept.picks` on twice the
/// beads.
fn checked<P: Pes>(
    ring: &mut Ring<'_, P>,
    frame: &Frame,
    swept: &Swept,
    fine: impl FnOnce(&mut P) -> Result<Vec<f64>, SiError>,
) -> Result<Checked, SiError> {
    let ahead = toward(0.0);
    let Swept {
        log_integral,
        trail,
        first,
        picks,
        radii,
        sides,
        nodes,
        ..
    } = swept;
    let coarse_rule = radial_rule(RADII[0], swept.radius)?;
    let coarse_rule = sum_over(&coarse_rule, first, sides, true)?;
    // Half of the stations leave 16 times the error of a rule of fourth order.
    // A quarter of the change allows for the distance from that limit.
    let sparse = sum_over(nodes, &First::new(trail, frame, ahead, 2), sides, true)?;
    let radial = (log_integral - coarse_rule).abs() + 0.25 * (log_integral - sparse).abs();
    let mut angular = (log_integral - sum_over(nodes, first, sides, false)?).abs();
    let inner = (radii.len() > 2).then_some(1);
    let outer = (swept.lost && radii.len() > 1).then(|| radii.len() - 1);
    for left_out in inner.into_iter().chain(outer) {
        let fewer: Vec<Side> = (sides.iter())
            .map(|side| Side {
                action: side.action.without(left_out),
                turn: side.turn.without(left_out),
                log_prefactor: side.log_prefactor.without(left_out),
            })
            .collect();
        angular += (log_integral - sum_over(nodes, first, &fewer, true)?).abs();
    }

    let on_first = |values: &dyn Fn(f64) -> Result<f64, SiError>| -> Result<f64, SiError> {
        let mut with = Vec::new();
        let mut without = Vec::new();
        for &(r, w) in nodes {
            let here = first.log_prefactor.at(r)? - first.action(r);
            without.push((w, here));
            with.push((w, here + values(r)?));
        }
        Ok(log_mean_exp(with) - log_mean_exp(without))
    };
    let near = swept.needed.min(picks.len());
    // Which end of the orbit comes first is arbitrary, so both tilts count.
    let mut coordinate = 0.0_f64;
    for tilt in [0.5, -0.5] {
        let other = tilted(ring, frame, trail, ahead, &picks[..near], tilt)?;
        coordinate = coordinate.max(on_first(&|r| other.at(r))?.abs());
    }

    let added = fine(ring.pes)?;
    let added: Vec<f64> = (added.iter().zip(picks))
        .map(|(fine, &i)| fine - over(&trail[i], frame))
        .collect();
    let doubling = Curve::new(&radii[..added.len()], added, 2);
    let doubling = on_first(&|r| doubling.at(r))?;

    // Where the integrand is largest. The integral stands on its value there over
    // the one at the straight ring.
    let top = trail[1..]
        .iter()
        .max_by(|a, b| height(a, frame).total_cmp(&height(b, frame)));
    let there = top.and_then(|s| Some((s.y.as_slice(), s.along.as_deref()?)));
    let mut points = 0.0;
    for (sign, (y, along)) in [1.0, -1.0].into_iter().zip(
        there.into_iter().chain(
            frame
                .along
                .as_ref()
                .map(|along| (frame.y.as_slice(), along)),
        ),
    ) {
        points += sign * ring.with_more_points(y, along, frame)?;
    }
    let points = POINTS_REST * points.abs();
    Ok(Checked {
        radial,
        angular,
        coordinate,
        points,
        doubling,
    })
}

/// The logarithm of the integrand over `3φ` at one radius.
struct Waves {
    /// Cosine and sine of each harmonic.
    harmonics: Vec<[f64; 2]>,
}

impl Waves {
    /// Without `turns`, only the harmonics that the values alone give.
    fn new(first: &First, sides: &[Side], r: f64, turns: bool) -> Result<Self, SiError> {
        let count = sides.len() + 1;
        let (action, turn) = (first.action(r), first.turn.at(r)?);
        let log_prefactor = first.log_prefactor.at(r)?;
        let mut values = vec![[action, turn / 3.0, log_prefactor]];
        for side in sides {
            values.push([
                action + side.action.at(r)?,
                (turn + side.turn.at(r)?) / 3.0,
                log_prefactor + side.log_prefactor.at(r)?,
            ]);
        }
        // `Σ_k v_k exp(-i p θ_k)/count`
        let wave = |which: usize, p: usize| -> [f64; 2] {
            let mut out = [0.0; 2];
            for (k, value) in values.iter().enumerate() {
                let (s, c) = (2.0 * PI * (p * k) as f64 / count as f64).sin_cos();
                out[0] += value[which] * c / count as f64;
                out[1] -= value[which] * s / count as f64;
            }
            out
        };
        let mut harmonics = vec![[0.0; 2]; count];
        harmonics[0][0] = wave(2, 0)[0] - wave(0, 0)[0];
        let mut add = |m: usize, c: [f64; 2]| {
            // `c exp(imθ)` and its conjugate, halved because each pair comes twice.
            harmonics[m][0] += c[0];
            harmonics[m][1] -= c[1];
        };
        for p in 1..count {
            let (value, slope) = (wave(0, p), wave(1, p));
            let other = count - p;
            // `c_{p - count}` and `c_p` of the action.
            let low = [
                (p as f64 * value[0] - slope[1]) / count as f64,
                (p as f64 * value[1] + slope[0]) / count as f64,
            ];
            if turns {
                add(p, [low[0] - value[0], low[1] - value[1]]);
                add(other, [-low[0], low[1]]);
            } else if 2 * p < count {
                add(p, [-2.0 * value[0], -2.0 * value[1]]);
            }
            let turned = wave(2, p);
            if 2 * p < count {
                add(p, [2.0 * turned[0], 2.0 * turned[1]]);
            }
            if 2 * p == count {
                add(p, [turned[0], 0.0]);
                if !turns {
                    add(p, [-value[0], 0.0]);
                }
            }
        }
        Ok(Self { harmonics })
    }

    fn at(&self, angle: f64) -> f64 {
        (self.harmonics.iter().enumerate())
            .map(|(m, [c, s])| {
                let (sin, cos) = (m as f64 * angle).sin_cos();
                c * cos + s * sin
            })
            .sum()
    }
}

/// The amplitude that moves an atom by [`APART`].
fn apart<P: Pes>(ring: &Ring<'_, P>, frame: &Frame, direction: [f64; 2]) -> f64 {
    let across: Vec<f64> = (frame.plane.chunks_exact(2))
        .map(|c| dot(c, &direction))
        .collect();
    APART / ring.largest(&across)
}

/// The first ring of `trail` from `before` on whose prefactor is far above that of
/// the ring before it, where the integrand is not small against its `top`.
fn steep(trail: &Trail, before: usize, frame: &Frame, top: f64) -> Option<usize> {
    (before..trail.len()).find(|&i| {
        let rise = trail[i].log_prefactor - trail[i - 1].log_prefactor;
        rise > RISE && height(&trail[i], frame) > top - COMPARED
    })
}

/// Takes the last rings off a trail whose next one is lost. The prefactor turns up
/// just before that, and the end of the integral is estimated from its slope there.
/// The integrand stays below `low` at the end.
fn before_the_turn(trail: &mut Trail, frame: &Frame, low: f64) {
    while let [.., before, last] = &trail[..] {
        let rise = last.log_prefactor - before.log_prefactor;
        if 2.0 * rise < last.action - before.action || height(before, frame) > low {
            return;
        }
        trail.pop();
    }
}

/// The rings from the straight one to where the integrand has fallen by `fall`.
/// They are [`APART`] over `closer` from each other.
fn first_ray<P: Pes>(
    ring: &mut Ring<'_, P>,
    frame: &Frame,
    direction: [f64; 2],
    fall: f64,
    closer: f64,
) -> Result<Trail, SiError> {
    let (mut ray, mut trail) = Ray::new(ring, frame, direction)?;
    let unit = ray.unit;
    let mut step = unit / closer;
    let mut top = f64::NEG_INFINITY;
    for _ in 0..200 {
        let before = trail.len();
        let at = trail[before - 1].r;
        let (next, lost) = match ray.follow(trail.clone(), at + step) {
            Ok(trail) => (trail, None),
            Err(error) if ray.reached.len() >= before => (ray.reached.clone(), Some(error)),
            Err(error) => return Err(error),
        };
        if let Some(i) = steep(&next, before, frame, top) {
            step = 0.5 * (next[i].r - next[i - 1].r);
            if step < SHORTEST * unit {
                return Err(SiError::runtime(format!(
                    "a second mode of the orbit goes soft at bend amplitude {:.3}, where the \
                     integrand is still large",
                    next[i].r
                )));
            }
            trail = next;
            trail.truncate(i);
            ray.back_to(&trail[i - 1])?;
            continue;
        }
        trail = next;
        for station in &trail[before..] {
            let here = height(station, frame);
            top = top.max(here);
            if here < top - fall {
                let end = trail.iter().position(|s| Rc::ptr_eq(s, station));
                trail.truncate(end.map_or(trail.len(), |i| i + 1));
                return Ok(trail);
            }
        }
        let last = &trail[trail.len() - 1];
        if let Some(error) = lost {
            // How much lies beyond is then known from the slope at the end.
            return if height(last, frame) < top - COMPARED {
                before_the_turn(&mut trail, frame, top - KEPT);
                Ok(trail)
            } else {
                Err(error)
            };
        }
        step = last.r - trail[trail.len() - 2].r;
        if last.sweeps <= 4 {
            step = (1.3 * step).min(1.5 * unit / closer);
        }
    }
    Err(SiError::runtime("the action does not confine the bend"))
}

/// Logarithm of the integrand over its value at the straight ring.
fn over(station: &Station, frame: &Frame) -> f64 {
    frame.centre.action - station.action + station.log_prefactor - frame.centre.log_prefactor
}

/// Logarithm of the integrand and of the ring of the plane at its amplitude.
fn height(station: &Station, frame: &Frame) -> f64 {
    station.r.ln() + over(station, frame)
}

/// The largest [`height`] on a ray.
fn top_of(trail: &Trail, frame: &Frame) -> f64 {
    let heights = trail[1..].iter().map(|s| height(s, frame));
    heights.fold(f64::NEG_INFINITY, f64::max)
}

/// How many of `picks`, one at least, are where the integrand is within
/// [`COMPARED`] of its top.
fn compared(trail: &Trail, picks: &[usize], frame: &Frame) -> usize {
    let top = top_of(trail, frame);
    let near = (picks.iter()).take_while(|&&i| height(&trail[i], frame) > top - COMPARED);
    near.count().max(1)
}

/// Stations near [`PARTS`] of the radius where the integrand is still felt.
fn picked(trail: &Trail, frame: &Frame) -> Vec<usize> {
    let top = top_of(trail, frame);
    let last = (1..trail.len())
        .rev()
        .find(|&i| height(&trail[i], frame) > top - WEIGHTY)
        .unwrap_or(1);
    let mut out: Vec<usize> = Vec::new();
    for part in PARTS {
        let want = part * trail[last].r;
        let near = (1..=last).min_by(|&a, &b| {
            (trail[a].r - want)
                .abs()
                .total_cmp(&(trail[b].r - want).abs())
        });
        out.extend(near.filter(|i| out.last() != Some(i)));
    }
    out
}

/// Rings close to those of the first ray, each held on its own border.
struct Beside<'b> {
    border: &'b [f64],
    origin: &'b [f64],
    /// First guess of the ring beside a station, and its amplitudes.
    guess: &'b dyn Fn(&Station) -> Vec<f64>,
    amplitude: &'b dyn Fn(&Station) -> [f64; 2],
    /// Power of `r` with which the ring leaves the guess.
    order: i32,
}

impl Beside<'_> {
    /// The rings beside the stations `picks` of `trail`. Stations between them
    /// help where one is too far from the last. Fewer rings come back when one
    /// after the first `needed` is lost, and the inner error when one before is.
    fn rings<P: Pes>(
        &self,
        ring: &mut Ring<'_, P>,
        trail: &Trail,
        picks: &[usize],
        needed: usize,
    ) -> Result<Result<Vec<Relaxed>, SiError>, SiError> {
        let mut out = Vec::with_capacity(picks.len());
        // What the last rings differ by from the guess.
        let mut apart: Vec<(usize, Vec<f64>)> = Vec::new();
        for &pick in picks {
            let mut open = vec![pick];
            while let Some(&want) = open.last() {
                let of = &trail[want];
                let guess = (self.guess)(of);
                let mut start = guess.clone();
                let used = &apart[apart.len().saturating_sub(3)..];
                if !used.is_empty() {
                    let radii: Vec<f64> = used.iter().map(|(i, _)| trail[*i].r).collect();
                    let weights = barycentric_weights(&radii)?;
                    let weights = lagrange_cardinals(&radii, &weights, of.r)?;
                    for ((w, r), (_, d)) in weights.iter().zip(&radii).zip(used) {
                        let scale = w * (of.r / r).powi(self.order);
                        start.iter_mut().zip(d).for_each(|(s, d)| *s += scale * d);
                    }
                }
                let mut at = vec![0.0; RIGID];
                at.extend((self.amplitude)(of));
                let held = Held {
                    border: self.border,
                    k: RIGID + 2,
                    origin: self.origin,
                    at,
                };
                let chord = (of.along.as_deref())
                    .map(|along| ring.chord(along, self.border, RIGID + 2))
                    .transpose()?;
                let found = ring.relaxed(&held, start, chord.as_ref(), ring.tight)?;
                let found = found.filter(|found| !ring.has_jumped(&guess, &found.y));
                let Some(found) = found else {
                    let last = apart.last().map_or(0, |(i, _)| *i);
                    let between = usize::midpoint(last, want);
                    if between == last {
                        if out.len() >= needed {
                            return Ok(Ok(out));
                        }
                        return Ok(Err(SiError::runtime(format!(
                            "the bend was lost at amplitude {:.3} beside the first direction",
                            of.r
                        ))));
                    }
                    open.push(between);
                    continue;
                };
                let left = found.y.iter().zip(&guess).map(|(y, g)| y - g).collect();
                apart.push((want, left));
                open.pop();
                if open.is_empty() {
                    out.push(found);
                }
            }
        }
        Ok(Ok(out))
    }
}

/// Rings of another direction at the radii of the stations `picks` of `trail`. The
/// inner error says that one of them was lost, or that a second mode goes soft there.
fn side<P: Pes>(
    ring: &mut Ring<'_, P>,
    frame: &Frame,
    trail: &Trail,
    ahead: [f64; 2],
    direction: [f64; 2],
    picks: &[usize],
    needed: usize,
) -> Result<Result<Vec<Station>, SiError>, SiError> {
    let change = [direction[0] - ahead[0], direction[1] - ahead[1]];
    let turned = combine(&frame.plane, 2, &change, 1);
    let rings = Beside {
        border: &frame.border,
        origin: &frame.y,
        guess: &|of| {
            of.y.iter()
                .zip(&turned)
                .map(|(y, t)| y + of.r * t)
                .collect()
        },
        amplitude: &|of| direction.map(|u| u * of.r),
        order: 2,
    }
    .rings(ring, trail, picks, needed)?;
    let rings = match rings {
        Ok(rings) => rings,
        Err(lost) => return Ok(Err(lost)),
    };
    let scale = -2.0 * ring.step;
    let mut out = Vec::with_capacity(rings.len());
    for (found, &pick) in rings.into_iter().zip(picks) {
        let (weight, _, _) = ring.measured(&found.y, found.action, frame, true)?;
        if let Err(soft) = weight.require_index_one() {
            return Ok(Err(soft));
        }
        out.push(Station {
            r: trail[pick].r,
            action: found.action,
            slope: [0, 1].map(|i| scale * found.multiplier[RIGID + i]),
            tangent: None,
            along: None,
            log_prefactor: weight.log_prefactor,
            sweeps: found.sweeps,
            y: found.y,
        });
    }
    Ok(Ok(out))
}

fn weighed<P: Pes>(
    ring: &mut Ring<'_, P>,
    found: &Relaxed,
    frame: &Frame,
) -> Result<Weight, SiError> {
    let (weight, _, _) = ring.measured(&found.y, found.action, frame, true)?;
    weight.require_index_one()?;
    Ok(weight)
}

/// What another choice of the two coordinates adds to the logarithm of the
/// integrand on the first ray, at its own amplitude of the same rings.
fn tilted<P: Pes>(
    ring: &mut Ring<'_, P>,
    frame: &Frame,
    trail: &Trail,
    ahead: [f64; 2],
    picks: &[usize],
    tilt: f64,
) -> Result<Curve, SiError> {
    let (n, d) = (ring.n, ring.d);
    let plane: Vec<f64> = (frame.plane.chunks_exact(2 * d).enumerate())
        .flat_map(|(j, bead)| {
            let scale = 1.0 + tilt * (PI * (j as f64 + 0.5) / n as f64).cos();
            bead.iter().map(move |v| scale * v)
        })
        .collect();
    let along = frame
        .along
        .as_ref()
        .ok_or_else(|| SiError::runtime("the straight ring has no Hessians"))?;
    let other = ring.frame_on(frame.y.clone(), plane, frame.centre.action, along)?;
    let amplitude = |of: &Station| -> [f64; 2] {
        let shift: Vec<f64> = of.y.iter().zip(&frame.y).map(|(a, b)| a - b).collect();
        let z = gram(&other.plane, 2, &shift, 1);
        [z[0], z[1]]
    };
    let rings = Beside {
        border: &other.border,
        origin: &frame.y,
        guess: &|of| of.y.clone(),
        amplitude: &amplitude,
        order: 1,
    }
    .rings(ring, trail, picks, 1)??;
    let mut radii = vec![0.0];
    // The new amplitude over the old one.
    let straight = gram(&other.plane, 2, &combine(&frame.plane, 2, &ahead, 1), 1);
    let mut stretch = vec![dot(&straight, &straight).sqrt()];
    let mut added = vec![other.centre.log_prefactor - frame.centre.log_prefactor];
    for (found, &pick) in rings.iter().zip(picks) {
        let station = &trail[pick];
        let z = amplitude(station);
        let weight = weighed(ring, found, &other)?;
        radii.push(station.r);
        stretch.push(dot(&z, &z).sqrt() / station.r);
        added.push(weight.log_prefactor - weight.action - (station.log_prefactor - station.action));
    }
    // The area element of the new amplitude `s(r) r` over that of `r`.
    let mut values = Vec::with_capacity(radii.len());
    for (i, &r) in radii.iter().enumerate() {
        let h = 1e-3 * radii[radii.len() - 1];
        let change =
            (through(&radii, &stretch, r + h)? - through(&radii, &stretch, r - h)?) / (2.0 * h);
        values.push(added[i] + stretch[i].ln() + (stretch[i] + r * change).ln());
    }
    Ok(Curve::new(&radii, values, 0))
}

/// Logarithm of the integrand of `ring`, which has twice the beads, over its
/// value at the straight ring of `frame`, at the rings `picks` of the coarse ring.
fn doubled<P: Pes>(
    ring: &mut Ring<'_, P>,
    frame: &Frame,
    coarse: &Frame,
    trail: &Trail,
    picks: &[usize],
    needed: usize,
) -> Result<Vec<f64>, SiError> {
    let (n, d) = (ring.n / 2, ring.d);
    let ahead = toward(0.0);
    let rings = Beside {
        border: &frame.border,
        origin: &frame.y,
        guess: &|of| {
            let shift: Vec<f64> = of.y.iter().zip(&coarse.y).map(|(a, b)| a - b).collect();
            let shift = super::refine(&shift, n, d);
            frame.y.iter().zip(&shift).map(|(a, b)| a + b).collect()
        },
        amplitude: &|of| ahead.map(|u| u * of.r * 2.0_f64.sqrt()),
        order: 1,
    }
    .rings(ring, trail, picks, needed)??;
    (rings.iter())
        .map(|found| Ok(weighed(ring, found, frame)?.over(&frame.centre)))
        .collect()
}

/// The amplitude of the least action and the curvature there next to a split,
/// where the action along the first ray does not show it: those of
/// `a r^2 / 2 + c r^4`, with `a` from the Hessians of the straight ring and `c`
/// from the action of the ring `first`.
fn shallow<P: Pes>(
    ring: &Ring<'_, P>,
    frame: &Frame,
    first: &Station,
) -> Result<Option<(f64, f64)>, SiError> {
    let Some(along) = frame.along.as_ref() else {
        return Ok(None);
    };
    let chord = ring.chord(along, &frame.border, RIGID + 2)?;
    let mut target = [0.0; RIGID + 2];
    target[RIGID] = 1.0;
    let zero = vec![0.0; frame.y.len()];
    let (_, multiplier) = chord.sector.solve(&chord.factor, &zero, &target);
    let curvature = -2.0 * ring.step * multiplier[RIGID];
    let square = first.r.powi(2);
    let quartic = (first.action - frame.centre.action - 0.5 * curvature * square) / square.powi(2);
    let least = -0.25 * curvature / quartic;
    Ok((quartic > 0.0 && least > 0.0 && least < square).then(|| (least.sqrt(), -2.0 * curvature)))
}

/// The bent orbit from the ring of least action on the first ray, where the
/// straight one is unstable.
fn bent<P: Pes>(ring: &mut Ring<'_, P>, frame: &Frame, swept: &Swept) -> Result<Bent, SiError> {
    const PLACES: usize = 200;
    let none = || SiError::runtime("the straight orbit has index 3 but no bent orbit was found");
    let last = swept.first.r[swept.first.r.len() - 1];
    let lowest = (1..PLACES)
        .map(|i| last * i as f64 / PLACES as f64)
        .map(|r| (swept.first.action(r), r))
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .filter(|(action, _)| *action < 0.0);
    let (r, curvature) = match lowest {
        Some((action, r)) => {
            let [below, above] = [0.9, 1.1].map(|part| swept.first.action(part * r));
            (r, (below + above - 2.0 * action) / (0.1 * r).powi(2))
        }
        None => shallow(ring, frame, &swept.trail[1])?.ok_or_else(none)?,
    };
    let above = swept.trail.partition_point(|s| s.r < r).max(1);
    let start = predicted(&swept.trail[..=above], r)?;
    let known = swept.trail[above].along.as_deref().ok_or_else(none)?;
    let found = ring.bent(frame, start, known, curvature, None)?;
    if found.action < frame.centre.action {
        return Ok(found);
    }
    Err(SiError::runtime(
        "the bent orbit does not lie below the straight one",
    ))
}

/// Cosines of an orbit and their count.
pub(super) type Cosines = (Vec<f64>, usize);

/// What the integral over the bend adds to the Gaussian `ln κ` of the orbit of
/// Morse index 1.
#[derive(Clone, Debug)]
pub(crate) struct BendShift {
    /// `ln ∫ - ln ∫_G`, extrapolated to a ring without steps.
    pub(crate) shift: f64,
    /// The same on the coarse ring.
    pub(crate) coarse: f64,
    /// With no part for the Gaussian rate.
    pub(crate) bar: BendBar,
    pub(crate) soft_eigenvalue: f64,
    /// Beads of the coarse and the fine full ring.
    pub(crate) beads: [usize; 2],
    /// The bent orbit, below the split.
    pub(crate) bent: Option<Cosines>,
    /// The pair of modes that was bent.
    pub(crate) pair: Pair,
}

/// Distinct beads of the coarse ring.
pub(super) fn beads(beta: f64, stiffest: f64, settings: &BendSettings) -> usize {
    let mut n = settings.minimum_beads.max(8).next_power_of_two();
    while beta * stiffest > settings.stiffest_step * (2 * n) as f64 {
        n *= 2;
    }
    n
}

/// The integral on the coarse ring.
struct Coarse {
    frame: Frame,
    swept: Swept,
    /// `ln ∫_G` about the ring of Morse index 1.
    gaussian: f64,
    bent: Option<(Bent, Along)>,
}

/// `ln ∫_G` about a stationary ring, over the straight ring of `frame`, from its
/// weight with a free bend.
fn gaussian<P: Pes>(ring: &Ring<'_, P>, frame: &Frame, weight: &Weight) -> Result<f64, SiError> {
    weight.require_index_one()?;
    Ok(weight.over(&frame.centre) - (2.0 * ring.step).ln())
}

/// [`gaussian`] about the straight ring itself.
fn straight_gaussian<P: Pes>(ring: &Ring<'_, P>, frame: &Frame) -> Result<f64, SiError> {
    let along = (frame.along.as_ref())
        .ok_or_else(|| SiError::runtime("the straight ring has no Hessians"))?;
    let (weight, _) = ring.weight_from(&frame.y, frame.centre.action, along, frame, false)?;
    gaussian(ring, frame, &weight)
}

fn require_index(eigenvalue: f64, index: usize) -> Result<(), SiError> {
    if (eigenvalue > 0.0) == (index == 1) {
        return Ok(());
    }
    Err(SiError::runtime(format!(
        "{NEAR_SPLIT} the split to tell the index of the straight orbit"
    )))
}

/// `frame` whose first direction lies half way between two that a threefold axis
/// makes the same as the present one, which is as far from it as any direction is.
fn turned<P: Pes>(ring: &Ring<'_, P>, frame: Frame) -> Result<Frame, SiError> {
    let along =
        (frame.along).ok_or_else(|| SiError::runtime("the straight ring has no Hessians"))?;
    let [c, s] = toward(PI);
    let plane = combine(&frame.plane, 2, &[c, -s, s, c], 2);
    let mut frame = ring.frame_on(frame.y, plane, frame.centre.action, &along)?;
    frame.along = Some(along);
    Ok(frame)
}

fn coarse<P: Pes>(
    ring: &mut Ring<'_, P>,
    (orbit, index): (&Orbit, usize),
    settings: &BendSettings,
    closer: f64,
    pair: Option<&Pair>,
) -> Result<Coarse, SiError> {
    let (mut frame, eigenvalue) = straight_frame(ring, orbit, pair, None, None)?;
    require_index(eigenvalue, index)?;
    let swept = match swept(ring, &frame, settings, closer) {
        Err(Stop::Beside { cut, .. }) => {
            frame = turned(ring, frame).map_err(unfinished)?;
            swept(ring, &frame, settings, closer).map(|again| Swept {
                cut: again.cut.max(cut),
                ..again
            })
        }
        found => found,
    }
    .map_err(|stop| match stop {
        Stop::Beside { error, .. } | Stop::Error(error) => unfinished(error),
    })?;
    let (gaussian, bent) = if index == 1 {
        (straight_gaussian(ring, &frame)?, None)
    } else {
        let bent = bent(ring, &frame, &swept).map_err(unfinished)?;
        let (weight, _, along) = ring.measured(&bent.y, bent.action, &frame, false)?;
        let value = gaussian(ring, &frame, &weight)?;
        (value, Some((bent, along)))
    };
    Ok(Coarse {
        frame,
        swept,
        gaussian,
        bent,
    })
}

/// [`BendShift::coarse`] to about 0.01, what the end of the rays leaves out and the
/// bent orbit, for `orbit` and its Morse index. Without the bar, the larger ring
/// and the third direction this takes about a third of the calls. The first
/// direction has `closer` times as many rings, see [`CLOSER`].
pub(crate) fn coarse_shift<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    orbit: (&Orbit, usize),
    stiffest: f64,
    closer: f64,
    pair: Option<&Pair>,
) -> Result<(f64, f64, Option<Cosines>), SiError> {
    let settings = BendSettings {
        angular: 1,
        fall: 7.0,
        ..BendSettings::default()
    };
    let mut ring = Ring::new(pes, system, beta, beads(beta, stiffest, &settings));
    ring.tight = ROUGH;
    let found = coarse(&mut ring, orbit, &settings, closer, pair)?;
    let bent = (found.bent.as_ref()).map(|(bent, _)| super::cosines_of(&ring, &bent.y));
    let shift = found.swept.log_integral - found.gaussian;
    Ok((shift, found.swept.cut, bent))
}

/// [`BendShift`] for the straight `orbit` with its Morse index, on a surface
/// whose stiffest vibration at the saddle has the frequency `stiffest`. The
/// orbit is not solved again. `pair` is the one to bend, or `None` for the lowest one.
pub(crate) fn shift_over_plane<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    orbit: (&Orbit, usize),
    stiffest: f64,
    settings: &BendSettings,
    pair: Option<&Pair>,
) -> Result<BendShift, SiError> {
    let n = beads(beta, stiffest, settings);
    let mut ring = Ring::new(pes, system, beta, n);
    let coarse = coarse(&mut ring, orbit, settings, CLOSER, pair)?;
    let (frame, swept) = (&coarse.frame, &coarse.swept);
    let pair = Pair {
        beads: n,
        plane: frame.plane.clone(),
    };

    let mut fine_side = None;
    let checked = checked(&mut ring, frame, swept, |pes| {
        let mut ring = Ring::new(pes, system, beta, 2 * n);
        let onto = super::refine(&frame.plane, n, 2 * ring.d);
        let known = frame.along.as_ref();
        let (fine_frame, eigenvalue) =
            straight_frame(&mut ring, orbit.0, Some(&pair), known, Some(&onto))?;
        require_index(eigenvalue, orbit.1)?;
        let values = doubled(
            &mut ring,
            &fine_frame,
            frame,
            &swept.trail,
            &swept.picks,
            swept.needed,
        )?;
        fine_side = Some((fine_frame, eigenvalue));
        Ok(values)
    })
    .map_err(unfinished)?;
    let (fine_frame, soft_eigenvalue) =
        fine_side.ok_or_else(|| SiError::runtime("the integral has no fine ring"))?;
    let mut seed = (coarse.bent.as_ref()).map(|(bent, _)| super::cosines_of(&ring, &bent.y));

    let points = ring.points;
    let mut ring = Ring::new(pes, system, beta, 2 * n);
    ring.points = points;
    let fine_gaussian = if let Some((bent, along)) = &coarse.bent {
        let shift: Vec<f64> = bent.y.iter().zip(&frame.y).map(|(a, b)| a - b).collect();
        let shift = super::refine(&shift, n, ring.d);
        let start = fine_frame
            .y
            .iter()
            .zip(&shift)
            .map(|(a, b)| a + b)
            .collect();
        let bent = ring
            .bent(
                &fine_frame,
                start,
                along,
                0.5 * bent.curvature,
                Some(bent.sway),
            )
            .map_err(unfinished)?;
        let (weight, _, _) = ring.measured(&bent.y, bent.action, &fine_frame, false)?;
        // The orbit of a ring without steps, which the solver takes in one step.
        if let Some((cosines, _)) = &mut seed {
            let (fine, _) = super::cosines_of(&ring, &bent.y);
            for (coarse, fine) in cosines.iter_mut().zip(fine) {
                *coarse = fine + RICHARDSON * (fine - *coarse);
            }
        }
        gaussian(&ring, &fine_frame, &weight)?
    } else {
        straight_gaussian(&ring, &fine_frame)?
    };

    // The bend amplitude of a ring grows with the root of the beads, and the
    // area with their number.
    let doubling = checked.doubling + 2.0_f64.ln() - (fine_gaussian - coarse.gaussian);
    let on_coarse = swept.log_integral - coarse.gaussian;
    let shift = on_coarse + (1.0 + RICHARDSON) * doubling;
    let bar = BendBar {
        gaussian: 0.0,
        beads: doubling.abs() + checked.points,
        radial: checked.radial,
        angular: checked.angular,
        cut: swept.cut,
        coordinate: checked.coordinate,
    };
    if !(shift.is_finite() && bar.total().is_finite()) {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("integral over the bend"),
        });
    }
    Ok(BendShift {
        shift,
        coarse: on_coarse,
        bar,
        soft_eigenvalue,
        beads: [2 * n, 4 * n],
        bent: seed,
        pair,
    })
}

/// The frame of the straight ring at `orbit` with the eigenvalue of its bend.
/// `pair` is the bend, or `None` for the lowest one. `known` are Hessians of the
/// same path, and the plane is turned onto `onto`.
pub(super) fn straight_frame<P: Pes>(
    ring: &mut Ring<'_, P>,
    orbit: &Orbit,
    pair: Option<&Pair>,
    known: Option<&Along>,
    onto: Option<&[f64]>,
) -> Result<(Frame, f64), SiError> {
    let mut start = Vec::with_capacity(ring.n * ring.d);
    for j in 0..ring.n {
        let x = orbit.at(PI * (j as f64 + 0.5) / ring.n as f64)?;
        start.extend(x.iter().zip(&ring.root).map(|(x, r)| x * r));
    }
    let (y, action) = ring.rest(start, known)?;
    let rigid = super::orthonormal(&ring.generators(&y), RIGID)?;
    let along = ring.along(&y, ring.points, None)?;
    let mut blocks = along.at_beads(ring.n)?;
    ring.add_springs(&mut blocks);
    let bend = |ring: &Ring<'_, P>, blocks: &[Vec<f64>]| {
        let sector = ring.sector(blocks, -1.0, &rigid, RIGID);
        match pair {
            None => super::bend_of(&sector, &ring.root),
            Some(pair) => pair.on(&sector, &ring.root),
        }
    };
    let (mut eigenvalue, mut plane) = bend(ring, &blocks)?;
    if let Some(onto) = onto {
        plane = combine(&plane, 2, &polar(&gram(&plane, 2, onto, 2)), 2);
    }
    let mut frame = ring.frame_on(y, plane, action, &along)?;
    let points = ring.points;
    let (centre, _, along) = ring.measured(&frame.y, action, &frame, true)?;
    if ring.points > points {
        let mut blocks = along.at_beads(ring.n)?;
        ring.add_springs(&mut blocks);
        (eigenvalue, _) = bend(ring, &blocks)?;
    }
    frame.centre = centre;
    frame.along = Some(along);
    Ok((frame, eigenvalue))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cold::{cold_ln_kappa_with_orbit, ColdOptions};
    use crate::pes::PesDeriv;
    use crate::workflow::uniform::tests::SoftBend;
    use crate::KB_DEFAULT;

    /// The unstable mode has come out positive and a stable one negative.
    #[test]
    fn a_step_leads_down_the_lowest_mode_and_up_the_others() {
        let values = [0.02, 0.5, 3.0, 4.0, 5.0, 6.0, 7.0];
        for lowest in [0.02, -0.02, -2.0] {
            let mut values = values;
            values[0] = lowest;
            // The last coordinate is held.
            let sector = Sector {
                m: values.len() + 1,
                d: 1,
                diag: values.iter().chain(&[1.0]).map(|v| vec![*v]).collect(),
                off: vec![0.0; values.len()],
                border: [0.0; 7].into_iter().chain([1.0]).collect(),
                k: 1,
            };
            let factor = sector.factor().expect("factor");
            let chord = (Chord::new(sector, factor).toward_index_one(1.0)).expect("chord");
            let (newton, step, _) = chord.step(&[1.0; 8], &[0.0]);
            let taken = [-1.0 / lowest.abs().max(1.0), 1.0];
            for (i, value) in values.iter().enumerate() {
                assert!((newton[i] * value - 1.0).abs() < 1e-9, "{lowest} {i}");
                let expected = taken.get(i).copied().unwrap_or(1.0 / value);
                assert!((step[i] - expected).abs() < 1e-6, "{lowest} {i}: {step:?}");
            }
        }
    }

    /// Rings with these amplitudes, actions and logarithms of the prefactor, and
    /// a frame whose straight ring has zero for both.
    fn hand_made<const N: usize>(rings: [(f64, f64, f64); N]) -> (Trail, Frame) {
        let frame = Frame {
            y: Vec::new(),
            rigid: Vec::new(),
            velocity: Vec::new(),
            plane: Vec::new(),
            border: Vec::new(),
            centre: Weight {
                action: 0.0,
                log_prefactor: 0.0,
                index: (1, 0),
            },
            along: None,
        };
        let trail = rings.map(|(r, action, log_prefactor)| {
            Rc::new(Station {
                r,
                y: Vec::new(),
                action,
                slope: [0.0; 2],
                tangent: None,
                along: None,
                log_prefactor,
                sweeps: 1,
            })
        });
        (trail.to_vec(), frame)
    }

    #[test]
    fn a_prefactor_that_jumps_counts_only_where_the_integrand_does() {
        for (last, jump) in [(1.0, Some(2)), (9.0, None)] {
            let (trail, frame) = hand_made([(0.0, 0.0, 0.0), (1.0, 0.1, 0.1), (2.0, last, 0.6)]);
            assert_eq!(steep(&trail, 1, &frame, 0.0), jump);
        }
    }

    #[test]
    fn a_ray_ends_before_the_prefactor_of_a_lost_ring_turns_up() {
        let end = |last: f64| {
            let rings = [(0.0, 0.0, 0.0), (1.0, 4.0, -0.1), (2.0, 7.0, -0.2)];
            let [a, b, c] = rings;
            let (mut trail, frame) = hand_made([a, b, c, (3.0, 8.0, last), (3.1, 8.2, last + 0.3)]);
            before_the_turn(&mut trail, &frame, -5.0);
            trail.len()
        };
        assert_eq!(end(-0.3), 4);
        assert_eq!(end(0.4), 3);
        // The integrand is not small yet at the third ring.
        let (mut trail, frame) = hand_made([(1.0, 3.0, 0.0), (2.0, 5.0, 0.0), (3.0, 8.0, 2.0)]);
        before_the_turn(&mut trail, &frame, -5.0);
        assert_eq!(trail.len(), 3);
    }

    /// [`SoftBend`] with a curvature that jumps by `2 c` where the first bond is
    /// longer than at the saddle by 0.4 bohr.
    struct Kinked(f64);

    impl Kinked {
        const BOND: f64 = 2.9;

        fn bond(x: &[f64]) -> (f64, [f64; 3]) {
            let d = [0, 1, 2].map(|a| x[3 + a] - x[a]);
            let length = dot(&d, &d).sqrt();
            (length, d.map(|v| v / length))
        }
    }

    impl Pes for Kinked {
        fn evaluate(&mut self, xs: &[f64], n: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let mut out = SoftBend.evaluate(xs, n, n_dof, deriv);
            for (i, x) in xs.chunks_exact(n_dof).enumerate() {
                let (length, unit) = Self::bond(x);
                let beyond = (length - Self::BOND).max(0.0);
                out.energy[i] += self.0 * beyond * beyond;
                if let Some(gradient) = &mut out.gradient {
                    for (a, u) in unit.iter().enumerate() {
                        gradient[i * n_dof + 3 + a] += 2.0 * self.0 * beyond * u;
                        gradient[i * n_dof + a] -= 2.0 * self.0 * beyond * u;
                    }
                }
            }
            out
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let mut out = SoftBend.product(x, v)?;
            let (length, unit) = Self::bond(x);
            if length > Self::BOND {
                let w = [0, 1, 2].map(|a| v[3 + a] - v[a]);
                let along = dot(&w, &unit);
                let across = (length - Self::BOND) / length;
                for a in 0..3 {
                    let change = along * unit[a] + across * (w[a] - along * unit[a]);
                    out[3 + a] += 2.0 * self.0 * change;
                    out[a] -= 2.0 * self.0 * change;
                }
            }
            Ok(out)
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// Few points of the path give the prefactor of the Hessians at every bead,
    /// and where the curvature jumps the error shows with twice the points.
    #[test]
    fn a_curvature_that_jumps_shows_with_twice_the_points() {
        let geometry = SoftBend::geometry();
        for jump in [0.0, 0.003] {
            let mut pes = Kinked(jump);
            let system = ColdSystem {
                masses: &geometry.masses_au,
                x_ts: &geometry.coordinates_bohr,
                e_ts: pes.evaluate(&geometry.coordinates_bohr, 1, 18, 0).energy[0],
                molecule: true,
                periodic: false,
            };
            let beta = 1.0 / (KB_DEFAULT * 200.0);
            let mut orbit = None;
            cold_ln_kappa_with_orbit(
                &mut SoftBend,
                &system,
                beta,
                ColdOptions::default(),
                |coeff, k_count, map| {
                    orbit = Some(Orbit::new(coeff, k_count, map));
                    Ok(())
                },
            )
            .expect("rate");
            let orbit = orbit.expect("orbit");
            let mut ring = Ring::new(&mut pes, &system, beta, 64);
            let (frame, _) = straight_frame(&mut ring, &orbit, None, None, None).expect("frame");
            let along = frame.along.as_ref().expect("Hessians");
            let more = ring
                .with_more_points(&frame.y, along, &frame)
                .expect("twice");
            let beads = ring.along(&frame.y, 64, None).expect("at the beads");
            let (exact, _) =
                (ring.weight_from(&frame.y, 0.0, &beads, &frame, true)).expect("exact");
            let error = (exact.log_prefactor - frame.centre.log_prefactor).abs();
            if jump > 0.0 {
                assert!(more.abs() > 1e-4, "{more}");
                assert!(error < POINTS_REST * more.abs(), "{error} {more}");
            } else {
                assert!(error < 1e-3 && more.abs() < 1e-3, "{error} {more}");
            }
        }
    }

    /// Below the split the straight ring rises in no direction of the bend, and
    /// the ring that the search over the plane finds has no force on it. The
    /// second temperature is 0.09 K below the split.
    #[test]
    fn the_bent_orbit_has_no_force_and_lies_below_the_straight_one() {
        let geometry = SoftBend::geometry();
        let system = ColdSystem {
            masses: &geometry.masses_au,
            x_ts: &geometry.coordinates_bohr,
            e_ts: (SoftBend.evaluate(&geometry.coordinates_bohr, 1, 18, 0)).energy[0],
            molecule: true,
            periodic: false,
        };
        for (temperature, beads) in [(120.0, 64), (130.7, 128)] {
            let beta = 1.0 / (KB_DEFAULT * temperature);
            let mut orbit = None;
            let refused = cold_ln_kappa_with_orbit(
                &mut SoftBend,
                &system,
                beta,
                ColdOptions::default(),
                |coeff, k_count, map| {
                    orbit = Some(Orbit::new(coeff, k_count, map));
                    Ok(())
                },
            );
            assert!(matches!(refused, Err(SiError::Index { found: 3, .. })));
            let orbit = orbit.expect("orbit");
            let mut pes = SoftBend;
            let mut ring = Ring::new(&mut pes, &system, beta, beads);
            let found = coarse(
                &mut ring,
                (&orbit, 3),
                &BendSettings::default(),
                CLOSER,
                None,
            )
            .expect("coarse");
            let (bent, _) = found.bent.expect("bent orbit");
            assert!(bent.action < found.frame.centre.action);
            let mut force = |part: f64| {
                let y: Vec<f64> = (found.frame.y.iter().zip(&bent.y))
                    .map(|(a, b)| a + part * (b - a))
                    .collect();
                let (_, g) = ring.gradient(&y).expect("force");
                dot(&g, &g).sqrt()
            };
            let [on_the_way, there] = [0.5, 1.0].map(&mut force);
            assert!(
                there < 1e-3 * on_the_way,
                "{temperature} K: {there} {on_the_way}"
            );
        }
    }

    /// [`SoftBend`] with a relative error of at most this in its gradients.
    struct Noisy(f64, u64);

    impl Pes for Noisy {
        fn evaluate(&mut self, xs: &[f64], n: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let mut out = SoftBend.evaluate(xs, n, n_dof, deriv);
            for gradient in (out.gradient.iter_mut()).flat_map(|g| g.chunks_exact_mut(n_dof)) {
                let size = self.0 * dot(gradient, gradient).sqrt();
                for v in gradient {
                    self.1 += 1;
                    *v += size * (2.3 * (self.1 as f64).powi(2)).sin();
                }
            }
            out
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            SoftBend.product(x, v)
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// The straight orbit is stable at the first temperature and not at the other.
    #[test]
    fn noise_in_the_forces_leaves_the_integral() {
        let geometry = SoftBend::geometry();
        let system = ColdSystem {
            masses: &geometry.masses_au,
            x_ts: &geometry.coordinates_bohr,
            e_ts: (SoftBend.evaluate(&geometry.coordinates_bohr, 1, 18, 0)).energy[0],
            molecule: true,
            periodic: false,
        };
        for (temperature, index) in [(200.0, 1), (120.0, 3)] {
            let beta = 1.0 / (KB_DEFAULT * temperature);
            let mut orbit = None;
            let rate = cold_ln_kappa_with_orbit(
                &mut SoftBend,
                &system,
                beta,
                ColdOptions::default(),
                |coeff, k_count, map| {
                    orbit = Some(Orbit::new(coeff, k_count, map));
                    Ok(())
                },
            );
            assert_eq!(rate.is_ok(), index == 1);
            let orbit = orbit.expect("orbit");
            let [exact, noisy] = [0.0, 1e-6].map(|noise| {
                let settings = BendSettings::default();
                let mut pes = Noisy(noise, 0);
                shift_over_plane(
                    &mut pes,
                    &system,
                    beta,
                    (&orbit, index),
                    0.02,
                    &settings,
                    None,
                )
                .expect("integral")
            });
            let miss = noisy.shift - exact.shift;
            assert!(miss.abs() < 0.1 * exact.bar.total(), "{index}: {miss}");
        }
    }

    /// [`SoftBend`] without a value where the bend of a geometry, `at` from `origin`
    /// along two vectors, is larger than `from` within 10 degrees of `angle`.
    struct Torn {
        origin: Vec<f64>,
        across: [Vec<f64>; 2],
        from: f64,
        angle: f64,
        calls: u64,
    }

    impl Torn {
        fn holds(&self, x: &[f64]) -> bool {
            let shift: Vec<f64> = x.iter().zip(&self.origin).map(|(a, b)| a - b).collect();
            let [a, b] = [0, 1].map(|i| dot(&self.across[i], &shift));
            let apart = (b.atan2(a) - self.angle).cos();
            a.hypot(b) < self.from || apart < 10.0_f64.to_radians().cos()
        }
    }

    impl Pes for Torn {
        fn evaluate(&mut self, xs: &[f64], n: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            self.calls += n as u64;
            let mut out = SoftBend.evaluate(xs, n, n_dof, deriv);
            for (energy, x) in out.energy.iter_mut().zip(xs.chunks_exact(n_dof)) {
                if !self.holds(x) {
                    *energy = f64::NAN;
                }
            }
            out
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            self.calls += 2;
            SoftBend.product(x, v)
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// The directions of the first try are 0, 40 and 80 degrees, and those of the
    /// second one 60, 100 and 140.
    #[test]
    fn a_bend_that_is_lost_beside_the_first_direction_is_followed_along_another() {
        let geometry = SoftBend::geometry();
        let system = ColdSystem {
            masses: &geometry.masses_au,
            x_ts: &geometry.coordinates_bohr,
            e_ts: (SoftBend.evaluate(&geometry.coordinates_bohr, 1, 18, 0)).energy[0],
            molecule: true,
            periodic: false,
        };
        let beta = 1.0 / (KB_DEFAULT * 200.0);
        let mut orbit = None;
        cold_ln_kappa_with_orbit(
            &mut SoftBend,
            &system,
            beta,
            ColdOptions::default(),
            |coeff, k_count, map| {
                orbit = Some(Orbit::new(coeff, k_count, map));
                Ok(())
            },
        )
        .expect("rate");
        let orbit = orbit.expect("orbit");
        let mut torn = Torn {
            origin: geometry.coordinates_bohr.clone(),
            across: [vec![0.0; 18], vec![0.0; 18]],
            from: f64::INFINITY,
            angle: 0.0,
            calls: 0,
        };
        let mut integral = |torn: &mut Torn| {
            torn.calls = 0;
            let mut ring = Ring::new(torn, &system, beta, 64);
            let settings = BendSettings::default();
            let found = coarse(&mut ring, (&orbit, 1), &settings, CLOSER, None);
            let root = ring.root.clone();
            (found, root, torn.calls)
        };
        let (whole, root, once) = integral(&mut torn);
        let whole = whole.expect("the whole integral");
        // The bend of the bead in the middle of the path.
        let bead = &whole.frame.plane[2 * 18 * 32..2 * 18 * 33];
        for i in [0, 1] {
            let row: Vec<f64> = bead.chunks_exact(2).map(|v| v[i]).collect();
            let square = dot(&row, &row);
            torn.across[i] = row.iter().zip(&root).map(|(v, m)| v * m / square).collect();
        }
        // The picked rings go to 0.65 of the last radius and beyond.
        torn.from = 0.5 * whole.swept.radius;

        torn.angle = 40.0_f64.to_radians();
        let (again, _, twice) = integral(&mut torn);
        let again = again.expect("the second try");
        let miss = again.swept.log_integral - whole.swept.log_integral;
        assert!(miss.abs() < 3e-3, "{miss}");
        let turned = dot(&again.frame.plane, &whole.frame.plane);
        assert!(
            (turned - 2.0 * 60.0_f64.to_radians().cos()).abs() < 1e-6,
            "{turned}"
        );
        // What the first try left out on its own direction stays in the bar.
        let Swept {
            trail,
            first,
            nodes,
            ..
        } = &whole.swept;
        let alone = sum_over(nodes, first, &[], true).expect("the sum along the first direction");
        let fall = BendSettings::default().fall;
        let left = beyond(trail, &whole.frame, fall, first, &[], alone).expect("the rest");
        assert!(
            left > 0.0 && again.swept.cut >= left,
            "{} {left}",
            again.swept.cut
        );
        assert!(once < twice && twice < 3 * once, "{once} {twice}");

        // An end of the first direction itself is no reason for another.
        torn.angle = 0.0;
        let (lost, _, calls) = integral(&mut torn);
        assert!(lost.is_err_and(|error| super::super::is_unfinished(&error)));
        assert!(calls < once, "{once} {calls}");
    }
}
