//! Other places where the two states of a molecule cross, with other bonds or angles.
//!
//! The golden rule in the classical limit is an integral over all of the crossing. A rate from the
//! path through one place has the part around that place. Where the states cross again after a bond
//! has become longer or shorter, that place has a part of its own, and it can be the larger one.
//!
//! The search follows each bond and each angle from the known places and from the minimum of the
//! reactant. A bond in a ring is left out, because it has no length that changes alone. A place
//! that an integral along a bend has passed already is not counted again, see [`PassedAngles`].
//!
//! The rates of the places add up, each as in nonadiabatic transition-state theory with the classical
//! integral along the crossing in place of its harmonic width. Nothing in the error of that is a
//! chosen number, see [`Search::along_bonds`] and [`Molecule::other_places`].

use std::f64::consts::PI;

use rgsafemath_core::{blue_norm2, exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};
use serde::Serialize;

use super::{
    coordinate_masses, joined, lowest_crossing, na_tst_and_wc_rate, valence, CrossingPoint,
    GoldenRecord, Molecule, RigidSplit, State, BOHR_TO_ANGSTROM, KCAL_MOL, LOWEST_CROSSING,
};
use crate::linalg;
use crate::SiError;

/// Energy above the crossing, in `k_B T`, up to which a walk goes on. What is above it has less
/// than `exp(-9)`, 1e-4, of the rate.
const TOP: f64 = 9.0;
/// Step of a bond in a walk, in bohr. Two changes of the order of the states within one step are
/// not seen.
const STEP: f64 = 0.12;
/// The same for an angle, in radians.
const TURN: f64 = 0.1;
/// Lengths of a bond in bohr between which a walk stays. No bond is shorter, and atoms that are
/// farther apart hardly feel each other.
const LENGTHS: [f64; 2] = [1.0, 8.0];
/// The smallest angle in radians between two bonds of one atom.
const SMALLEST_ANGLE: f64 = 0.4;
/// Angle in radians from which three atoms are on a line.
const ON_A_LINE: f64 = PI - 1e-3;
/// Largest change of a distance between two atoms for one place, in bohr.
const SAME: f64 = 0.05;
/// Places from which the bonds are followed.
const STARTS: usize = 6;
/// Steps to the lowest point of the crossing, and the longest one of an atom in bohr.
const DESCENT: usize = 60;
const LONGEST: f64 = 0.2;
/// Least curvature in hartree/bohr^2 for the first step down.
const SOFTEST: f64 = 0.02;
/// Steps of the bonds to their lowest place at one angle, and the length in bohr from which they
/// have settled. A valley that goes on needs one to three.
const FOLLOWING: usize = 6;
const SETTLED: f64 = 0.03;
/// Energy over `k_B T` that a descent may leave when the noise of the engine stops it.
const LEFT: f64 = 1e-2;
/// Planck's constant over its value, for a rate without quantum effects.
const CLASSICAL: f64 = 1e-3;

/// The angles in radians between three atoms, the middle one in the middle, that an integral along
/// the bend of the crossing point has passed. The rate has every place on that way already.
#[derive(Clone, Copy, Debug)]
pub(super) struct PassedAngles {
    pub atoms: [usize; 3],
    pub range: [f64; 2],
}

/// Energy and gradient of the reactant and of the product.
type Both = [(f64, Vec<f64>); 2];

/// The part of the other places in a row.
#[derive(Clone, Debug, Serialize)]
pub struct OtherPlacesRecord {
    /// Logarithm of the rate through all places over that through the crossing point. `None` where
    /// the rate of the row has the crossing point only.
    pub ln_factor: Option<f64>,
    /// What this and the width of the crossing add to the error of the logarithm of the rate.
    pub ln_error: Option<f64>,
    pub places: Vec<PlaceRecord>,
}

#[derive(Clone, Debug, Serialize)]
pub struct PlaceRecord {
    pub above_the_crossing_kcal_mol: f64,
    /// Share of the rate of all places. `None` where the place has no rate.
    pub share: Option<f64>,
    pub coordinates_angstrom: Vec<[f64; 3]>,
}

impl PlaceRecord {
    fn new(energy: f64, share: Option<f64>, x: &[f64]) -> Self {
        let atoms = x.chunks_exact(3);
        Self {
            above_the_crossing_kcal_mol: energy / KCAL_MOL,
            share,
            coordinates_angstrom: atoms
                .map(|atom| [0, 1, 2].map(|axis| atom[axis] * BOHR_TO_ANGSTROM))
                .collect(),
        }
    }
}

fn minus(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

/// `a + factor b`.
fn plus(a: &[f64], factor: f64, b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a + factor * b).collect()
}

fn product(matrix: &[f64], x: &[f64]) -> Vec<f64> {
    let rows = matrix.chunks_exact(x.len());
    rows.map(|row| exact_dot_f64(row, x)).collect()
}

/// The bonds that are in no ring, and the angles between them.
struct Bonds {
    /// The two atoms of a bond, and the atoms that move with the second one.
    all: Vec<([usize; 2], Vec<usize>)>,
    /// Three atoms with the middle one in the middle, and the atoms that turn with the last one.
    angles: Vec<([usize; 3], Vec<usize>)>,
}

impl Bonds {
    fn new(elements: &[String], x: &[f64]) -> Self {
        let bound = valence::neighbours(elements, x);
        // `None` for a bond in a ring.
        let behind = |from: usize, to: usize| {
            let mut found = vec![to];
            let mut next = 0;
            while next < found.len() {
                let own = found[next];
                for atom in &bound[own] {
                    if (own, *atom) == (to, from) || found.contains(atom) {
                        continue;
                    }
                    if *atom == from {
                        return None;
                    }
                    found.push(*atom);
                }
                next += 1;
            }
            Some(found)
        };
        let ends = (0..bound.len()).flat_map(|i| bound[i].iter().map(move |j| [i, *j]));
        let ends = ends.filter(|[i, j]| i < j);
        let angles = valence::pairs(&bound);
        Self {
            all: ends
                .filter_map(|[i, j]| Some(([i, j], behind(i, j)?)))
                .collect(),
            angles: angles
                .filter_map(|[i, middle, j]| Some(([i, middle, j], behind(middle, j)?)))
                .collect(),
        }
    }

    /// The stretches of the bonds at `x`.
    fn frame(&self, x: &[f64]) -> Frame {
        let one = |([i, j], moving): &([usize; 2], Vec<usize>)| {
            let apart = minus(&x[3 * j..3 * j + 3], &x[3 * i..3 * i + 3]);
            let length = blue_norm2(&apart);
            let mut along = vec![0.0; x.len()];
            for atom in moving {
                (0..3).for_each(|axis| along[3 * atom + axis] = apart[axis] / length);
            }
            (length, along)
        };
        let (lengths, along) = self.all.iter().map(one).unzip();
        Frame {
            x: x.to_vec(),
            lengths,
            along,
        }
    }
}

/// Geometries around `x` along a few directions. For the stretches of the bonds each step is the
/// change of a length, and no angle changes.
struct Frame {
    x: Vec<f64>,
    lengths: Vec<f64>,
    along: Vec<Vec<f64>>,
}

impl Frame {
    /// All directions of the atoms.
    fn whole(x: &[f64]) -> Self {
        let unit = |i: usize| {
            let mut along = vec![0.0; x.len()];
            along[i] = 1.0;
            along
        };
        Self {
            x: x.to_vec(),
            lengths: Vec::new(),
            along: (0..x.len()).map(unit).collect(),
        }
    }

    /// The same directions without the rigid motions in them. A quadratic surface changes when the
    /// molecule turns, and its rate has no such change.
    fn without_rigid_motions(self, masses: &[f64]) -> Result<Self, SiError> {
        let split = RigidSplit::new(&self.x, masses, true)?;
        let internal = |along: &Vec<f64>| -> Vec<f64> {
            let weighted = along
                .iter()
                .zip(masses)
                .map(|(own, mass)| own * mass.sqrt());
            let weighted = ndarray::Array1::from_iter(weighted);
            let inside = split.internal.dot(&split.internal.t().dot(&weighted));
            (inside.iter().zip(masses))
                .map(|(own, mass)| own / mass.sqrt())
                .collect()
        };
        Ok(Self {
            along: self.along.iter().map(internal).collect(),
            ..self
        })
    }

    fn start(&self) -> Vec<f64> {
        vec![0.0; self.along.len()]
    }

    fn at(&self, steps: &[f64]) -> Vec<f64> {
        let mut x = self.x.clone();
        for (step, along) in steps.iter().zip(&self.along) {
            x = plus(&x, *step, along);
        }
        x
    }

    fn slopes(&self, gradient: &[f64]) -> Vec<f64> {
        product(&self.along.concat(), gradient)
    }

    fn curvatures(&self, hessian: &[f64]) -> Vec<f64> {
        let forces = self.along.iter().map(|along| product(hessian, along));
        forces.flat_map(|force| self.slopes(&force)).collect()
    }

    fn is_bound(&self, steps: &[f64]) -> bool {
        let [shortest, longest] = LENGTHS;
        let mut lengths = self.lengths.iter().zip(steps).map(|(own, step)| own + step);
        lengths.all(|length| (shortest..longest).contains(&length))
    }

    /// Volume of the coordinates of the atoms over that of the lengths, up to a constant.
    fn volume(&self, steps: &[f64]) -> f64 {
        let lengths = self.lengths.iter().zip(steps);
        lengths.map(|(own, step)| (own + step).powi(2)).product()
    }
}

/// `ln` of the classical integrals along the crossing over the harmonic ones.
#[derive(Clone, Copy, Default)]
struct Missed {
    /// The sum over the directions.
    sum: f64,
    /// The same with the size of each.
    size: f64,
}

impl Missed {
    fn plus(self, ln: f64) -> Self {
        Self {
            sum: self.sum + ln,
            size: self.size + ln.abs(),
        }
    }

    fn and(self, other: Self) -> Self {
        Self {
            sum: self.sum + other.sum,
            size: self.size + other.size,
        }
    }
}

/// Two states in the directions of a [`Frame`].
struct Local {
    /// Energy of the reactant.
    energy: f64,
    slope: Vec<f64>,
    /// Energy and slope of the reactant minus those of the product.
    gap: f64,
    normal: Vec<f64>,
}

impl Local {
    fn new(frame: &Frame, [reactant, product]: &Both) -> Self {
        let slope = frame.slopes(&reactant.1);
        Self {
            energy: reactant.0,
            gap: reactant.0 - product.0,
            normal: minus(&slope, &frame.slopes(&product.1)),
            slope,
        }
    }

    /// The share of the product in the surface that has no slope along the crossing.
    fn share(&self) -> f64 {
        exact_dot_f64(&self.slope, &self.normal) / exact_dot_f64(&self.normal, &self.normal)
    }

    /// The energy where the crossing is, to first order.
    fn on_the_crossing(&self) -> f64 {
        self.energy - self.share() * self.gap
    }

    /// The step to the lowest point of the crossing for the curvatures `k`, with the force of the
    /// constraint and the energy there.
    fn step(&self, k: &[f64]) -> Option<(Vec<f64>, f64, f64)> {
        let n = self.slope.len();
        let [slope, normal] = [&self.slope, &self.normal].map(|b| linalg::solve(k, n, b).ok());
        let (slope, normal) = (slope?, normal?);
        let across = exact_dot_f64(&self.normal, &normal);
        let force = (exact_dot_f64(&self.normal, &slope) - self.gap) / across;
        let step = minus(&plus(&vec![0.0; n], force, &normal), &slope);
        let energy = self.energy
            + exact_dot_f64(&self.slope, &step)
            + 0.5 * exact_dot_f64(&step, &product(k, &step));
        (energy.is_finite() && step.iter().all(|own| own.is_finite()))
            .then_some((step, force, energy))
    }
}

/// `k` with every curvature positive and none below [`SOFTEST`].
fn bound_curvatures(k: &[f64], n: usize) -> Option<Vec<f64>> {
    let (values, columns) = linalg::eigh(k, n).ok()?;
    let entry = |i: usize, j: usize| -> f64 {
        let parts = values.iter().enumerate();
        parts
            .map(|(m, value)| value.abs().max(SOFTEST) * columns[i * n + m] * columns[j * n + m])
            .sum()
    };
    Some((0..n * n).map(|cell| entry(cell / n, cell % n)).collect())
}

/// The mixture of two states that has no slope along their crossing.
fn mixed(share: f64, [reactant, product]: [&[f64]; 2]) -> Vec<f64> {
    let both = reactant.iter().zip(product);
    both.map(|(r, p)| (1.0 - share) * r + share * p).collect()
}

/// The integral over points `(place, exponent, weight)` in the order of their places.
fn integral(points: &[(f64, f64, f64)]) -> f64 {
    let height = |(_, exponent, weight): &(f64, f64, f64)| weight * exp_certified(-exponent);
    let parts = points.windows(2);
    let parts =
        parts.map(|ends| 0.5 * (ends[1].0 - ends[0].0) * (height(&ends[0]) + height(&ends[1])));
    exact_sum_f64(&parts.collect::<Vec<_>>())
}

/// Largest difference between the distances of the atoms, whichever of equal atoms has which.
fn apart(elements: &[String], a: &[f64], b: &[f64]) -> f64 {
    let n = elements.len();
    let distances = |x: &[f64]| {
        let pairs = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j)));
        let mut all: Vec<(&str, &str, f64)> = pairs
            .map(|(i, j)| {
                let (one, other) = (elements[i].as_str(), elements[j].as_str());
                let far = blue_norm2(&minus(&x[3 * i..3 * i + 3], &x[3 * j..3 * j + 3]));
                (one.min(other), one.max(other), far)
            })
            .collect();
        all.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)).then(a.2.total_cmp(&b.2)));
        all
    };
    let both = distances(a).into_iter().zip(distances(b));
    both.map(|(a, b)| (a.2 - b.2).abs()).fold(0.0, f64::max)
}

/// The two states around their crossing at one temperature.
struct Search<'a> {
    both: &'a mut dyn FnMut(&[f64]) -> Option<Both>,
    beta: f64,
    /// Energy of the known crossing point.
    crossing: f64,
}

impl Search<'_> {
    fn local(&mut self, frame: &Frame, steps: &[f64]) -> Option<Local> {
        let there = (self.both)(&frame.at(steps))?;
        let found = Local::new(frame, &there);
        (found.energy.is_finite() && found.gap.is_finite()).then_some(found)
    }

    fn top(&self) -> f64 {
        self.crossing + TOP / self.beta
    }

    /// Where the states change their order on a walk from a place with the energy and the gap `from`,
    /// in steps, and where the energy of the reactant has a dip. `None` for `gap` when the walk
    /// starts on the crossing, which has no order of its own. `place` is `None` where the walk ends.
    fn walk(
        &mut self,
        (mut energy, mut gap): (f64, Option<f64>),
        place: &dyn Fn(f64) -> Option<Vec<f64>>,
    ) -> [Vec<f64>; 2] {
        let (mut found, mut dips) = (Vec::new(), Vec::new());
        let (mut step, mut falls) = (0.0, false);
        while let Some([reactant, product]) = place(step + 1.0).and_then(|x| (self.both)(&x)) {
            let here = reactant.0 - product.0;
            if !(reactant.0.is_finite() && here.is_finite()) {
                break;
            }
            if let Some(gap) = gap.filter(|gap| gap * here < 0.0) {
                found.push(step + gap / (gap - here));
            }
            if reactant.0 > self.top() && reactant.0 > energy {
                break;
            }
            if falls && reactant.0 > energy {
                dips.push(step);
            }
            falls = reactant.0 < energy;
            (gap, energy) = (Some(here), reactant.0);
            step += 1.0;
        }
        dips.extend(falls.then_some(step));
        [found, dips]
    }

    /// Where the states change their order when one bond after the other gets longer or shorter.
    fn changes(&mut self, frame: &Frame, start: &[f64], on_crossing: bool) -> Vec<Vec<f64>> {
        let Some(from) = self.local(frame, start) else {
            return Vec::new();
        };
        let from = (from.energy, Some(from.gap).filter(|_| !on_crossing));
        let mut found = Vec::new();
        for bond in 0..frame.along.len() {
            for side in [STEP, -STEP] {
                let after = |step: f64| {
                    let mut steps = start.to_vec();
                    steps[bond] += side * step;
                    steps
                };
                let place = |step: f64| {
                    let steps = after(step);
                    frame.is_bound(&steps).then(|| frame.at(&steps))
                };
                let [changes, _] = self.walk(from, &place);
                found.extend(changes.into_iter().map(after));
            }
        }
        found
    }

    /// The same when one angle after the other opens or closes. The states can stay together on such
    /// a walk from the crossing, so its dips are starts too.
    fn turns(&mut self, bonds: &Bonds, x: &[f64], on_crossing: bool) -> Vec<Vec<f64>> {
        let Some([reactant, product]) = (self.both)(x) else {
            return Vec::new();
        };
        let from = (
            reactant.0,
            Some(reactant.0 - product.0).filter(|_| !on_crossing),
        );
        let mut found = Vec::new();
        for turning in &bonds.angles {
            let angle = angle_of(x, turning.0);
            for (side, room) in [(1.0, PI - angle), (-1.0, angle - SMALLEST_ANGLE)] {
                let after = |step: f64| turned(x, turning, side * (step * TURN).min(room));
                let place = |step: f64| ((step - 1.0) * TURN < room).then(|| after(step));
                let [changes, dips] = self.walk(from, &place);
                found.extend(changes.into_iter().map(after));
                found.extend(dips.into_iter().filter(|_| on_crossing).map(after));
            }
        }
        found
    }

    /// The lowest point of the crossing below `start`, or the energy that the way there has come
    /// to. `k` has the curvatures for the first step.
    fn descend(&mut self, frame: &Frame, start: Vec<f64>, k: &[f64]) -> Result<Vec<f64>, f64> {
        let n = start.len();
        let mut at = start;
        let mut here = self.local(frame, &at).ok_or(f64::INFINITY)?;
        let mut k = bound_curvatures(k, n).ok_or_else(|| here.on_the_crossing())?;
        let mut longest = LONGEST;
        for _ in 0..DESCENT {
            let (step, force, energy) = here.step(&k).ok_or_else(|| here.on_the_crossing())?;
            let slope = plus(&here.slope, -here.share(), &here.normal);
            let slope = slope.iter().fold(0.0, |most: f64, own| most.max(own.abs()));
            let off = here.gap.abs() / blue_norm2(&here.normal);
            let is_there = slope.max(off) < 0.4 * LOWEST_CROSSING;
            let moved = minus(&frame.at(&step), &frame.x);
            let far = moved.chunks_exact(3).map(blue_norm2).fold(0.0, f64::max);
            let left = self.beta * (here.energy - force * here.gap - energy).abs();
            if is_there || (longest < 1e-6 && left < LEFT) {
                return Ok(at);
            }
            if longest < 1e-6 {
                return Err(here.on_the_crossing());
            }
            let step = plus(&vec![0.0; n], (longest / far).min(1.0), &step);
            let next = plus(&at, 1.0, &step);
            let merit = |of: &Local| of.energy + (force.abs() + 1.0) * of.gap.abs();
            let there = self.local(frame, &next);
            let Some(there) = there.filter(|there| merit(there) <= merit(&here) + 1e-11) else {
                longest = 0.3 * far.min(longest);
                continue;
            };
            let slope = |of: &Local| plus(&of.slope, -force, &of.normal);
            let change = minus(&slope(&there), &slope(&here));
            let pull = product(&k, &step);
            let [own, new] = [&pull, &change].map(|a| exact_dot_f64(&step, a));
            // Damped as by Powell, so that every curvature stays positive.
            let share = if new >= 0.2 * own {
                1.0
            } else {
                0.8 * own / (own - new)
            };
            let change = plus(&plus(&pull, -share, &pull), share, &change);
            let new = exact_dot_f64(&step, &change);
            for (cell, own_k) in k.iter_mut().enumerate() {
                let (i, j) = (cell / n, cell % n);
                *own_k += change[i] * change[j] / new - pull[i] * pull[j] / own;
            }
            longest = (2.0 * longest).min(LONGEST);
            (at, here) = (next, there);
        }
        Err(here.on_the_crossing())
    }

    /// What the harmonic width of a place misses along the crossing in the lengths of the bonds, from
    /// the classical integral in each direction. The integral ends at a pass to another place.
    /// `None` where the crossing has no width.
    fn along_bonds(&mut self, frame: &Frame, states: [&State; 2]) -> Option<Missed> {
        let n = frame.along.len();
        let here = Local::new(frame, &states.map(|own| (own.energy, own.gradient.clone())));
        let hessians = states.map(|state| &state.hessian[..]);
        let k = frame.curvatures(&mixed(here.share(), hessians));
        let normal = blue_norm2(&here.normal);
        let unit: Vec<f64> = here.normal.iter().map(|own| own / normal).collect();
        let pull = product(&k, &unit);
        let across = exact_dot_f64(&unit, &pull);
        let inside: Vec<f64> = (0..n * n)
            .map(|cell| (cell / n, cell % n))
            .map(|(i, j)| {
                k[i * n + j] - unit[i] * pull[j] - pull[i] * unit[j] + across * unit[i] * unit[j]
            })
            .collect();
        let (curvatures, columns) = linalg::eigh(&inside, n).ok()?;
        let directions: Vec<Vec<f64>> = (0..n)
            .map(|m| columns.iter().skip(m).step_by(n).copied().collect())
            .collect();
        let along_normal = |m: &usize| exact_dot_f64(&directions[*m], &unit).abs();
        let crossed = (0..n).max_by(|a, b| along_normal(a).total_cmp(&along_normal(b)));
        let mut missed = Missed::default();
        for m in (0..n).filter(|m| Some(*m) != crossed) {
            if curvatures[m] <= 0.0 {
                return None;
            }
            let width = 1.0 / (self.beta * curvatures[m]).sqrt();
            let sides = [-1.0, 1.0].map(|side| {
                let direction = plus(&vec![0.0; n], side, &directions[m]);
                self.side(frame, &k, &here, direction, (0.5 * width).min(STEP))
            });
            let [mut points, after] = sides;
            points.iter_mut().for_each(|(place, ..)| *place = -*place);
            points.reverse();
            points.push((0.0, 0.0, frame.volume(&frame.start()) / normal));
            points.extend(after);
            let harmonic = frame.volume(&frame.start()) / normal * width * (2.0 * PI).sqrt();
            missed = missed.plus(ln_certified(integral(&points) / harmonic));
        }
        Some(missed)
    }

    /// Points on the crossing on one side of a place, with the way there, the energy over `k_B T`
    /// and the weight.
    fn side(
        &mut self,
        frame: &Frame,
        k: &[f64],
        from: &Local,
        mut direction: Vec<f64>,
        step: f64,
    ) -> Vec<(f64, f64, f64)> {
        let mut points = Vec::new();
        let (mut at, mut way, mut highest) = (frame.start(), 0.0, 0.0);
        loop {
            let ahead = plus(&at, step, &direction);
            if !frame.is_bound(&ahead) {
                break;
            }
            let Some(there) = self.local(frame, &ahead) else {
                break;
            };
            // The energies follow the slopes back to the crossing, which is close.
            let size = exact_dot_f64(&there.normal, &there.normal);
            let back = plus(&frame.start(), -there.gap / size, &there.normal);
            let energy = there.energy
                + exact_dot_f64(&there.slope, &back)
                + 0.5 * exact_dot_f64(&back, &product(k, &back));
            let exponent = self.beta * (energy - from.energy);
            if exponent < highest {
                break;
            }
            highest = exponent;
            let next = plus(&ahead, 1.0, &back);
            way += blue_norm2(&minus(&next, &at));
            at = next;
            points.push((way, exponent, frame.volume(&at) / size.sqrt()));
            let across = exact_dot_f64(&direction, &there.normal) / size;
            direction = plus(&direction, -across, &there.normal);
            let length = blue_norm2(&direction);
            direction.iter_mut().for_each(|own| *own /= length);
            if exponent > TOP {
                break;
            }
        }
        points
    }

    /// The same as [`Self::along_bonds`] for the angles of a place, with the bonds at their lowest
    /// place on the crossing for each angle.
    fn along_angles(&mut self, bonds: &Bonds, x: &[f64], states: [&State; 2]) -> Option<Missed> {
        let frame = bonds.frame(x);
        let here = Local::new(
            &frame,
            &states.map(|own| (own.energy, own.gradient.clone())),
        );
        let hessian = mixed(here.share(), states.map(|state| &state.hessian[..]));
        let k = frame.curvatures(&hessian);
        let gap = minus(&states[0].gradient, &states[1].gradient);
        let mut missed = Missed::default();
        for angle in &bonds.angles {
            missed = missed.plus(self.along_angle(
                bonds,
                angle,
                (&frame, &here),
                (&hessian, &k),
                &gap,
            )?);
        }
        Some(missed)
    }

    fn along_angle(
        &mut self,
        bonds: &Bonds,
        turning: &([usize; 3], Vec<usize>),
        (frame, here): (&Frame, &Local),
        (hessian, k): (&[f64], &[f64]),
        gap: &[f64],
    ) -> Option<f64> {
        let x = &frame.x;
        let angle = angle_of(x, turning.0);
        let is_straight = angle > ON_A_LINE;
        let axis = axis_of(x, turning.0);
        let mut turn = vec![0.0; x.len()];
        for atom in &turning.1 {
            let from = valence::sub(valence::atom(x, *atom), valence::atom(x, turning.0[1]));
            turn[3 * atom..3 * atom + 3].copy_from_slice(&valence::cross(axis, from));
        }
        // The curvature along the turn when the bonds follow it on the crossing.
        let force = product(hessian, &turn);
        let following = Local {
            energy: 0.5 * exact_dot_f64(&turn, &force),
            slope: frame.slopes(&force),
            gap: exact_dot_f64(&turn, gap),
            normal: here.normal.clone(),
        };
        let curvature = 2.0 * following.step(k)?.2;
        if curvature <= 0.0 {
            return None;
        }
        let width = 1.0 / (self.beta * curvature).sqrt();
        let step = (0.5 * width).min(TURN);
        let weight = |steps: &[f64], normal: &[f64], angle: f64| {
            frame.volume(steps) / blue_norm2(normal) * angle.sin().max(0.0)
        };
        let mut side = |side: f64| {
            let mut points = Vec::new();
            let (mut at, mut way, mut highest) = (frame.start(), 0.0_f64, 0.0);
            let mut last = frame.start();
            'turn: loop {
                let next = (way + side * step).min(PI - angle);
                if next == way || angle + next < SMALLEST_ANGLE {
                    break;
                }
                way = next;
                let turned_frame = bonds.frame(&turned(x, turning, way));
                let before = at.clone();
                at = plus(&at, 1.0, &last);
                let mut found = None;
                for _ in 0..FOLLOWING {
                    if !frame.is_bound(&at) {
                        break 'turn;
                    }
                    let there = self.local(&turned_frame, &at);
                    let step = there.and_then(|there| there.step(k).map(|step| (there, step)));
                    let Some((there, (back, _, energy))) = step else {
                        break 'turn;
                    };
                    let far = blue_norm2(&back);
                    at = plus(&at, (LONGEST / far).min(1.0), &back);
                    if far < SETTLED {
                        found = Some((self.beta * (energy - here.energy), there.normal));
                        break;
                    }
                }
                // Bonds without a lowest place have left the valley of this place for another one.
                let Some((exponent, normal)) = found else {
                    break;
                };
                last = minus(&at, &before);
                if exponent < highest || !frame.is_bound(&at) {
                    break;
                }
                highest = exponent;
                points.push((way, exponent, weight(&at, &normal, angle + way)));
                if exponent > TOP {
                    break;
                }
            }
            points
        };
        let mut points = side(-1.0);
        points.reverse();
        points.push((0.0, 0.0, weight(&frame.start(), &here.normal, angle)));
        if !is_straight {
            points.extend(side(1.0));
        }
        let harmonic = match is_straight {
            true => width * width,
            false => angle.sin() * width * (2.0 * PI).sqrt(),
        };
        let harmonic = harmonic * frame.volume(&frame.start()) / blue_norm2(&here.normal);
        Some(ln_certified(integral(&points) / harmonic))
    }
}

/// The unit vector about which the last one of three atoms turns to a larger angle.
fn axis_of(x: &[f64], [i, middle, j]: [usize; 3]) -> [f64; 3] {
    let [one, other] =
        [i, j].map(|end| valence::sub(valence::atom(x, end), valence::atom(x, middle)));
    match angle_of(x, [i, middle, j]) > ON_A_LINE {
        true => valence::across(valence::unit(one).0)[0],
        false => valence::unit(valence::cross(one, other)).0,
    }
}

fn angle_of(x: &[f64], [i, middle, j]: [usize; 3]) -> f64 {
    let [i, middle, j] = [i, middle, j].map(|atom| valence::atom(x, atom));
    valence::angle([i, j], middle)
}

/// `x` after the atoms `turning` have turned about the middle one of three atoms.
fn turned(x: &[f64], (atoms, turning): &([usize; 3], Vec<usize>), by: f64) -> Vec<f64> {
    let axis = axis_of(x, *atoms);
    let middle = valence::atom(x, atoms[1]);
    let mut moved = x.to_vec();
    for atom in turning {
        let from = valence::sub(valence::atom(x, *atom), middle);
        let to = valence::add(middle, rotated(from, axis, by));
        moved[3 * atom..3 * atom + 3].copy_from_slice(&to);
    }
    moved
}

/// A vector after a turn by `angle` about the unit vector `axis`.
fn rotated(a: [f64; 3], axis: [f64; 3], angle: f64) -> [f64; 3] {
    let across = valence::cross(axis, a);
    let along = valence::dot(axis, a) * (1.0 - angle.cos());
    std::array::from_fn(|k| a[k] * angle.cos() + across[k] * angle.sin() + axis[k] * along)
}

/// What the row does with the other places.
pub(super) enum OtherPlaces {
    /// The rate gets the factor and the error.
    Counted(OtherPlacesRecord),
    /// The surfaces are those of the crossing point and tell nothing sure about another place.
    Seen(OtherPlacesRecord, f64),
}

impl Molecule {
    /// Logarithms of the rate through this crossing in transition-state theory: with classical
    /// vibrations, with those of quantum mechanics, and with the tunnelling through straight lines.
    fn log_rates(&self, beta: f64) -> Result<[f64; 3], SiError> {
        let crossing = CrossingPoint {
            coordinates: &self.crossing,
            energy: self.crossed[0].energy,
            gradients: self.crossed.each_ref().map(|state| &state.gradient[..]),
            hessians: self.crossed.each_ref().map(|state| &state.hessian[..]),
            coupling: 1.0,
        };
        let mut sums = [0.0; 3];
        for kind in &self.crossings.kinds {
            let masses = coordinate_masses(&kind.masses);
            // The rate leaves out `hbar^(-1/2)` of each rigid motion, and a place on a line has one
            // less of them than a bent one.
            let rigid = RigidSplit::new(&self.crossing, &masses, true)?.modes;
            let without_hbar = -0.5 * rigid as f64 * ln_certified(CLASSICAL);
            let rate =
                |hbar| na_tst_and_wc_rate(&crossing, &self.well(), &masses, beta, hbar, true);
            let (classical, quantum) = (rate(CLASSICAL)?, rate(1.0)?);
            let ways = self.crossings.ways(kind);
            let zero_point =
                ways * exp_certified(quantum.log_na_tst_rate - classical.log_na_tst_rate);
            // Only ratios of these rates count, so the largest kind needs no care.
            let own = exp_certified(classical.log_na_tst_rate);
            sums[0] += ways * own * exp_certified(without_hbar);
            sums[1] += zero_point * own;
            sums[2] += zero_point * own * exp_certified(quantum.t_onset_over_t.powi(3));
        }
        let logs = sums.map(ln_certified);
        match logs.iter().all(|log| log.is_finite()) {
            true => Ok(logs),
            false => Err(SiError::value(
                "the crossing has no rate that a number can hold",
            )),
        }
    }

    /// The other places of the crossing, or `None` where a sum over states has them already.
    ///
    /// The rate of another place is that of transition-state theory times what its harmonic widths
    /// miss, in the lengths of the bonds and in the angles. The crossing point has the rate of the row.
    ///
    /// The error is the sum of two parts, and none of them has a chosen number:
    /// - How much the zero-point energies and the tunnelling change the shares of the places.
    /// - The whole of what the harmonic widths miss, for each place by its share. For the crossing
    ///   point these are the bonds only, because the row has the bends of its own.
    ///
    /// A place whose rate is not known counts in the error with its Boltzmann factor.
    ///
    /// The places in `passed` have their part in the rate of the row and are left out.
    pub(super) fn other_places(
        &self,
        beta: f64,
        passed: &[PassedAngles],
    ) -> Result<Option<OtherPlaces>, SiError> {
        if self.has_coupling() {
            return Ok(None);
        }
        let bonds = Bonds::new(&self.elements, &self.crossing);
        if bonds.all.is_empty() {
            return Ok(None);
        }
        match &self.engines {
            Some(_) => self.places_of_engines(&bonds, beta, passed).map(Some),
            None => self.places_of_files(&bonds, beta),
        }
    }

    /// Whether an integral along one bend of the crossing point has passed the place `x`: its angle is
    /// in the range, and the crossing point has the bonds of `x` after the turn to that angle.
    fn is_passed(
        &self,
        search: &mut Search<'_>,
        (bonds, passed): (&Bonds, &[PassedAngles]),
        hessian: &[f64],
        x: &[f64],
    ) -> bool {
        passed.iter().any(|way| {
            let [i, middle, j] = way.atoms;
            let mut angles = bonds.angles.iter();
            let turning = angles.find(|(own, _)| [[i, middle, j], [j, middle, i]].contains(own));
            let angle = angle_of(x, way.atoms);
            let Some(turning) = turning.filter(|_| (way.range[0]..=way.range[1]).contains(&angle))
            else {
                return false;
            };
            let by = angle - angle_of(&self.crossing, way.atoms);
            let frame = bonds.frame(&turned(&self.crossing, turning, by));
            let there = search.descend(&frame, frame.start(), &frame.curvatures(hessian));
            there.is_ok_and(|steps| apart(&self.elements, &frame.at(&steps), x) < SAME)
        })
    }

    fn places_of_engines(
        &self,
        bonds: &Bonds,
        beta: f64,
        passed: &[PassedAngles],
    ) -> Result<OtherPlaces, SiError> {
        let Some(engines) = &self.engines else {
            return Err(super::no_engine());
        };
        let masses = coordinate_masses(&self.masses_amu);
        let mut both = |x: &[f64]| -> Option<Both> {
            let one = |state: usize| {
                let (energy, gradient) = engines.states[state].borrow_mut().one(x).ok()?;
                Some((energy - engines.zero, gradient))
            };
            Some([one(0)?, one(1)?])
        };
        let mut search = Search {
            both: &mut both,
            beta,
            crossing: self.crossed[0].energy,
        };
        let states = self.crossed.each_ref();
        let share = valence::seam_share(&self.crossed, &masses);
        let hessian = mixed(share, states.map(|state| &state.hessian[..]));
        let mut minimum = self.minimum.clone();
        rgmin::align_rigid(&mut minimum, &self.crossing, None, [false; 3]);
        let mut starts = vec![(self.crossing.clone(), true), (minimum, false)];
        let mut known = vec![self.crossing.clone()];
        let mut places: Vec<(Self, [f64; 3])> = Vec::new();
        let mut unknown = 0.0;
        let mut records = Vec::new();
        let mut next = 0;
        while next < starts.len().min(STARTS) {
            let (x, on_crossing) = starts[next].clone();
            next += 1;
            let frame = bonds.frame(&x);
            let changes = search.changes(&frame, &frame.start(), on_crossing);
            let mut near: Vec<Vec<f64>> = changes.iter().map(|steps| frame.at(steps)).collect();
            near.extend(search.turns(bonds, &x, on_crossing));
            for x in near {
                let whole = Frame::whole(&x);
                let lowest = search.descend(&whole, whole.start(), &hessian);
                let x = match lowest {
                    Ok(steps) => whole.at(&steps),
                    Err(energy) => {
                        unknown += exp_certified(-beta * (energy - search.crossing));
                        continue;
                    }
                };
                if known
                    .iter()
                    .any(|own| apart(&self.elements, own, &x) < SAME)
                {
                    continue;
                }
                known.push(x.clone());
                starts.push((x.clone(), true));
                if self.is_passed(&mut search, (bonds, passed), &hessian, &x) {
                    continue;
                }
                let place = lowest_crossing(&engines.states, &self.elements, &x, &masses)
                    .and_then(|(_, x, states)| self.at_place(&x, states))
                    .and_then(|place| Ok((place.log_rates(beta)?, place)));
                match place {
                    Ok((rates, place)) => {
                        if place.crossed[0].energy < search.top() {
                            places.push((place, rates));
                        }
                    }
                    Err(_) => {
                        let energy = (search.both)(&x).map_or(f64::INFINITY, |[own, _]| own.0);
                        unknown += exp_certified(-beta * (energy - search.crossing));
                        records.push(PlaceRecord::new(energy - search.crossing, None, &x));
                    }
                }
            }
        }
        // What the widths miss. The bends of the crossing point are in the row already.
        let own_width = search.along_bonds(&bonds.frame(&self.crossing), states);
        let widths: Vec<Option<Missed>> = (places.iter())
            .map(|(place, _)| {
                let states = place.crossed.each_ref();
                let along = search.along_bonds(&bonds.frame(&place.crossing), states)?;
                Some(along.and(search.along_angles(bonds, &place.crossing, states)?))
            })
            .collect();
        let own = self.log_rates(beta);
        let ratios = |which: usize| -> Vec<f64> {
            let own = own.as_ref().map_or(f64::NAN, |own| own[which]);
            let others = places.iter().zip(&widths).map(|((_, rates), width)| {
                exp_certified(rates[which] - own + width.map_or(0.0, |width| width.sum))
            });
            std::iter::once(1.0).chain(others).collect()
        };
        let [classical, quantum, tunnelling] =
            [0, 1, 2].map(|which| ln_certified(exact_sum_f64(&ratios(which))));
        let (log_factor, of_shares) = match places.is_empty() {
            true => (0.0, 0.0),
            false => (
                quantum,
                (quantum - classical).abs() + (tunnelling - quantum).abs(),
            ),
        };
        let shares: Vec<f64> = match places.is_empty() {
            true => vec![1.0],
            false => (ratios(1).iter())
                .map(|ratio| ratio * exp_certified(-quantum))
                .collect(),
        };
        let all = std::iter::once(&own_width).chain(&widths);
        let missed: Option<Vec<f64>> = (all.zip(&shares))
            .map(|(width, share)| width.map(|width| share * width.size))
            .collect();
        let of_unknown = ln_certified(1.0 + unknown * exp_certified(-log_factor));
        let error = missed.map(|missed| of_shares + exact_sum_f64(&missed) + of_unknown);
        for ((place, _), share) in places.iter().zip(&shares[1..]) {
            let energy = place.crossed[0].energy - search.crossing;
            records.push(PlaceRecord::new(energy, Some(*share), &place.crossing));
        }
        Ok(OtherPlaces::Counted(OtherPlacesRecord {
            ln_factor: Some(log_factor),
            ln_error: error.filter(|error| error.is_finite()),
            places: records,
        }))
    }

    /// This molecule with another crossing point, on the quadratic surfaces of that point.
    fn at_place(&self, x: &[f64], mut states: [State; 2]) -> Result<Self, SiError> {
        let zero = self.engines.as_ref().map_or(0.0, |engines| engines.zero);
        states.iter_mut().for_each(|state| state.energy -= zero);
        Self::new(
            &self.masses_amu,
            (
                self.elements.clone(),
                self.minimum.clone(),
                self.reactant.clone(),
            ),
            (self.elements.clone(), x.to_vec(), states),
            None,
        )
    }

    /// The other places of the quadratic surfaces at the crossing point. How far these hold is not
    /// known, so the rate does not have the places.
    fn places_of_files(&self, bonds: &Bonds, beta: f64) -> Result<Option<OtherPlaces>, SiError> {
        let masses = coordinate_masses(&self.masses_amu);
        let frame = bonds.frame(&self.crossing).without_rigid_motions(&masses)?;
        let n = frame.along.len();
        let states = self.crossed.each_ref();
        let curvatures = states.map(|state| frame.curvatures(&state.hessian));
        let mut both = |x: &[f64]| -> Option<Both> {
            let step = minus(x, &self.crossing);
            Some(states.map(|state| {
                let force = product(&state.hessian, &step);
                let gradient = plus(&state.gradient, 1.0, &force);
                let energy = exact_dot_f64(&state.gradient, &step);
                (
                    state.energy + energy + 0.5 * exact_dot_f64(&step, &force),
                    gradient,
                )
            }))
        };
        let mut search = Search {
            both: &mut both,
            beta,
            crossing: states[0].energy,
        };
        let mut starts = vec![(frame.start(), true)];
        let here = search.local(&frame, &frame.start());
        let bottom = here.and_then(|here| linalg::solve(&curvatures[0], n, &here.slope).ok());
        let bottom = bottom.map(|step| plus(&frame.start(), -1.0, &step));
        starts.extend(
            bottom
                .filter(|own| frame.is_bound(own))
                .map(|own| (own, false)),
        );
        // Logarithm of the classical rate through a place, up to a constant. `None` where it is not
        // the lowest point next to it.
        let log_rate = |search: &mut Search<'_>, steps: &[f64]| -> Option<f64> {
            let there = search.local(&frame, steps)?;
            let k = mixed(there.share(), curvatures.each_ref().map(|own| &own[..]));
            let normal = linalg::solve(&k, n, &there.normal).ok()?;
            let (values, _) = linalg::eigh(&k, n).ok()?;
            let width = values.iter().product::<f64>() * exact_dot_f64(&there.normal, &normal);
            (width > 0.0).then(|| {
                ln_certified(frame.volume(steps))
                    - 0.5 * ln_certified(width)
                    - beta * (there.energy - search.crossing)
            })
        };
        let Some(own) = log_rate(&mut search, &frame.start()) else {
            return Ok(None);
        };
        let mut known = vec![self.crossing.clone()];
        let mut found: Vec<(Vec<f64>, f64, f64)> = Vec::new();
        let mut next = 0;
        while next < starts.len().min(STARTS) {
            let (start, on_crossing) = starts[next].clone();
            next += 1;
            for change in search.changes(&frame, &start, on_crossing) {
                let k = mixed(0.5, curvatures.each_ref().map(|own| &own[..]));
                let Ok(steps) = search.descend(&frame, change, &k) else {
                    continue;
                };
                let x = frame.at(&steps);
                if known
                    .iter()
                    .any(|own| apart(&self.elements, own, &x) < SAME)
                {
                    continue;
                }
                known.push(x.clone());
                starts.push((steps.clone(), true));
                let energy = search.local(&frame, &steps).map(|there| there.energy);
                let rate = log_rate(&mut search, &steps).filter(|_| frame.is_bound(&steps));
                if let Some((rate, energy)) = rate.zip(energy) {
                    found.push((x, energy - search.crossing, rate - own));
                }
            }
        }
        if found.is_empty() {
            return Ok(None);
        }
        let others = found.iter().map(|(_, _, log)| exp_certified(*log));
        let sum = 1.0 + exact_sum_f64(&others.collect::<Vec<_>>());
        let record = |(x, energy, log): &(Vec<f64>, f64, f64)| {
            PlaceRecord::new(*energy, Some(exp_certified(*log) / sum), x)
        };
        let places = OtherPlacesRecord {
            ln_factor: None,
            ln_error: None,
            places: found.iter().map(record).collect(),
        };
        Ok(Some(OtherPlaces::Seen(places, ln_certified(sum))))
    }
}

impl GoldenRecord {
    /// A row whose search for the places failed has no known error.
    pub(super) fn without_places(self, error: &SiError) -> Self {
        let warning = format!("the search for other places of the crossing failed: {error}");
        Self {
            status: "approximate",
            ln_rate_error: None,
            target_met: self.target_met.map(|_| false),
            warning: joined(self.warning.into_iter().chain([warning])),
            ..self
        }
    }

    /// The row with the rate through the other places. A row without a rate stays as it is.
    pub(super) fn with_other_places(self, places: OtherPlaces) -> Self {
        if self.rate_per_s.is_none() {
            return self;
        }
        let approximate = |row: Self, warning: String| Self {
            status: "approximate",
            target_met: row.target_met.map(|_| false),
            warning: joined(row.warning.into_iter().chain([warning])),
            ..row
        };
        match places {
            OtherPlaces::Counted(found) => {
                let factor = found.ln_factor.unwrap_or(0.0);
                let error = self.ln_rate_error.zip(found.ln_error).map(|(a, b)| a + b);
                let scaled = |rate: Option<f64>| match factor {
                    0.0 => rate,
                    _ => rate.map(|rate| rate * exp_certified(factor)),
                };
                let was_known = self
                    .ln_rate_error
                    .is_some_and(|own| own <= valence::LARGEST_ERROR);
                let row = Self {
                    rate_per_s: scaled(self.rate_per_s),
                    classical_rate_per_s: scaled(self.classical_rate_per_s),
                    ln_rate: self.ln_rate.map(|log| log + factor),
                    ln_rate_error: error,
                    ..self
                };
                let row = match error {
                    None if found.ln_error.is_none() => approximate(
                        row,
                        "the states cross on a line or a surface that has no width of its own in \
                         the lengths of the bonds, so the error of the rate is not known"
                            .to_string(),
                    ),
                    Some(error) if was_known && error > valence::LARGEST_ERROR => approximate(
                        row,
                        "the crossing is not harmonic in the lengths of the bonds, or another place \
                         of it has a part of the rate that is not sure, and the error of the rate \
                         is above a factor of 2"
                            .to_string(),
                    ),
                    _ => row,
                };
                Self {
                    other_places: Some(found),
                    ..row
                }
            }
            OtherPlaces::Seen(found, missed) => {
                let row = match self.ln_rate_error {
                    Some(error) if missed <= error => Self {
                        ln_rate_error: Some(error + missed),
                        ..self
                    },
                    _ => {
                        let warning = format!(
                            "the quadratic surfaces cross again where the bonds have other lengths, \
                             and with that place the rate would be {:.1} times as large. The files do \
                             not show whether the molecule has this crossing. The rate does not have \
                             it, and its error is not known",
                            exp_certified(missed)
                        );
                        let row = Self {
                            ln_rate_error: None,
                            ..self
                        };
                        approximate(row, warning)
                    }
                };
                Self {
                    other_places: Some(found),
                    ..row
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::sync::Arc;

    use super::super::{Engines, State};
    use super::*;
    use crate::units::KB_HARTREE;
    use crate::workflow::EngineEval;
    use crate::RgpotGate;

    const BETA: f64 = 1.0 / (KB_HARTREE * 1_000.0);
    const COUPLING: f64 = 1e-4;
    /// Both bonds in bohr and the cosine of the angle at the minimum.
    const BOTTOM: [f64; 3] = [2.3, 2.3, -0.8];
    /// Where the states cross in the first bond.
    const CROSSED: f64 = 2.6;

    /// An energy over both bonds and the cosine, with its slopes.
    type Curve = Arc<dyn Fn([f64; 3]) -> (f64, [f64; 3]) + Send + Sync>;

    fn place([a, b, z]: [f64; 3]) -> Vec<f64> {
        let across = a * (1.0 - z * z).sqrt();
        vec![across, 0.0, a * z, 0.0, 0.0, 0.0, 0.0, 0.0, b]
    }

    fn angle_at(z: f64) -> f64 {
        z.acos()
    }

    fn engine(curve: Curve) -> EngineEval {
        Box::new(move |x: &[f64]| {
            let ends = [0, 2].map(|end| valence::sub(valence::atom(x, end), valence::atom(x, 1)));
            let [(one, a), (other, b)] = ends.map(valence::unit);
            let z = valence::dot(one, other);
            let (energy, [of_a, of_b, of_z]) = curve([a, b, z]);
            let mut gradient = vec![0.0; 9];
            for k in 0..3 {
                gradient[k] = of_a * one[k] + of_z * (other[k] - z * one[k]) / a;
                gradient[6 + k] = of_b * other[k] + of_z * (one[k] - z * other[k]) / b;
                gradient[3 + k] = -gradient[k] - gradient[6 + k];
            }
            Ok((energy, gradient))
        })
    }

    fn spring(constant: f64, step: f64) -> (f64, f64) {
        (0.5 * constant * step * step, constant * step)
    }

    fn well([a, b, z]: [f64; 3]) -> (f64, [f64; 3]) {
        let parts = [
            spring(0.45, a - BOTTOM[0]),
            spring(0.5, b - BOTTOM[1]),
            spring(0.2, z - BOTTOM[2]),
        ];
        (parts.iter().map(|own| own.0).sum(), parts.map(|own| own.1))
    }

    /// The reactant with another energy in one of the three coordinates.
    fn with(which: usize, own: impl Fn(f64) -> (f64, f64) + Send + Sync + 'static) -> Curve {
        Arc::new(move |q| {
            let mut plain = q;
            plain[which] = BOTTOM[which];
            let (energy, mut slopes) = well(plain);
            let (more, slope) = own(q[which]);
            slopes[which] = slope;
            (energy + more, slopes)
        })
    }

    /// `reactant` and a product that is above it by `gap` of the first bond.
    fn molecule(reactant: Curve, gap: fn(f64) -> (f64, f64), at: [f64; 3]) -> Molecule {
        let below = reactant.clone();
        let product: Curve = Arc::new(move |q| {
            let (energy, mut slopes) = below(q);
            let (more, slope) = gap(q[0]);
            slopes[0] += slope;
            (energy + more, slopes)
        });
        let states = [reactant, product].map(|curve| RefCell::new(RgpotGate::new(engine(curve))));
        let elements = || ["C", "O", "N"].map(String::from).to_vec();
        let minimum = place(BOTTOM);
        let bottom = State::of_engine(&states[0], &minimum).unwrap();
        let x = place(at);
        let crossed = [0, 1].map(|state| State::of_engine(&states[state], &x).unwrap());
        Molecule::new(
            &[400.0, 1500.0, 900.0],
            (elements(), minimum, bottom),
            (elements(), x, crossed),
            Some(Engines::new(states, 0.0, 0)),
        )
        .unwrap()
    }

    fn once(a: f64) -> (f64, f64) {
        (-0.2 * (a - CROSSED), -0.2)
    }

    /// The states cross at 2.02 bohr once more.
    const AGAIN: f64 = 2.02;

    fn twice(a: f64) -> (f64, f64) {
        let [one, other] = [a - CROSSED, a - AGAIN];
        (0.4 * one * other, 0.4 * (one + other))
    }

    fn counted(molecule: &Molecule, passed: &[PassedAngles]) -> OtherPlacesRecord {
        match molecule.other_places(BETA, passed).unwrap() {
            Some(OtherPlaces::Counted(found)) => found,
            _ => panic!("engines have a rate for each place"),
        }
    }

    #[test]
    fn a_second_place_in_a_bond_has_its_share_of_the_rate() {
        let found = counted(
            &molecule(Arc::new(well), twice, [CROSSED, BOTTOM[1], BOTTOM[2]]),
            &[],
        );
        let energy = |a: f64| spring(0.45, a - BOTTOM[0]).0;
        let ratio = (AGAIN / CROSSED).powi(2) * (BETA * (energy(CROSSED) - energy(AGAIN))).exp();
        // The cosine of the bend ends at the straight molecule.
        let bend = (0..2_000).map(|step| 1e-3 * (f64::from(step) + 0.5) - 1.0);
        let bend = bend.map(|z| (-BETA * spring(0.2, z - BOTTOM[2]).0).exp() * 1e-3);
        let ratio = ratio * bend.sum::<f64>() / (2.0 * PI / (BETA * 0.2)).sqrt();
        let off = found.ln_factor.unwrap() - (1.0 + ratio).ln();
        assert!(off.abs() < 0.01, "{off} {found:?}");
        assert_eq!(found.places.len(), 1);
        let share = found.places[0].share.unwrap();
        assert!((share - ratio / (1.0 + ratio)).abs() < 0.01, "{share}");
        assert!(found.ln_error.unwrap() < 0.2, "{found:?}");
    }

    #[test]
    fn a_molecule_with_one_place_keeps_its_rate() {
        let one = || molecule(Arc::new(well), once, [CROSSED, BOTTOM[1], BOTTOM[2]]);
        let (alone, _) = one().from_the_minimum(1_000.0, COUPLING, true);
        let (row, _) = one().row_of_paths(1_000.0, COUPLING, true);
        let found = row.other_places.unwrap();
        assert_eq!((found.places.len(), found.ln_factor), (0, Some(0.0)));
        assert_eq!(row.ln_rate, alone.ln_rate);
        assert_eq!(row.rate_per_s, alone.rate_per_s);
        assert!(row.ln_rate_error > alone.ln_rate_error);
        assert!(row.engine_calls > alone.engine_calls);
    }

    /// A bend with two wells of different depths, and no change of any bond between them.
    const BENDS: [f64; 2] = [-0.8, -0.3];

    fn two_bends(z: f64) -> (f64, f64) {
        let [one, other] = BENDS.map(|own| z - own);
        let height = 0.02 / 0.25_f64.powi(4);
        (
            height * (one * other).powi(2) + 0.002 * one,
            2.0 * height * one * other * (one + other) + 0.002,
        )
    }

    /// The rule for the bend of a crossing and this one must not both have the same place, and none
    /// of them may leave it to the other.
    #[test]
    fn a_place_that_differs_by_its_bend_counts_unless_an_integral_has_passed_it() {
        let lowest = |from: f64| {
            let slope = |z: f64| two_bends(z).1;
            let (mut low, mut high) = (from - 0.05, from + 0.05);
            assert!(slope(low) < 0.0 && slope(high) > 0.0);
            for _ in 0..60 {
                let middle = 0.5 * (low + high);
                match slope(middle) > 0.0 {
                    true => high = middle,
                    false => low = middle,
                }
            }
            low
        };
        let [own, other] = BENDS.map(lowest);
        let bent = molecule(with(2, two_bends), once, [CROSSED, BOTTOM[1], own]);
        // The integral of the other well from the pass on, over the harmonic width of this one.
        let curvature = (two_bends(own + 1e-4).1 - two_bends(own - 1e-4).1) / 2e-4;
        let height = |z: f64| (BETA * (two_bends(own).0 - two_bends(z).0)).exp();
        let pass = (-60..=-50)
            .map(|step| 0.01 * f64::from(step))
            .min_by(|a, b| height(*a).total_cmp(&height(*b)));
        let pass = pass.unwrap();
        let steps = (0..1_000).map(|step| height(pass + 1e-3 * (f64::from(step) + 0.5)) * 1e-3);
        let ratio = steps.sum::<f64>() / (2.0 * PI / (BETA * curvature)).sqrt();
        let way = |atoms: [usize; 3], to: f64| PassedAngles {
            atoms,
            range: [angle_at(to), angle_at(own - 0.1)],
        };
        let all = [];
        let up_to_the_pass = [way([0, 1, 2], -0.55)];
        for passed in [&all[..], &up_to_the_pass[..]] {
            let found = counted(&bent, passed);
            assert_eq!(found.places.len(), 1, "{found:?}");
            let off = found.ln_factor.unwrap() - (1.0 + ratio).ln();
            assert!(off.abs() < 0.05, "{off} {found:?}");
        }
        for atoms in [[0, 1, 2], [2, 1, 0]] {
            let found = counted(&bent, &[way(atoms, other + 0.1)]);
            assert_eq!((found.places.len(), found.ln_factor), (0, Some(0.0)));
        }
    }

    /// A straight place next to a bent one has one rotation less. Heavy atoms have no part of the
    /// error from that.
    #[test]
    fn a_straight_place_of_heavy_atoms_has_no_error_from_its_zero_point_energy() {
        // Lowest at the bend of the minimum, with a pass at -0.92 and an end at -1 that is lower.
        let wells = |z: f64| {
            let [one, other] = [z - BOTTOM[2], z + 0.98];
            (10.0 * one * one * other, 10.0 * one * (one + 2.0 * other))
        };
        let bent = molecule(with(2, wells), once, [CROSSED, BOTTOM[1], BOTTOM[2]]);
        let found = counted(&bent, &[]);
        assert_eq!(found.places.len(), 1, "{found:?}");
        let share = found.places[0].share.unwrap();
        assert!(share > 0.2 && found.ln_error.unwrap() < 1.0, "{found:?}");
    }

    /// The bond stays in the range of angles here and has another length, so no integral along the
    /// bend can have this place.
    #[test]
    fn an_integral_along_the_bend_does_not_hide_a_place_in_a_bond() {
        let two = molecule(Arc::new(well), twice, [CROSSED, BOTTOM[1], BOTTOM[2]]);
        let passed = PassedAngles {
            atoms: [0, 1, 2],
            range: [SMALLEST_ANGLE, PI],
        };
        let found = counted(&two, &[passed]);
        assert_eq!(found.places.len(), 1);
        assert_eq!(found.ln_factor, counted(&two, &[]).ln_factor);
    }

    #[test]
    fn a_crossing_that_is_flat_along_a_bond_has_a_larger_error() {
        let flat = |b: f64| {
            let step = b - BOTTOM[1];
            (
                0.5 * 0.03 * step * step + 2.0 * step.powi(4),
                0.03 * step + 8.0 * step.powi(3),
            )
        };
        let error = |curve: Curve| {
            let one = molecule(curve, once, [CROSSED, BOTTOM[1], BOTTOM[2]]);
            counted(&one, &[]).ln_error.unwrap()
        };
        let harmonic = error(Arc::new(well));
        let flat = error(with(1, flat));
        assert!(harmonic < 0.03 && flat > 0.4, "{harmonic} {flat}");
    }

    #[test]
    fn a_file_with_a_second_place_has_no_known_error() {
        let mut files = molecule(Arc::new(well), twice, [CROSSED, BOTTOM[1], BOTTOM[2]]);
        files.engines = None;
        let (alone, _) = files.from_the_minimum(1_000.0, COUPLING, true);
        let (row, _) = files.row_of_paths(1_000.0, COUPLING, true);
        assert_eq!((row.status, row.ln_rate_error), ("approximate", None));
        assert_eq!(row.ln_rate, alone.ln_rate);
        let warning = row.warning.unwrap();
        assert!(warning.contains("cross again"), "{warning}");
        let found = row.other_places.unwrap();
        assert_eq!((found.places.len(), found.ln_factor), (1, None));

        let mut files = molecule(Arc::new(well), once, [CROSSED, BOTTOM[1], BOTTOM[2]]);
        files.engines = None;
        assert!(files.other_places(BETA, &[]).unwrap().is_none());
    }

    #[test]
    fn a_bond_in_a_ring_is_not_followed() {
        let elements = ["C", "C", "C", "H"].map(String::from);
        let ring = [0.0, 0.0, 0.0, 2.8, 0.0, 0.0, 1.4, 2.4, 0.0, 1.4, 4.4, 0.0];
        let bonds = Bonds::new(&elements, &ring);
        let ends: Vec<[usize; 2]> = bonds.all.iter().map(|(ends, _)| *ends).collect();
        assert_eq!(ends, [[2, 3]]);
    }

    /// Two equal bonds of which either can break. The program has both in its number of ways.
    #[test]
    fn a_place_with_the_equal_atoms_exchanged_is_the_same_one() {
        let elements = ["O", "C", "O"].map(String::from);
        let [one, other] = [[2.6, 2.3, -0.8], [2.3, 2.6, -0.8]].map(place);
        assert!(apart(&elements, &one, &other) < 1e-9);
        assert!(apart(&elements, &one, &place([2.6, 2.4, -0.8])) > SAME);
    }
}
