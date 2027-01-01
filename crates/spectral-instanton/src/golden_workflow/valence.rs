//! The minimum or the lowest crossing behind the structure of a file, from its gradients and
//! Hessians alone.
//!
//! Forces are left on the bonds of a structure that is not quite optimized. The Cartesian
//! Hessian there has them too: a bond that pulls with the force `f` bends the surface by `f / r`
//! across it. A methyl group turns across three such bonds, and what they add is as large as the
//! curvature of the turn itself. The Cartesian harmonic surface so has a turn that is much too
//! soft or none at all, and its minimum is several bohr away where the true one is next to the
//! structure.
//!
//! In lengths, angles and torsions a leftover force on a bond is a slope along the bond only.
//! [`point_behind`] writes each surface to second order in these coordinates, goes to the
//! minimum of one or to the lowest crossing of two, and takes the Hessians there.
//!
//! The errors that this leaves were measured with GFN2-xTB for 64 molecules with 3 to 14 atoms,
//! optimized to five thresholds from six structures each. The constants of
//! [`Doubted::log_error`] come from the minima of half of the molecules. For the other half the
//! error covers the difference from the tightly optimized molecule in at least 99 % of the cases,
//! at 200 K and at 600 K, where it is below [`LARGEST_ERROR`]. The crossing points had no part in
//! the constants.

use std::f64::consts::{LN_2, PI};

use ndarray::{Array1, Array2, Axis};
use readcon_core::helpers::symbol_to_atomic_number;
use rgsafemath_core::{blue_norm2, exact_dot_f64, exact_sum_f64};

use super::molecule::State;
use super::INVERSE_CM;
use crate::error::SiError;
use crate::linalg;
use crate::nonadiabatic_lobatto::{
    largest_component, mass_weighted, per_root_mass, row_major, RigidSplit,
};
use crate::spin_boson::log_vibrational_partition;
use crate::units::BOHR_TO_ANGSTROM;
use crate::ward::ward_project_hessian;

/// Error of `ln k` by the structure from which a rate is only approximate, a factor of two.
pub(super) const LARGEST_ERROR: f64 = LN_2;
/// Largest slope in hartree/bohr of a structure that is the point itself.
const STATIONARY: f64 = 1e-9;
/// Largest distance in bohr of such a structure from the seam of its two states.
const ON_SEAM: f64 = 1e-6;
/// Curvature in hartree/bohr^2 of a stretched bond, which makes a slope of a distance.
const STRETCH: f64 = 0.5;
/// Distance of two bound atoms over the sum of their radii.
const BOUND: f64 = 1.3;
/// Radius in angstrom of an element after radon or of no element.
const OTHER_RADIUS: f64 = 1.5;
/// Angle in degrees from which three atoms are on a line and a torsion about them has no meaning.
const STRAIGHT: f64 = 170.0;
/// The same for a molecule of which all atoms may be on one line. Below `ON_LINE` the forces decide
/// about it: they pull a bent structure of a linear molecule onto the line, and by the Hessian not
/// more than `OFF_LINE` of the pull is left there. A bent minimum has no such forces.
const LINEAR: f64 = 160.0;
const ON_LINE: f64 = 179.0;
const OFF_LINE: f64 = 0.5;
/// Exponent `a` in 1/bohr of `(1 - exp(-a (r - r0))) / a`, in which the energy of a bond is
/// close to a parabola. Bonds between light atoms have about this one.
const BOND_EXPONENT: f64 = 1.0;
/// Decay in 1/bohr of the curvature of an angle with the lengths of its bonds.
const ANGLE_DECAY: f64 = 1.0;
/// Step in bohr of the differences that give the second derivatives of a coordinate.
const STEP: f64 = 2e-4;
/// Longest step of an atom in bohr on the way to the minimum, and the last one.
const LONGEST_STEP: f64 = 0.3;
const FOUND: f64 = 1e-9;
const STEPS: usize = 60;
/// Distance of an atom from the structure in bohr at which the surface has no meaning.
const FARTHEST: f64 = 1.5;
/// Singular value of the derivatives of the coordinates over the largest one, below which the
/// coordinates miss a motion of the molecule.
const COMPLETE: f64 = 1e-6;
/// Relative error of a curvature over its relative change between the two harmonic surfaces.
const CHANGE_SHARE: f64 = 1.5;
/// Way in bohr along a soft vibration that changes its curvature by all of it.
const SOFT_WAY: f64 = 0.2;
/// A vibration below this wavenumber is soft, in cm^-1.
const SOFT: f64 = 300.0;
/// Lowest wavenumber in cm^-1 of a vibration that the file says nothing about. Where a file does not
/// show the point, that is each one below `UNSURE`.
const LOWEST: f64 = 10.0;
const UNSURE: f64 = 100.0;

/// Covalent radii in angstrom of Cordero et al., doi:10.1039/b801115j, from hydrogen to radon.
#[rustfmt::skip]
const RADII: [f64; 86] = [
    0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58, 1.66, 1.41,
    1.21, 1.11, 1.07, 1.05, 1.02, 1.06, 2.03, 1.76, 1.70, 1.60, 1.53, 1.39,
    1.39, 1.32, 1.26, 1.24, 1.32, 1.22, 1.22, 1.20, 1.19, 1.20, 1.20, 1.16,
    2.20, 1.95, 1.90, 1.75, 1.64, 1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44,
    1.42, 1.39, 1.39, 1.38, 1.39, 1.40, 2.44, 2.15, 2.07, 2.04, 2.03, 2.01,
    1.99, 1.98, 1.98, 1.96, 1.94, 1.92, 1.92, 1.89, 1.90, 1.87, 1.87, 1.75,
    1.70, 1.62, 1.51, 1.44, 1.41, 1.36, 1.36, 1.32, 1.45, 1.46, 1.48, 1.40,
    1.50, 1.50,
];

type Vector = [f64; 3];

fn sub(a: Vector, b: Vector) -> Vector {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add(a: Vector, b: Vector) -> Vector {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn times(a: Vector, factor: f64) -> Vector {
    a.map(|value| value * factor)
}

fn dot(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Vector, b: Vector) -> Vector {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The direction of a vector and its length.
fn unit(a: Vector) -> (Vector, f64) {
    let length = blue_norm2(&a);
    (times(a, 1.0 / length), length)
}

/// Two directions across `axis`.
fn across(axis: Vector) -> [Vector; 2] {
    let smallest = (0..3).min_by(|a, b| axis[*a].abs().total_cmp(&axis[*b].abs()));
    let mut other = [0.0; 3];
    other[smallest.unwrap_or(0)] = 1.0;
    let (first, _) = unit(cross(axis, other));
    [first, cross(axis, first)]
}

fn atom(x: &[f64], index: usize) -> Vector {
    [x[3 * index], x[3 * index + 1], x[3 * index + 2]]
}

fn angle(ends: [Vector; 2], middle: Vector) -> f64 {
    let [(a, _), (b, _)] = ends.map(|end| unit(sub(end, middle)));
    rgsafemath_core::atan2_certified(blue_norm2(&cross(a, b)), dot(a, b))
}

/// What a coordinate measures, with the numbers of its atoms.
#[derive(Clone, Debug)]
enum Kind {
    Bond([usize; 2]),
    /// The middle atom is the second one.
    Angle([usize; 3]),
    /// The cosine of an angle, in which the energy is smooth on both sides of a straight line.
    Cosine([usize; 3]),
    /// The bend of a straight angle along a direction.
    Bend([usize; 3], Vector),
    Torsion([usize; 4]),
    /// Sine of the angle between the first bond and the plane of the two others. The atom that
    /// they share is the second one.
    OutOfPlane([usize; 4]),
}

impl Kind {
    fn atoms(&self) -> &[usize] {
        match self {
            Self::Bond(atoms) => atoms,
            Self::Angle(atoms) | Self::Cosine(atoms) | Self::Bend(atoms, _) => atoms,
            Self::Torsion(atoms) | Self::OutOfPlane(atoms) => atoms,
        }
    }

    /// The bonds that hold the coordinate, as places in [`Self::atoms`].
    fn bonds(&self) -> &'static [[usize; 2]] {
        match self {
            Self::Angle(_) | Self::Cosine(_) | Self::Bend(..) => &[[0, 1], [2, 1]],
            Self::OutOfPlane(_) => &[[0, 1], [2, 1], [3, 1]],
            Self::Bond(_) | Self::Torsion(_) => &[],
        }
    }

    /// The value at the places `x` of the atoms, and its gradient.
    fn value(&self, x: &[Vector]) -> (f64, Vec<Vector>) {
        match self {
            Self::Bond(_) => {
                let (u, length) = unit(sub(x[0], x[1]));
                (length, vec![u, times(u, -1.0)])
            }
            Self::Angle(_) => {
                let (u, a) = unit(sub(x[0], x[1]));
                let (v, b) = unit(sub(x[2], x[1]));
                let (cos, sin) = (dot(u, v), blue_norm2(&cross(u, v)));
                let first = times(sub(times(u, cos), v), 1.0 / (a * sin));
                let last = times(sub(times(v, cos), u), 1.0 / (b * sin));
                let middle = times(add(first, last), -1.0);
                (
                    rgsafemath_core::atan2_certified(sin, cos),
                    vec![first, middle, last],
                )
            }
            Self::Cosine(_) => {
                let (u, a) = unit(sub(x[0], x[1]));
                let (v, b) = unit(sub(x[2], x[1]));
                let cos = dot(u, v);
                let first = times(sub(v, times(u, cos)), 1.0 / a);
                let last = times(sub(u, times(v, cos)), 1.0 / b);
                let middle = times(add(first, last), -1.0);
                (cos, vec![first, middle, last])
            }
            Self::Bend(_, along) => {
                let (u, a) = unit(sub(x[0], x[1]));
                let (v, b) = unit(sub(x[2], x[1]));
                let side = |u: Vector, length: f64| {
                    times(sub(*along, times(u, dot(*along, u))), 1.0 / length)
                };
                let (first, last) = (side(u, a), side(v, b));
                let middle = times(add(first, last), -1.0);
                (dot(*along, add(u, v)), vec![first, middle, last])
            }
            Self::Torsion(_) => {
                let (f, g, h) = (sub(x[0], x[1]), sub(x[1], x[2]), sub(x[3], x[2]));
                let (a, b) = (cross(f, g), cross(h, g));
                let length = blue_norm2(&g);
                let (aa, bb) = (dot(a, a), dot(b, b));
                let value =
                    rgsafemath_core::atan2_certified(dot(cross(b, a), g) / length, dot(a, b));
                let first = times(a, -length / aa);
                let last = times(b, length / bb);
                let middle = sub(
                    times(a, dot(f, g) / (aa * length)),
                    times(b, dot(h, g) / (bb * length)),
                );
                let second = sub(middle, first);
                let third = times(add(middle, last), -1.0);
                (value, vec![first, second, third, last])
            }
            Self::OutOfPlane(_) => {
                let (a, la) = unit(sub(x[0], x[1]));
                let (b, lb) = unit(sub(x[2], x[1]));
                let (d, ld) = unit(sub(x[3], x[1]));
                let (normal, length) = unit(cross(b, d));
                let sine = dot(a, normal);
                let turn = times(sub(a, times(normal, sine)), 1.0 / length);
                let across = |force: Vector, u: Vector, length: f64| {
                    times(sub(force, times(u, dot(force, u))), 1.0 / length)
                };
                let first = across(normal, a, la);
                let third = across(cross(d, turn), b, lb);
                let last = across(cross(turn, b), d, ld);
                let second = times(add(add(first, third), last), -1.0);
                (sine, vec![first, second, third, last])
            }
        }
    }
}

/// A coordinate that is zero at the structure of the file.
struct Coordinate {
    kind: Kind,
    /// Its value and the lengths of its bonds there.
    start: f64,
    lengths: Vec<f64>,
    /// Whether it is used as it is, without what makes the energy closer to a parabola.
    plain: bool,
}

impl Coordinate {
    fn new(kind: Kind, x: &[f64]) -> Self {
        let places: Vec<Vector> = kind.atoms().iter().map(|index| atom(x, *index)).collect();
        let bonds = kind.bonds().iter();
        let lengths = bonds.map(|[i, j]| blue_norm2(&sub(places[*i], places[*j])));
        Self {
            start: kind.value(&places).0,
            lengths: lengths.collect(),
            plain: false,
            kind,
        }
    }

    /// The value with its gradient by the places of its atoms. In it the energy is closer to a
    /// parabola than in the length or in the angle itself: a bond gets softer as it gets longer,
    /// and so does an angle between longer bonds.
    fn local(&self, places: &[Vector]) -> (f64, Vec<Vector>) {
        let (value, mut gradient) = self.kind.value(places);
        let change = value - self.start;
        match self.kind {
            Kind::Bond(_) | Kind::OutOfPlane(_) | Kind::Cosine(_) if self.plain => {
                (change, gradient)
            }
            Kind::Bond(_) => {
                let slope = rgsafemath_core::exp_certified(-BOND_EXPONENT * change);
                gradient.iter_mut().for_each(|g| *g = times(*g, slope));
                ((1.0 - slope) / BOND_EXPONENT, gradient)
            }
            Kind::Torsion(_) => (change - 2.0 * PI * (change / (2.0 * PI)).round(), gradient),
            Kind::Angle(_) | Kind::Cosine(_) | Kind::Bend(..) | Kind::OutOfPlane(_) => {
                let bonds = self.kind.bonds().iter().zip(&self.lengths);
                let bonds: Vec<_> = bonds
                    .map(|([i, j], start)| {
                        let (u, length) = unit(sub(places[*i], places[*j]));
                        (*i, *j, u, length - start)
                    })
                    .collect();
                let longer: f64 = bonds.iter().map(|(.., longer)| longer).sum();
                let factor = rgsafemath_core::exp_certified(-0.5 * ANGLE_DECAY * longer);
                let scaled = change * factor;
                gradient.iter_mut().for_each(|g| *g = times(*g, factor));
                for (i, j, u, _) in bonds {
                    let part = times(u, -0.5 * ANGLE_DECAY * scaled);
                    gradient[i] = add(gradient[i], part);
                    gradient[j] = sub(gradient[j], part);
                }
                (scaled, gradient)
            }
        }
    }

    /// Smallest and largest change that the coordinate can have.
    fn limits(&self) -> [f64; 2] {
        match self.kind {
            Kind::Cosine(_) | Kind::OutOfPlane(_) => [-1.0 - self.start, 1.0 - self.start],
            Kind::Angle(_) => [-self.start, PI - self.start],
            Kind::Torsion(_) => [-PI, PI],
            Kind::Bond(_) => [-self.start, f64::INFINITY],
            Kind::Bend(..) => [f64::NEG_INFINITY, f64::INFINITY],
        }
    }

    /// Change of the angle in radians, or of a length as a part of it, for a change of the
    /// coordinate.
    fn turn(&self) -> f64 {
        match self.kind {
            Kind::Cosine(_) | Kind::OutOfPlane(_) => 1.0 / (1.0 - self.start * self.start).sqrt(),
            Kind::Bond(_) => 1.0 / self.start,
            Kind::Angle(_) | Kind::Torsion(_) | Kind::Bend(..) => 1.0,
        }
    }

    fn places(&self, x: &[f64]) -> Vec<Vector> {
        let atoms = self.kind.atoms().iter();
        atoms.map(|index| atom(x, *index)).collect()
    }

    /// The value with its gradient by all coordinates.
    fn at(&self, x: &[f64]) -> (f64, Vec<f64>) {
        let (value, local) = self.local(&self.places(x));
        let mut gradient = vec![0.0; x.len()];
        for (index, part) in self.kind.atoms().iter().zip(local) {
            gradient[3 * index..3 * index + 3].copy_from_slice(&part);
        }
        (value, gradient)
    }

    /// Adds `force` times the second derivatives to `hessian`.
    fn bend(&self, x: &[f64], force: f64, hessian: &mut Array2<f64>) {
        let (atoms, places) = (self.kind.atoms(), self.places(x));
        for (i, index) in atoms.iter().enumerate() {
            for axis in 0..3 {
                let shifted = |step: f64| {
                    let mut places = places.clone();
                    places[i][axis] += step;
                    self.local(&places).1
                };
                let (forward, back) = (shifted(STEP), shifted(-STEP));
                for ((other, a), b) in atoms.iter().zip(&forward).zip(&back) {
                    for k in 0..3 {
                        let value = force * (a[k] - b[k]) / (4.0 * STEP);
                        hessian[[3 * index + axis, 3 * other + k]] += value;
                        hessian[[3 * other + k, 3 * index + axis]] += value;
                    }
                }
            }
        }
    }
}

/// Distance of two atoms over the sum of their covalent radii.
fn stretch<'a>(elements: &'a [String], x: &'a [f64]) -> impl Fn(usize, usize) -> f64 + 'a {
    let radius = |element: &String| {
        let number = symbol_to_atomic_number(element) as usize;
        let known = RADII.get(number.wrapping_sub(1));
        known.copied().unwrap_or(OTHER_RADIUS) / BOHR_TO_ANGSTROM
    };
    move |i, j| {
        blue_norm2(&sub(atom(x, i), atom(x, j))) / (radius(&elements[i]) + radius(&elements[j]))
    }
}

/// The pairs of atoms with a bond between them, in order.
pub(crate) fn bonds(elements: &[String], x: &[f64]) -> Vec<(usize, usize)> {
    let (n, apart) = (elements.len(), stretch(elements, x));
    (0..n)
        .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
        .filter(|(i, j)| apart(*i, *j) < BOUND)
        .collect()
}

/// The bonds of a molecule, as the neighbours of every atom. Pieces are joined between their
/// closest atoms.
pub(super) fn neighbours(elements: &[String], x: &[f64]) -> Vec<Vec<usize>> {
    let (n, apart) = (elements.len(), stretch(elements, x));
    let mut bound = vec![Vec::new(); n];
    let mut piece: Vec<usize> = (0..n).collect();
    let mut join = |i: usize, j: usize, piece: &mut Vec<usize>| {
        bound[i].push(j);
        bound[j].push(i);
        let (from, to) = (piece[j], piece[i]);
        piece
            .iter_mut()
            .filter(|own| **own == from)
            .for_each(|own| *own = to);
    };
    let pairs = || (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j)));
    for (i, j) in bonds(elements, x) {
        join(i, j, &mut piece);
    }
    loop {
        let gaps = pairs().filter(|(i, j)| piece[*i] != piece[*j]);
        let closest = gaps.min_by(|a, b| apart(a.0, a.1).total_cmp(&apart(b.0, b.1)));
        let Some((i, j)) = closest else {
            break;
        };
        join(i, j, &mut piece);
    }
    bound.iter_mut().for_each(|atoms| atoms.sort_unstable());
    bound
}

/// Pairs of neighbours of every atom.
fn pairs(bound: &[Vec<usize>]) -> impl Iterator<Item = [usize; 3]> + '_ {
    bound.iter().enumerate().flat_map(|(middle, ends)| {
        let pairs = ends.iter().enumerate();
        pairs.flat_map(move |(k, i)| ends[k + 1..].iter().map(move |j| [*i, middle, *j]))
    })
}

/// Bonds, angles, torsions and bends out of a plane, more than the molecule has motions.
fn coordinates(bound: &[Vec<usize>], x: &[f64]) -> Vec<Coordinate> {
    let straight = |i: usize, middle: usize, j: usize| {
        angle([atom(x, i), atom(x, j)], atom(x, middle)) >= STRAIGHT.to_radians()
    };
    let mut kinds = Vec::new();
    for (i, ends) in bound.iter().enumerate() {
        kinds.extend(ends.iter().filter(|j| i < **j).map(|j| Kind::Bond([i, *j])));
    }
    for [i, middle, j] in pairs(bound) {
        if straight(i, middle, j) {
            let (axis, _) = unit(sub(atom(x, j), atom(x, i)));
            kinds.extend(across(axis).map(|along| Kind::Bend([i, middle, j], along)));
        } else {
            kinds.push(Kind::Angle([i, middle, j]));
        }
    }
    for (first, ends) in bound.iter().enumerate() {
        for next in ends {
            // A torsion goes over a straight chain to the first atom with a bond off the line.
            let (mut before, mut last) = (first, *next);
            let mut length = 0;
            while length < bound.len() {
                let mut ahead = bound[last].iter().filter(|atom| **atom != before);
                let Some(on) = ahead.find(|atom| straight(before, last, **atom)) else {
                    break;
                };
                (before, last) = (last, *on);
                length += 1;
            }
            if last <= first {
                continue;
            }
            let heads = ends
                .iter()
                .filter(|i| *i != next && !straight(**i, first, *next));
            for i in heads {
                let tails = bound[last].iter();
                let tails = tails.filter(|j| **j != before && !straight(before, last, **j));
                for j in tails.filter(|j| *j != i && **j != first && *i != last) {
                    kinds.push(Kind::Torsion([*i, first, last, *j]));
                }
            }
        }
    }
    for (middle, ends) in bound.iter().enumerate() {
        for [a, _, b] in pairs(bound).filter(|triple| triple[1] == middle) {
            for own in ends.iter().filter(|own| **own != a && **own != b) {
                let flat = [(a, b), (a, *own), (b, *own)];
                if !flat.iter().any(|(i, j)| straight(*i, middle, *j)) {
                    kinds.push(Kind::OutOfPlane([*own, middle, a, b]));
                }
            }
        }
    }
    let of_kind = |kind: Kind| Coordinate::new(kind, x);
    kinds.into_iter().map(of_kind).collect()
}

/// The structure on a line, with the gradients of its axis only, for a molecule whose point has all
/// atoms on one line.
struct Straight {
    x: Vec<f64>,
    axis: Vector,
    states: Vec<State>,
}

impl Straight {
    fn of(
        bound: &[Vec<usize>],
        x: &[f64],
        states: &[State],
        masses: &[f64],
    ) -> Result<Option<Self>, SiError> {
        let angles = pairs(bound)
            .map(|[i, middle, j]| angle([atom(x, i), atom(x, j)], atom(x, middle)).to_degrees());
        let smallest = angles.fold(180.0, f64::min);
        if smallest < LINEAR {
            return Ok(None);
        }
        let n = bound.len();
        let mut center = [0.0; 3];
        (0..n).for_each(|i| center = add(center, times(atom(x, i), 1.0 / n as f64)));
        let from_center: Vec<f64> = (0..n).flat_map(|i| sub(atom(x, i), center)).collect();
        let (_, _, rows) = linalg::svd_full_thin(&from_center, n, 3)?;
        let (axis, _) = unit([rows[0], rows[1], rows[2]]);
        let on_axis = |a: Vector| times(axis, dot(a, axis));
        let straight: Vec<f64> = (0..n)
            .flat_map(|i| add(center, on_axis(sub(atom(x, i), center))))
            .collect();
        let step: Vec<f64> = straight.iter().zip(x).map(|(a, b)| a - b).collect();
        let pulls = states.iter().map(|state| {
            let hessian = dense(x.len(), x.len(), state.hessian.clone())?;
            Ok(hessian.dot(&Array1::from(step.clone())))
        });
        let pulls: Vec<Array1<f64>> = pulls.collect::<Result<_, SiError>>()?;
        if smallest < ON_LINE {
            let share = seam_share(states, masses);
            let off_axis = |of: [&Array1<f64>; 2]| {
                let force = mixed(share, of[0], of[1]).to_vec();
                let across = (0..n).flat_map(|i| {
                    let own = atom(&force, i);
                    sub(own, on_axis(own))
                });
                blue_norm2(&across.collect::<Vec<_>>())
            };
            let (first, last) = (0, states.len() - 1);
            let left = |k: usize| Array1::from(states[k].gradient.clone()) + &pulls[k];
            let pulled = off_axis([&pulls[first], &pulls[last]]);
            if off_axis([&left(first), &left(last)]) > OFF_LINE * pulled {
                return Ok(None);
            }
        }
        let states = states.iter().zip(&pulls).map(|(state, pull)| {
            let pull = pull.to_vec();
            let force: Vec<f64> = state
                .gradient
                .iter()
                .zip(&pull)
                .map(|(g, p)| g + p)
                .collect();
            State {
                energy: exact_sum_f64(&[
                    state.energy,
                    exact_dot_f64(&state.gradient, &step),
                    0.5 * exact_dot_f64(&pull, &step),
                ]),
                gradient: (0..n).flat_map(|i| on_axis(atom(&force, i))).collect(),
                hessian: state.hessian.clone(),
            }
        });
        Ok(Some(Self {
            states: states.collect(),
            x: straight,
            axis,
        }))
    }
}

/// A state to second order in the coordinates of [`coordinates`].
struct Surface {
    energy: f64,
    /// Slope by every coordinate.
    slope: Array1<f64>,
    /// The curvatures are `spread stiffness spread^T`.
    stiffness: Array2<f64>,
}

/// One or two states about one structure. Its point is the minimum of the first or the lowest
/// crossing of both.
struct Model<'a> {
    coordinates: Vec<Coordinate>,
    masses: &'a [f64],
    spread: Array2<f64>,
    states: Vec<Surface>,
    axis: Option<Vector>,
}

/// The internal directions of a geometry, with the derivatives of the coordinates along them.
struct Place {
    split: RigidSplit,
    values: Array1<f64>,
    along: Array2<f64>,
}

/// A state at a place, in its internal directions. `slope` is by the coordinates.
struct Local {
    energy: f64,
    slope: Array1<f64>,
    force: Array1<f64>,
    curvature: Array2<f64>,
}

/// The surface whose minimum in the directions `free` is the point of a model.
struct Mixed {
    force: Array1<f64>,
    curvature: Array2<f64>,
    /// The way to the crossing.
    onto: Array1<f64>,
    free: Array2<f64>,
}

fn dense(rows: usize, columns: usize, values: Vec<f64>) -> Result<Array2<f64>, SiError> {
    Array2::from_shape_vec((rows, columns), values)
        .map_err(|_| SiError::runtime("dense block has the wrong size"))
}

/// `(1 - share) a + share b`.
fn mixed<D: ndarray::Dimension>(
    share: f64,
    a: &ndarray::Array<f64, D>,
    b: &ndarray::Array<f64, D>,
) -> ndarray::Array<f64, D> {
    a * (1.0 - share) + b * share
}

impl Mixed {
    /// `None` where the two states have the same slope.
    fn of(states: &[Local]) -> Result<Option<Self>, SiError> {
        let one = &states[0];
        let n = one.force.len();
        let Some(other) = states.get(1) else {
            return Ok(Some(Self {
                force: one.force.clone(),
                curvature: one.curvature.clone(),
                onto: Array1::zeros(n),
                free: Array2::eye(n),
            }));
        };
        let normal = &other.force - &one.force;
        let steepness = normal.dot(&normal);
        if !(steepness > 0.0) {
            return Ok(None);
        }
        // The mixture that has no slope across the seam.
        let share = -one.force.dot(&normal) / steepness;
        let free = linalg::orthonormal_complement(&normal.to_vec(), n, 1)?;
        Ok(Some(Self {
            force: mixed(share, &one.force, &other.force),
            curvature: mixed(share, &one.curvature, &other.curvature),
            onto: &normal * ((one.energy - other.energy) / steepness),
            free: dense(n, n - 1, free)?,
        }))
    }

    /// Curvatures in the free directions, and those directions one per column.
    fn vibrations(&self) -> Result<(Vec<f64>, Array2<f64>), SiError> {
        let n = self.free.ncols();
        if n == 0 {
            return Ok((Vec::new(), self.free.clone()));
        }
        let inner = self.free.t().dot(&self.curvature.dot(&self.free));
        let (values, modes) = linalg::eigh(&row_major(&inner), n)?;
        Ok((values, self.free.dot(&dense(n, n, modes)?)))
    }

    /// The way to the point.
    fn step(&self) -> Result<Array1<f64>, SiError> {
        let (values, modes) = self.vibrations()?;
        let mut along = modes
            .t()
            .dot(&(&self.force + &self.curvature.dot(&self.onto)));
        // Down along a direction that curves down too.
        along
            .iter_mut()
            .zip(&values)
            .for_each(|(step, value)| *step /= -value.abs());
        Ok(&self.onto + &modes.dot(&along))
    }
}

/// Takes out what differs around the axis of a linear molecule. No force pulls its atoms off the
/// line, and both directions across it are the same. A path along the line would leave it for the
/// smallest rest of a structure that was bent.
fn same_around(axis: Vector, state: &mut State) {
    let d = state.gradient.len();
    for part in state.gradient.chunks_exact_mut(3) {
        let along = dot([part[0], part[1], part[2]], axis);
        part.copy_from_slice(&times(axis, along));
    }
    for i in (0..d).step_by(3) {
        for j in (0..d).step_by(3) {
            let cell = |k: usize, l: usize| (i + k) * d + j + l;
            let row = |k: usize| [0, 1, 2].map(|l| state.hessian[cell(k, l)]);
            let along = dot(axis, [0, 1, 2].map(|k| dot(row(k), axis)));
            let across = 0.5 * ((0..3).map(|k| row(k)[k]).sum::<f64>() - along);
            for k in 0..3 {
                for l in 0..3 {
                    let same = if k == l { across } else { 0.0 };
                    state.hessian[cell(k, l)] = same + (along - across) * axis[k] * axis[l];
                }
            }
        }
    }
}

impl<'a> Model<'a> {
    /// `None` when the coordinates do not describe all motions of the molecule.
    fn new(
        bound: &[Vec<usize>],
        x: &[f64],
        states: &[State],
        masses: &'a [f64],
        axis: Option<Vector>,
    ) -> Result<Option<Self>, SiError> {
        Self::with(coordinates(bound, x), x, states, masses, axis)
    }

    fn with(
        coordinates: Vec<Coordinate>,
        x: &[f64],
        states: &[State],
        masses: &'a [f64],
        axis: Option<Vector>,
    ) -> Result<Option<Self>, SiError> {
        let mut model = Self {
            coordinates,
            masses,
            spread: Array2::zeros((0, 0)),
            states: Vec::new(),
            axis,
        };
        let place = model.place(x)?;
        let (m, n) = place.along.dim();
        if n == 0 || m < n {
            return Ok(None);
        }
        let (u, scales, vt) = linalg::svd_full_thin(&row_major(&place.along), m, n)?;
        if scales[n - 1] <= COMPLETE * scales[0] {
            return Ok(None);
        }
        let mut inverse = dense(n, n, vt)?;
        for (mut row, scale) in inverse.rows_mut().into_iter().zip(&scales) {
            row /= *scale;
        }
        model.spread = dense(m, n, u)?.dot(&inverse);
        let internal = place.split.internal.t();
        for state in states {
            let force = internal.dot(&Array1::from(per_root_mass(&state.gradient, masses)));
            let slope = model.spread.dot(&force);
            let mut rest = dense(x.len(), x.len(), state.hessian.clone())?;
            rest -= &model.bends(x, &slope);
            let stiffness = (place.split).reduce(&mass_weighted(&row_major(&rest), masses)?);
            model.states.push(Surface {
                energy: state.energy,
                slope,
                stiffness,
            });
        }
        Ok(Some(model))
    }

    fn place(&self, x: &[f64]) -> Result<Place, SiError> {
        let split = RigidSplit::new(x, self.masses, true)?;
        let (m, d) = (self.coordinates.len(), x.len());
        let mut values = Vec::with_capacity(m);
        let mut rows = Vec::with_capacity(m * d);
        for coordinate in &self.coordinates {
            let (value, gradient) = coordinate.at(x);
            values.push(value);
            rows.extend(per_root_mass(&gradient, self.masses));
        }
        Ok(Place {
            along: dense(m, d, rows)?.dot(&split.internal),
            values: Array1::from(values),
            split,
        })
    }

    /// Second derivatives of the coordinates, each times its slope.
    fn bends(&self, x: &[f64], slope: &Array1<f64>) -> Array2<f64> {
        let mut sum = Array2::zeros((x.len(), x.len()));
        for (coordinate, force) in self.coordinates.iter().zip(slope) {
            coordinate.bend(x, *force, &mut sum);
        }
        sum
    }

    fn energies(&self, x: &[f64]) -> Vec<f64> {
        let values = self.coordinates.iter().map(|own| own.at(x).0);
        let values = Array1::from(values.collect::<Vec<_>>());
        let inner = self.spread.t().dot(&values);
        let energy = |state: &Surface| {
            let half = 0.5 * inner.dot(&state.stiffness.dot(&inner));
            state.energy + state.slope.dot(&values) + half
        };
        self.states.iter().map(energy).collect()
    }

    /// The states at a place. Their curvatures are without the ones of the coordinates.
    fn at(&self, place: &Place) -> Vec<Local> {
        let inner = self.spread.t().dot(&place.along);
        let values = self.spread.t().dot(&place.values);
        let states = self.states.iter().map(|state| {
            let pull = self.spread.dot(&state.stiffness.dot(&values));
            let half = 0.5 * &pull + &state.slope;
            let slope = &state.slope + &pull;
            Local {
                energy: state.energy + exact_dot_f64(&half.to_vec(), &place.values.to_vec()),
                force: place.along.t().dot(&slope),
                curvature: inner.t().dot(&state.stiffness.dot(&inner)),
                slope,
            }
        });
        states.collect()
    }

    /// The states at `x` in all coordinates. Net forces and noise are those of the states that
    /// were given at `start`.
    fn cartesian(
        &self,
        x: &[f64],
        internal: &Array2<f64>,
        states: &[Local],
        (start, given): (&[f64], &[State]),
    ) -> Result<Vec<State>, SiError> {
        // The net force and torque of a structure are those about its own atoms.
        let own = RigidSplit::new(start, self.masses, true)?.internal;
        let states = states.iter().zip(given).map(|(state, given)| {
            let weighted = |force: Array1<f64>| -> Vec<f64> {
                force
                    .iter()
                    .zip(self.masses)
                    .map(|(g, mass)| g * mass.sqrt())
                    .collect()
            };
            let mut hessian = internal.dot(&state.curvature.dot(&internal.t()));
            for ((i, j), value) in hessian.indexed_iter_mut() {
                *value *= (self.masses[i] * self.masses[j]).sqrt();
            }
            let gradient = weighted(internal.dot(&state.force));
            let whole = Array1::from(per_root_mass(&given.gradient, self.masses));
            let rigid = &whole - &own.dot(&own.t().dot(&whole));
            let rigid = weighted(&rigid - &internal.dot(&internal.t().dot(&rigid)));
            // The gradient fixes how the Hessian turns with the molecule. What the given one has
            // wrong there is its noise, and that stays visible. The turn of a slightly bent
            // molecule about its axis is a vibration of the linear one and has no part in it.
            let exact = |x: &[f64], gradient: &[f64], hessian: &[f64]| {
                ward_project_hessian(x, gradient, self.masses, hessian)
            };
            let turned = exact(x, &gradient, &row_major(&hessian))?;
            let clean = exact(start, &given.gradient, &given.hessian)?;
            let noise: Vec<f64> = given
                .hessian
                .iter()
                .zip(&clean)
                .map(|(a, b)| a - b)
                .collect();
            let mut noise = mass_weighted(&noise, self.masses)?;
            let inner = internal.t().dot(&noise.dot(internal));
            noise -= &internal.dot(&inner.dot(&internal.t()));
            for ((i, j), value) in noise.indexed_iter_mut() {
                *value *= (self.masses[i] * self.masses[j]).sqrt();
            }
            let mut state = State {
                energy: state.energy,
                hessian: turned.iter().zip(&noise).map(|(a, b)| a + b).collect(),
                gradient: gradient.iter().zip(&rigid).map(|(a, b)| a + b).collect(),
            };
            if let Some(axis) = self.axis {
                same_around(axis, &mut state);
            }
            Ok(state)
        });
        states.collect()
    }

    /// Geometry of the point next to `start`, or `None` when the way there is too long.
    fn point(&self, start: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        let mut x = start.to_vec();
        for _ in 0..STEPS {
            let place = self.place(&x)?;
            let Some(surface) = Mixed::of(&self.at(&place))? else {
                return Ok(None);
            };
            let step = place.split.internal.dot(&surface.step()?);
            let mut step = per_root_mass(&step.to_vec(), self.masses);
            if let Some(axis) = self.axis {
                for part in step.chunks_exact_mut(3) {
                    let along = dot([part[0], part[1], part[2]], axis);
                    part.copy_from_slice(&times(axis, along));
                }
            }
            let longest = step.chunks_exact(3).map(blue_norm2).fold(0.0, f64::max);
            if !longest.is_finite() {
                return Ok(None);
            }
            let factor = if longest > LONGEST_STEP {
                LONGEST_STEP / longest
            } else {
                1.0
            };
            x.iter_mut()
                .zip(&step)
                .for_each(|(x, step)| *x += factor * step);
            if farthest(&x, start) > FARTHEST {
                return Ok(None);
            }
            if longest <= FOUND {
                return Ok(Some(x));
            }
        }
        Ok(None)
    }
}

/// Largest distance of an atom between two geometries.
fn farthest(a: &[f64], b: &[f64]) -> f64 {
    let atoms = (0..a.len() / 3).map(|i| blue_norm2(&sub(atom(a, i), atom(b, i))));
    atoms.fold(0.0, f64::max)
}

/// The point behind a structure, and how sure its vibrations are.
#[derive(Clone, Debug)]
pub(super) struct Behind {
    pub coordinates: Vec<f64>,
    /// The states there. Each gradient has the net force and the net torque of the structure.
    pub states: Vec<State>,
    /// Largest distance of an atom from its place in the structure, in bohr.
    pub moved: f64,
    pub vibrations: Doubted,
}

/// Frequencies, and the same as low as they may be.
#[derive(Clone, Debug, Default)]
pub(super) struct Doubted {
    omegas: Vec<f64>,
    lowest: Vec<f64>,
}

impl Doubted {
    /// A vibration with this curvature. `changed` is the difference from another value of it, and
    /// `moved` is the way of an atom along it in bohr.
    fn push(&mut self, curvature: f64, changed: f64, moved: f64) {
        let omega = curvature.sqrt();
        let softness = 1.0 / (1.0 + (omega / (SOFT * INVERSE_CM)).powi(2));
        let doubt = CHANGE_SHARE * changed.abs() / curvature + softness * moved / SOFT_WAY;
        self.omegas.push(omega);
        self.lowest.push(omega / (1.0 + doubt).sqrt());
    }

    /// Error at `beta` of the logarithm of the partition function of the vibrations. Those of a
    /// crossing point are the ones along the seam.
    pub fn log_error(&self, beta: f64) -> f64 {
        let [lowest, found] =
            [&self.lowest, &self.omegas].map(|omegas| log_vibrational_partition(omegas, beta));
        let levels = self.omegas.iter().zip(&self.lowest).map(|(a, b)| a - b);
        (lowest - found) + 0.5 * beta * exact_sum_f64(&levels.collect::<Vec<_>>())
    }
}

/// The minimum of one state, or the lowest crossing of two, behind the structure `x` of a free
/// molecule. `None` where the gradients and the Hessians there do not show one.
pub(super) fn point_behind(
    elements: &[String],
    x: &[f64],
    states: &[State],
    masses: &[f64],
) -> Result<Option<Behind>, SiError> {
    let bound = neighbours(elements, x);
    let straight = Straight::of(&bound, x, states, masses)?;
    let (start, bare, axis) = match &straight {
        Some(line) => (&line.x[..], &line.states[..], Some(line.axis)),
        None => (x, states, None),
    };
    let Some(model) = Model::new(&bound, start, bare, masses, axis)? else {
        return Ok(None);
    };
    let Some(found) = model.point(start)? else {
        return Ok(None);
    };
    let place = model.place(&found)?;
    let mut there = model.at(&place);
    for state in &mut there {
        let bends = mass_weighted(&row_major(&model.bends(&found, &state.slope)), masses)?;
        state.curvature += &place.split.reduce(&bends);
    }
    let Some(surface) = Mixed::of(&there)? else {
        return Ok(None);
    };
    let (curvatures, modes) = surface.vibrations()?;
    if !curvatures.iter().all(|curvature| *curvature > 0.0) {
        return Ok(None);
    }
    let internal = &place.split.internal;
    let moved_states = model.cartesian(&found, internal, &there, (start, bare))?;
    // The same with the Hessians of the structure.
    for (local, state) in there.iter_mut().zip(states) {
        local.curvature = place.split.reduce(&mass_weighted(&state.hessian, masses)?);
    }
    let Some(given) = Mixed::of(&there)? else {
        return Ok(None);
    };
    let change = &given.curvature - &surface.curvature;
    let way: Array1<f64> = found
        .iter()
        .zip(start)
        .zip(masses)
        .map(|((a, b), mass)| (a - b) * mass.sqrt())
        .collect();
    let directions = internal.dot(&modes);
    let mut vibrations = Doubted::default();
    for (k, curvature) in curvatures.iter().enumerate() {
        let mode = modes.index_axis(Axis(1), k);
        let direction = directions.index_axis(Axis(1), k);
        let moved = way_along(&direction.to_vec(), direction.dot(&way), masses);
        vibrations.push(*curvature, mode.dot(&change.dot(&mode)), moved);
    }
    Ok(Some(Behind {
        states: moved_states,
        moved: farthest(&found, x),
        vibrations,
        coordinates: found,
    }))
}

/// Row-major Hessians of the states at `x` with the lengths, angles and torsions as coordinates, in
/// the internal directions of `x`. A straight step across a bond also stretches it, so a state that
/// pulls on its bonds can bend down in Cartesian coordinates where its energy rises along the bend.
/// `None` when the coordinates do not describe all motions of the molecule.
pub(super) fn curved_hessians(
    elements: &[String],
    x: &[f64],
    states: &[State],
    masses: &[f64],
) -> Result<Option<Vec<Vec<f64>>>, SiError> {
    let model = Model::new(&neighbours(elements, x), x, states, masses, None)?;
    let stiffness = |state: &Surface| row_major(&state.stiffness);
    Ok(model.map(|model| model.states.iter().map(stiffness).collect()))
}

/// The energies of `states`, which belong to the structure `x`, at other places. They are to second
/// order in the bonds and angles of the structure, so a bond that breaks gets softer on the way.
/// `None` where these coordinates do not describe the molecule.
pub(super) fn energies_at(
    elements: &[String],
    x: &[f64],
    states: &[State],
    masses: &[f64],
    places: &[Vec<f64>],
) -> Result<Option<Vec<Vec<f64>>>, SiError> {
    let bound = neighbours(elements, x);
    let straight = Straight::of(&bound, x, states, masses)?;
    let (start, bare, axis) = match &straight {
        Some(line) => (&line.x[..], &line.states[..], Some(line.axis)),
        None => (x, states, None),
    };
    let model = Model::new(&bound, start, bare, masses, axis)?;
    Ok(model.map(|model| places.iter().map(|place| model.energies(place)).collect()))
}

/// Two states at their crossing point and the reactant at its minimum, in lengths, cosines of angles
/// and torsions. A unit of a direction is the mass-weighted step at the crossing point.
#[derive(Clone, Debug)]
pub(super) struct Bent {
    /// Of the reactant and the product at the crossing point.
    pub slopes: [Array1<f64>; 2],
    pub curvatures: [Array2<f64>; 2],
    /// The way from the minimum to the crossing point, and how much the curvature of the reactant
    /// changes on it.
    pub way: Array1<f64>,
    pub change: Array2<f64>,
    /// How much of the curvature at the minimum the surface of the rate does not have. `None` where
    /// that surface has no value at the minimum.
    pub beyond: Option<Array2<f64>>,
    /// Derivatives of the coordinates, one per row, and the changes that each can have.
    pub coordinates: Array2<f64>,
    pub limits: Vec<[f64; 2]>,
    /// Change of the angle in radians, or of a length as a part of it, for a change of each.
    pub turns: Vec<f64>,
}

/// `None` where three bound atoms are on a line in one of the two structures, or where the
/// coordinates do not describe all motions of both. `surface` has the gradient and the Hessian of
/// the surface of the rate at the minimum.
pub(super) fn bent(
    elements: &[String],
    (crossing, crossed): (&[f64], &[State; 2]),
    (minimum, hessian): (&[f64], &[f64]),
    surface: Option<(&[f64], &[f64])>,
    masses: &[f64],
) -> Result<Option<Bent>, SiError> {
    let bound = neighbours(elements, crossing);
    let straight = pairs(&bound).any(|[i, middle, j]| {
        [crossing, minimum]
            .iter()
            .any(|x| angle([atom(x, i), atom(x, j)], atom(x, middle)) >= STRAIGHT.to_radians())
    });
    if straight {
        return Ok(None);
    }
    let kinds = coordinates(&bound, crossing).into_iter().map(|own| {
        let kind = match own.kind {
            Kind::Angle(atoms) => Kind::Cosine(atoms),
            kind => kind,
        };
        Coordinate {
            plain: true,
            ..Coordinate::new(kind, crossing)
        }
    });
    let Some(model) = Model::with(kinds.collect(), crossing, crossed, masses, None)? else {
        return Ok(None);
    };
    let there = model.place(crossing)?;
    let here = model.place(minimum)?;
    let n = there.along.ncols();
    if here.along.ncols() != n {
        return Ok(None);
    }
    // A step at the minimum in the directions of the crossing point.
    let back = here.along.t().dot(&model.spread);
    let curvature = |hessian: &[f64]| {
        let own = here.split.reduce(&mass_weighted(hessian, masses)?);
        let half = linalg::solve_columns(&row_major(&back), n, &row_major(&own), n)?;
        let half = dense(n, n, half)?.t().to_owned();
        let own = linalg::solve_columns(&row_major(&back), n, &row_major(&half), n)?;
        let own = dense(n, n, own)?;
        Ok::<_, SiError>((&own + &own.t()) * 0.5)
    };
    let Ok(own) = curvature(hessian) else {
        return Ok(None);
    };
    let beyond = surface.and_then(|(gradient, hessian)| {
        let force = Array1::from(per_root_mass(gradient, masses));
        let force = here.split.internal.t().dot(&force);
        let slope = linalg::solve(&row_major(&back), n, &force.to_vec()).ok()?;
        let slope = model.spread.dot(&Array1::from(slope));
        let rest = dense(minimum.len(), minimum.len(), hessian.to_vec()).ok()?;
        let rest = rest - model.bends(minimum, &slope);
        Some(curvature(&row_major(&rest)).ok()? - &own)
    });
    let slope = |state: &Surface| there.along.t().dot(&state.slope);
    let [reactant, product] = &model.states[..] else {
        return Ok(None);
    };
    Ok(Some(Bent {
        slopes: [slope(reactant), slope(product)],
        change: &reactant.stiffness - &own,
        beyond,
        way: -model.spread.t().dot(&here.values),
        curvatures: [reactant.stiffness.clone(), product.stiffness.clone()],
        limits: model.coordinates.iter().map(Coordinate::limits).collect(),
        turns: model.coordinates.iter().map(Coordinate::turn).collect(),
        coordinates: there.along,
    }))
}

/// Largest way of an atom in bohr along a mass-weighted direction.
fn way_along(direction: &[f64], length: f64, masses: &[f64]) -> f64 {
    let step = per_root_mass(direction, masses);
    length.abs() * step.chunks_exact(3).map(blue_norm2).fold(0.0, f64::max)
}

/// The vibrations at the structure itself, for one that [`point_behind`] finds no point for. A
/// direction that does not show how far the point is can have a vibration as low as [`LOWEST`].
/// `None` where the surface curves down.
pub(super) fn vibrations_without_point(
    elements: &[String],
    x: &[f64],
    states: &[State],
    masses: &[f64],
) -> Result<Option<Doubted>, SiError> {
    let Some(model) = Model::new(&neighbours(elements, x), x, states, masses, None)? else {
        return Ok(None);
    };
    let place = model.place(x)?;
    let mut there = model.at(&place);
    let Some(bare) = Mixed::of(&there)? else {
        return Ok(None);
    };
    for (local, state) in there.iter_mut().zip(states) {
        local.curvature = place.split.reduce(&mass_weighted(&state.hessian, masses)?);
    }
    let Some(given) = Mixed::of(&there)? else {
        return Ok(None);
    };
    let (curvatures, modes) = given.vibrations()?;
    if !curvatures.iter().all(|curvature| *curvature > 0.0) {
        return Ok(None);
    }
    let directions = place.split.internal.dot(&modes);
    let mut vibrations = Doubted::default();
    for (k, curvature) in curvatures.iter().enumerate() {
        let mode = modes.index_axis(Axis(1), k);
        let other = mode.dot(&bare.curvature.dot(&mode));
        let direction = directions.index_axis(Axis(1), k).to_vec();
        let moved = way_along(&direction, given.force.dot(&mode) / other, masses);
        let known = other > 0.0 && moved < FARTHEST && curvature.sqrt() > UNSURE * INVERSE_CM;
        let moved = if known { moved } else { FARTHEST };
        vibrations.push(*curvature, curvature - other, moved);
        if let (false, Some(lowest)) = (known, vibrations.lowest.last_mut()) {
            *lowest = lowest.min(LOWEST * INVERSE_CM);
        }
    }
    Ok(Some(vibrations))
}

/// Share of the second state in the mixture of two that has no slope across their seam.
pub(super) fn seam_share(states: &[State], masses: &[f64]) -> f64 {
    let [one, other] = states else {
        return 0.0;
    };
    let [one, other] =
        [one, other].map(|state| Array1::from(per_root_mass(&state.gradient, masses)));
    let normal = &other - &one;
    -one.dot(&normal) / normal.dot(&normal)
}

/// Distance of two states from their seam in bohr, by their energies and gradients.
fn off_seam(states: &[State]) -> f64 {
    let [one, other] = states else {
        return 0.0;
    };
    let normal: Vec<f64> = (one.gradient.iter().zip(&other.gradient))
        .map(|(a, b)| b - a)
        .collect();
    (other.energy - one.energy).abs() / blue_norm2(&normal)
}

/// What is left towards the point in hartree/bohr: the slope of [`slope_left`], or the way to the
/// seam as the force that it stretches a bond with.
pub(super) fn left(states: &[State], masses: &[f64]) -> f64 {
    slope_left(states, masses).max(STRETCH * off_seam(states))
}

/// Largest slope in hartree/bohr towards the point that [`point_behind`] looks for. The slope of
/// two states is the one along their seam.
pub(super) fn slope_left(states: &[State], masses: &[f64]) -> f64 {
    let [one, other] = states else {
        return largest_component(states.iter().map(|state| &state.gradient[..]));
    };
    let [one, other] =
        [one, other].map(|state| Array1::from(per_root_mass(&state.gradient, masses)));
    let left = mixed(seam_share(states, masses), &one, &other);
    (left.iter().zip(masses)).fold(0.0, |most, (g, mass)| most.max((g * mass.sqrt()).abs()))
}

/// Whether a structure is the minimum of its state or the lowest crossing of its two states.
pub(super) fn is_there(states: &[State], masses: &[f64]) -> bool {
    slope_left(states, masses) <= STATIONARY && off_seam(states) <= ON_SEAM
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dft::AMU_TO_AU;
    use crate::golden_workflow::molecule::{Molecule, SurfacesConfig};
    use crate::golden_workflow::turning::{Frame, Turning};
    use crate::golden_workflow::{GoldenRecord, KCAL_MOL};
    use crate::pes::Pes;
    use crate::units::KB_HARTREE;

    fn elements(symbols: &str) -> Vec<String> {
        symbols.chars().map(String::from).collect()
    }

    fn length(x: &[f64], [i, j]: [usize; 2]) -> f64 {
        blue_norm2(&sub(atom(x, i), atom(x, j)))
    }

    fn coordinate_masses(masses_amu: &[f64]) -> Vec<f64> {
        let three = |mass: &f64| [mass * AMU_TO_AU; 3];
        masses_amu.iter().flat_map(three).collect()
    }

    /// Hydrogen peroxide, H O O H, from its bonds, its angles and its torsion.
    fn peroxide([oh, oo, ho]: [f64; 3], [a, b]: [f64; 2], turn: f64) -> Vec<f64> {
        let mut x = vec![oh * a.sin(), 0.0, oh * a.cos()];
        x.extend([0.0, 0.0, 0.0, 0.0, 0.0, oo]);
        x.extend([
            ho * b.sin() * turn.cos(),
            ho * b.sin() * turn.sin(),
            oo - ho * b.cos(),
        ]);
        x
    }

    /// Bonds of Morse, angles that get softer in longer bonds, and a soft turn.
    fn energy(x: &[f64]) -> f64 {
        let bond = |ends: [usize; 2], depth: f64, a: f64, start: f64| {
            let rest = 1.0 - (-a * (length(x, ends) - start)).exp();
            depth * rest * rest
        };
        let bend = |[i, middle, j]: [usize; 3]| {
            let off = angle([atom(x, i), atom(x, j)], atom(x, middle)) - 1.75;
            let longer = length(x, [i, middle]) - 1.83 + length(x, [middle, j]) - 2.74;
            0.09 * off * off * (-longer).exp()
        };
        let places: Vec<Vector> = (0..4).map(|i| atom(x, i)).collect();
        let (turn, _) = Kind::Torsion([0, 1, 2, 3]).value(&places);
        bond([0, 1], 0.17, 1.2, 1.83)
            + bond([1, 2], 0.09, 1.2, 2.74)
            + bond([3, 2], 0.17, 1.2, 1.83)
            + bend([0, 1, 2])
            + bend([3, 2, 1])
            + 0.002 * (turn.cos() + 0.4).powi(2)
    }

    /// Gradient and Hessian from differences.
    fn derivatives(energy: impl Fn(&[f64]) -> f64, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let h = 2e-3;
        let at = |moves: &[(usize, f64)]| {
            let mut x = x.to_vec();
            moves.iter().for_each(|(k, by)| x[*k] += by * h);
            energy(&x)
        };
        let n = x.len();
        let gradient = (0..n).map(|i| {
            let step = |s: f64| at(&[(i, s)]) - at(&[(i, -s)]);
            (8.0 * step(1.0) - step(2.0)) / (12.0 * h)
        });
        let hessian = (0..n * n).map(|k| {
            let (i, j) = (k / n, k % n);
            let step = |s: f64| {
                at(&[(i, s), (j, s)]) + at(&[(i, -s), (j, -s)])
                    - at(&[(i, s), (j, -s)])
                    - at(&[(i, -s), (j, s)])
            };
            (16.0 * step(1.0) - step(2.0)) / (48.0 * h * h)
        });
        (gradient.collect(), hessian.collect())
    }

    /// The point behind a structure on a surface that is zero there.
    fn behind(
        elements: &[String],
        x: &[f64],
        (gradient, hessian): (Vec<f64>, Vec<f64>),
        masses: &[f64],
    ) -> Option<Behind> {
        let state = State {
            energy: 0.0,
            gradient,
            hessian,
        };
        point_behind(elements, x, &[state], masses).unwrap()
    }

    fn vibrations(x: &[f64], hessian: &[f64], masses: &[f64]) -> Vec<f64> {
        let split = RigidSplit::new(x, masses, true).unwrap();
        let reduced = split.reduce(&mass_weighted(hessian, masses).unwrap());
        let (values, _) = linalg::eigh(&row_major(&reduced), reduced.nrows()).unwrap();
        values
            .iter()
            .map(|value| value.signum() * value.abs().sqrt())
            .collect()
    }

    /// `ln Z` from the energy of the minimum.
    fn log_partition(omegas: &[f64], beta: f64) -> f64 {
        log_vibrational_partition(omegas, beta) - 0.5 * beta * exact_sum_f64(omegas)
    }

    /// Close to the structure the energy is the one of its own derivatives, a turn does not change
    /// it, and far away it is that of the bonds: a hydrogen that goes around its bond keeps it.
    #[test]
    fn the_energy_at_another_place_is_that_of_the_bonds_and_angles() {
        let elements = elements("HOOH");
        let masses = coordinate_masses(&[1.0, 16.0, 16.0, 1.0]);
        let x = peroxide([1.9, 2.8, 1.8], [1.8, 1.7], 2.0);
        let (gradient, hessian) = derivatives(energy, &x);
        let state = State {
            energy: energy(&x),
            gradient,
            hessian,
        };
        let moved = |by: f64| -> Vec<f64> {
            let steps = x.iter().enumerate();
            steps
                .map(|(k, x)| x + by * (1.7 * k as f64).sin())
                .collect()
        };
        let turned = |x: &[f64]| -> Vec<f64> {
            let (sin, cos) = 1.0_f64.sin_cos();
            let turn = |place: &[f64]| {
                [
                    cos * place[0] - sin * place[1],
                    sin * place[0] + cos * place[1],
                    place[2],
                ]
            };
            x.chunks(3).flat_map(turn).collect()
        };
        let around = peroxide([1.9, 2.8, 1.8], [1.8, 1.7], 0.7);
        let places = [
            x.clone(),
            moved(0.01),
            moved(0.02),
            turned(&moved(0.02)),
            around,
        ];
        let found = energies_at(&elements, &x, &[state], &masses, &places);
        let found: Vec<f64> = found.unwrap().unwrap().concat();
        let off = |k: usize| (found[k] - energy(&places[k])).abs();
        assert!(off(0) < 1e-12, "{}", off(0));
        assert!(
            off(1) < 1e-6 && off(1) < off(2) / 6.0,
            "{} {}",
            off(1),
            off(2)
        );
        assert!((found[2] - found[3]).abs() < 1e-10, "{found:?}");
        assert!(off(4) < 0.01, "{}", off(4));
    }

    #[test]
    fn every_coordinate_has_the_gradient_of_its_value() {
        let x = [0.1, 0.0, 0.2, 1.9, 0.3, -0.1, 2.5, 2.1, 0.3, 2.9, -0.8, 1.6];
        let line = [0.0, 0.1, 0.0, 2.1, 0.0, 0.05, 4.2, 0.0, -0.1];
        let along = across(unit([4.2, -0.1, -0.1]).0)[0];
        for (kind, x) in [
            (Kind::Bond([0, 1]), &x[..]),
            (Kind::Angle([0, 1, 2]), &x[..]),
            (Kind::Cosine([0, 1, 2]), &x[..]),
            (Kind::Torsion([0, 1, 2, 3]), &x[..]),
            (Kind::OutOfPlane([0, 1, 2, 3]), &x[..]),
            (Kind::Bend([0, 1, 2], along), &line[..]),
        ] {
            let coordinate = Coordinate::new(kind, x);
            assert_eq!(coordinate.at(x).0, 0.0);
            let mut moved = x.to_vec();
            moved
                .iter_mut()
                .enumerate()
                .for_each(|(k, x)| *x += 0.02 * (k as f64).sin());
            let (gradient, hessian) = derivatives(|x| coordinate.at(x).0, &moved);
            for (found, expected) in coordinate.at(&moved).1.iter().zip(&gradient) {
                assert!((found - expected).abs() < 1e-9, "{:?}", coordinate.kind);
            }
            let mut bends = Array2::zeros((x.len(), x.len()));
            coordinate.bend(&moved, 1.0, &mut bends);
            for (found, expected) in bends.iter().zip(&hessian) {
                assert!((found - expected).abs() < 1e-6, "{:?}", coordinate.kind);
            }
        }
    }

    #[test]
    fn the_minimum_behind_a_loose_structure_has_the_vibrations_of_the_true_one() {
        let masses = coordinate_masses(&[1.008, 15.999, 15.999, 1.008]);
        let elements = elements("HOOH");
        let turn = (-0.4_f64).acos();
        let truth = peroxide([1.83, 2.74, 1.83], [1.75, 1.75], turn);
        let (_, hessian) = derivatives(energy, &truth);
        let expected = vibrations(&truth, &hessian, &masses);
        let loose = peroxide([1.824, 2.735, 1.825], [1.753, 1.746], turn + 0.04);
        let (gradient, raw) = derivatives(energy, &loose);
        let found = behind(&elements, &loose, (gradient, raw.clone()), &masses).unwrap();

        // The leftover forces on the bonds change the turn by a few times what the repair leaves.
        let turned = vibrations(&loose, &raw, &masses)[0] / expected[0] - 1.0;
        let left = found.vibrations.omegas[0] / expected[0] - 1.0;
        assert!(turned.abs() > 0.2 && left.abs() < 0.03, "{turned} {left}");
        assert!((found.states[0].energy + energy(&loose)).abs() < 0.02 * energy(&loose));
        for ends in [[0, 1], [1, 2], [2, 3], [0, 3]] {
            let off = length(&found.coordinates, ends) - length(&truth, ends);
            assert!(off.abs() < 2e-3, "{ends:?} {off}");
        }
        for temperature in [200.0, 600.0] {
            let beta = 1.0 / (KB_HARTREE * temperature);
            let error =
                log_partition(&found.vibrations.omegas, beta) - log_partition(&expected, beta);
            let bar = found.vibrations.log_error(beta);
            assert!(error.abs() < bar && bar < 1.0, "{error} {bar}");
        }
    }

    #[test]
    fn a_minimum_is_the_minimum_behind_itself() {
        let masses = coordinate_masses(&[1.008, 15.999, 15.999, 1.008]);
        let x = peroxide([1.83, 2.74, 1.83], [1.75, 1.75], (-0.4_f64).acos());
        let (_, hessian) = derivatives(energy, &x);
        let found = behind(
            &elements("HOOH"),
            &x,
            (vec![0.0; 12], hessian.clone()),
            &masses,
        )
        .unwrap();
        assert!(found.moved < 1e-9);
        assert!(found.vibrations.log_error(1.0 / (KB_HARTREE * 200.0)) < 1e-6);
        let expected = vibrations(&x, &hessian, &masses);
        for (found, expected) in found.vibrations.omegas.iter().zip(&expected) {
            assert!((found / expected - 1.0).abs() < 1e-6, "{found} {expected}");
        }
    }

    /// Carbon dioxide with a bend that the optimization has left.
    #[test]
    fn a_bent_file_of_a_linear_molecule_has_the_vibrations_of_the_line() {
        let masses = coordinate_masses(&[15.999, 12.011, 15.999]);
        let energy = |x: &[f64]| {
            let bond = |ends| 0.6 * (length(x, ends) - 2.2_f64).powi(2);
            let bend = angle([atom(x, 0), atom(x, 2)], atom(x, 1)).cos() + 1.0;
            bond([0, 1]) + bond([1, 2]) + 0.17 * bend
        };
        let line = [-2.2, 0.0, 0.0, 0.0, 0.0, 0.0, 2.2, 0.0, 0.0];
        let (_, hessian) = derivatives(energy, &line);
        let expected = vibrations(&line, &hessian, &masses);
        assert_eq!(expected.len(), 4);
        for bend in [1.0, 1e-4, 1e-6] {
            let bent = [
                -2.198,
                0.01 * bend,
                0.0,
                0.0,
                -0.01 * bend,
                0.0,
                2.203,
                0.012 * bend,
                0.0,
            ];
            let found =
                behind(&elements("OCO"), &bent, derivatives(energy, &bent), &masses).unwrap();
            assert_eq!(found.vibrations.omegas.len(), 4);
            for (found, expected) in found.vibrations.omegas.iter().zip(&expected) {
                assert!((found / expected - 1.0).abs() < 0.01, "{found} {expected}");
            }
            // The structure turns about its axis, and that is one of the two bends.
            let state = &found.states[0];
            let given = vibrations(&found.coordinates, &state.hessian, &masses);
            for (given, expected) in given.iter().zip(&found.vibrations.omegas) {
                assert!((given / expected - 1.0).abs() < 1e-3, "{given} {expected}");
            }
            assert!((given[1] / given[0] - 1.0).abs() < 1e-10, "{given:?}");
        }
    }

    /// The angle of the minimum is one that a loose file of a linear molecule can have too.
    #[test]
    fn a_nearly_straight_minimum_keeps_its_angle() {
        let masses = coordinate_masses(&[15.999, 12.011, 15.999]);
        for degrees in [163.0_f64, 168.0, 174.0] {
            let bent = |angle: f64, a: f64, b: f64| {
                let half = 0.5 * angle.to_radians();
                let (sin, cos) = half.sin_cos();
                [a * cos, -a * sin, 0.0, 0.0, 0.0, 0.0, b * cos, b * sin, 0.0]
            };
            let bottom = (PI - degrees.to_radians()).powi(2);
            let energy = |x: &[f64]| {
                let bond = |ends| 0.6 * (length(x, ends) - 2.2_f64).powi(2);
                let off = PI - angle([atom(x, 0), atom(x, 2)], atom(x, 1));
                bond([0, 1]) + bond([1, 2]) + 0.02 / bottom * (off * off - bottom).powi(2)
            };
            let truth = bent(degrees, 2.2, 2.2);
            let (_, hessian) = derivatives(energy, &truth);
            let expected = vibrations(&truth, &hessian, &masses);
            let loose = bent(degrees + 0.3, 2.202, 2.199);
            let found = behind(
                &elements("OCO"),
                &loose,
                derivatives(energy, &loose),
                &masses,
            )
            .unwrap();
            assert_eq!(found.vibrations.omegas.len(), 3);
            let ends = [0, 2].map(|i| atom(&found.coordinates, i));
            let angle = angle(ends, atom(&found.coordinates, 1)).to_degrees();
            assert!((angle - degrees).abs() < 0.1, "{degrees} {angle}");
            for (found, expected) in found.vibrations.omegas.iter().zip(&expected) {
                assert!((found / expected - 1.0).abs() < 0.1, "{found} {expected}");
            }
        }
    }

    /// The length of the bond of the oxygen atoms at the crossing of the surface with a product that
    /// falls apart along this bond, and the slope and the curvature of the difference.
    const CROSSED: (f64, f64, f64) = (2.95, 0.08, 0.2);

    /// Reactant and product about `x`.
    fn crossed(x: &[f64]) -> [State; 2] {
        let product = |x: &[f64]| {
            let step = length(x, [1, 2]) - CROSSED.0;
            energy(x) - CROSSED.1 * step - 0.5 * CROSSED.2 * step.powi(2)
        };
        let state = |energy: &dyn Fn(&[f64]) -> f64| {
            let (gradient, hessian) = derivatives(energy, x);
            State {
                energy: energy(x),
                gradient,
                hessian,
            }
        };
        [state(&energy), state(&product)]
    }

    #[test]
    fn the_crossing_behind_a_loose_structure_is_the_lowest_one() {
        let masses = coordinate_masses(&[1.008, 15.999, 15.999, 1.008]);
        let elements = elements("HOOH");
        let turn = (-0.4_f64).acos();
        let truth = peroxide([1.83, CROSSED.0, 1.83], [1.75, 1.75], turn);
        let states = crossed(&truth);
        assert!(slope_left(&states, &masses) < 1e-8);
        let known = point_behind(&elements, &truth, &states, &masses)
            .unwrap()
            .unwrap();
        let loose = peroxide(
            [1.824, CROSSED.0 + 0.003, 1.825],
            [1.753, 1.746],
            turn + 0.04,
        );
        let states = crossed(&loose);
        assert!(!is_there(&states, &masses));
        let found = point_behind(&elements, &loose, &states, &masses)
            .unwrap()
            .unwrap();
        assert_eq!(found.vibrations.omegas.len(), 5);
        let [reactant, product] = [&found.states[0], &found.states[1]];
        assert!((reactant.energy - product.energy).abs() < 1e-10);
        assert!((reactant.energy - known.states[0].energy).abs() < 2e-5);
        assert!((length(&found.coordinates, [1, 2]) - CROSSED.0).abs() < 1e-3);
        for temperature in [200.0, 600.0] {
            let beta = 1.0 / (KB_HARTREE * temperature);
            let [error, exact] =
                [&found, &known].map(|one| log_partition(&one.vibrations.omegas, beta));
            let bar = found.vibrations.log_error(beta);
            assert!(
                (error - exact).abs() < bar && bar < 1.0,
                "{error} {exact} {bar}"
            );
        }
    }

    /// The rate of a molecule in files with these structures of the minimum and of the crossing.
    fn rate(name: &str, minimum: &[f64], crossing: &[f64]) -> GoldenRecord {
        let (gradient, hessian) = derivatives(energy, minimum);
        let well = State {
            energy: energy(minimum),
            gradient,
            hessian,
        };
        let molecule = in_files(
            name,
            "HOOH",
            &[1.008, 15.999, 15.999, 1.008],
            (minimum, well),
            (crossing, crossed(crossing)),
        );
        molecule.thermal_row(600.0, 1e-5)
    }

    fn in_files(
        name: &str,
        symbols: &str,
        masses_amu: &[f64],
        (minimum, well): (&[f64], State),
        (crossing, [reactant, product]): (&[f64], [State; 2]),
    ) -> Molecule {
        let place =
            std::env::temp_dir().join(format!("spectral-valence-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&place).unwrap();
        let write = |file: &str, x: &[f64], state: &State| {
            let point = serde_json::json!({
                "elements": elements(symbols),
                "coordinates_bohr": x,
                "energy_hartree": state.energy,
                "gradient_hartree_bohr": state.gradient,
                "hessian_hartree_bohr2": state.hessian,
            });
            let path = place.join(file);
            std::fs::write(&path, point.to_string()).unwrap();
            path
        };
        let surfaces = SurfacesConfig::Quadratic {
            minimum: write("minimum.json", minimum, &well),
            reactant: write("reactant.json", crossing, &reactant),
            product: write("product.json", crossing, &product),
            crossing_height_kcal_mol: None,
        };
        let molecule = Molecule::read(masses_amu, &surfaces).unwrap();
        std::fs::remove_dir_all(&place).unwrap();
        molecule
    }

    /// The seam is four times softer along the bend than the part of the reactant in it. On these
    /// surfaces, which have a third order of the bend, the rate at 500 K is 0.33 larger in `ln k`
    /// than on their files.
    #[test]
    fn a_flat_seam_makes_no_ok_rate_where_the_molecule_swings_far() {
        let bent = |[a, b, z]: [f64; 3]| {
            let across = a * (1.0 - z * z).sqrt();
            vec![across, 0.0, a * z, 0.0, 0.0, 0.0, 0.0, 0.0, b]
        };
        type Constants = [[f64; 2]; 3];
        let energy = |x: &[f64], [first, second, bend]: Constants, skew: f64| {
            let stretch = |ends, [k, start]: [f64; 2]| 0.5 * k * (length(x, ends) - start).powi(2);
            let off = angle([atom(x, 0), atom(x, 2)], atom(x, 1)).cos() - bend[1];
            let bend = bend[0] * off * off * (1.0 + skew * off);
            stretch([0, 1], first) + stretch([1, 2], second) + bend
        };
        let state = |energy: &dyn Fn(&[f64]) -> f64, x: &[f64]| {
            let (gradient, hessian) = derivatives(energy, x);
            State {
                energy: energy(x),
                gradient,
                hessian,
            }
        };
        let reactant = |x: &[f64]| {
            let constants = [
                [0.391118727884, 1.961098596796],
                [0.535400244534, 2.187132698210],
                [0.032999125840, -0.690187809720],
            ];
            energy(x, constants, 0.391127250013)
        };
        let product = |x: &[f64]| {
            let constants = [
                [0.308417887676, 2.209190086120],
                [0.434573114136, 2.286044035553],
                [0.092115904072, -0.719646891101],
            ];
            energy(x, constants, -0.190167295457) - 0.023955332498
        };
        let minimum = bent([1.961098596796, 2.187132698210, -0.690187809720]);
        let crossing = bent([1.858145977040, 2.144362355340, -0.492725774971]);
        let molecule = in_files(
            "flat",
            "HCO",
            &[13.129e6, 1.014e6, 8.358e6],
            (&minimum, state(&reactant, &minimum)),
            (
                &crossing,
                [state(&reactant, &crossing), state(&product, &crossing)],
            ),
        );
        let cold = molecule.thermal_row(50.0, 1e-4);
        assert_eq!(cold.status, "ok", "{cold:?}");
        assert!(cold.ln_rate_error.unwrap() > 0.08, "{cold:?}");
        let hot = molecule.thermal_row(500.0, 1e-4);
        assert_eq!(hot.status, "approximate", "{hot:?}");
        assert!((hot.ln_rate_error.unwrap() - 0.31).abs() < 0.01, "{hot:?}");
        let warning = hot.warning.unwrap();
        assert!(warning.contains("swings far along the seam"), "{warning}");
    }

    /// The reactant is quadratic in the places of the atoms and turns with the molecule. The files of
    /// its two structures then show no third order, although the angle has one.
    #[test]
    fn a_minimum_on_the_surface_of_the_rate_shows_no_third_order() {
        let names = elements("HCO");
        let masses = coordinate_masses(&[1.0, 12.0, 16.0]);
        let crossing = [1.9, 0.0, -0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 2.2];
        let energy = |x: &[f64], start: [f64; 3]| {
            let bend = angle([atom(x, 0), atom(x, 2)], atom(x, 1)).cos() - start[2];
            0.2 * (length(x, [0, 1]) - start[0]).powi(2)
                + 0.3 * (length(x, [1, 2]) - start[1]).powi(2)
                + 0.03 * bend * bend
        };
        let state = |start| {
            let (gradient, hessian) = derivatives(|x| energy(x, start), &crossing);
            State {
                energy: 0.0,
                gradient,
                hessian,
            }
        };
        let states = [[1.98, 2.25, -0.65], [2.2, 2.1, -0.1]].map(state);
        let split = RigidSplit::new(&crossing, &masses, true).unwrap();
        let n = split.internal.ncols();
        let curvature = split.reduce(&mass_weighted(&states[0].hessian, &masses).unwrap());
        let force = Array1::from(per_root_mass(&states[0].gradient, &masses));
        let force = split.internal.t().dot(&force);
        let way = linalg::solve(&row_major(&curvature), n, &force.to_vec()).unwrap();
        let way = split.internal.dot(&Array1::from(way)).to_vec();
        let way = per_root_mass(&way, &masses);
        let minimum: Vec<f64> = crossing
            .iter()
            .zip(&way)
            .map(|(x, step)| x - step)
            .collect();
        let frame = Frame::new(&crossing, &masses, 6).unwrap();
        let mut surface = Turning {
            frame: &frame,
            energy: 0.0,
            gradient: &states[0].gradient,
            hessian: &states[0].hessian,
        };
        let found = surface.evaluate(&minimum, 1, 9, 2);
        let (gradient, hessian) = (found.gradient.unwrap(), found.hessian.unwrap());
        assert!(
            gradient.iter().all(|force| force.abs() < 1e-6),
            "{gradient:?}"
        );
        let given = (&minimum[..], &hessian[..]);
        let surface = Some((&gradient[..], &hessian[..]));
        let bent = bent(&names, (&crossing, &states), given, surface, &masses);
        let bent = bent.unwrap().unwrap();
        let largest = |change: &Array2<f64>| change.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
        let known = largest(&bent.change);
        assert!(largest(&bent.beyond.unwrap()) < 1e-4 * known, "{known}");
    }

    #[test]
    fn loose_files_give_the_rate_of_the_tight_ones_within_their_error() {
        let turn = (-0.4_f64).acos();
        let at = |oo: f64| peroxide([1.83, oo, 1.83], [1.75, 1.75], turn);
        let off = |oo: f64| peroxide([1.824, oo, 1.825], [1.753, 1.746], turn + 0.04);
        let tight = rate("tight", &at(2.74), &at(CROSSED.0));
        // The instanton is 0.94 times the integral over the time, and nearly all of the error is that.
        assert!(tight.ln_rate_error.unwrap() < 0.14, "{tight:?}");
        for (name, minimum, crossing) in [
            ("minimum", off(2.735), at(CROSSED.0)),
            ("crossing", at(2.74), off(CROSSED.0)),
            ("both", off(2.735), off(CROSSED.0)),
        ] {
            let loose = rate(name, &minimum, &crossing);
            let apart = (loose.ln_rate.unwrap() - tight.ln_rate.unwrap()).abs();
            assert!(
                apart < loose.ln_rate_error.unwrap(),
                "{name} {apart} {loose:?}"
            );
            assert!(apart < 0.1, "{name} {apart}");
        }
    }

    /// The farther the crossing is from the structure, the less the files show of it.
    #[test]
    fn a_file_far_from_the_crossing_gives_no_error() {
        let turn = (-0.4_f64).acos();
        let at = |oo: f64, more: f64| peroxide([1.83, oo, 1.83], [1.75, 1.75], turn + more);
        let mut with_error = [0, 0];
        for more in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5] {
            let row = rate("far", &at(2.74, 0.0), &at(CROSSED.0, more));
            let warning = row.warning.unwrap_or_default();
            let is_known = !warning.contains("so the rate has no error");
            assert_eq!(row.ln_rate_error.is_some(), is_known, "{more} {warning}");
            assert!(is_known || row.status == "approximate", "{more} {warning}");
            with_error[usize::from(is_known)] += 1;
        }
        assert!(with_error.iter().all(|rows| *rows > 0), "{with_error:?}");
    }

    /// The way to the lowest crossing is longer than what the second order of a file is good for.
    #[test]
    fn a_crossing_far_above_the_lowest_one_makes_no_ok_rate() {
        let turn = (-0.4_f64).acos();
        let at = |oo: f64, angles: [f64; 2]| peroxide([1.83, oo, 1.83], angles, turn);
        let minimum = at(2.74, [1.75; 2]);
        let lowest = rate("lowest", &minimum, &at(CROSSED.0, [1.75; 2]));
        assert_eq!(lowest.status, "ok");
        let high = rate("high", &minimum, &at(CROSSED.0, [1.88, 1.63]));
        assert_eq!(high.status, "approximate", "{high:?}");
        let warning = high.warning.unwrap();
        assert!(warning.contains("and 1.43 kcal/mol lower"), "{warning}");
        let height = 1.43 * KCAL_MOL / (KB_HARTREE * 600.0);
        assert!(high.ln_rate_error.unwrap() > height, "{height}");
    }

    /// The turn is on top of its barrier, and the stretched bonds hide it from the Hessian.
    #[test]
    fn a_file_that_hides_its_minimum_has_a_rate_with_a_wide_error() {
        let turn = (-0.4_f64).acos();
        let hidden = peroxide([1.84, 2.745, 1.84], [1.75, 1.75], PI - 0.01);
        let masses = coordinate_masses(&[1.008, 15.999, 15.999, 1.008]);
        let found = behind(
            &elements("HOOH"),
            &hidden,
            derivatives(energy, &hidden),
            &masses,
        );
        assert!(found.is_none());
        let at = |oo: f64| peroxide([1.83, oo, 1.83], [1.75, 1.75], turn);
        let row = rate("hidden", &hidden, &at(CROSSED.0));
        assert_eq!(row.status, "approximate");
        assert!(row.ln_rate_error.unwrap() > LARGEST_ERROR, "{row:?}");
        let warning = row.warning.unwrap();
        assert!(
            warning.contains("the structure of the reactant is not its minimum"),
            "{warning}"
        );
    }
}
