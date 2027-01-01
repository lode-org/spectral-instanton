//! How many orbits belong to one saddle.
//!
//! `κ` is the rate of one orbit over the harmonic rate of one saddle. The
//! surface has as many equivalent orbits for each saddle as the saddle has
//! symmetry operations for each one of the orbit. A twisted saddle has a mirror
//! image of its own. Where the cold orbit is planar, both share it, and each has
//! one half. A planar saddle whose orbit leaves the plane has two.
//!
//! An operation is a rotation, or a rotation with an inversion, that takes every
//! atom to one of its kind all along the path. One that swaps the two ends of
//! the path takes reactants to products and is none.

use super::Geometry;
use crate::step_error::Orbit;
use crate::Rotation;

/// Largest distance in bohr of an atom from the image of another one.
const SAME: f64 = 1.0e-2;
/// The same for one part of a molecule while the other part turns, which bends
/// it a little.
const SAME_PART: f64 = 0.2;
/// How far the atoms of the saddle move along the reaction coordinate, in bohr.
const ALONG: f64 = 0.3;

type Point = [f64; 3];

fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: Point) -> f64 {
    dot(a, a).sqrt()
}

fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Orthonormal axes with the first one along `p` and the second one in the
/// plane of `p` and `q`.
fn axes(p: Point, q: Point) -> [Point; 3] {
    let unit = |v: Point| v.map(|x| x / norm(v));
    let (first, third) = (unit(p), unit(cross(p, q)));
    [first, cross(third, first), third]
}

fn apart(a: Point, b: Point) -> f64 {
    norm([a[0] - b[0], a[1] - b[1], a[2] - b[2]])
}

/// Largest distance of an atom of `a` from one of its kind in `b`, for the best way
/// to lay one on the other, mirrored or not. `None` where no way fits.
pub(super) fn distance(geometry: &Geometry, a: &[f64], b: &[f64]) -> Option<f64> {
    let (a, b) = (Path::new(geometry, a), Path::new(geometry, b));
    match [&a, &b].map(|path| path.is_straight(SAME)) {
        [false, false] => a.over(&b),
        [true, true] => a.along_line(&b),
        _ => None,
    }
}

/// The atoms at several places along a path.
#[derive(Clone, Debug)]
pub(super) struct Path {
    kinds: Vec<(String, u64)>,
    masses: Vec<f64>,
    /// One row for each atom, about the common centre of mass.
    rows: Vec<Vec<Point>>,
}

/// Operations of a path that is not straight, by handedness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Operations {
    proper: usize,
    improper: usize,
}

impl Path {
    /// `beads` has the coordinates of all atoms of `geometry`, one place after
    /// the other.
    pub(super) fn new(geometry: &Geometry, beads: &[f64]) -> Self {
        Self::of_atoms(
            geometry,
            beads,
            &(0..geometry.symbols.len()).collect::<Vec<_>>(),
        )
    }

    /// An orbit from one turning point to the other.
    pub(super) fn along(geometry: &Geometry, orbit: &Orbit) -> Self {
        const INTERVALS: usize = 8;
        let beads: Vec<f64> = (0..=INTERVALS)
            .flat_map(|i| orbit.at_mapped(std::f64::consts::PI * i as f64 / INTERVALS as f64))
            .collect();
        Self::new(geometry, &beads)
    }

    /// `beads` has the coordinates of `atoms` alone.
    pub(super) fn of_atoms(geometry: &Geometry, beads: &[f64], atoms: &[usize]) -> Self {
        let masses: Vec<f64> = atoms.iter().map(|a| geometry.masses_au[3 * a]).collect();
        let kinds = (atoms.iter().zip(&masses))
            .map(|(a, mass)| (geometry.symbols[*a].clone(), mass.to_bits()))
            .collect();
        let rows = (0..atoms.len())
            .map(|i| {
                let bead = |x: &[f64]| [x[3 * i], x[3 * i + 1], x[3 * i + 2]];
                beads.chunks_exact(3 * atoms.len()).map(bead).collect()
            })
            .collect();
        Self::centred(kinds, masses, rows)
    }

    fn centred(kinds: Vec<(String, u64)>, masses: Vec<f64>, mut rows: Vec<Vec<Point>>) -> Self {
        let (mut centre, mut total) = ([0.0; 3], 0.0);
        for (row, mass) in rows.iter().zip(&masses) {
            for point in row {
                total += mass;
                for (sum, x) in centre.iter_mut().zip(point) {
                    *sum += mass * x;
                }
            }
        }
        for x in rows.iter_mut().flatten() {
            *x = [0, 1, 2].map(|i| x[i] - centre[i] / total);
        }
        Self {
            kinds,
            masses,
            rows,
        }
    }

    /// The saddle and a little of the reaction coordinate on both sides of it.
    /// `mode` is its mass-weighted direction.
    pub(super) fn of_saddle(geometry: &Geometry, mode: &[f64]) -> Self {
        let x = &geometry.coordinates_bohr;
        let step: Vec<f64> = (mode.iter().zip(&geometry.masses_au))
            .map(|(v, m)| v / m.sqrt())
            .collect();
        let largest = (step.chunks_exact(3))
            .map(|s| norm([s[0], s[1], s[2]]))
            .fold(0.0, f64::max);
        let beads: Vec<f64> = [ALONG, -ALONG]
            .iter()
            .flat_map(|by| x.iter().zip(&step).map(move |(x, s)| x + by * s / largest))
            .collect();
        Self::new(geometry, &beads)
    }

    fn part(&self, atoms: &[usize]) -> Self {
        Self::centred(
            atoms.iter().map(|a| self.kinds[*a].clone()).collect(),
            atoms.iter().map(|a| self.masses[*a]).collect(),
            atoms.iter().map(|a| self.rows[*a].clone()).collect(),
        )
    }

    /// The path without its turn about the line through its first two atoms.
    fn without_turn(&self) -> Self {
        let from = |a: Point, b: Point| [0, 1, 2].map(|k| b[k] - a[k]);
        // Each point of `place` from the first atom, along the line and off it.
        let split = |place: usize| -> (Point, Vec<(f64, Point)>) {
            let line = from(self.rows[0][place], self.rows[1][place]);
            let line = line.map(|x| x / norm(line));
            let parts = (self.rows.iter())
                .map(|row| {
                    let x = from(self.rows[0][place], row[place]);
                    let along = dot(x, line);
                    (along, [0, 1, 2].map(|k| x[k] - along * line[k]))
                })
                .collect();
            (line, parts)
        };
        let (_, first) = split(0);
        let mut rows = self.rows.clone();
        for place in 0..self.rows[0].len() {
            let (line, parts) = split(place);
            let (mut sine, mut cosine) = (0.0, 0.0);
            for ((mass, (_, off)), (_, to)) in self.masses.iter().zip(&parts).zip(&first) {
                sine += mass * dot(line, cross(*off, *to));
                cosine += mass * dot(*off, *to);
            }
            let (sine, cosine) =
                rgsafemath_core::sincos_certified(rgsafemath_core::atan2_certified(sine, cosine));
            for (row, (along, off)) in rows.iter_mut().zip(&parts) {
                let aside = cross(line, *off);
                row[place] = [0, 1, 2].map(|k| {
                    self.rows[0][place][k] + along * line[k] + cosine * off[k] + sine * aside[k]
                });
            }
        }
        Self::centred(self.kinds.clone(), self.masses.clone(), rows)
    }

    /// Atom and place of the point farthest from the centre, and of the one
    /// farthest from the line through both.
    fn frame(&self) -> [(usize, usize); 2] {
        let farthest = |height: &dyn Fn(Point) -> f64| {
            let mut best = ((0, 0), f64::NEG_INFINITY);
            for (atom, row) in self.rows.iter().enumerate() {
                for (place, point) in row.iter().enumerate() {
                    if height(*point) > best.1 {
                        best = ((atom, place), height(*point));
                    }
                }
            }
            best.0
        };
        let first = farthest(&norm);
        let along = self.rows[first.0][first.1];
        [first, farthest(&|point| norm(cross(along, point)))]
    }

    fn at(&self, (atom, place): (usize, usize)) -> Point {
        self.rows[atom][place]
    }

    fn is_straight(&self, tolerance: f64) -> bool {
        let [first, second] = self.frame().map(|at| self.at(at));
        norm(cross(first, second)) <= tolerance * norm(first).max(tolerance)
    }

    /// Operations that keep each atom of `held` where it is. `None` for a
    /// straight path, which has infinitely many.
    fn operations(&self, held: &[usize], tolerance: f64) -> Option<Operations> {
        if self.is_straight(tolerance) {
            return None;
        }
        let [first, second] = self.frame();
        let from = axes(self.at(first), self.at(second));
        let count = |sign: f64| {
            let image = |at| self.at(at).map(|x| sign * x);
            let mut found = 0;
            for i in 0..self.rows.len() {
                for j in 0..self.rows.len() {
                    let (p, q) = (image((i, first.1)), image((j, second.1)));
                    if (first.0 == second.0) != (i == j)
                        || (norm(p) - norm(self.at(first))).abs() > tolerance
                        || (apart(p, q) - apart(self.at(first), self.at(second))).abs()
                            > 2.0 * tolerance
                        || norm(cross(p, q)) <= tolerance * norm(p)
                    {
                        continue;
                    }
                    let to = axes(p, q);
                    let turned = |x: Point| {
                        let along = from.map(|axis| dot(axis, x));
                        [0, 1, 2].map(|k| (0..3).map(|n| along[n] * to[n][k]).sum::<f64>())
                    };
                    // Two atoms in one plane with the axis can both lie where the
                    // second point goes to, for the same operation.
                    let image = self.image(&turned, sign, held, tolerance);
                    found += usize::from(
                        image.is_some_and(|image| image[first.0] == i && image[second.0] == j),
                    );
                }
            }
            found
        };
        Some(Operations {
            proper: count(1.0),
            improper: count(-1.0),
        })
    }

    /// The atom of the same kind to which `turned` takes every one, inverted when
    /// `sign` is −1.
    fn image(
        &self,
        turned: &dyn Fn(Point) -> Point,
        sign: f64,
        held: &[usize],
        tolerance: f64,
    ) -> Option<Vec<usize>> {
        let mut image = Vec::with_capacity(self.rows.len());
        for (atom, row) in self.rows.iter().enumerate() {
            let row: Vec<Point> = row.iter().map(|x| turned(*x)).collect();
            let partner = (0..self.rows.len()).find(|&other| {
                !image.contains(&other)
                    && self.kinds[other] == self.kinds[atom]
                    && (other == atom || !(held.contains(&atom) || held.contains(&other)))
                    && (row.iter().zip(&self.rows[other]))
                        .all(|(x, y)| apart(*x, y.map(|y| sign * y)) <= tolerance)
            })?;
            image.push(partner);
        }
        Some(image)
    }

    /// Whether all atoms stay on one line.
    pub(super) fn is_line(&self) -> bool {
        self.is_straight(SAME)
    }

    /// Whether it differs from its mirror image.
    pub(super) fn is_chiral(&self) -> bool {
        (self.operations(&[], SAME)).is_some_and(|all| all.improper == 0)
    }

    /// Whether all atoms stay in one plane.
    pub(super) fn is_planar(&self) -> bool {
        let [first, second] = self.frame().map(|at| self.at(at));
        let normal = cross(first, second);
        let size = norm(normal);
        size <= SAME * norm(first)
            || (self.rows.iter().flatten()).all(|x| dot(*x, normal).abs() <= SAME * size)
    }

    /// [`distance`] of two single places that are not straight.
    fn over(&self, other: &Self) -> Option<f64> {
        let [first, second] = self.frame();
        let from = axes(self.at(first), self.at(second));
        let atoms = self.rows.len();
        let flat = |path: &Self, order: &[usize], sign: f64| -> Vec<f64> {
            (order.iter())
                .flat_map(|atom| path.rows[*atom][0].map(|x| sign * x))
                .collect()
        };
        let own: Vec<usize> = (0..atoms).collect();
        let mut least: Option<f64> = None;
        for sign in [1.0, -1.0] {
            for (i, j) in (0..atoms).flat_map(|i| (0..atoms).map(move |j| (i, j))) {
                let [p, q] = [i, j].map(|atom| other.rows[atom][0].map(|x| sign * x));
                if (first.0 == second.0) != (i == j)
                    || other.kinds[i] != self.kinds[first.0]
                    || other.kinds[j] != self.kinds[second.0]
                    || norm(cross(p, q)) <= SAME * norm(p)
                {
                    continue;
                }
                let to = axes(p, q);
                let mut left: Vec<usize> = own.clone();
                let order: Option<Vec<usize>> = (0..atoms)
                    .map(|atom| {
                        let along = from.map(|axis| dot(axis, self.rows[atom][0]));
                        let x = [0, 1, 2].map(|k| (0..3).map(|n| along[n] * to[n][k]).sum::<f64>());
                        let gap = |b: usize| apart(x, other.rows[b][0].map(|y| sign * y));
                        let next = (0..left.len())
                            .filter(|at| other.kinds[left[*at]] == self.kinds[atom])
                            .min_by(|a, b| gap(left[*a]).total_cmp(&gap(left[*b])))?;
                        Some(left.swap_remove(next))
                    })
                    .collect();
                let Some(order) = order else { continue };
                let (a, b) = (flat(self, &own, 1.0), flat(other, &order, sign));
                let Ok((turn, _)) = crate::soft_doublet::procrustes_rotation(&a, &b, false) else {
                    continue;
                };
                let farthest = (a.chunks_exact(3).zip(b.chunks_exact(3)))
                    .map(|(a, b)| {
                        let x = [0, 1, 2].map(|k| (0..3).map(|n| a[n] * turn[3 * n + k]).sum());
                        apart(x, [b[0], b[1], b[2]])
                    })
                    .fold(0.0, f64::max);
                least = Some(least.map_or(farthest, |least| least.min(farthest)));
            }
        }
        least
    }

    /// [`distance`] of two straight single places.
    fn along_line(&self, other: &Self) -> Option<f64> {
        let line = |path: &Self| -> Vec<(f64, usize)> {
            let end = path.at(path.frame()[0]);
            let mut found: Vec<(f64, usize)> = (path.rows.iter().enumerate())
                .map(|(atom, row)| (dot(row[0], end) / norm(end), atom))
                .collect();
            found.sort_by(|a, b| a.0.total_cmp(&b.0));
            found
        };
        let (own, mut other_line) = (line(self), line(other));
        let mut least: Option<f64> = None;
        for _ in 0..2 {
            let pairs = || own.iter().zip(&other_line);
            if pairs().all(|(a, b)| self.kinds[a.1] == other.kinds[b.1]) {
                let farthest = pairs().map(|(a, b)| (a.0 - b.0).abs()).fold(0.0, f64::max);
                least = Some(least.map_or(farthest, |least| least.min(farthest)));
            }
            other_line.reverse();
            other_line.iter_mut().for_each(|(x, _)| *x = -*x);
        }
        least
    }

    /// Ways to take the atoms of the mirror image for those of the path: the atom
    /// of the image that stands for each one. The image of every atom itself comes
    /// first. The others are those of the closest atoms of the same kind, for each
    /// way to lay the image on the path.
    pub(super) fn images(&self) -> Vec<Vec<usize>> {
        let mut found = vec![(0..self.rows.len()).collect::<Vec<_>>()];
        if self.is_straight(SAME) {
            return found;
        }
        let [first, second] = self.frame();
        let from = axes(self.at(first), self.at(second));
        for i in 0..self.rows.len() {
            for j in 0..self.rows.len() {
                if (first.0 == second.0) != (i == j)
                    || self.kinds[i] != self.kinds[first.0]
                    || self.kinds[j] != self.kinds[second.0]
                {
                    continue;
                }
                let [p, q] = [(i, first.1), (j, second.1)].map(|at| self.at(at).map(|x| -x));
                if norm(cross(p, q)) <= SAME * norm(p) {
                    continue;
                }
                let to = axes(p, q);
                let turned = |x: Point| {
                    let along = from.map(|axis| dot(axis, x));
                    [0, 1, 2].map(|k| (0..3).map(|n| along[n] * to[n][k]).sum::<f64>())
                };
                let partner = |atom: usize| {
                    let row: Vec<Point> = self.rows[atom].iter().map(|x| turned(*x)).collect();
                    let far = |other: usize| -> f64 {
                        (row.iter().zip(&self.rows[other]))
                            .map(|(x, y)| apart(*x, y.map(|y| -y)).powi(2))
                            .sum()
                    };
                    (0..self.rows.len())
                        .filter(|other| self.kinds[*other] == self.kinds[atom])
                        .min_by(|a, b| far(*a).total_cmp(&far(*b)))
                };
                let image: Option<Vec<usize>> = (0..self.rows.len()).map(partner).collect();
                let Some(image) = image else { continue };
                let mut each = image.clone();
                each.sort_unstable();
                each.dedup();
                if each.len() == image.len() && !found.contains(&image) {
                    found.push(image);
                }
            }
        }
        found
    }

    /// The symmetry number that a rate takes for this species: that of the
    /// rotation, and half of it for one of two mirror images.
    pub(super) fn number(&self) -> f64 {
        if self.rows.len() == 1 {
            return 1.0;
        }
        if let Some(all) = self.operations(&[], SAME) {
            return 0.5 * (all.proper + all.improper) as f64;
        }
        let swaps = self.rows.iter().zip(&self.kinds).all(|(row, kind)| {
            (self.rows.iter().zip(&self.kinds)).any(|(other, same)| {
                same == kind
                    && (row.iter().zip(other)).all(|(x, y)| apart(*x, y.map(|y| -y)) <= SAME)
            })
        });
        if swaps {
            2.0
        } else {
            1.0
        }
    }

    /// Orbits like `orbit` for each saddle like this one. `None` where only one
    /// of them is straight: a straight saddle has a whole circle of bent orbits.
    pub(super) fn orbits(&self, orbit: &Path) -> Option<f64> {
        if self.is_straight(SAME) && orbit.is_straight(SAME) {
            return Some(1.0);
        }
        let [saddle, orbit] = [self, orbit].map(|path| {
            let all = path.operations(&[], SAME)?;
            Some((all.proper + all.improper) as f64)
        });
        Some(saddle? / orbit?)
    }

    /// The same for the rate integrated over an internal rotation. One period
    /// of it holds the mirror image of a saddle that only the turn makes
    /// unlike its image, so the two share the integral.
    pub(super) fn turns(&self, rotation: &Rotation) -> Option<f64> {
        let all = self.operations(&[], SAME)?;
        let atoms = |of: &dyn Fn(usize) -> bool| -> Vec<usize> {
            let others = (0..self.rows.len()).filter(|a| !rotation.axis.contains(a) && of(*a));
            rotation.axis.iter().copied().chain(others).collect()
        };
        let turning = atoms(&|a| rotation.rotor.contains(&a));
        let resting = atoms(&|a| !rotation.rotor.contains(&a));
        let mirrored = [turning, resting].iter().all(|atoms| {
            let part = self.part(atoms).without_turn();
            (part.operations(&[0, 1], SAME_PART)).is_none_or(|all| all.improper > 0)
        });
        Some(if all.improper == 0 && mirrored {
            0.5
        } else {
            1.0
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn path(symbols: &[&str], beads: &[&[[f64; 3]]]) -> Path {
        let kinds = symbols.iter().map(|s| (s.to_string(), 0)).collect();
        let rows = (0..symbols.len())
            .map(|i| beads.iter().map(|bead| bead[i]).collect())
            .collect();
        Path::centred(kinds, vec![1.0; symbols.len()], rows)
    }

    /// A chain of four atoms with this dihedral and this first bond.
    fn chain(angle: f64, bond: f64) -> [[f64; 3]; 4] {
        let (s, c) = angle.sin_cos();
        [
            [bond, 0.0, -0.4],
            [0.0; 3],
            [0.0, 0.0, 2.4],
            [1.7 * c, 1.7 * s, 3.0],
        ]
    }

    #[test]
    fn a_structure_is_compared_whichever_way_it_lies() {
        let line = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 5.0, 0.0, 0.0];
        let bent = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 3.0, 0.0];
        let geometry = |symbols: [&str; 3]| Geometry {
            symbols: symbols.map(str::to_string).to_vec(),
            coordinates_bohr: bent.to_vec(),
            masses_au: vec![1.0; 9],
            cell_angstrom: [0.0; 9],
            periodic_axes: [false; 3],
            fixed: vec![false; 9],
        };
        let kinds = geometry(["H", "O", "H"]);
        let near = |a: &[f64], b: &[f64], at: f64| {
            let found = distance(&kinds, a, b).expect("a way");
            assert!((found - at).abs() < 1.0e-2, "{found}");
        };
        // The outer atoms swapped, turned and moved.
        let swapped = [4.0, 1.0, 7.0, 1.0, 1.0, 7.0, 1.0, 1.0, 5.0];
        near(&bent, &swapped, 0.0);
        near(&line, &[1.0, 5.0, 0.0, 1.0, 2.0, 0.0, 1.0, 0.0, 0.0], 0.0);
        near(&line, &[0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 5.3, 0.0, 0.0], 0.2);
        assert!(distance(&kinds, &bent, &line).is_none());
        let other = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 4.0, 0.0];
        assert!(distance(&kinds, &bent, &other).is_none_or(|far| far > 0.1));
        assert!(distance(&geometry(["H", "O", "F"]), &bent, &swapped).is_none_or(|far| far > 0.1));
    }

    fn turn() -> Rotation {
        Rotation {
            axis: [1, 2],
            rotor: vec![0],
            frame: vec![3],
        }
    }

    #[test]
    fn two_twisted_saddles_share_a_planar_orbit() {
        let symbols = ["H", "O", "O", "F"];
        let of = |a: f64, b: f64| path(&symbols, &[&chain(a, 1.5), &chain(b, 2.6)]);
        let (twisted, planar) = (of(0.9, 0.8), of(0.0, 0.0));
        assert_eq!(twisted.number(), 0.5);
        assert_eq!(planar.number(), 1.0);
        assert_eq!(twisted.orbits(&twisted), Some(1.0));
        assert_eq!(twisted.orbits(&planar), Some(0.5));
        assert_eq!(planar.orbits(&twisted), Some(2.0));
        assert_eq!(twisted.turns(&turn()), Some(0.5));
        assert_eq!(planar.turns(&turn()), Some(1.0));
    }

    /// An orbit on which a second atom comes near the point that fixes the turn.
    #[test]
    fn an_operation_of_a_planar_path_counts_once() {
        let bead = |[a, b, c, d]: [[f64; 2]; 4]| [a, b, c, d].map(|[x, z]| [x, 0.0, z]);
        let start = [
            [2.2321743, -2.1523549],
            [-0.1929163, -1.3978837],
            [-0.1435346, 1.4007399],
            [1.8052368, 2.1180802],
        ];
        let middle = [
            [2.0220107, -2.1224830],
            [-0.1685009, -1.3993141],
            [-0.1685009, 1.3993141],
            [2.0220107, 2.1224830],
        ];
        let [a, b, c, d] = start.map(|[x, z]| [x, -z]);
        let beads = [start, middle, [d, c, b, a]].map(bead);
        let light = path(&["H", "C", "C", "H"], &beads.each_ref().map(|x| &x[..]));
        let orbit = Path::centred(light.kinds, vec![1.0, 12.0, 12.0, 1.0], light.rows);
        assert_eq!(orbit.number(), 1.0);
        assert_eq!(orbit.operations(&[], SAME).unwrap().proper, 1);
    }

    #[test]
    fn the_images_exchange_atoms_of_one_kind() {
        let twisted = |symbols: &[&str]| path(symbols, &[&chain(0.9, 1.8), &chain(0.8, 1.7)]);
        assert_eq!(twisted(&["H", "O", "O", "F"]).images(), [[0, 1, 2, 3]]);
        let images = twisted(&["H", "O", "O", "H"]).images();
        assert_eq!(images[0], [0, 1, 2, 3]);
        assert!(images.contains(&vec![3, 2, 1, 0]), "{images:?}");
        assert!(!twisted(&["H", "O", "O", "H"]).is_planar());
        assert!(path(&["H", "O", "O", "H"], &[&chain(0.0, 1.8)]).is_planar());
    }

    /// A centre with four different neighbours stays unlike its mirror image
    /// at every angle of the turn.
    #[test]
    fn a_turn_does_not_reach_the_image_of_a_chiral_centre() {
        let symbols = ["H", "O", "C", "F", "Cl", "N"];
        let atoms = |bond: f64| {
            let [a, b, c, d] = chain(0.9, bond);
            [a, b, c, d, [-1.9, 1.2, 3.1], [-1.0, -1.7, 3.2]]
        };
        let saddle = path(&symbols, &[&atoms(1.5), &atoms(2.6)]);
        assert_eq!(saddle.number(), 0.5);
        assert_eq!(saddle.turns(&turn()), Some(1.0));
    }

    #[test]
    fn known_molecules_have_their_symmetry_numbers() {
        let third = 2.0 * std::f64::consts::PI / 3.0;
        let ring = |r: f64, z: f64| {
            [0.0, 1.0, 2.0].map(|k| {
                let (s, c) = (third * k).sin_cos();
                [r * c, r * s, z]
            })
        };
        let [a, b, c] = ring(1.9, -0.7);
        let methane = [
            [0.0; 3],
            [0.0, 0.0, 2.05],
            [1.933, 0.0, -0.683],
            [-0.9665, 1.674, -0.683],
            [-0.9665, -1.674, -0.683],
        ];
        assert_eq!(path(&["C", "H", "H", "H", "H"], &[&methane]).number(), 12.0);
        assert_eq!(
            path(&["N", "H", "H", "H"], &[&[[0.0; 3], a, b, c]]).number(),
            3.0
        );
        let [a, b, c] = ring(1.9, 0.0);
        assert_eq!(
            path(&["C", "H", "H", "H"], &[&[[0.0; 3], a, b, c]]).number(),
            6.0
        );
        let water = [[0.0; 3], [1.4, 1.1, 0.0], [-1.4, 1.1, 0.0]];
        assert_eq!(path(&["O", "H", "H"], &[&water]).number(), 2.0);
        assert_eq!(
            path(&["H", "H"], &[&[[0.0; 3], [0.0, 1.4, 0.0]]]).number(),
            2.0
        );
        assert_eq!(
            path(&["O", "H"], &[&[[0.0; 3], [0.0, 1.8, 0.0]]]).number(),
            1.0
        );
        // The two ends of an exchange are reactants and products.
        let [near, far] = [1.5, 2.1];
        let start = [[0.0, 0.0, -near], [0.0; 3], [0.0, 0.0, far]];
        let end = [[0.0, 0.0, -far], [0.0; 3], [0.0, 0.0, near]];
        let exchange = path(&["H", "H", "H"], &[&start, &end]);
        assert_eq!(exchange.number(), 1.0);
        assert_eq!(exchange.orbits(&exchange), Some(1.0));
    }
}
