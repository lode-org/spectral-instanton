//! A reactant with a group of atoms that can turn freely.
//!
//! At the exact minimum such a turn is a zero of the ring, which the
//! elimination refuses. Off it the force that is left gives the turn a small
//! curvature, and the determinant depends on how exactly the minimum was found.
//!
//! A motion `v = ω × r + t` of some atoms as one piece that costs no energy
//! satisfies `H v = ω × g` at every geometry. So `H v − ω × g` tells it from a
//! vibration without the exact minimum.

use ndarray::{s, Array2, ArrayView2};
use rgmin::vecops::{dot_slice, gemm, nrm2_slice};

use crate::GenericPesError;

/// How far the atoms must move, against a turn at the same rate across the
/// group. A linear group does not move about its own axis, and with any amount
/// of that turn the force can explain the curvature of a weak vibration. For a
/// linear group this is the sine of the angle between the two axes, 1.7 degrees.
const LEAST_MOTION: f64 = 0.03;

/// One bead of a reactant.
pub(crate) struct Station<'a> {
    pub x: &'a [f64],
    pub masses: &'a [f64],
    pub gradient: &'a [f64],
    /// As the surface returned it, before its two halves are averaged.
    pub hessian: &'a [f64],
    /// The mass-weighted translations that the caller takes out, normalized.
    pub removed: &'a [Vec<f64>],
}

#[derive(Debug)]
pub(crate) struct FreeMotion {
    /// Counted from zero, in rising order.
    pub atoms: Vec<usize>,
    /// The atoms can also be shifted, without a turn.
    pub shift: bool,
    /// A curvature below this one cannot be told from zero.
    pub resolution: f64,
    /// The resolution is that of the Hessian and not the window of the ring.
    pub noisy: bool,
}

/// The first group of atoms that moves freely as one piece, `None` if there is
/// none or if the coordinates are not three for each atom.
///
/// `window` is the mass-weighted curvature that the ring takes for zero.
pub(crate) fn free_motion(
    station: &Station,
    window: f64,
) -> Result<Option<FreeMotion>, GenericPesError> {
    let n = station.x.len();
    let atoms = station.masses.chunks(3);
    if n < 6 || !n.is_multiple_of(3) || atoms.clone().any(|m| m.iter().any(|mass| *mass != m[0])) {
        return Ok(None);
    }
    let root: Vec<f64> = station.masses.iter().map(|mass| mass.sqrt()).collect();
    let weighted = |i: usize, j: usize| station.hessian[i * n + j] / (root[i] * root[j]);
    let even = Array2::from_shape_fn((n, n), |(i, j)| 0.5 * (weighted(i, j) + weighted(j, i)));
    let forces: Vec<Vec<f64>> = station
        .removed
        .iter()
        .map(|t| (0..n).map(|i| dot_slice(row(&even, i), t)).collect())
        .collect();
    for group in clusters(station.x) {
        let members: Vec<usize> = group.iter().flat_map(|a| 3 * a..3 * a + 3).collect();
        let odd: f64 = members
            .iter()
            .flat_map(|&j| (0..n).map(move |i| (i, j)))
            .map(|(i, j)| (0.5 * (weighted(i, j) - weighted(j, i))).powi(2))
            .sum();
        // A named translation shows the noise of three columns' worth of
        // entries. All columns of the group have as much for each entry.
        let shown: f64 = forces
            .iter()
            .flat_map(|force| members.iter().map(|&i| force[i] * force[i]))
            .sum();
        let shown = shown * n as f64 / station.removed.len().max(1) as f64;
        let noise = odd.max(shown).sqrt();
        let resolution = noise.max(window);
        let motions = Motions::new(station, &root, &group);
        let sizes = without(motions.columns.clone(), station.removed);
        let whole = motions.mass.sqrt();
        // At the resolution the added rows alone reach it for a motion that is
        // slower than the least one.
        let mut left = Array2::zeros((n + 6, 6));
        left.slice_mut(s![..n, ..])
            .assign(&motions.left(&even, &members, station.gradient, &root));
        for k in 0..6 {
            left[[n + k, k]] = resolution * LEAST_MOTION * whole;
        }
        let free = |motions: std::ops::Range<usize>| {
            let of = left.slice(s![.., motions.clone()]);
            least(of, sizes.slice(s![.., motions]), whole) <= resolution
        };
        if free(0..6) {
            return Ok(Some(FreeMotion {
                shift: free(3..6),
                atoms: group,
                resolution,
                noisy: noise > window,
            }));
        }
    }
    Ok(None)
}

fn row(matrix: &Array2<f64>, i: usize) -> &[f64] {
    let n = matrix.ncols();
    &matrix.as_slice().expect("row-major")[i * n..(i + 1) * n]
}

/// The turns about the centre of mass of a group and its shifts, along the
/// three axes.
struct Motions {
    /// The atoms of the group with their places from its centre of mass.
    places: Vec<(usize, [f64; 3])>,
    /// Angular velocity and shift of each motion.
    kinds: Vec<([f64; 3], [f64; 3])>,
    mass: f64,
    /// `√m v`, one column for each motion.
    columns: Array2<f64>,
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn at(v: &[f64], atom: usize) -> [f64; 3] {
    [v[3 * atom], v[3 * atom + 1], v[3 * atom + 2]]
}

impl Motions {
    fn new(station: &Station, root: &[f64], group: &[usize]) -> Self {
        let mass = |atom: usize| station.masses[3 * atom];
        let total: f64 = group.iter().map(|&a| mass(a)).sum();
        // From the first atom, so that a distant origin costs no digits.
        let first = at(station.x, group[0]);
        let mut places: Vec<(usize, [f64; 3])> = group
            .iter()
            .map(|&a| {
                let r = at(station.x, a);
                (a, [r[0] - first[0], r[1] - first[1], r[2] - first[2]])
            })
            .collect();
        for axis in 0..3 {
            let centre = places.iter().map(|(a, r)| mass(*a) * r[axis]).sum::<f64>() / total;
            places.iter_mut().for_each(|(_, r)| r[axis] -= centre);
        }
        // In units in which a turn moves the atoms about as far as a shift.
        let inertia: f64 = places
            .iter()
            .map(|(a, r)| mass(*a) * (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]))
            .sum();
        let per_turn = if inertia > 0.0 {
            (total / inertia).sqrt()
        } else {
            0.0
        };
        let unit = |axis: usize, size: f64| {
            let mut e = [0.0; 3];
            e[axis] = size;
            e
        };
        let kinds: Vec<_> = (0..3)
            .map(|axis| (unit(axis, per_turn), [0.0; 3]))
            .chain((0..3).map(|axis| ([0.0; 3], unit(axis, 1.0))))
            .collect();
        let mut columns = Array2::zeros((root.len(), kinds.len()));
        for (k, (turn, shift)) in kinds.iter().enumerate() {
            for (atom, r) in &places {
                let v = cross(*turn, *r);
                for c in 0..3 {
                    columns[[3 * atom + c, k]] = root[3 * atom + c] * (v[c] + shift[c]);
                }
            }
        }
        Self {
            places,
            kinds,
            mass: total,
            columns,
        }
    }

    /// `ω × f` for each motion, over the atoms of the group, weighted by `scale`.
    fn turn_of(&self, f: impl Fn(usize) -> [f64; 3], scale: impl Fn(usize) -> f64) -> Array2<f64> {
        let mut out = Array2::zeros(self.columns.dim());
        for (k, (turn, _)) in self.kinds.iter().enumerate() {
            for (atom, _) in &self.places {
                let v = cross(*turn, f(*atom));
                for c in 0..3 {
                    out[[3 * atom + c, k]] = scale(3 * atom + c) * v[c];
                }
            }
        }
        out
    }

    /// `(H v − ω × g) / √m`.
    fn left(
        &self,
        even: &Array2<f64>,
        members: &[usize],
        gradient: &[f64],
        root: &[f64],
    ) -> Array2<f64> {
        let block = Array2::from_shape_fn((even.nrows(), members.len()), |(i, j)| {
            even[[i, members[j]]]
        });
        let moved = Array2::from_shape_fn((members.len(), self.kinds.len()), |(j, k)| {
            self.columns[[members[j], k]]
        });
        gemm(block.view(), moved.view()) - self.turn_of(|a| at(gradient, a), |i| 1.0 / root[i])
    }
}

/// The columns without the translations that are taken out of the ring.
fn without(mut columns: Array2<f64>, removed: &[Vec<f64>]) -> Array2<f64> {
    for t in removed {
        for mut column in columns.columns_mut() {
            let part: f64 = column.iter().zip(t).map(|(c, t)| c * t).sum();
            column.iter_mut().zip(t).for_each(|(c, t)| *c -= part * t);
        }
    }
    columns
}

/// Single linkage: the groups that form when the atoms are joined in the order
/// of their distances. Each is closer together than to any other atom.
fn clusters(x: &[f64]) -> Vec<Vec<usize>> {
    let count = x.len() / 3;
    let distance = |a: usize, b: usize| {
        let (p, q) = (at(x, a), at(x, b));
        nrm2_slice(&[p[0] - q[0], p[1] - q[1], p[2] - q[2]])
    };
    // The shortest tree through all atoms has the links that join groups.
    let mut nearest: Vec<(f64, usize)> = (0..count).map(|a| (distance(0, a), 0)).collect();
    let mut outside: Vec<usize> = (1..count).collect();
    let mut links = Vec::with_capacity(count);
    while !outside.is_empty() {
        let next = (0..outside.len())
            .min_by(|&i, &j| nearest[outside[i]].0.total_cmp(&nearest[outside[j]].0))
            .expect("an atom is outside");
        let atom = outside.swap_remove(next);
        links.push((nearest[atom].0, nearest[atom].1, atom));
        for &other in &outside {
            let d = distance(atom, other);
            if d < nearest[other].0 {
                nearest[other] = (d, atom);
            }
        }
    }
    links.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut group: Vec<usize> = (0..count).collect();
    links
        .iter()
        .map(|&(_, a, b)| {
            let (into, from) = (group[a], group[b]);
            group
                .iter_mut()
                .filter(|g| **g == from)
                .for_each(|g| *g = into);
            (0..count).filter(|&a| group[a] == into).collect()
        })
        .collect()
}

/// The smallest `|of ω| / |size ω|` over the combinations `ω` of the columns,
/// infinite if none has a size. `whole` is the size of a motion of which
/// nothing is taken out. The columns of `of` are independent.
///
/// A turn about the axis of a linear group has no size and can still have a
/// part in `of`, so that a combination may contain any amount of it.
fn least(of: ArrayView2<f64>, size: ArrayView2<f64>, whole: f64) -> f64 {
    let (turns, sizes) = singular(&size);
    let floor = size.nrows() as f64 * f64::EPSILON * whole;
    let (some, none): (Vec<usize>, Vec<usize>) = (0..sizes.len()).partition(|&k| sizes[k] > floor);
    if some.is_empty() {
        return f64::INFINITY;
    }
    let part = |kept: &[usize], scale: &dyn Fn(usize) -> f64| {
        let turns = Array2::from_shape_fn((sizes.len(), kept.len()), |(i, k)| {
            turns[[i, kept[k]]] / scale(kept[k])
        });
        gemm(of, turns.view())
    };
    let mut rest = part(&some, &|k| sizes[k]);
    if !none.is_empty() {
        let free = part(&none, &|_| 1.0);
        let (turns, lengths) = singular(&free.view());
        let free = gemm(free.view(), turns.view());
        for (k, length) in lengths.iter().enumerate() {
            let along = free.column(k).to_owned() / *length;
            for mut column in rest.columns_mut() {
                // Twice, so that a short column is removed to rounding.
                for _ in 0..2 {
                    let part = column.dot(&along);
                    column.scaled_add(-part, &along);
                }
            }
        }
    }
    singular(&rest.view())
        .1
        .into_iter()
        .fold(f64::INFINITY, f64::min)
}

/// Right singular vectors, as columns, and singular values of a few columns,
/// by one-sided Jacobi. The eigenvalues of `AᵀA` would lose a singular value
/// below `√ε` of the largest one, which is where a soft motion lies.
fn singular(matrix: &ArrayView2<f64>) -> (Array2<f64>, Vec<f64>) {
    let count = matrix.ncols();
    let mut columns: Vec<Vec<f64>> = matrix.columns().into_iter().map(|c| c.to_vec()).collect();
    let mut right: Vec<Vec<f64>> = (0..count)
        .map(|k| (0..count).map(|i| f64::from(i == k)).collect())
        .collect();
    // Convergence is quadratic; six columns take fewer than ten sweeps.
    for _ in 0..40 {
        let mut turned = false;
        for p in 0..count {
            for q in p + 1..count {
                let (pp, qq) = (
                    dot_slice(&columns[p], &columns[p]),
                    dot_slice(&columns[q], &columns[q]),
                );
                let pq = dot_slice(&columns[p], &columns[q]);
                if pq == 0.0 || pq.abs() <= f64::EPSILON * (pp * qq).sqrt() {
                    continue;
                }
                turned = true;
                let zeta = (qq - pp) / (2.0 * pq);
                let t = zeta.signum() / (zeta.abs() + zeta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = c * t;
                for pair in [&mut columns, &mut right] {
                    let (low, high) = pair.split_at_mut(q);
                    for (a, b) in low[p].iter_mut().zip(&mut high[0]) {
                        (*a, *b) = (c * *a - s * *b, s * *a + c * *b);
                    }
                }
            }
        }
        if !turned {
            break;
        }
    }
    let sizes = columns.iter().map(|c| nrm2_slice(c)).collect();
    (
        Array2::from_shape_fn((count, count), |(i, k)| right[k][i]),
        sizes,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const CM: f64 = 1.0 / 219_474.631_363;
    const MASS: [f64; 2] = [1837.0, 3672.0];
    const WINDOW: f64 = 1e-16;

    /// A bond of 1.4 bohr along `axis`, a stiff bond, and springs for the
    /// centre of mass, for the height of each atom and for each coordinate.
    struct Two {
        axis: [f64; 3],
        centre: f64,
        height: f64,
        /// Wavenumber of a spring at each atom.
        held: f64,
    }

    impl Two {
        fn at(&self, off: f64) -> Point {
            let step = [0.3, -0.5, 0.2, -0.4, 0.6, 0.3];
            let rest: Vec<f64> = (0..6)
                .map(|i| 5.0 + if i < 3 { 0.0 } else { 1.4 * self.axis[i - 3] })
                .collect();
            let x: Vec<f64> = rest.iter().zip(step).map(|(r, s)| r + off * s).collect();
            let r: Vec<f64> = (0..3).map(|c| x[3 + c] - x[c]).collect();
            let length = nrm2_slice(&r);
            let stretch = 0.35 * (length - 1.4);
            let total = MASS[0] + MASS[1];
            let sign = |i: usize| if i < 3 { -1.0 } else { 1.0 };
            let mut gradient: Vec<f64> = (0..6)
                .map(|i| sign(i) * stretch * r[i % 3] / length)
                .collect();
            let mut hessian = vec![0.0; 36];
            for i in 0..6 {
                for j in 0..6 {
                    let same = f64::from(i % 3 == j % 3);
                    let along = r[i % 3] * r[j % 3] / (length * length);
                    let mut value =
                        sign(i) * sign(j) * (0.35 * along + stretch / length * (same - along));
                    value += same * self.centre * MASS[i / 3] * MASS[j / 3] / (total * total);
                    if i == j {
                        value += MASS[i / 3] * (self.held * CM).powi(2);
                        value += if i % 3 == 2 { self.height } else { 0.0 };
                    }
                    hessian[6 * i + j] = value;
                }
            }
            for i in 0..6 {
                let centre: f64 = (0..2)
                    .map(|a| MASS[a] / total * (x[3 * a + i % 3] - rest[3 * a + i % 3]))
                    .sum();
                gradient[i] += self.centre * MASS[i / 3] / total * centre;
                gradient[i] += MASS[i / 3] * (self.held * CM).powi(2) * (x[i] - rest[i]);
                if i % 3 == 2 {
                    gradient[i] += self.height * (x[i] - rest[i]);
                }
            }
            Point {
                x,
                gradient,
                hessian,
                removed: Vec::new(),
            }
        }
    }

    struct Point {
        x: Vec<f64>,
        gradient: Vec<f64>,
        hessian: Vec<f64>,
        removed: Vec<Vec<f64>>,
    }

    impl Point {
        fn moves(&self) -> Option<FreeMotion> {
            self.with(&[0, 0, 0, 1, 1, 1].map(|a: usize| MASS[a]))
        }

        fn with(&self, masses: &[f64]) -> Option<FreeMotion> {
            let station = Station {
                x: &self.x,
                masses,
                gradient: &self.gradient,
                hessian: &self.hessian,
                removed: &self.removed,
            };
            free_motion(&station, WINDOW).unwrap()
        }
    }

    const ACROSS: [f64; 3] = [0.6, 0.8, 0.0];
    const OFF: [f64; 6] = [0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4];

    #[test]
    fn a_free_turn_is_found_at_every_distance_from_the_minimum() {
        // Held at its centre, and by the height of each atom at a tilt.
        for (axis, height) in [(ACROSS, 0.0), (ACROSS, 0.02), ([0.6, 0.0, 0.8], 0.02)] {
            for off in OFF {
                let two = Two {
                    axis,
                    centre: 0.05,
                    height,
                    held: 0.0,
                };
                let found = two.at(off).moves().expect("a free turn");
                assert_eq!(found.atoms, [0, 1]);
                assert!(!found.shift && !found.noisy, "{off:e}: {found:?}");
            }
        }
    }

    #[test]
    fn a_weak_force_is_not_a_free_turn() {
        for (held, farthest) in [(1.0, 1e-8), (10.0, 1e-6), (50.0, 1e-4)] {
            for off in OFF.into_iter().filter(|off| *off <= farthest) {
                let two = Two {
                    axis: ACROSS,
                    centre: 0.05,
                    height: 0.0,
                    held,
                };
                let found = two.at(off).moves();
                assert!(found.is_none(), "{held} cm-1, {off:e}: {found:?}");
            }
        }
    }

    #[test]
    fn a_turn_about_the_axis_of_the_molecule_is_no_motion() {
        for off in OFF {
            // Upright: the heights do not hold the tilt, the springs do.
            let two = Two {
                axis: [0.0, 0.0, 1.0],
                centre: 0.05,
                height: 0.02,
                held: 50.0,
            };
            assert!(two.at(off).moves().is_none(), "{off:e}");
        }
    }

    #[test]
    fn a_molecule_that_nothing_holds_moves_or_turns() {
        let two = Two {
            axis: ACROSS,
            centre: 0.0,
            height: 0.0,
            held: 0.0,
        };
        for off in OFF {
            let mut station = two.at(off);
            assert!(station.moves().expect("free").shift);
            let total = MASS[0] + MASS[1];
            station.removed = (0..3)
                .map(|c| {
                    (0..6)
                        .map(|i| f64::from(i % 3 == c) * (MASS[i / 3] / total).sqrt())
                        .collect()
                })
                .collect();
            assert!(!station.moves().expect("free to turn").shift);
        }
    }

    #[test]
    fn the_noise_of_the_hessian_is_the_reason_when_it_hides_the_vibration() {
        let two = Two {
            axis: ACROSS,
            centre: 0.05,
            height: 0.0,
            held: 10.0,
        };
        let mut station = two.at(0.0);
        assert!(station.moves().is_none());
        for (k, h) in station.hessian.iter_mut().enumerate() {
            *h += 1e-5 * f64::from(k / 6 < k % 6);
        }
        assert!(station.moves().expect("too noisy to tell").noisy);
    }

    #[test]
    fn other_coordinates_are_not_tried() {
        let two = Two {
            axis: ACROSS,
            centre: 0.05,
            height: 0.0,
            held: 0.0,
        };
        let station = two.at(1e-6);
        assert!(station.moves().is_some());
        assert!(station.with(&[1.0, 2.0, 1.0, 1.0, 1.0, 1.0]).is_none());
    }
}
