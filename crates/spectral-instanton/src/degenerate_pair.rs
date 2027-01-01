//! Pairs of modes that a rotation of the molecule turns into each other.
//!
//! A saddle with an axis of three or more equal positions has bends in pairs of
//! one curvature. The two directions of a pair are arbitrary: an eigensolver
//! gives any two of its plane, others for a molecule that is turned. What belongs
//! to one direction alone is no property of the molecule.
//!
//! The curvatures cannot tell a pair. Noise in the Hessian splits it, and a mode
//! that has nothing to do with it may lie as close. The rotation can: it takes
//! each mode of a pair out of its own direction and into the other one, and a
//! single mode to itself or its reverse. So the Hessian of the modes that lie
//! close together is averaged over the rotation first. That leaves out the noise
//! that splits a pair and the one that mixes a neighbour into it.

use std::f64::consts::PI;

use crate::cbe::SaddleModes;
use crate::cold::ColdSystem;
use crate::error::SiError;
use crate::linalg;
use crate::spectral::{principal_inertia, ExternalMotion};

/// Distance in bohr within which a turned atom lies on one of its kind. A force
/// error of 1e-3 eV/Å moves a saddle by more than 0.02 along a soft bend.
const PLACE: f64 = 0.1;
/// Highest number of equal positions about an axis that is looked for.
const MOST: usize = 12;
/// Relative distance of two neighbouring curvatures that noise may cause.
const CLOSE: f64 = 0.2;
/// Share of a turned mode that stays among the modes of its group, and in the plane
/// of its pair.
const INSIDE: f64 = 0.9;
/// Smallest part of a turned mode along its partner. It is the sine of the angle. One
/// of the repeated turns gives a pair 0.86 or more, and none gives a single mode any.
const ACROSS: f64 = 0.5;

/// Vibrations of a saddle with their degenerate pairs.
#[derive(Clone, Debug)]
pub(crate) struct Paired {
    pub values: Vec<f64>,
    pub vectors: Vec<Vec<f64>>,
    pairs: Vec<Option<Partner>>,
}

/// The other mode of a pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Partner {
    pub mode: usize,
    /// Equal directions in the plane of the pair. It is 3 or 4, or more, where no
    /// term up to the fourth order tells the directions apart.
    pub fold: usize,
}

impl Paired {
    /// The `modes` of `system`, with the ones that belong together averaged over
    /// the rotation. Without an axis they stay as they are, and none has a partner.
    pub fn new(
        system: &ColdSystem<'_>,
        motion: ExternalMotion,
        modes: &SaddleModes,
    ) -> Result<Self, SiError> {
        let mut out = Self {
            values: modes.values.clone(),
            vectors: modes.vectors.clone(),
            pairs: vec![None; modes.values.len()],
        };
        let Some(turn) = Turn::of(system, motion)? else {
            return Ok(out);
        };
        let mut order: Vec<usize> = (0..out.values.len())
            .filter(|&k| out.values[k] > 0.0)
            .collect();
        order.sort_by(|&i, &j| out.values[i].total_cmp(&out.values[j]));
        let mut rest = order.as_slice();
        while !rest.is_empty() {
            let end = (1..rest.len())
                .find(|&i| {
                    let (low, high) = (out.values[rest[i - 1]], out.values[rest[i]]);
                    high - low > CLOSE * high
                })
                .unwrap_or(rest.len());
            let (group, after) = rest.split_at(end);
            if group.len() > 1 {
                out.average(&turn, group)?;
            }
            rest = after;
        }
        Ok(out)
    }

    /// The mode that forms a pair with `mode`.
    pub fn partner(&self, mode: usize) -> Option<Partner> {
        self.pairs[mode]
    }

    /// Averages the Hessian within the modes of `group` over the rotation, and
    /// finds the pairs in it.
    fn average(&mut self, turn: &Turn, group: &[usize]) -> Result<(), SiError> {
        let n = group.len();
        let turned: Vec<Vec<f64>> = group
            .iter()
            .map(|&k| turn.of_mode(&self.vectors[k]))
            .collect();
        let mut rotation = vec![0.0; n * n];
        for (i, &k) in group.iter().enumerate() {
            for (j, image) in turned.iter().enumerate() {
                rotation[i * n + j] = dot(&self.vectors[k], image);
            }
        }
        let kept = |j: usize| (0..n).map(|i| rotation[i * n + j].powi(2)).sum::<f64>();
        if (0..n).any(|j| kept(j) < INSIDE) {
            return Ok(());
        }
        let product = |a: &[f64], b: &[f64]| -> Vec<f64> {
            (0..n * n)
                .map(|at| (0..n).map(|l| a[at / n * n + l] * b[l * n + at % n]).sum())
                .collect()
        };
        let mut power: Vec<f64> = (0..n * n)
            .map(|at| if at / n == at % n { 1.0 } else { 0.0 })
            .collect();
        let mut mean = vec![0.0; n * n];
        for _ in 0..turn.positions {
            for i in 0..n {
                for j in 0..n {
                    mean[i * n + j] += (group.iter().enumerate())
                        .map(|(l, &k)| power[i * n + l] * self.values[k] * power[j * n + l])
                        .sum::<f64>()
                        / turn.positions as f64;
                }
            }
            power = product(&rotation, &power);
        }
        let (values, change) = linalg::eigh(&mean, n)?;
        let vectors: Vec<Vec<f64>> = (0..n)
            .map(|j| {
                let mut vector = vec![0.0; self.vectors[group[0]].len()];
                for (i, &k) in group.iter().enumerate() {
                    for (to, from) in vector.iter_mut().zip(&self.vectors[k]) {
                        *to += change[i * n + j] * from;
                    }
                }
                vector
            })
            .collect();
        let partner = |j: usize| -> Option<(usize, usize)> {
            let once = turn.of_mode(&vectors[j]);
            let mut image = once.clone();
            let mut best = (j, 0.0, 0.0);
            for _ in 0..turn.positions / 2 {
                for i in (0..n).filter(|&i| i != j) {
                    let across = dot(&vectors[i], &image).abs();
                    if across > best.1 {
                        best = (i, across, dot(&vectors[j], &image));
                    }
                }
                image = turn.of_mode(&image);
            }
            let (other, across, along) = best;
            let step = rgsafemath_core::atan2_certified(
                dot(&vectors[other], &once).abs(),
                dot(&vectors[j], &once),
            );
            (across > ACROSS && along * along + across * across > INSIDE)
                .then(|| (other, turn.fold(step)))
        };
        let found: Vec<Option<(usize, usize)>> = (0..n).map(partner).collect();
        for (j, &k) in group.iter().enumerate() {
            self.pairs[k] = found[j]
                .filter(|&(other, _)| found[other].is_some_and(|(back, _)| back == j))
                .map(|(other, fold)| Partner {
                    mode: group[other],
                    fold,
                });
        }
        for ((&k, value), vector) in group.iter().zip(values).zip(vectors) {
            self.values[k] = value;
            self.vectors[k] = vector;
        }
        Ok(())
    }
}

/// A rotation that takes every atom of a molecule to one of its kind.
struct Turn {
    /// Turns that take the molecule back.
    positions: usize,
    matrix: [[f64; 3]; 3],
    /// Atom that each atom comes to lie on.
    image: Vec<usize>,
}

impl Turn {
    /// The turn with the most positions, or none with three or more.
    fn of(system: &ColdSystem<'_>, motion: ExternalMotion) -> Result<Option<Self>, SiError> {
        let ExternalMotion::Molecule { linear } = motion else {
            return Ok(None);
        };
        let atoms = system.masses.len() / 3;
        if atoms < 2 {
            return Ok(None);
        }
        let total: f64 = system.masses.iter().step_by(3).sum();
        let centre = [0, 1, 2].map(|c| {
            (0..atoms)
                .map(|a| system.masses[3 * a] * system.x_ts[3 * a + c])
                .sum::<f64>()
                / total
        });
        let places: Vec<[f64; 3]> = (0..atoms)
            .map(|a| [0, 1, 2].map(|c| system.x_ts[3 * a + c] - centre[c]))
            .collect();
        let mut far: Vec<(f64, [f64; 3])> = (places.iter())
            .map(|place| (dot(place, place).sqrt(), *place))
            .filter(|(length, _)| *length > PLACE)
            .collect();
        far.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut axes: Vec<[f64; 3]> = (far.iter())
            .map(|(length, place)| place.map(|x| x / length))
            .collect();
        if linear {
            // Any angle turns a line into itself. This one leaves no term up to the
            // fourth order that depends on the direction of a bend.
            return Ok(axes.pop().map(|axis| Self {
                positions: 5,
                matrix: about(axis, 5),
                image: (0..atoms).collect(),
            }));
        }
        axes.extend(principal_inertia(system.x_ts, system.masses)?.axes);
        for positions in (3..=MOST).rev() {
            for axis in &axes {
                let matrix = about(*axis, positions);
                let image: Option<Vec<usize>> = (0..atoms)
                    .map(|a| {
                        let turned = times(&matrix, &places[a]);
                        (0..atoms).find(|&b| {
                            let apart: [f64; 3] = [0, 1, 2].map(|c| turned[c] - places[b][c]);
                            system.masses[3 * a] == system.masses[3 * b]
                                && dot(&apart, &apart) < PLACE * PLACE
                        })
                    })
                    .collect();
                // A bent molecule that is almost straight has every atom near one line.
                let moves = |image: &Vec<usize>| image.iter().enumerate().any(|(a, b)| a != *b);
                // A turn by a twelfth takes a ring of eleven close to itself.
                let returns = |image: &Vec<usize>| {
                    (0..atoms).all(|a| (0..positions).fold(a, |at, _| image[at]) == a)
                };
                if let Some(image) = image.filter(|image| moves(image) && returns(image)) {
                    return Ok(Some(Self {
                        positions,
                        matrix,
                        image,
                    }));
                }
            }
        }
        Ok(None)
    }

    fn of_mode(&self, vector: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; vector.len()];
        for (atom, &image) in self.image.iter().enumerate() {
            let turned = times(&self.matrix, &vector[3 * atom..3 * atom + 3]);
            out[3 * image..3 * image + 3].copy_from_slice(&turned);
        }
        out
    }

    /// Equal directions in a plane that the turn rotates by `angle`.
    fn fold(&self, angle: f64) -> usize {
        let steps = (angle * self.positions as f64 / (2.0 * PI)).round() as usize;
        let (mut a, mut b) = (self.positions, steps);
        while b > 0 {
            (a, b) = (b, a % b);
        }
        self.positions / a
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn times(matrix: &[[f64; 3]; 3], v: &[f64]) -> [f64; 3] {
    [0, 1, 2].map(|c| dot(&matrix[c], v))
}

/// Rotation about the unit vector `axis` by one of `positions` parts of a turn.
fn about(axis: [f64; 3], positions: usize) -> [[f64; 3]; 3] {
    let (sin, cos) = rgsafemath_core::sincos_certified(2.0 * PI / positions as f64);
    let [x, y, z] = axis;
    let across = [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]];
    [0, 1, 2].map(|i| {
        [0, 1, 2].map(|j| {
            let same = if i == j { cos } else { 0.0 };
            same + (1.0 - cos) * axis[i] * axis[j] + sin * across[i][j]
        })
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::spectral::projection_basis;

    /// Two atoms on an axis and `positions` hydrogens about it, turned by `angle`.
    pub(crate) fn top(positions: usize, angle: f64) -> (Vec<f64>, Vec<f64>) {
        let mut x = vec![0.0, 0.0, 0.3, 0.0, 0.0, 2.6];
        let mut masses = vec![22000.0; 3];
        masses.extend([1837.0; 3]);
        for i in 0..positions {
            let at = angle + 2.0 * PI * i as f64 / positions as f64;
            x.extend([
                1.9 * rgsafemath_core::cos_certified(at),
                1.9 * rgsafemath_core::sin_certified(at),
                -0.4,
            ]);
            masses.extend([1837.0; 3]);
        }
        (x, masses)
    }

    fn system<'a>(x: &'a [f64], masses: &'a [f64]) -> ColdSystem<'a> {
        ColdSystem {
            masses,
            x_ts: x,
            e_ts: 0.0,
            molecule: true,
            periodic: false,
        }
    }

    /// A number in `-1..1` that looks random.
    fn draw(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*state >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }

    /// Modes of a random Hessian with the symmetry of the molecule, where `values`
    /// changes the curvatures of the single modes and the pairs, and `noise` is
    /// then added to every element.
    fn modes(
        system: &ColdSystem<'_>,
        noise: f64,
        change: impl Fn(&mut [f64], &[bool]),
    ) -> (SaddleModes, usize) {
        let motion = ExternalMotion::Molecule { linear: false };
        let (rigid, _, _) = projection_basis(system.x_ts, system.masses, motion).unwrap();
        let d = system.masses.len();
        let count = rigid.len() / d;
        let mut state = 7;
        let mut basis: Vec<Vec<f64>> = (0..count)
            .map(|c| (0..d).map(|i| rigid[i * count + c]).collect())
            .collect();
        while basis.len() < d {
            let mut v: Vec<f64> = (0..d).map(|_| draw(&mut state)).collect();
            for _ in 0..2 {
                for b in &basis {
                    let part = dot(b, &v);
                    v.iter_mut().zip(b).for_each(|(v, b)| *v -= part * b);
                }
            }
            let length = dot(&v, &v).sqrt();
            basis.push(v.iter().map(|v| v / length).collect());
        }
        let basis = basis.split_off(count);
        let n = basis.len();
        let turn = Turn::of(system, motion).unwrap().expect("an axis");
        let mut start = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let value = draw(&mut state) + if i == j { 6.0 } else { 0.0 };
                start[i * n + j] = value;
                start[j * n + i] = value;
            }
        }
        let diagonal = |h: &[f64]| -> (Vec<f64>, Vec<Vec<f64>>) {
            let (values, change) = linalg::eigh(h, n).unwrap();
            let vectors = (0..n)
                .map(|j| {
                    (0..d)
                        .map(|a| (0..n).map(|i| change[i * n + j] * basis[i][a]).sum())
                        .collect()
                })
                .collect();
            (values, vectors)
        };
        let (values, vectors) = diagonal(&start);
        let mut whole = vec![0.0; d * d];
        for (value, v) in values.iter().zip(&vectors) {
            let mut v = v.clone();
            for _ in 0..turn.positions {
                for i in 0..d {
                    for j in 0..d {
                        whole[i * d + j] += value * v[i] * v[j];
                    }
                }
                v = turn.of_mode(&v);
            }
        }
        let inner = |whole: &[f64]| -> Vec<f64> {
            (0..n * n)
                .map(|at| {
                    let (a, b) = (&basis[at / n], &basis[at % n]);
                    (0..d)
                        .map(|i| a[i] * dot(&whole[i * d..(i + 1) * d], b))
                        .sum()
                })
                .collect()
        };
        let (mut values, vectors) = diagonal(&inner(&whole));
        let single: Vec<bool> = (vectors.iter())
            .map(|v| dot(v, &turn.of_mode(v)).abs() > 0.99)
            .collect();
        change(&mut values, &single);
        let mut noisy = vec![0.0; d * d];
        for (value, v) in values.iter().zip(&vectors) {
            for i in 0..d {
                for j in 0..d {
                    noisy[i * d + j] += value * v[i] * v[j];
                }
            }
        }
        for i in 0..d {
            for j in 0..=i {
                let extra = noise * draw(&mut state);
                noisy[i * d + j] += extra;
                if i != j {
                    noisy[j * d + i] += extra;
                }
            }
        }
        let (values, vectors) = diagonal(&inner(&noisy));
        let pairs = single.iter().filter(|single| !**single).count() / 2;
        let modes = SaddleModes {
            mode: vectors[0].clone(),
            values,
            vectors,
            products: 0,
            enclosure: None,
        };
        (modes, pairs)
    }

    fn pairs_of(paired: &Paired) -> usize {
        let n = paired.values.len();
        for k in 0..n {
            if let Some(partner) = paired.partner(k) {
                assert_eq!(paired.partner(partner.mode).expect("both").mode, k);
                let apart = paired.values[k] - paired.values[partner.mode];
                // What the noise mixes in from outside the group stays, to second order.
                assert!(apart.abs() < 1e-6 * paired.values[k], "{apart}");
            }
        }
        (0..n).filter(|&k| paired.partner(k).is_some()).count() / 2
    }

    #[test]
    fn noise_does_not_split_a_pair() {
        let motion = ExternalMotion::Molecule { linear: false };
        for positions in (3..=9).chain([MOST]) {
            let (x, masses) = top(positions, 0.2);
            let system = system(&x, &masses);
            for noise in [0.0, 1e-6, 1e-2] {
                let (modes, pairs) = modes(&system, noise, |_, _| {});
                let split = (modes.values.windows(2))
                    .map(|pair| (pair[1] - pair[0]) / pair[1])
                    .fold(f64::INFINITY, f64::min);
                assert!(split < 1e-9 || noise > 0.0);
                let paired = Paired::new(&system, motion, &modes).unwrap();
                assert!(pairs > 1);
                assert_eq!(pairs_of(&paired), pairs, "{positions} positions, {noise}");
            }
        }
    }

    /// A single mode lies closer to a pair than noise tells apart, and three modes
    /// mix. Two single modes lie as close together.
    #[test]
    fn a_neighbour_by_accident_is_no_partner() {
        let motion = ExternalMotion::Molecule { linear: false };
        let (x, masses) = top(3, 0.2);
        let system = system(&x, &masses);
        for noise in [0.0, 1e-3] {
            let (modes, pairs) = modes(&system, noise, |values, single| {
                let pair = (0..values.len()).find(|&k| !single[k]).unwrap();
                let alone: Vec<usize> = (0..values.len()).filter(|&k| single[k]).collect();
                values[alone[0]] = values[pair] * (1.0 + 1e-5);
                values[alone[1]] = 40.0;
                values[alone[2]] = 40.0 * (1.0 + 1e-5);
            });
            let paired = Paired::new(&system, motion, &modes).unwrap();
            assert_eq!(pairs_of(&paired), pairs);
            let near = (0..paired.values.len()).filter(|&k| (paired.values[k] - 40.0).abs() < 0.1);
            assert_eq!(near.clone().count(), 2);
            assert!(near.clone().all(|k| paired.partner(k).is_none()));
        }
    }

    #[test]
    fn only_equal_atoms_at_equal_places_make_an_axis() {
        let motion = ExternalMotion::Molecule { linear: false };
        let positions = |x: &[f64], masses: &[f64]| {
            let turn = Turn::of(&system(x, masses), motion).unwrap();
            turn.map(|turn| turn.positions)
        };
        for count in 3..=MOST {
            let (x, masses) = top(count, 0.4);
            assert_eq!(positions(&x, &masses), Some(count));
        }
        let (mut x, mut masses) = top(3, 0.4);
        masses[6..9].fill(3670.0);
        assert_eq!(positions(&x, &masses), None);
        masses[6..9].fill(1837.0);
        x[8] += 0.05;
        assert_eq!(positions(&x, &masses), Some(3));
        x[8] += 0.25;
        assert_eq!(positions(&x, &masses), None);
        let almost_straight = [-2.3, 0.0, 0.0, 0.0, 0.05, 0.0, 2.3, 0.0, 0.0];
        assert_eq!(positions(&almost_straight, &[29000.0; 9]), None);
    }

    /// The second bend of six positions is turned by a third of a circle.
    #[test]
    fn a_plane_has_the_symmetry_of_its_angle() {
        let turn = |positions| Turn {
            positions,
            matrix: about([0.0, 0.0, 1.0], positions),
            image: Vec::new(),
        };
        assert_eq!(turn(3).fold(2.0 * PI / 3.0), 3);
        assert_eq!(turn(4).fold(PI / 2.0), 4);
        assert_eq!(turn(5).fold(4.0 * PI / 5.0), 5);
        assert_eq!(turn(6).fold(PI / 3.0), 6);
        assert_eq!(turn(6).fold(2.0 * PI / 3.0), 3);
        assert_eq!(turn(7).fold(6.0 * PI / 7.0), 7);
        assert_eq!(turn(8).fold(PI / 2.0), 4);
    }
}
