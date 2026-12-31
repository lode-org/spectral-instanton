//! Whether a molecule is linear.
//!
//! A linear molecule has two rotations and one vibration more than a bent one, so this answer
//! changes its rate by a factor. It is given here and nowhere else, by the largest distance of an
//! atom from the best line through all atoms. A moment of inertia is no measure for it: the same
//! distance gives a heavy atom a larger moment, and rounding a larger one far from the origin.

use crate::error::SiError;
use crate::linalg;

/// Largest distance in bohr of an atom from the line through a linear molecule.
///
/// Six decimals in angstrom put an atom up to `sqrt(3) * 0.5e-6` angstrom, which is 1.6e-6 bohr,
/// from its place. The best line through `n` such atoms leaves one of them at most
/// `(1 + sqrt(n)) / 2` times as far away, which is 1.4 times for three atoms and 3 times for 25.
pub const LINEAR_DISTANCE: f64 = 5e-6;

/// Distance in bohr of an atom from that line from which on a molecule is clearly bent. The
/// atoms of water are this far from a line at 179 degrees.
pub const BENT_DISTANCE: f64 = 1e-2;

/// Distance of the atoms from one line, over the one that noise can make, up to which noise
/// explains it.
pub(crate) const NOISE_ASIDE: f64 = 10.0;
/// The same below which a molecule that is bent for certain has no known moment about its long
/// axis.
const KNOWN_BEND: f64 = 3.0;
/// A curvature has a sign where it is this many times as large as its error.
const SIGN: f64 = 3.0;

/// The line with the smallest sum of squared distances from the atoms. Every atom has the same
/// weight, so that isotopes do not change the answer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MolecularLine {
    centre: [f64; 3],
    axis: [f64; 3],
    /// Largest distance of an atom from the line, in bohr.
    pub off_axis: f64,
    /// Largest `off_axis` of a linear molecule.
    limit: f64,
}

impl MolecularLine {
    /// The line through the atoms at `x`, with three coordinates for each.
    pub fn through(x: &[f64]) -> Result<Self, SiError> {
        if x.is_empty() || !x.len().is_multiple_of(3) {
            return Err(SiError::value("a molecule has three coordinates per atom"));
        }
        let atoms = (x.len() / 3) as f64;
        let mut centre = [0.0; 3];
        for atom in x.chunks_exact(3) {
            for (sum, value) in centre.iter_mut().zip(atom) {
                *sum += value / atoms;
            }
        }
        let mut spread = [0.0; 9];
        for atom in x.chunks_exact(3) {
            for i in 0..3 {
                for j in 0..3 {
                    spread[3 * i + j] += (atom[i] - centre[i]) * (atom[j] - centre[j]);
                }
            }
        }
        if spread.iter().any(|value| !value.is_finite()) {
            return Err(SiError::value("a molecular geometry is not finite"));
        }
        let (_, vectors) = linalg::eigh(&spread, 3)?;
        let mut line = Self {
            centre,
            axis: [vectors[2], vectors[5], vectors[8]],
            off_axis: 0.0,
            limit: LINEAR_DISTANCE,
        };
        for atom in x.chunks_exact(3) {
            let foot = line.foot(atom);
            let square: f64 = atom.iter().zip(foot).map(|(x, y)| (x - y) * (x - y)).sum();
            line.off_axis = line.off_axis.max(square.sqrt());
        }
        // The last digit of a coordinate is as large as this only beyond 1e9 bohr.
        let farthest = x.iter().fold(0.0_f64, |most, value| most.max(value.abs()));
        line.limit = line.limit.max(8.0 * f64::EPSILON * farthest);
        Ok(line)
    }

    pub fn is_linear(&self) -> bool {
        self.off_axis <= self.limit
    }

    /// Puts every atom on the line.
    pub fn collect(&self, x: &mut [f64]) {
        for atom in x.chunks_exact_mut(3) {
            let foot = self.foot(atom);
            atom.copy_from_slice(&foot);
        }
    }

    /// The places of the atoms of `x` along the line.
    pub fn places(&self, x: &[f64]) -> Vec<f64> {
        (x.chunks_exact(3))
            .map(|atom| {
                (0..3)
                    .map(|k| (atom[k] - self.centre[k]) * self.axis[k])
                    .sum()
            })
            .collect()
    }

    /// `x` with every atom moved along the line and in two directions across it by its parts of
    /// these steps.
    pub fn shifted(&self, x: &[f64], along: &[f64], across: [&[f64]; 2]) -> Vec<f64> {
        let (axis, one) = (self.axis, self.direction_across());
        let turn = [(1, 2), (2, 0), (0, 1)];
        let other = turn.map(|(i, j)| axis[i] * one[j] - axis[j] * one[i]);
        (x.chunks_exact(3).enumerate())
            .flat_map(|(i, atom)| {
                let [a, b, c] = [along[i], across[0][i], across[1][i]];
                [0, 1, 2].map(|k| atom[k] + a * axis[k] + b * one[k] + c * other[k])
            })
            .collect()
    }

    /// A unit vector across the line.
    fn direction_across(&self) -> [f64; 3] {
        let least = |a: &usize, b: &usize| self.axis[*a].abs().total_cmp(&self.axis[*b].abs());
        let k = (0..3).min_by(least).unwrap_or(0);
        let size = (1.0 - self.axis[k] * self.axis[k]).sqrt();
        [0, 1, 2].map(|i| (f64::from(u8::from(i == k)) - self.axis[k] * self.axis[i]) / size)
    }

    /// The components along the line of a vector with three for each atom.
    pub fn along(&self, vector: &[f64]) -> Vec<f64> {
        (vector.chunks_exact(3))
            .map(|part| part.iter().zip(self.axis).map(|(v, a)| v * a).sum())
            .collect()
    }

    /// Second derivatives of a molecule on the line for steps of its atoms along it, and for
    /// steps in one direction across it, row by row.
    pub fn along_and_across(&self, hessian: &[f64]) -> [Vec<f64>; 2] {
        let n = hessian.len().isqrt();
        let mut parts = [Vec::new(), Vec::new()];
        for i in (0..n).step_by(3) {
            for j in (0..n).step_by(3) {
                let at = |k: usize, l: usize| hessian[n * (i + k) + j + l];
                let pairs = (0..3).flat_map(|k| (0..3).map(move |l| (k, l)));
                let along: f64 = pairs
                    .map(|(k, l)| self.axis[k] * at(k, l) * self.axis[l])
                    .sum();
                let all: f64 = (0..3).map(|k| at(k, k)).sum();
                parts[0].push(along);
                parts[1].push(0.5 * (all - along));
            }
        }
        parts
    }

    /// The part of a vector with three components for each atom that points away from the line.
    pub fn across(&self, vector: &[f64]) -> Vec<f64> {
        (vector.chunks_exact(3))
            .flat_map(|part| {
                let along: f64 = part.iter().zip(self.axis).map(|(v, a)| v * a).sum();
                [0, 1, 2].map(|i| part[i] - along * self.axis[i])
            })
            .collect()
    }

    /// Averages second derivatives, row by row, over the turns about the line and the reflections
    /// at it. Those of a molecule on the line stay as they are.
    pub fn average_about(&self, hessian: &mut [f64]) {
        let n = hessian.len().isqrt();
        for i in (0..n).step_by(3) {
            for j in (0..n).step_by(3) {
                let block = |k: usize, l: usize| n * (i + k) + j + l;
                let pairs = (0..3).flat_map(|k| (0..3).map(move |l| (k, l)));
                let along: f64 = (pairs.clone())
                    .map(|(k, l)| self.axis[k] * hessian[block(k, l)] * self.axis[l])
                    .sum();
                let all: f64 = (0..3).map(|k| hessian[block(k, k)]).sum();
                let across = 0.5 * (all - along);
                for (k, l) in pairs {
                    let one = if k == l { across } else { 0.0 };
                    hessian[block(k, l)] = one + (along - across) * self.axis[k] * self.axis[l];
                }
            }
        }
    }

    /// Takes the part that points away from the line from a vector with three components
    /// for each atom.
    pub fn align(&self, vector: &mut [f64]) {
        let across = self.across(vector);
        for (part, across) in vector.iter_mut().zip(across) {
            *part -= across;
        }
    }

    /// The point of the line next to an atom.
    fn foot(&self, atom: &[f64]) -> [f64; 3] {
        let along: f64 = (0..3)
            .map(|i| (atom[i] - self.centre[i]) * self.axis[i])
            .sum();
        [0, 1, 2].map(|i| self.centre[i] + along * self.axis[i])
    }
}

/// What [`shape_behind_noise`] finds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Shape {
    Straight,
    /// The logarithm of the smallest moment of inertia has twice this error.
    Bent {
        error: f64,
    },
    /// The noise leaves both possible, and a rate would be a guess.
    Hidden,
}

/// Whether a molecule or an orbit is straight, where noise of the forces moves its atoms.
///
/// `frames` holds the atoms of one geometry, or those of all geometries of an orbit one after
/// another. An orbit that swings about is then not straight.
///
/// `noise` is how far in bohr the errors of the forces can move an atom off the line: the largest
/// distance from it that a Newton step makes. The force there across the line is such an error,
/// because it is zero by symmetry. Without noise the answer is that of [`LINEAR_DISTANCE`].
///
/// `bends` are the curvatures of the bends in any unit, with the atoms put on the line. Those of
/// an orbit belong to its action and not to the potential at the saddle: they can fall where the
/// saddle is straight, and the orbit is then bent. A straight molecule bends as easily in two
/// planes, so the difference of a pair is the error of both. A single one has none.
pub(crate) fn shape_behind_noise(
    frames: &[f64],
    noise: f64,
    bends: &[f64],
) -> Result<Shape, SiError> {
    let line = MolecularLine::through(frames)?;
    if line.is_linear() {
        return Ok(Shape::Straight);
    }
    let mut bends = bends.to_vec();
    bends.sort_by(f64::total_cmp);
    let unequal = (bends.chunks_exact(2)).fold(0.0_f64, |most, pair| most.max(pair[1] - pair[0]));
    let softest = bends.first().copied().unwrap_or(f64::NAN);
    let farther = line.off_axis / noise;
    let bent = farther > NOISE_ASIDE || softest < -SIGN * unequal && farther > KNOWN_BEND;
    Ok(if bent {
        Shape::Bent {
            error: farther.recip(),
        }
    } else if softest > SIGN * unequal {
        Shape::Straight
    } else {
        Shape::Hidden
    })
}

/// Puts the atoms of a linear molecule on its line. A bent one stays as it is.
pub(crate) fn straighten(x: &mut [f64]) -> Result<(), SiError> {
    let line = MolecularLine::through(x)?;
    if x.len() < 9 || !line.is_linear() {
        return Ok(());
    }
    line.collect(x);
    Ok(())
}

/// Puts the atoms on their best line, however far from it they are.
pub(crate) fn onto_line(x: &mut [f64]) -> Result<(), SiError> {
    MolecularLine::through(x)?.collect(x);
    Ok(())
}

/// What to know about the geometries that are neither linear nor clearly bent, each with its
/// name.
pub(crate) fn warning<X: AsRef<[f64]>>(places: &[(&str, X)]) -> Option<String> {
    let distances: Vec<String> = places
        .iter()
        .filter_map(|(name, x)| {
            let line = MolecularLine::through(x.as_ref()).ok()?;
            (!line.is_linear() && line.off_axis < BENT_DISTANCE)
                .then(|| format!("{:.1e} bohr in {name}", line.off_axis))
        })
        .collect();
    (!distances.is_empty()).then(|| {
        format!(
            "the largest distance of an atom from the best line through all atoms is {}. This is \
             almost linear and was counted as bent, with 3 rotations. A molecule is linear up to \
             {LINEAR_DISTANCE:.0e} bohr. If this one is linear, the rate is wrong: give its \
             coordinates with six decimals or put its atoms on one line",
            distances.join(" and ")
        )
    })
}

/// Refusal of a `place` and a reactant minimum whose rigid motions cannot belong to one molecule.
pub(crate) fn different_rigid_motions(place: &str) -> SiError {
    SiError::value(format!(
        "{place} and the reactant minimum have different rigid motions"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cold::{system_rigid_modes, ColdSystem};
    use crate::rigid::cartesian_rigid_symmetry;
    use crate::spectral::{eckart_basis, eckart_rank_basis, molecule_is_linear};
    use crate::state_count::{Rotation, Rotor};
    use crate::units::{ANGSTROM_TO_BOHR, BOHR_TO_ANGSTROM};
    use crate::ward::ward_rigid_basis;
    use crate::AMU;

    /// Rotations of a molecule, which every count in the crate has to agree on.
    fn rotations(x: &[f64], amu: &[f64]) -> usize {
        let masses: Vec<f64> = amu.iter().flat_map(|mass| [mass * AMU; 3]).collect();
        let count = if molecule_is_linear(x, &masses).unwrap() {
            2
        } else {
            3
        };
        let symmetry = cartesian_rigid_symmetry(x, &masses, 3).unwrap();
        assert_eq!(symmetry.rotations, count, "{x:?}");
        let ward = ward_rigid_basis(x, &vec![0.0; x.len()], &masses, true).unwrap();
        assert_eq!(ward.rank, 3 + count, "{x:?}");
        for (basis, ..) in
            [eckart_basis(x, &masses), eckart_rank_basis(x, &masses)].map(Result::unwrap)
        {
            assert_eq!(basis.len(), (3 + count) * x.len(), "{x:?}");
        }
        let system = ColdSystem {
            masses: &masses,
            x_ts: x,
            e_ts: 0.0,
            molecule: true,
            periodic: false,
        };
        assert_eq!(system_rigid_modes(&system).unwrap().rotations, count);
        // The classical rotation has the power 1 or 3/2 of the temperature.
        let rotor = Rotor::of_atoms(x, &masses).unwrap();
        let log = rotor.log_partition(Rotation::Whole).unwrap();
        let power = (log(1.0) - log(4.0)) / 4.0_f64.ln();
        assert!((power - 0.5 * count as f64).abs() < 1e-9, "{power}");
        count
    }

    /// Atoms at `stations` along a direction, from a place.
    fn row(stations: &[f64], along: [f64; 3], from: f64) -> Vec<f64> {
        let size = along.iter().map(|c| c * c).sum::<f64>().sqrt();
        let place = [from, -0.7 * from, 0.4 * from];
        (stations.iter())
            .flat_map(|z| [0, 1, 2].map(|i| place[i] + z * along[i] / size))
            .collect()
    }

    fn water(degrees: f64, from: f64) -> Vec<f64> {
        let half = 0.5 * degrees.to_radians();
        let (across, along) = (1.81 * half.cos(), 1.81 * half.sin());
        let x = [0.0, 0.0, 0.0, across, along, 0.0, across, -along, 0.0];
        x.map(|value| value + from).to_vec()
    }

    #[test]
    fn six_decimals_of_a_linear_molecule_are_linear() {
        let molecules: [(&[f64], &[f64]); 5] = [
            (&[0.0, 2.19, 5.44], &[15.995, 12.0, 31.972]),
            (&[0.0, 2.01, 4.19], &[1.008, 12.0, 14.003]),
            (&[0.0, 1.4, 60.0], &[238.05, 238.05, 1.008]),
            (&[0.0, 3.0, 6.1], &[1.008, 238.05, 2.014]),
            (
                &[0.0, 2.0, 4.3, 6.9, 9.2, 11.8, 14.1, 16.1],
                &[1.008, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 1.008],
            ),
        ];
        let directions = [
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [0.36, -0.48, 0.8],
            [0.577, 0.577, 0.578],
            [-0.91, 0.13, 0.4],
        ];
        for (stations, amu) in molecules {
            for along in directions {
                for from in [0.0, 0.123_456_7, 100.0, 1e4] {
                    for unit in [1.0, BOHR_TO_ANGSTROM] {
                        let mut x = row(stations, along, from);
                        for value in &mut x {
                            *value = (*value * unit * 1e6).round() / 1e6 / unit;
                        }
                        assert_eq!(rotations(&x, amu), 2, "{x:?}");
                        assert_eq!(warning(&[("it", &x)]), None);
                        straighten(&mut x).unwrap();
                        let left = MolecularLine::through(&x).unwrap().off_axis;
                        assert!(left < 1e-14 * (100.0 + from), "{left}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_average_about_a_line_keeps_what_a_linear_molecule_has() {
        let line = MolecularLine::through(&[0.0, 0.0, 0.0, 3.0, 4.0, 0.0]).unwrap();
        // Two along the line and three across it, for every pair of atoms.
        let block = [
            [3.0 - 0.36, -0.48, 0.0],
            [-0.48, 3.0 - 0.64, 0.0],
            [0.0, 0.0, 3.0],
        ];
        let linear: Vec<f64> = (0..36).map(|k| block[k / 6 % 3][k % 6 % 3]).collect();
        let mut found = linear.clone();
        line.average_about(&mut found);
        for (found, expected) in found.iter().zip(&linear) {
            assert!((found - expected).abs() < 1e-14, "{found} {expected}");
        }
        // A difference of the two directions across it goes away, and so does what mixes them.
        let mut bent = linear.clone();
        bent[14] += 0.02;
        bent[2] += 0.1;
        line.average_about(&mut bent);
        assert!((bent[14] - 3.01).abs() < 1e-14 && bent[2].abs() < 1e-14);
    }

    #[test]
    fn a_molecule_that_is_really_bent_is_never_linear() {
        let water_and_others: [&[f64]; 4] = [
            &[15.995, 1.008, 1.008],
            &[238.05, 1.008, 1.008],
            &[1.008, 238.05, 238.05],
            &[15.995, 1.008, 2.014],
        ];
        for amu in water_and_others {
            for degrees in [90.0, 104.5, 170.0, 179.0, 179.5, 179.9, 179.99] {
                for from in [0.0, 100.0] {
                    let mut x = water(degrees, from);
                    let given = x.clone();
                    assert_eq!(rotations(&x, amu), 3, "{degrees} {from}");
                    straighten(&mut x).unwrap();
                    assert_eq!(x, given);
                }
            }
        }
    }

    #[test]
    fn a_molecule_between_linear_and_bent_has_a_warning_with_its_distance() {
        assert_eq!(warning(&[("it", water(178.5, 0.0))]), None);
        let text = warning(&[("the saddle", water(179.9, 0.0)), ("it", water(90.0, 0.0))]).unwrap();
        // The middle atom is this far from the line of the other two, and 2/3 of it from the best.
        let distance = 2.0 / 3.0 * 1.81 * 0.05_f64.to_radians().sin();
        assert!(
            text.contains(&format!("is {distance:.1e} bohr in the saddle. This")),
            "{text}"
        );
        assert!(text.contains("almost linear"), "{text}");
        assert!(text.contains("counted as bent"), "{text}");
        assert!(text.contains("up to 5e-6 bohr"), "{text}");
        // One decimal less than six.
        let x = [
            0.0,
            0.0,
            0.0,
            1e-5 * ANGSTROM_TO_BOHR,
            0.0,
            2.0,
            0.0,
            0.0,
            4.0,
        ];
        assert_eq!(rotations(&x, &[16.0, 12.0, 32.0]), 3);
        assert!(warning(&[("it", &x)]).is_some());
        for pair in [[0.0, 0.0, 0.0, 1.0, 1.0, 1.0], [0.0; 6]] {
            assert_eq!(warning(&[("it", pair)]), None);
        }
    }

    #[test]
    fn noise_explains_a_bend_only_up_to_its_size_and_with_bends_that_rise() {
        let at = |off: f64| [-1.8, 0.0, 0.0, 0.0, 1.5 * off, 0.0, 1.8, 0.0, 0.0];
        let shape = |off: f64, noise: f64, bends: &[f64]| {
            shape_behind_noise(&at(off), noise, bends).expect("shape")
        };
        let (stable, falling, open) = ([0.020, 0.021], [-0.021, -0.020], [-0.01, 0.02]);
        for bends in [stable, falling, open] {
            // Without noise, and next to a line.
            let Shape::Bent { error } = shape(1.0e-5, 0.0, &bends) else {
                panic!("{bends:?}");
            };
            assert_eq!(error, 0.0);
            assert_eq!(shape(4.0e-6, 0.0, &bends), Shape::Straight);
            assert!(matches!(shape(1.1e-3, 1.0e-4, &bends), Shape::Bent { error } if error < 0.1));
        }
        for times in [0.5, 1.0, 5.0, 9.0] {
            assert_eq!(shape(times * 1.0e-4, 1.0e-4, &stable), Shape::Straight);
            assert_eq!(shape(times * 1.0e-4, 1.0e-4, &open), Shape::Hidden);
        }
        assert_eq!(shape(2.0e-4, 1.0e-4, &falling), Shape::Hidden);
        assert!(matches!(
            shape(5.0e-4, 1.0e-4, &falling),
            Shape::Bent { .. }
        ));
        // Nothing is known about bends that nobody gave.
        assert_eq!(shape(2.0e-4, 1.0e-4, &[]), Shape::Hidden);
    }

    #[test]
    fn an_orbit_is_straight_when_all_its_geometries_are_on_one_line() {
        let orbit = |turn: f64, off: f64| -> Vec<f64> {
            (0..20)
                .flat_map(|t| {
                    let swing = (0.3 * f64::from(t)).cos();
                    let (sin, cos) = (turn * swing).sin_cos();
                    [-1.8 + 0.2 * swing, 0.1 * swing, 1.8 + 0.2 * swing]
                        .into_iter()
                        .zip([0.0, off * swing, 0.0])
                        .flat_map(move |(x, y)| [x * cos - y * sin, x * sin + y * cos, 0.0])
                })
                .collect()
        };
        let shape =
            |orbit: &[f64]| shape_behind_noise(orbit, 1.0e-4, &[0.02, 0.02]).expect("shape");
        assert_eq!(shape(&orbit(0.0, 0.0)), Shape::Straight);
        assert_eq!(shape(&orbit(0.0, 5.0e-4)), Shape::Straight);
        assert!(matches!(shape(&orbit(0.0, 5.0e-3)), Shape::Bent { .. }));
        assert!(matches!(shape(&orbit(0.01, 0.0)), Shape::Bent { .. }));
    }
}
