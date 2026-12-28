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

    fn collect(&self, x: &mut [f64]) {
        for atom in x.chunks_exact_mut(3) {
            let foot = self.foot(atom);
            atom.copy_from_slice(&foot);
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

/// Puts the atoms of a linear molecule on its line. A bent one stays as it is.
pub(crate) fn straighten(x: &mut [f64]) -> Result<(), SiError> {
    let line = MolecularLine::through(x)?;
    if x.len() >= 9 && line.is_linear() {
        line.collect(x);
    }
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

/// Refusal of a `place` and a reactant minimum of which one is linear and the other is bent.
pub(crate) fn different_rigid_motions(place: &str) -> SiError {
    SiError::value(format!(
        "{place} and the reactant minimum have different rigid motions: one of them is linear and \
         the other is bent. If the molecule is linear in both, give its coordinates with six \
         decimals or put its atoms on one line"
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
}
