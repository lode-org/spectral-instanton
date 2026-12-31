//! The turn of a group that a soft mode of the saddle is.
//!
//! A soft mode of a molecule can be the turn of one of its parts about a bond. In
//! straight displacements such a mode has a large anharmonicity that says nothing
//! about the rate, because its atoms move on arcs. The geometry of the saddle alone
//! names the turn: each link of a tree through the atoms splits the molecule, and the
//! rigid turn of one side against the other about it is compared with the mode.

use super::{azimuth, turn_atoms, Rotation, OFF_AXIS};
use crate::bend::dot;
use crate::cbe::SaddleModes;
use crate::error::SiError;
use crate::linalg::project_out;
use crate::spectral::{eckart_basis, molecule_is_linear};

/// Least square of the overlap of a mode with a rigid turn that makes it one.
const TURN: f64 = 0.9;
/// Step in radians of the difference that gives the direction of a rigid turn.
const STEP: f64 = 1e-4;

/// A soft mode that is a turn.
#[derive(Clone, Debug)]
pub(crate) struct FoundTurn {
    pub rotation: Rotation,
    /// Square of the overlap of the mode with the rigid turn.
    pub overlap: f64,
    /// Mass-weighted curvature of the mode.
    pub curvature: f64,
}

/// The softest mode of a nonlinear molecule that is softer than the barrier and is a
/// turn. `x` and `masses` have one entry for each coordinate.
pub(crate) fn find(
    x: &[f64],
    masses: &[f64],
    modes: &SaddleModes,
) -> Result<Option<FoundTurn>, SiError> {
    if x.len() < 12 || molecule_is_linear(x, masses)? {
        return Ok(None);
    }
    let lowest = modes.values.iter().copied().fold(f64::INFINITY, f64::min);
    let mut soft: Vec<usize> = (0..modes.values.len())
        .filter(|&k| modes.values[k] > 0.0 && modes.values[k] < -lowest)
        .collect();
    soft.sort_by(|&i, &j| modes.values[i].total_cmp(&modes.values[j]));
    let turns = turns(x, masses)?;
    for k in soft {
        let best = (turns.iter())
            .map(|(rotation, turn)| (rotation, dot(turn, &modes.vectors[k]).powi(2)))
            .max_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((rotation, overlap)) = best.filter(|(_, overlap)| *overlap >= TURN) {
            return Ok(Some(FoundTurn {
                rotation: rotation.clone(),
                overlap,
                curvature: modes.values[k],
            }));
        }
    }
    Ok(None)
}

/// The turn about every link with an atom off its axis on either side, and its
/// mass-weighted unit vector without the motion of the molecule as a whole.
fn turns(x: &[f64], masses: &[f64]) -> Result<Vec<(Rotation, Vec<f64>)>, SiError> {
    let (outer, ..) = eckart_basis(x, masses)?;
    let (d, links) = (x.len(), links(x));
    let mut out = Vec::new();
    for (i, link) in links.iter().enumerate() {
        let others: Vec<[usize; 2]> = (links.iter().enumerate())
            .filter(|(j, _)| *j != i)
            .map(|(_, link)| *link)
            .collect();
        let Some(rotation) = about(x, masses, *link, &others) else {
            continue;
        };
        let mut moved = x.to_vec();
        turn_atoms(
            &mut moved,
            rotation.axis,
            rotation.rotor.iter().copied(),
            STEP,
        );
        let mut turn: Vec<f64> = (moved.iter().zip(x).zip(masses))
            .map(|((to, from), mass)| (to - from) / STEP * mass.sqrt())
            .collect();
        project_out(&outer, d, outer.len() / d, &mut turn);
        let norm = dot(&turn, &turn).sqrt();
        turn.iter_mut().for_each(|v| *v /= norm);
        out.push((rotation, turn));
    }
    Ok(out)
}

/// The two sides of a link. Atoms next to its axis belong to neither, and the axis
/// goes through the heaviest of them on each side: a light atom between the two moves
/// too far on the path to hold the axis.
fn about(x: &[f64], masses: &[f64], link: [usize; 2], others: &[[usize; 2]]) -> Option<Rotation> {
    let sides = link.map(|end| side(end, others));
    let on_axis = |atom: usize| azimuth(x, link, atom).1 <= OFF_AXIS;
    let axis = [0, 1].map(|s| {
        (sides[s].iter().copied())
            .filter(|&atom| atom == link[s] || on_axis(atom))
            .max_by(|&a, &b| masses[3 * a].total_cmp(&masses[3 * b]))
            .unwrap_or(link[s])
    });
    let [frame, rotor] = [0, 1].map(|s| {
        let off = |atom: &usize| !axis.contains(atom) && azimuth(x, axis, *atom).1 > OFF_AXIS;
        sides[s].iter().copied().filter(off).collect::<Vec<_>>()
    });
    let named = !rotor.is_empty() && !frame.is_empty();
    named.then_some(Rotation { axis, rotor, frame })
}

/// The atoms that `links` join to `end`.
fn side(end: usize, links: &[[usize; 2]]) -> Vec<usize> {
    let mut found = vec![end];
    let mut place = 0;
    while let Some(&atom) = found.get(place) {
        for link in links {
            for (from, to) in [(link[0], link[1]), (link[1], link[0])] {
                if from == atom && !found.contains(&to) {
                    found.push(to);
                }
            }
        }
        place += 1;
    }
    found.sort_unstable();
    found
}

/// The tree with the shortest distances through all atoms.
fn links(x: &[f64]) -> Vec<[usize; 2]> {
    let atoms = x.len() / 3;
    let mut inside = vec![0];
    let mut out = Vec::new();
    while inside.len() < atoms {
        let next = (inside.iter())
            .flat_map(|&a| (0..atoms).map(move |b| [a, b]))
            .filter(|link| !inside.contains(&link[1]))
            .min_by(|a, b| distance(x, a[0], a[1]).total_cmp(&distance(x, b[0], b[1])));
        let Some(link) = next else { break };
        inside.push(link[1]);
        out.push(link);
    }
    out
}

fn distance(x: &[f64], a: usize, b: usize) -> f64 {
    (0..3)
        .map(|c| (x[3 * a + c] - x[3 * b + c]).powi(2))
        .sum::<f64>()
        .sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    const AMU: f64 = 1_822.888_486_209;

    /// A hydroxyl beside a methyl group, with the hydrogen that moves between C and O.
    fn hydroxyl_and_methyl() -> (Vec<f64>, Vec<f64>) {
        let mut x = vec![0.0, 0.0, 0.0, 0.05, 0.0, 2.3, 0.0, 0.0, 4.8];
        for k in 0..3 {
            let angle = f64::from(k) * 2.0 * std::f64::consts::PI / 3.0;
            x.extend([1.95 * angle.cos(), 1.95 * angle.sin(), -0.6]);
        }
        x.extend([1.75, 0.3, 5.2]);
        let atoms = [12.0, 1.008, 15.995, 1.008, 1.008, 1.008, 1.008];
        let masses = atoms.iter().flat_map(|mass| [mass * AMU; 3]).collect();
        (x, masses)
    }

    /// The motion of `atoms` about the line from `from` along z, without that of the
    /// whole molecule, plus `other` of a shift of the light atom in the middle.
    fn mode(x: &[f64], masses: &[f64], atoms: &[usize], other: f64) -> Vec<f64> {
        let (outer, ..) = eckart_basis(x, masses).expect("a molecule");
        let unit = |mut v: Vec<f64>| {
            project_out(&outer, x.len(), outer.len() / x.len(), &mut v);
            let norm = dot(&v, &v).sqrt();
            v.iter().map(|v| v / norm).collect::<Vec<_>>()
        };
        let mut turn = vec![0.0; x.len()];
        for &atom in atoms {
            turn[3 * atom] = -x[3 * atom + 1] * masses[3 * atom].sqrt();
            turn[3 * atom + 1] = x[3 * atom] * masses[3 * atom].sqrt();
        }
        let mut shift = vec![0.0; x.len()];
        shift[4] = 1.0;
        let (turn, shift) = (unit(turn), unit(shift));
        let both = turn.iter().zip(&shift).map(|(t, s)| t + other * s);
        unit(both.collect())
    }

    fn modes(values: &[f64], vectors: Vec<Vec<f64>>) -> SaddleModes {
        SaddleModes {
            mode: vectors[0].clone(),
            values: values.to_vec(),
            vectors,
            products: 0,
            enclosure: None,
        }
    }

    #[test]
    fn the_turn_of_a_hydroxyl_is_found_with_the_atoms_on_both_sides() {
        let (x, masses) = hydroxyl_and_methyl();
        let turn = mode(&x, &masses, &[6], 0.0);
        let path = mode(&x, &masses, &[6], 1.0e3);
        let all = modes(&[-4.0, 0.01], vec![path.clone(), turn.clone()]);
        let found = find(&x, &masses, &all).expect("a search").expect("a turn");
        assert!(found.overlap > 0.999, "{found:?}");
        assert_eq!(found.curvature, 0.01);
        let mut sides = [found.rotation.rotor, found.rotation.frame];
        sides.sort();
        assert_eq!(sides, [vec![3, 4, 5], vec![6]]);
        let mut axis = found.rotation.axis;
        axis.sort_unstable();
        assert_eq!(axis, [0, 2]);

        // Stiffer than the barrier, or not the turn alone, it is none.
        let stiff = modes(&[-4.0, 4.1], vec![path.clone(), turn]);
        assert!(find(&x, &masses, &stiff).expect("a search").is_none());
        let mixed = mode(&x, &masses, &[6], 0.6);
        let partly = modes(&[-4.0, 0.01], vec![path, mixed]);
        assert!(find(&x, &masses, &partly).expect("a search").is_none());
    }

    #[test]
    fn an_atom_beside_a_methyl_group_has_no_turn() {
        let (x, masses) = hydroxyl_and_methyl();
        let (mut x, masses) = (x[..18].to_vec(), &masses[..18]);
        x[3] = 0.0;
        assert!(turns(&x, masses).expect("the links").is_empty());
    }
}
