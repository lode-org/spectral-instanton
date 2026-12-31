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
/// Least square of what one of several turns has of its own, beside the others. Two links
/// on one axis give the same turn.
const OWN: f64 = 0.17;
/// Step in radians of the difference that gives the direction of a rigid turn.
const STEP: f64 = 1e-4;

/// A soft mode that is a turn, or a turn that lies in several soft modes.
#[derive(Clone, Debug)]
pub(crate) struct FoundTurn {
    pub rotation: Rotation,
    /// Square of the overlap of the mode, or of all soft modes, with the rigid turn.
    pub overlap: f64,
    /// Mass-weighted curvature of the mode, or along the turn.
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
    let turns = turns(x, masses)?;
    for k in soft(modes) {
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

/// The turns that do not follow from each other and lie in the modes that are softer than
/// the barrier, taken together. Two equal turns share both of their modes, so that neither
/// mode is a turn. The turn of `first` comes first, where it is one of them. The groups of
/// each leave out what another turn moves.
///
/// A turn that moves only the atom that crosses the barrier against the rest is a bend.
pub(crate) fn find_all(
    x: &[f64],
    masses: &[f64],
    modes: &SaddleModes,
    first: Option<&Rotation>,
) -> Result<Vec<FoundTurn>, SiError> {
    if x.len() < 12 || molecule_is_linear(x, masses)? {
        return Ok(Vec::new());
    }
    let steepest =
        (0..modes.values.len()).min_by(|&a, &b| modes.values[a].total_cmp(&modes.values[b]));
    let Some(path) = steepest.map(|k| &modes.vectors[k]) else {
        return Ok(Vec::new());
    };
    let weight = |atom: usize| dot(&path[3 * atom..3 * atom + 3], &path[3 * atom..3 * atom + 3]);
    let crossing = (0..x.len() / 3).max_by(|&a, &b| weight(a).total_cmp(&weight(b)));
    let moves_more = |group: &[usize]| group.iter().any(|&atom| Some(atom) != crossing);
    let soft = soft(modes);
    let mut found = Vec::new();
    for (rotation, turn) in turns(x, masses)? {
        if !moves_more(&rotation.rotor) || !moves_more(&rotation.frame) {
            continue;
        }
        let shares: Vec<f64> = (soft.iter())
            .map(|&k| dot(&turn, &modes.vectors[k]).powi(2))
            .collect();
        let overlap: f64 = shares.iter().sum();
        if overlap >= TURN {
            let along = shares.iter().zip(&soft).map(|(s, &k)| s * modes.values[k]);
            let curvature = along.sum::<f64>() / overlap;
            let own = FoundTurn {
                rotation,
                overlap,
                curvature,
            };
            found.push((own, turn));
        }
    }
    let first = first.and_then(|rotation| Some((rotation, rigid_turn(x, masses, rotation).ok()?)));
    if let Some((rotation, named)) = &first {
        for (own, turn) in &mut found {
            if dot(turn, named).powi(2) > 1.0 - OWN {
                own.rotation = (*rotation).clone();
            }
        }
    }
    let is_first = |own: &FoundTurn| {
        first
            .as_ref()
            .is_some_and(|(named, _)| own.rotation == **named)
    };
    found.sort_by(|(a, _), (b, _)| {
        (is_first(b).cmp(&is_first(a))).then(a.curvature.total_cmp(&b.curvature))
    });
    let mut kept: Vec<Vec<f64>> = Vec::new();
    let mut out = Vec::new();
    for (own, mut turn) in found {
        for other in &kept {
            let along = dot(&turn, other);
            turn.iter_mut()
                .zip(other)
                .for_each(|(v, o)| *v -= along * o);
        }
        let left = dot(&turn, &turn);
        if left >= OWN {
            turn.iter_mut().for_each(|v| *v /= left.sqrt());
            kept.push(turn);
            out.push(own);
        }
    }
    let whole: Vec<Rotation> = out.iter().map(|own| own.rotation.clone()).collect();
    for (k, own) in out.iter_mut().enumerate() {
        let others = whole.iter().enumerate().filter(|(other, _)| *other != k);
        own.rotation = apart(&own.rotation, others.map(|(_, other)| other));
    }
    Ok(out)
}

/// `turn` with a frame that no other turn moves against its axis. Its angle would change
/// with the other turn too, and the integral over it at a fixed angle would mix the two.
///
/// The rotor stays whole, because all of it turns. It is the side that the others leave
/// still, where there is one.
fn apart<'a>(turn: &Rotation, others: impl Iterator<Item = &'a Rotation>) -> Rotation {
    let moved: Vec<usize> = others
        .flat_map(|other| {
            let holds = |group: &[usize]| turn.axis.iter().any(|atom| group.contains(atom));
            let other_side = holds(&other.rotor) && !holds(&other.frame);
            (if other_side {
                &other.frame
            } else {
                &other.rotor
            })
            .clone()
        })
        .collect();
    let mut out = turn.clone();
    let is_moved = |group: &[usize]| group.iter().any(|atom| moved.contains(atom));
    if is_moved(&out.rotor) && !is_moved(&out.frame) {
        std::mem::swap(&mut out.rotor, &mut out.frame);
        out.axis.reverse();
    }
    let still: Vec<usize> = (out.frame.iter().copied())
        .filter(|atom| !moved.contains(atom))
        .collect();
    // A group with no other atom keeps them.
    if !still.is_empty() {
        out.frame = still;
    }
    out
}

/// The modes that are softer than the barrier, the softest first.
fn soft(modes: &SaddleModes) -> Vec<usize> {
    let lowest = modes.values.iter().copied().fold(f64::INFINITY, f64::min);
    let mut soft: Vec<usize> = (0..modes.values.len())
        .filter(|&k| modes.values[k] > 0.0 && modes.values[k] < -lowest)
        .collect();
    soft.sort_by(|&i, &j| modes.values[i].total_cmp(&modes.values[j]));
    soft
}

/// The turn about every link with an atom off its axis on either side, and its
/// mass-weighted unit vector without the motion of the molecule as a whole.
fn turns(x: &[f64], masses: &[f64]) -> Result<Vec<(Rotation, Vec<f64>)>, SiError> {
    let links = links(x);
    let mut out = Vec::new();
    for (i, link) in links.iter().enumerate() {
        let others: Vec<[usize; 2]> = (links.iter().enumerate())
            .filter(|(j, _)| *j != i)
            .map(|(_, link)| *link)
            .collect();
        let Some(rotation) = about(x, masses, *link, &others) else {
            continue;
        };
        let turn = rigid_turn(x, masses, &rotation)?;
        out.push((rotation, turn));
    }
    Ok(out)
}

/// The mass-weighted unit vector of a turn, without the motion of the molecule as a whole.
fn rigid_turn(x: &[f64], masses: &[f64], rotation: &Rotation) -> Result<Vec<f64>, SiError> {
    let d = x.len();
    let atoms = (rotation.axis.iter()).chain(&rotation.rotor);
    if atoms.copied().any(|atom| 3 * atom >= d) {
        return Err(SiError::value(
            "the rotation names an atom beyond the molecule",
        ));
    }
    let (outer, ..) = eckart_basis(x, masses)?;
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
    if !(norm > 0.0) {
        return Err(SiError::value("the rotation moves no atom"));
    }
    turn.iter_mut().for_each(|v| *v /= norm);
    Ok(turn)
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

    /// A frame of four heavy atoms with a light atom on an arc on either side, and the
    /// atom that crosses the barrier in the middle.
    fn two_arms() -> (Vec<f64>, Vec<f64>) {
        let r = 3.0_f64.sqrt();
        let x = vec![
            0.0, 0.0, -2.0, r, 0.0, -3.0, -r, 0.0, -3.0, 0.0, 1.6, -3.0, 3.83, 0.0, -1.37, -3.83,
            0.0, -1.37, 0.0, 0.0, 0.0,
        ];
        let atoms = [1.0e3, 1.0e3, 1.0e3, 1.0e3, 1.008, 1.008, 1.008];
        let masses = atoms.iter().flat_map(|mass| [mass * AMU; 3]).collect();
        (x, masses)
    }

    fn sum(a: &[f64], b: &[f64], of_a: f64, of_b: f64) -> Vec<f64> {
        a.iter().zip(b).map(|(a, b)| of_a * a + of_b * b).collect()
    }

    #[test]
    fn two_equal_turns_are_found_where_both_modes_hold_half_of_each() {
        let (x, masses) = two_arms();
        let turns = turns(&x, &masses).expect("turns");
        let of = |atom: usize| {
            let turn = turns.iter().find(|(turn, _)| turn.rotor == [atom]);
            turn.expect("a turn").clone()
        };
        let ((one, a), (two, b)) = (of(4), of(5));
        let mut path = vec![0.0; x.len()];
        path[20] = 1.0;
        let half = 0.5_f64.sqrt();
        let (even, odd) = (sum(&a, &b, half, half), sum(&a, &b, half, -half));
        let both = modes(
            &[-4.0, 0.01, 0.03],
            vec![path.clone(), even.clone(), odd.clone()],
        );
        assert!(find(&x, &masses, &both).expect("a search").is_none());
        let found = find_all(&x, &masses, &both, None).expect("a search");
        assert_eq!(found.len(), 2, "{found:?}");
        for turn in &found {
            assert!(turn.overlap > 0.99, "{turn:?}");
            assert!((turn.curvature - 0.02).abs() < 1.0e-3, "{turn:?}");
        }
        // The one that the run has already stands first. The angle of neither turn is
        // measured against the atom that the other one moves, and the rotor is the side that
        // the other one leaves still.
        let other_way = Rotation {
            axis: [two.axis[1], two.axis[0]],
            rotor: two.frame.clone(),
            frame: two.rotor.clone(),
        };
        assert_eq!(
            (&one.frame, &two.frame),
            (&vec![2, 3, 5, 6], &vec![1, 3, 4, 6])
        );
        let without = |turn: &Rotation, atom: usize| Rotation {
            frame: (turn.frame.iter().copied())
                .filter(|own| *own != atom)
                .collect(),
            ..turn.clone()
        };
        for first in [&two, &other_way] {
            let found = find_all(&x, &masses, &both, Some(first)).expect("a search");
            assert_eq!(found[0].rotation, without(&two, 4));
            assert_eq!(found[1].rotation, without(&one, 5));
        }

        // With one of the two modes stiff neither turn is soft as a whole.
        let half_stiff = modes(&[-4.0, 0.01, 4.1], vec![path, even, odd]);
        assert!(find_all(&x, &masses, &half_stiff, None)
            .expect("a search")
            .is_empty());
    }

    #[test]
    fn the_atom_that_crosses_turns_nothing() {
        let (x, masses) = two_arms();
        let turns = turns(&x, &masses).expect("turns");
        let (_, turn) = (turns.iter())
            .find(|(turn, _)| turn.rotor == [4])
            .expect("a turn");
        let mut path = vec![0.0; x.len()];
        path[14] = 1.0;
        let all = modes(&[-4.0, 0.01], vec![path, turn.clone()]);
        assert!(find_all(&x, &masses, &all, None)
            .expect("a search")
            .is_empty());
    }

    #[test]
    fn two_links_on_one_axis_give_one_turn() {
        let (x, masses) = hydroxyl_and_methyl();
        let turn = mode(&x, &masses, &[6], 0.0);
        let mut path = vec![0.0; x.len()];
        path[5] = 1.0;
        let all = modes(&[-4.0, 0.01], vec![path, turn]);
        assert_eq!(
            find_all(&x, &masses, &all, None).expect("a search").len(),
            1
        );
    }

    /// In the middle one of three turns of a chain both sides have an atom that another
    /// turn moves. Its rotor stays whole.
    #[test]
    fn a_rotor_stays_whole_between_two_other_turns() {
        let turn = |axis: [usize; 2], rotor: &[usize], frame: &[usize]| Rotation {
            axis,
            rotor: rotor.to_vec(),
            frame: frame.to_vec(),
        };
        let left = turn([1, 0], &[4], &[5, 2, 3, 6, 7]);
        let middle = turn([1, 2], &[3, 6, 7], &[0, 4, 5]);
        let right = turn([2, 3], &[7], &[6, 1, 0, 4, 5]);
        let own = apart(&middle, [&left, &right].into_iter());
        assert_eq!(own, turn([1, 2], &[3, 6, 7], &[0, 5]));
        assert_eq!(
            apart(&right, [&left].into_iter()),
            turn([2, 3], &[7], &[6, 1, 0, 5])
        );
    }
}
