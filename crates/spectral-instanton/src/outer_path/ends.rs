//! Whether two paths come down at the same place.
//!
//! A path can leave a well over a hill and arrive where the reaction started. Only
//! the structure shows this. Every atom has to land on itself: a structure that is
//! equal after a swap of equal atoms, or in the mirror, is the result of a reaction.

use super::floor::{minimum, rest_apart, Ending, Floor, Rest, Size};
use super::dot;
use crate::error::SiError;
use crate::pes::Pes;
use crate::soft_doublet::procrustes_rotation;
use crate::spectral::ExternalMotion;
use crate::ColdSystem;

/// Largest distance of an atom in bohr between equal structures.
const EQUAL: f64 = 1.0e-2;

/// The distance from which on they differ.
fn different(rest: Rest) -> f64 {
    match rest {
        Rest::Rough => 0.5,
        Rest::Full => 0.1,
    }
}

/// Where a path comes down.
#[derive(Clone, Debug)]
pub(crate) enum End {
    /// At this minimum, in bohr.
    Minimum(Vec<f64>),
    /// With two species that are apart. The atoms of one of them are marked.
    Apart(Vec<f64>, Vec<bool>),
    /// In a valley that goes on in this direction.
    Level(Vec<f64>, Vec<f64>),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Match {
    Equal,
    Different,
    Unclear,
}

/// Where a path comes down in its minima at the distances `minima`, and at its
/// open end if `to_end`. An entry is an error where a place did not relax.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ends<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    motion: ExternalMotion,
    hessian: &[f64],
    path: &Floor,
    minima: &[f64],
    to_end: bool,
    size: Size,
    rest: Rest,
) -> Vec<Result<End, SiError>> {
    let mut found: Vec<_> = (minima.iter())
        .map(|s| {
            let at = path.at(*s).0;
            Ok(End::Minimum(
                minimum(pes, system, motion, hessian, at, size, rest)?.0,
            ))
        })
        .collect();
    let open = to_end && matches!(path.ending, Ending::Flat | Ending::Endless);
    if let Some(last) = path.places.last().filter(|_| open) {
        let apart = rest_apart(pes, system, motion, hessian, last.q.clone(), size, rest);
        found.push(apart.map(|apart| match apart {
            Some((x, first)) => End::Apart(x, first),
            None => {
                let [x, along] = [&last.q, &path.at(last.s).1].map(|q| -> Vec<f64> {
                    (q.iter().zip(system.masses))
                        .map(|(q, mass)| q / mass.sqrt())
                        .collect()
                });
                End::Level(x, along)
            }
        }));
    }
    found
}

/// Whether two ends are the same place. `free` is for a molecule that turns freely.
pub(crate) fn compare(a: &End, b: &End, masses: &[f64], free: bool, rest: Rest) -> Match {
    let far = different(rest);
    let judged = |distance: f64| {
        if distance <= EQUAL {
            Match::Equal
        } else if distance > far {
            Match::Different
        } else {
            Match::Unclear
        }
    };
    match (a, b) {
        (End::Minimum(a), End::Minimum(b)) => {
            let every = vec![true; a.len() / 3];
            judged(distance(a, b, masses, &every, free))
        }
        (End::Apart(a, first), End::Apart(b, other)) => {
            let same = first == other;
            if !same && first.iter().zip(other).any(|(a, b)| a == b) {
                return Match::Different;
            }
            let rest: Vec<bool> = first.iter().map(|inside| !inside).collect();
            let [one, two] = [first, &rest].map(|atoms| distance(a, b, masses, atoms, free));
            judged(one.max(two))
        }
        (End::Minimum(_), End::Apart(..)) | (End::Apart(..), End::Minimum(_)) => Match::Different,
        (End::Apart(..), End::Level(..)) | (End::Level(..), End::Apart(..)) => Match::Unclear,
        (End::Level(a, along), End::Minimum(b)) | (End::Minimum(b), End::Level(a, along)) => {
            // A turned molecule has no common direction to compare.
            if !free && runs_away(a, along, b, far) {
                Match::Different
            } else {
                Match::Unclear
            }
        }
        (End::Level(a, along), End::Level(b, other)) => {
            if !free && runs_away(a, along, b, far) && runs_away(b, other, a, far) {
                Match::Different
            } else {
                Match::Unclear
            }
        }
    }
}

/// Whether a valley that goes on along `along` from `from` leaves `other` behind.
fn runs_away(from: &[f64], along: &[f64], other: &[f64], far: f64) -> bool {
    let to: Vec<f64> = other.iter().zip(from).map(|(b, a)| b - a).collect();
    dot(&to, along) < -far * dot(along, along).sqrt()
}

/// Largest distance of a marked atom of `a` from the same atom of `b`, in bohr. A
/// free molecule is turned for the least sum of squares, and never mirrored.
fn distance(a: &[f64], b: &[f64], masses: &[f64], atoms: &[bool], free: bool) -> f64 {
    let most = |a: &[f64], b: &[f64]| {
        (a.chunks(3).zip(b.chunks(3)))
            .map(|(a, b)| a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f64>())
            .fold(0.0_f64, f64::max)
            .sqrt()
    };
    if !free {
        return most(a, b);
    }
    let centred = |x: &[f64]| -> Vec<f64> {
        let marked = || (0..atoms.len()).filter(|atom| atoms[*atom]);
        let total: f64 = marked().map(|atom| masses[3 * atom]).sum();
        let centre: Vec<f64> = (0..3)
            .map(|k| {
                marked()
                    .map(|atom| masses[3 * atom] * x[3 * atom + k])
                    .sum::<f64>()
                    / total
            })
            .collect();
        marked()
            .flat_map(|atom| (0..3).map(move |k| (atom, k)))
            .map(|(atom, k)| x[3 * atom + k] - centre[k])
            .collect()
    };
    let (a, b) = (centred(a), centred(b));
    // One atom is at its centre.
    let Ok((turn, _)) = procrustes_rotation(&a, &b, false) else {
        return most(&a, &b);
    };
    let turned: Vec<f64> = (a.chunks_exact(3))
        .flat_map(|a| [0, 1, 2].map(|k| (0..3).map(|n| a[n] * turn[3 * n + k]).sum()))
        .collect();
    most(&turned, &b)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MASSES: [f64; 12] = [1.0; 12];
    const BENT: [f64; 12] = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.5, 2.0, 0.0, 3.0, 2.5, 1.5];

    fn turned(x: &[f64]) -> Vec<f64> {
        let (sin, cos) = 0.7_f64.sin_cos();
        (x.chunks_exact(3))
            .flat_map(|x| {
                [
                    cos * x[0] - sin * x[1] + 1.0,
                    sin * x[0] + cos * x[1],
                    x[2] - 2.0,
                ]
            })
            .collect()
    }

    #[test]
    fn a_minimum_is_the_same_only_with_every_atom_on_itself() {
        let same = |b: &[f64]| {
            let ends = [&BENT[..], b].map(|x| End::Minimum(x.to_vec()));
            compare(&ends[0], &ends[1], &MASSES, true, Rest::Full)
        };
        assert_eq!(same(&turned(&BENT)), Match::Equal);
        let mirror: Vec<f64> = (BENT.chunks_exact(3))
            .flat_map(|x| [x[0], x[1], -x[2]])
            .collect();
        assert_eq!(same(&mirror), Match::Different);
        let mut swapped = BENT.to_vec();
        swapped.rotate_left(3);
        assert_eq!(same(&swapped), Match::Different);
        let mut close = BENT.to_vec();
        close[11] += 0.05;
        assert_eq!(same(&close), Match::Unclear);
        let still = [&BENT[..], &turned(&BENT)].map(|x| End::Minimum(x.to_vec()));
        assert_eq!(
            compare(&still[0], &still[1], &MASSES, false, Rest::Full),
            Match::Different
        );
    }

    #[test]
    fn two_species_are_the_same_wherever_they_are() {
        let mut far = BENT.to_vec();
        for (k, x) in turned(&BENT[6..]).into_iter().enumerate() {
            far[6 + k] = x + 20.0;
        }
        let pair = |x: &[f64], first: [bool; 4]| End::Apart(x.to_vec(), first.to_vec());
        let halves = [true, true, false, false];
        let one = pair(&BENT, halves);
        let of = |other: &End| compare(&one, other, &MASSES, true, Rest::Full);
        assert_eq!(of(&pair(&far, halves)), Match::Equal);
        assert_eq!(of(&pair(&far, halves.map(|inside| !inside))), Match::Equal);
        assert_eq!(
            of(&pair(&far, [true, false, true, false])),
            Match::Different
        );
        assert_eq!(of(&End::Minimum(BENT.to_vec())), Match::Different);
        far[3] += 0.5;
        assert_eq!(of(&pair(&far, halves)), Match::Different);
    }

    #[test]
    fn an_open_valley_differs_from_what_it_leaves_behind() {
        let level = |x: f64, along: f64| End::Level(vec![x, 0.0, 0.0], vec![along, 0.0, 0.0]);
        let of = |a: &End, b: &End| compare(a, b, &MASSES[..3], false, Rest::Full);
        assert_eq!(of(&level(9.0, 1.0), &level(-9.0, -1.0)), Match::Different);
        assert_eq!(of(&level(9.0, 1.0), &level(20.0, -1.0)), Match::Unclear);
        let well = End::Minimum(vec![4.0, 1.0, 0.0]);
        assert_eq!(of(&level(9.0, 1.0), &well), Match::Different);
        assert_eq!(of(&well, &level(9.0, -1.0)), Match::Unclear);
    }
}
