//! Rearrangements of the atoms of a structure that leave the structure as it is.
//!
//! Atoms of one element trade places, and the structure may be reflected as well. The masses
//! do not count, so the isotopes of an element are equal here.

use crate::error::SiError;

/// Largest distance of an atom from the place that a rearrangement gives it, in bohr.
/// Optimized structures are this far from exact.
const SAME_PLACE: f64 = 0.1;

/// Atoms on the places of others, in the mirror image or not.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rearrangement {
    /// The atom whose place each atom takes.
    pub places: Vec<usize>,
    pub reflected: bool,
}

impl Rearrangement {
    pub fn is_identity(&self) -> bool {
        let mut places = self.places.iter().enumerate();
        !self.reflected && places.all(|(atom, place)| atom == *place)
    }

    /// The rearranged geometries, turned and moved onto the old ones as one body.
    /// `geometries` has them one after the other, and `masses` weighs the atoms of one.
    pub fn apply(&self, geometries: &[f64], masses: Option<&[f64]>) -> Vec<f64> {
        let side = if self.reflected { -1.0 } else { 1.0 };
        let mut moved = Vec::with_capacity(geometries.len());
        for x in geometries.chunks_exact(3 * self.places.len()) {
            for place in &self.places {
                let atom = &x[3 * place..3 * place + 3];
                moved.extend([side * atom[0], atom[1], atom[2]]);
            }
        }
        let count = geometries.len() / (3 * self.places.len());
        let weights = masses.map(|masses| masses.repeat(count));
        rgmin::align_rigid(&mut moved, geometries, weights.as_deref(), [false; 3]);
        moved
    }
}

/// Largest distance between an atom of `a` and the same atom of `b`.
pub fn distance(a: &[f64], b: &[f64]) -> f64 {
    let square =
        |(p, q): (&[f64], &[f64])| -> f64 { p.iter().zip(q).map(|(x, y)| (x - y) * (x - y)).sum() };
    let largest = a.chunks(3).zip(b.chunks(3)).map(square).fold(0.0, f64::max);
    largest.sqrt()
}

/// The rearrangements that leave the structure `x` as it is, with the identity. `masses`
/// weighs the atoms where the two structures are compared.
pub fn rearrangements(
    elements: &[String],
    masses: Option<&[f64]>,
    x: &[f64],
) -> Vec<Rearrangement> {
    let sides = |places: Vec<usize>| {
        [false, true].map(|reflected| Rearrangement {
            places: places.clone(),
            reflected,
        })
    };
    renumberings(elements, x)
        .into_iter()
        .flat_map(sides)
        .filter(|found| distance(&found.apply(x, masses), x) < SAME_PLACE)
        .collect()
}

/// Atoms in another order with the same elements and nearly the same distances.
fn renumberings(elements: &[String], x: &[f64]) -> Vec<Vec<usize>> {
    let between = |i: usize, j: usize| distance(&x[3 * i..3 * i + 3], &x[3 * j..3 * j + 3]);
    let mut found = vec![Vec::new()];
    for atom in 0..elements.len() {
        let fits = |places: &[usize], place: usize| {
            elements[place] == elements[atom]
                && !places.contains(&place)
                && places.iter().enumerate().all(|(other, &taken)| {
                    (between(place, taken) - between(atom, other)).abs() < 2.0 * SAME_PLACE
                })
        };
        let longer = |places: &Vec<usize>| -> Vec<Vec<usize>> {
            (0..elements.len())
                .filter(|&place| fits(places, place))
                .map(|place| [&places[..], &[place]].concat())
                .collect()
        };
        found = found.iter().flat_map(longer).collect();
    }
    found
}

/// Crossing points of one shape that a minimum reaches in ways of the same rate.
#[derive(Clone, Debug, PartialEq)]
pub struct EquivalentCrossings {
    /// Masses of the atoms in the order of the atoms of the crossing point.
    pub masses: Vec<f64>,
    pub count: usize,
}

/// The crossing points around one minimum that are rearrangements of the one at `crossing`.
///
/// A rearrangement that keeps the minimum takes the crossing point to one that the same well
/// reaches as well. It is another one unless it also keeps the crossing point. Isotopes can sit
/// on different places of it, and those crossing points are listed apart.
pub fn equivalent_crossings(
    elements: &[String],
    masses: &[f64],
    minimum: &[f64],
    crossing: &[f64],
) -> Result<Vec<EquivalentCrossings>, SiError> {
    let own = rearrangements(elements, None, crossing);
    let mut images: Vec<Vec<f64>> = Vec::new();
    let mut found: Vec<EquivalentCrossings> = Vec::new();
    for operation in rearrangements(elements, None, minimum) {
        let image = operation.apply(crossing, None);
        let known = |other: &Vec<f64>| {
            let mut turned = image.clone();
            rgmin::align_rigid(&mut turned, other, None, [false; 3]);
            distance(&turned, other) < 2.0 * SAME_PLACE
        };
        if images.iter().any(known) {
            continue;
        }
        let mut there = vec![0.0; masses.len()];
        for (mass, place) in masses.iter().zip(&operation.places) {
            there[*place] = *mass;
        }
        let same = |other: &EquivalentCrossings| {
            own.iter().any(|operation| {
                let mut pairs = operation.places.iter().zip(&other.masses);
                pairs.all(|(place, mass)| there[*place] == *mass)
            })
        };
        match found.iter_mut().find(|other| same(other)) {
            Some(other) => other.count += 1,
            None => found.push(EquivalentCrossings {
                masses: there,
                count: 1,
            }),
        }
        images.push(image);
    }
    if found.is_empty() {
        return Err(SiError::value("the structures have no atoms"));
    }
    Ok(found)
}

/// Distance of `crossing` from the nearest image that [`equivalent_crossings`] takes for the
/// same crossing point although [`rearrangements`] does not. Between these two limits it is open
/// whether there are two.
pub fn undecided_image(elements: &[String], minimum: &[f64], crossing: &[f64]) -> Option<f64> {
    rearrangements(elements, None, minimum)
        .iter()
        .map(|operation| distance(&operation.apply(crossing, None), crossing))
        .filter(|image| (SAME_PLACE..2.0 * SAME_PLACE).contains(image))
        .min_by(f64::total_cmp)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIGHT: f64 = 1.0;
    const HEAVY: f64 = 2.0;

    fn elements() -> Vec<String> {
        ["C", "O", "H", "H", "H"].map(String::from).into()
    }

    /// CH3O+ with the bond along `z` and the hydrogen atoms at the given heights and angles.
    fn methoxy(hydrogen: [(f64, f64); 3]) -> Vec<f64> {
        let mut x = vec![0.0, 0.0, 0.0, 0.0, 0.0, 2.4];
        for (height, degrees) in hydrogen {
            let (sin, cos) = degrees.to_radians().sin_cos();
            x.extend([1.9 * cos, 1.9 * sin, height]);
        }
        x
    }

    fn crossings(hydrogen: [f64; 3], crossing: &[f64]) -> Vec<(Vec<f64>, usize)> {
        let minimum = methoxy([(-0.7, 0.0), (-0.7, 120.0), (-0.7, 240.0)]);
        let masses = [&[12.0, 16.0], &hydrogen[..]].concat();
        equivalent_crossings(&elements(), &masses, &minimum, crossing)
            .unwrap()
            .into_iter()
            .map(|found| (found.masses[2..].to_vec(), found.count))
            .collect()
    }

    #[test]
    fn isotopes_split_the_three_crossings_of_a_methyl_group() {
        // One hydrogen atom stays and two leave, with a mirror plane between them.
        let plane = methoxy([(0.3, 0.0), (-0.9, 150.0), (-0.9, 210.0)]);
        let all = [LIGHT; 3].to_vec();
        assert_eq!(crossings([LIGHT; 3], &plane), [(all, 3)]);
        let mut mixed = crossings([LIGHT, HEAVY, HEAVY], &plane);
        mixed.sort_by_key(|(_, count)| *count);
        assert_eq!(mixed[0], (vec![LIGHT, HEAVY, HEAVY], 1));
        assert_eq!((mixed[1].0[0], mixed[1].1), (HEAVY, 2));
        assert_eq!(mixed.len(), 2);
    }

    #[test]
    fn a_crossing_without_symmetry_has_a_mirror_image_too() {
        let skew = methoxy([(0.3, 0.0), (-1.4, 130.0), (-0.4, 210.0)]);
        assert_eq!(crossings([LIGHT; 3], &skew), [([LIGHT; 3].to_vec(), 6)]);
        let mixed = crossings([LIGHT, HEAVY, HEAVY], &skew);
        assert_eq!(mixed.len(), 3);
        assert!(mixed.iter().all(|(_, count)| *count == 2));
    }

    #[test]
    fn an_image_between_the_two_limits_is_undecided() {
        let minimum = methoxy([(-0.7, 0.0), (-0.7, 120.0), (-0.7, 240.0)]);
        let undecided = |height: f64| {
            let crossing = methoxy([(0.3, 0.0), (-0.9 - height, 150.0), (-0.9 + height, 210.0)]);
            let count = crossings([LIGHT; 3], &crossing)[0].1;
            (undecided_image(&elements(), &minimum, &crossing), count)
        };
        assert_eq!(undecided(0.0), (None, 3));
        let (image, count) = undecided(0.08);
        assert!((0.1..0.2).contains(&image.unwrap()), "{image:?}");
        assert_eq!(count, 3);
        assert_eq!(undecided(0.3), (None, 6));
    }
}
