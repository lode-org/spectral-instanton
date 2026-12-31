//! The image of a minimum that lies nearest to a hop.
//!
//! Atoms of one element and mass are equal, so a minimum has an image for each of their orders, and
//! one more for each in the mirror. All of these are the same minimum. The files of a minimum and of
//! a crossing point can number equal atoms differently, and a straight line between the two then
//! takes atoms through each other. The line to a hop starts at the image that is nearest to it.
//!
//! The nearest image is an assignment for a fixed orientation, and an orientation for a fixed
//! assignment. The search takes both in turn, from orientations in which two atoms and the centre
//! of mass lie as in the other structure.

use crate::shooting::hungarian;

/// Pairs of atoms that give a first orientation, and most orientations for each one.
const PAIRS: usize = 24;
const ORIENTATIONS: usize = 24;
/// Assignments from one orientation. They end where the order stays.
const ROUNDS: usize = 20;
/// An image has to be nearer than the structure as it is by more than this part. An optimization
/// leaves a symmetric structure a little off its symmetry, and its images are not all equally near.
const NEARER: f64 = 0.01;
/// Pairs whose plane with the centre has less than this part of the largest area fix no
/// orientation.
const FLAT: f64 = 0.1;

type Point = [f64; 3];

fn point(x: &[f64], atom: usize) -> Point {
    [x[3 * atom], x[3 * atom + 1], x[3 * atom + 2]]
}

fn square(a: Point, b: Point) -> f64 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum()
}

/// The coordinates about the centre of mass.
fn centred(x: &[f64], masses: &[f64]) -> Vec<f64> {
    let total: f64 = masses.iter().sum();
    let centre = [0, 1, 2].map(|k| {
        let moments = masses.iter().enumerate().map(|(i, m)| m * x[3 * i + k]);
        moments.sum::<f64>() / total
    });
    x.iter()
        .enumerate()
        .map(|(i, x)| x - centre[i % 3])
        .collect()
}

/// The atoms of two structures, by element and mass.
struct Equal {
    /// Atoms of the hop and those of the minimum that can stand for them.
    kinds: Vec<[Vec<usize>; 2]>,
}

impl Equal {
    /// `None` when the structures have different atoms.
    fn new(elements: &[String], masses: [&[f64]; 2]) -> Option<Self> {
        let mut kinds: Vec<(&String, f64, [Vec<usize>; 2])> = Vec::new();
        for (side, masses) in masses.into_iter().enumerate() {
            for (atom, (element, mass)) in elements.iter().zip(masses).enumerate() {
                match kinds
                    .iter_mut()
                    .find(|own| own.0 == element && own.1 == *mass)
                {
                    Some(kind) => kind.2[side].push(atom),
                    None => {
                        let mut atoms = [Vec::new(), Vec::new()];
                        atoms[side].push(atom);
                        kinds.push((element, *mass, atoms));
                    }
                }
            }
        }
        let kinds: Vec<_> = kinds.into_iter().map(|(_, _, atoms)| atoms).collect();
        let is_same = kinds.iter().all(|[hop, own]| hop.len() == own.len());
        is_same.then_some(Self { kinds })
    }

    fn of(&self, atom: usize) -> &[usize] {
        let kind = self.kinds.iter().find(|[hop, _]| hop.contains(&atom));
        kind.map_or(&[], |[_, own]| own)
    }

    /// The atom of `placed` that takes the place of each atom of `hop`, with the smallest sum of
    /// the squared distances.
    fn assigned(&self, placed: &[f64], hop: &[f64]) -> Vec<usize> {
        let mut order = vec![0; hop.len() / 3];
        for [places, atoms] in &self.kinds {
            let cost = |place: &usize| -> Vec<f64> {
                let to = |atom: &usize| square(point(placed, *atom), point(hop, *place));
                atoms.iter().map(to).collect()
            };
            let costs: Vec<Vec<f64>> = places.iter().map(cost).collect();
            for (place, column) in places.iter().zip(hungarian(&costs)) {
                order[*place] = atoms[column];
            }
        }
        order
    }

    /// Pairs of atoms of the hop that fix an orientation, those with the fewest images first.
    fn pairs(&self, hop: &[f64]) -> Vec<[usize; 2]> {
        let mut pairs = Vec::new();
        for a in 0..hop.len() / 3 {
            for b in 0..a {
                let (p, q) = (point(hop, a), point(hop, b));
                let along: f64 = (0..3).map(|k| p[k] * q[k]).sum();
                let [far, near] = [p, q].map(|p| square(p, [0.0; 3]));
                let area = (far * near - along * along).max(0.0).sqrt();
                pairs.push((self.of(a).len() * self.of(b).len(), area, [a, b]));
            }
        }
        let largest = pairs.iter().map(|own| own.1).fold(0.0, f64::max);
        pairs.retain(|own| own.1 >= FLAT * largest);
        pairs.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1)));
        pairs.into_iter().take(PAIRS).map(|own| own.2).collect()
    }

    /// Pairs of atoms of the minimum for one of the hop, those with the most similar distances from
    /// each other and from the centre first.
    fn images_of(&self, [a, b]: [usize; 2], hop: &[f64], own: &[f64]) -> Vec<[usize; 2]> {
        let shape = |x: &[f64], [a, b]: [usize; 2]| {
            let (p, q) = (point(x, a), point(x, b));
            [square(p, [0.0; 3]), square(q, [0.0; 3]), square(p, q)].map(f64::sqrt)
        };
        let wanted = shape(hop, [a, b]);
        let mut found = Vec::new();
        for &c in self.of(a) {
            for &d in self.of(b).iter().filter(|d| **d != c) {
                found.push((square(shape(own, [c, d]), wanted), [c, d]));
            }
        }
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        let nearest = found.into_iter().take(ORIENTATIONS);
        nearest.map(|own| own.1).collect()
    }
}

/// A structure with other numbers of its equal atoms, in the mirror where `side` is -1.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Image {
    /// The atom of the structure in each place.
    order: Vec<usize>,
    side: f64,
    /// The image, laid on the hop.
    pub laid: Vec<f64>,
}

impl Image {
    fn sign(&self, k: usize) -> f64 {
        if k % 3 == 0 {
            self.side
        } else {
            1.0
        }
    }

    fn source(&self, k: usize) -> usize {
        3 * self.order[k / 3] + k % 3
    }

    /// Coordinates or a gradient of the structure for the image, in the orientation of the
    /// structure.
    pub fn of(&self, x: &[f64]) -> Vec<f64> {
        let places = 0..x.len();
        places.map(|k| self.sign(k) * x[self.source(k)]).collect()
    }

    /// The same for a Hessian.
    pub fn of_hessian(&self, hessian: &[f64]) -> Vec<f64> {
        let n = 3 * self.order.len();
        let row = |k: usize| self.of(&hessian[n * self.source(k)..][..n]);
        (0..n)
            .flat_map(|k| row(k).into_iter().map(move |h| self.sign(k) * h))
            .collect()
    }
}

/// The image of the structure `x` with the atomic masses `own` that lies nearest to `hop` with the
/// atomic masses `masses`, by the mass-weighted distance after both are laid on each other. Its
/// atoms have the order of the hop. `None` when no image is nearer than `x` itself.
pub(super) fn nearest_image(
    elements: &[String],
    [x, own]: [&[f64]; 2],
    [hop, masses]: [&[f64]; 2],
) -> Option<Image> {
    let atoms = elements.len();
    // Two atoms that trade places are a turned molecule.
    if atoms < 3 {
        return None;
    }
    let equal = Equal::new(elements, [masses, own])?;
    let x = centred(x, own);
    let hop = centred(hop, masses);
    let laid = |x: &mut [f64]| rgmin::align_rigid(x, &hop, Some(masses), [false; 3]);
    let mut nearest = match own == masses {
        true => laid(&mut x.clone()) * (1.0 - NEARER),
        false => f64::INFINITY,
    };
    let mut found = None;
    let pairs = equal.pairs(&hop);
    for side in [1.0, -1.0] {
        let mut body = x.clone();
        body.iter_mut().step_by(3).for_each(|x| *x *= side);
        // The centre is one more point.
        let mut with_centre = body.clone();
        with_centre.extend([0.0; 3]);
        for pair in &pairs {
            for image in equal.images_of(*pair, &hop, &body) {
                let mut target = vec![0.0; 3 * atoms + 3];
                let mut weights = vec![0.0; atoms + 1];
                weights[atoms] = 1.0;
                for (place, atom) in pair.iter().zip(image) {
                    target[3 * atom..3 * atom + 3].copy_from_slice(&point(&hop, *place));
                    weights[atom] = 1.0;
                }
                let mut placed = with_centre.clone();
                rgmin::align_rigid(&mut placed, &target, Some(&weights), [false; 3]);
                let mut order = Vec::new();
                for _ in 0..ROUNDS {
                    let next = equal.assigned(&placed, &hop);
                    if next == order {
                        break;
                    }
                    order = next;
                    let mut image: Vec<f64> = order.iter().flat_map(|a| point(&body, *a)).collect();
                    let apart = laid(&mut image);
                    if apart < nearest {
                        nearest = apart;
                        found = Some(Image {
                            order: order.clone(),
                            side,
                            laid: image.clone(),
                        });
                    }
                    for (place, atom) in order.iter().enumerate() {
                        let laid = point(&image, place);
                        placed[3 * atom..3 * atom + 3].copy_from_slice(&laid);
                    }
                }
            }
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers between -1 and 1.
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
        }
    }

    fn orders(kinds: &[[Vec<usize>; 2]], atoms: usize) -> Vec<Vec<usize>> {
        let mut orders = vec![Vec::new()];
        for place in 0..atoms {
            let own = &kinds.iter().find(|[hop, _]| hop.contains(&place)).unwrap()[1];
            orders = (orders.iter())
                .flat_map(|order: &Vec<usize>| {
                    let free = own.iter().filter(|atom| !order.contains(atom));
                    free.map(|atom| [&order[..], &[*atom]].concat())
                })
                .collect();
        }
        orders
    }

    #[test]
    fn the_nearest_image_is_that_of_all_orders() {
        let mut random = Random(7);
        let cases: [&[(&str, f64)]; 4] = [
            &[("C", 12.0), ("O", 16.0), ("H", 1.0), ("H", 1.0), ("H", 1.0)],
            &[
                ("C", 12.0),
                ("O", 16.0),
                ("H", 1.0),
                ("H", 2.0),
                ("H", 2.0),
                ("H", 1.0),
            ],
            &[
                ("N", 14.0),
                ("H", 1.0),
                ("H", 1.0),
                ("H", 1.0),
                ("H", 1.0),
                ("H", 1.0),
            ],
            &[("O", 16.0), ("O", 16.0), ("O", 16.0)],
        ];
        let mut changed = 0;
        for case in 0..40 {
            let atoms = cases[case % cases.len()];
            let elements: Vec<String> = atoms.iter().map(|own| own.0.to_string()).collect();
            let masses: Vec<f64> = atoms.iter().map(|own| own.1).collect();
            let x: Vec<f64> = (0..3 * atoms.len()).map(|_| 3.0 * random.next()).collect();
            let equal = Equal::new(&elements, [&masses, &masses]).unwrap();
            let orders = orders(&equal.kinds, atoms.len());
            // The hop is an image of the minimum with other places of the atoms.
            let order = &orders[(random.next().abs() * orders.len() as f64) as usize];
            let side = random.next().signum();
            let hop: Vec<f64> = (order.iter())
                .flat_map(|a| {
                    let [x, y, z] = point(&x, *a);
                    [y + 1.0, z, side * x].map(|x| x + 0.4 * random.next())
                })
                .collect();
            let apart = |image: &[f64]| {
                rgmin::align_rigid(&mut image.to_vec(), &hop, Some(&masses), [false; 3])
            };
            let nearest = (orders.iter())
                .flat_map(|order| {
                    [1.0, -1.0].map(|side| {
                        let image = order.iter().flat_map(|a| {
                            let [x_, y, z] = point(&x, *a);
                            [side * x_, y, z]
                        });
                        apart(&image.collect::<Vec<f64>>())
                    })
                })
                .fold(f64::INFINITY, f64::min);
            let found = nearest_image(&elements, [&x, &masses], [&hop, &masses]);
            changed += usize::from(found.is_some());
            if let Some(image) = &found {
                // Only the orientation is another one.
                assert!((apart(&image.of(&x)) - apart(&image.laid)).abs() < 1e-5 * nearest);
                let outer: Vec<f64> = x
                    .iter()
                    .flat_map(|a| x.iter().map(move |b| a * b))
                    .collect();
                let own = image.of(&x);
                let expected = own.iter().flat_map(|a| own.iter().map(move |b| a * b));
                let hessian = image.of_hessian(&outer);
                assert!(hessian.into_iter().eq(expected), "{case}");
            }
            let found = apart(found.as_ref().map_or(&x[..], |image| &image.laid[..]));
            assert!(
                (found - nearest).abs() < 1e-5 * nearest,
                "{case}: {found} {nearest}"
            );
        }
        assert!(changed > 20, "{changed}");
    }

    #[test]
    fn a_minimum_with_the_numbers_of_the_hop_stays_as_it_is() {
        let elements = ["N", "H", "H", "H"].map(String::from);
        let masses = [14.0, 1.0, 1.0, 1.0];
        let x = [
            0.0, 0.0, 0.2, 1.8, 0.0, -0.5, -0.9, 1.56, -0.5, -0.9, -1.56, -0.5,
        ];
        let mut hop = x;
        hop[3] += 0.8;
        assert_eq!(
            nearest_image(&elements, [&x, &masses], [&hop, &masses]),
            None
        );
    }

    /// The masses of the hop are those of another isotope that trades places with this one.
    #[test]
    fn an_isotope_keeps_its_place_in_the_minimum() {
        let elements = ["O", "H", "H"].map(String::from);
        let x = [0.0, 0.0, 0.0, 1.8, 0.0, 0.0, -0.5, 2.6, 0.0];
        let (own, masses) = ([16.0, 1.0, 2.0], [16.0, 2.0, 1.0]);
        let hop = [0.0, 0.0, 0.0, 1.9, 0.0, 0.0, -0.5, 2.5, 0.0];
        let found = nearest_image(&elements, [&x, &own], [&hop, &masses])
            .unwrap()
            .laid;
        let bond = |atom: usize| square(point(&found, 0), point(&found, atom)).sqrt();
        assert!((bond(1) - 2.6_f64.hypot(0.5)).abs() < 1e-12, "{}", bond(1));
        assert!((bond(2) - 1.8).abs() < 1e-12, "{}", bond(2));
    }
}
