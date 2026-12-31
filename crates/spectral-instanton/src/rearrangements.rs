//! Rearrangements of the atoms of a structure that leave the structure as it is.
//!
//! Atoms of one element trade places, and the structure may be reflected as well. The masses
//! do not count, so the isotopes of an element are equal here.

use std::collections::HashMap;

use rgsafemath_core::{blue_norm2, exact_dot_f64, exact_sum_f64, ln_certified};

use crate::error::SiError;

/// Largest distance of an atom from the place that a rearrangement gives it, in bohr.
/// Optimized structures are this far from exact.
const SAME_PLACE: f64 = 0.1;
/// The same distance for a minimum, where the energy decides, see [`SAME_WELL`]. A loose
/// optimization leaves a methyl group turned by up to 0.33 bohr.
const NEAR_PLACE: f64 = 0.4;
/// Largest energy of the image of a minimum on the harmonic surface of the minimum where the
/// two are one, in hartree: 1 kcal/mol. A distance cannot tell a soft turn that an optimization
/// has left from bonds of different length. The energy can: symmetric molecules after a loose
/// optimization stay below 0.51 kcal/mol, and the distorted methoxy radical has 1.8.
const SAME_WELL: f64 = 1.6e-3;
/// The same energy from which the minimum can already be one without the symmetry: 0.1 kcal/mol.
/// Structures that meet the default criteria of common programs stay below it.
const DOUBTFUL_WELL: f64 = 1.6e-4;
/// Largest change of the force of a state by a swap that leaves the state as it is, over this
/// force. Noise of 1e-4 hartree/bohr changes a force of 0.05 by 0.01.
const SAME_FORCE: f64 = 0.03;
/// The same change from which on the swap counts as making another state. The smallest one in 132
/// molecules whose states do not have the symmetry was 0.11.
const OTHER_FORCE: f64 = 0.1;
/// The same change from which on it is another state without a doubt. Noise of 1e-3 hartree/bohr
/// can change the force of a symmetric state by this much.
const CERTAINLY_OTHER_FORCE: f64 = 0.3;
/// What a symmetric state can add to this change where the swap moves the structure, in
/// hartree/bohr for the cube of the way in bohr. The Hessians on both ends leave this order. In
/// random symmetric molecules it was at most 22 for 99 % at a way of up to 0.05 bohr.
const STEEPEST: f64 = 20.0;

/// Below this part of the force that leads to the middle between a crossing point and its image,
/// the two are different ones. A crossing point that is a lowest one itself has no such force.
const OTHER_CROSSING: f64 = 0.3;

/// Above this part they are one symmetric crossing point from an optimization that stopped early.
/// A harmonic seam has the whole force then.
const SAME_CROSSING: f64 = 0.7;

/// Error of a force in hartree/bohr below which it does not tell the two apart.
const FORCE_ERROR: f64 = 2e-5;

/// Distance of an image in bohr below which the forces are not asked.
const NO_DISTANCE: f64 = 0.002;

/// Atoms on the places of others, in the mirror image or not.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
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
        let count = geometries.len() / (3 * self.places.len());
        let weights = masses.map(|masses| masses.repeat(count));
        self.apply_weighted(geometries, weights.as_deref())
    }

    /// The same with a weight for each atom of each geometry.
    fn apply_weighted(&self, geometries: &[f64], weights: Option<&[f64]>) -> Vec<f64> {
        let side = if self.reflected { -1.0 } else { 1.0 };
        let mut moved = Vec::with_capacity(geometries.len());
        for x in geometries.chunks_exact(3 * self.places.len()) {
            for place in &self.places {
                let atom = &x[3 * place..3 * place + 3];
                moved.extend([side * atom[0], atom[1], atom[2]]);
            }
        }
        rgmin::align_rigid(&mut moved, geometries, weights, [false; 3]);
        moved
    }

    /// This rearrangement after the reverse of `first`.
    fn after_reverse_of(&self, first: &Self) -> Self {
        let mut places = vec![0; self.places.len()];
        for (own, before) in self.places.iter().zip(&first.places) {
            places[*before] = *own;
        }
        Self {
            places,
            reflected: self.reflected != first.reflected,
        }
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
    rearrangements_within(SAME_PLACE, elements, masses, x)
        .into_iter()
        .map(|(operation, _)| operation)
        .collect()
}

/// The rearrangements that move no atom of `x` by `within` or more, each with the structure that
/// it makes of `x`.
fn rearrangements_within(
    within: f64,
    elements: &[String],
    masses: Option<&[f64]>,
    x: &[f64],
) -> Vec<(Rearrangement, Vec<f64>)> {
    let sides = |places: Vec<usize>| {
        [false, true].map(|reflected| Rearrangement {
            places: places.clone(),
            reflected,
        })
    };
    renumberings(within, elements, x)
        .into_iter()
        .flat_map(sides)
        .map(|found| {
            let image = found.apply(x, masses);
            (found, image)
        })
        .filter(|(_, image)| distance(image, x) < within)
        .collect()
}

/// Energy of an image of the minimum on the harmonic surface of the minimum. `hessian` is row-major.
fn energy_of_image(image: &[f64], minimum: &[f64], hessian: &[f64]) -> f64 {
    let step: Vec<f64> = image.iter().zip(minimum).map(|(a, b)| a - b).collect();
    let rows = hessian.chunks_exact(step.len());
    let force: Vec<f64> = rows.map(|row| exact_dot_f64(row, &step)).collect();
    0.5 * exact_dot_f64(&force, &step)
}

/// The rearrangements that take a minimum to itself, each with the energy of the image.
fn rearrangements_of_well(
    elements: &[String],
    minimum: &[f64],
    hessian: &[f64],
) -> Vec<(Rearrangement, f64)> {
    rearrangements_within(NEAR_PLACE, elements, None, minimum)
        .into_iter()
        .map(|(operation, image)| (operation, energy_of_image(&image, minimum, hessian)))
        .filter(|(_, energy)| *energy < SAME_WELL)
        .collect()
}

/// The rearrangements that count as those of the reactant, see [`equivalent_crossings`]. The energy
/// is infinite for one that keeps only `structure` and not the minimum of its harmonic surface.
fn kept_by_reactant(
    elements: &[String],
    (structure, minimum, hessian): (&[f64], &[f64], &[f64]),
) -> Vec<(Rearrangement, f64)> {
    let mut kept = rearrangements_of_well(elements, minimum, hessian);
    if structure != minimum {
        for (operation, _) in rearrangements_of_well(elements, structure, hessian) {
            if kept.iter().all(|(other, _)| *other != operation) {
                kept.push((operation, f64::INFINITY));
            }
        }
    }
    kept
}

/// Energies between the minima that count as the one of the reactant, in hartree: each of them is
/// linked to its nearest one, so there is one less than there are rearrangements.
///
/// The surface of a molecule does not change when equal atoms swap or in a mirror. A minimum that
/// is not symmetric then has images, which are wells too. An energy is that of one of them on the
/// harmonic surface of the other, the larger one of both ways. It is zero for two that are the
/// same and infinite when it is not known. The energies do not depend on the order of the atoms.
fn links_between(
    kept: &[(Rearrangement, f64)],
    (_, minimum, hessian): (&[f64], &[f64], &[f64]),
) -> Vec<f64> {
    let known = kept.iter().filter(|(_, energy)| energy.is_finite());
    let mut energies: HashMap<Rearrangement, f64> = known.cloned().collect();
    // The surface around an image is that of the minimum with the atoms in the order of the image.
    let mut between = |one: &Rearrangement, other: &Rearrangement| {
        let ways = [other.after_reverse_of(one), one.after_reverse_of(other)];
        if !ways.iter().any(|way| energies.contains_key(way)) {
            return f64::INFINITY;
        }
        let along = ways.map(|way| {
            let own = energies
                .entry(way.clone())
                .or_insert_with(|| energy_of_image(&way.apply(minimum, None), minimum, hessian));
            own.max(0.0)
        });
        along[0].max(along[1])
    };
    let mut links = Vec::new();
    let mut last = 0;
    let mut open: Vec<(usize, f64)> = (1..kept.len()).map(|own| (own, f64::INFINITY)).collect();
    while !open.is_empty() {
        for (own, least) in &mut open {
            *least = least.min(between(&kept[last].0, &kept[*own].0));
        }
        let next = (0..open.len()).min_by(|&a, &b| open[a].1.total_cmp(&open[b].1));
        let (own, energy) = open.swap_remove(next.expect("an open well"));
        links.push(energy);
        last = own;
    }
    links
}

/// Logarithm of the most by which wells with these [links](links_between) have a larger partition
/// function together than one of them.
///
/// The border between two wells that are `e` apart is where the harmonic surface has a quarter of
/// `e`. So a well adds at most `erf(sqrt(beta e) / 2)` of itself to those that are there already,
/// which is exact for two wells with the same vibrations.
fn ln_of_wells(links: &[f64], beta: f64) -> f64 {
    let own = |energy: &f64| libm::erf(0.5 * (beta * energy).sqrt());
    let more: Vec<f64> = links.iter().map(own).collect();
    ln_certified(1.0 + exact_sum_f64(&more))
}

/// Atoms in another order with the same elements and nearly the same distances.
fn renumberings(within: f64, elements: &[String], x: &[f64]) -> Vec<Vec<usize>> {
    let between = |i: usize, j: usize| distance(&x[3 * i..3 * i + 3], &x[3 * j..3 * j + 3]);
    let mut found = vec![Vec::new()];
    for atom in 0..elements.len() {
        let fits = |places: &[usize], place: usize| {
            elements[place] == elements[atom]
                && !places.contains(&place)
                && places.iter().enumerate().all(|(other, &taken)| {
                    (between(place, taken) - between(atom, other)).abs() < 2.0 * within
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
    /// Those of them that the minimum has for certain. See [`Crossings::undecided_minimum`].
    pub certain: usize,
}

/// The crossing points around one minimum.
#[derive(Clone, Debug)]
pub struct Crossings {
    pub kinds: Vec<EquivalentCrossings>,
    /// Distances of the crossing point from the images that count as the same one although each of
    /// them may be another one.
    pub open_images: Vec<f64>,
    /// The ways from the crossing point to the images that are so close to it that the distance
    /// alone would make them the same one, and that count as others.
    pub close_images: Vec<Vec<f64>>,
    /// The ways to all other images that the same well reaches, which are others by the distance
    /// alone. A light atom can still be at both.
    pub far_images: Vec<Vec<f64>>,
    /// The rearrangements of the minimum that lead to [`Self::close_images`].
    pub apart: Vec<Rearrangement>,
    /// Set when the minimum may be one without the symmetry that the count is for: the largest
    /// energy of an image that adds a crossing, on the harmonic surface of the minimum, in
    /// hartree. Infinite when only the structure beside the minimum has the symmetry.
    pub undecided_minimum: Option<f64>,
    /// Energies between the minima behind these crossings, see [`links_between`].
    links: Vec<f64>,
    /// Minima of the same shape that share one of these crossing points, with the one of the
    /// reactant.
    pub wells: usize,
    /// The same when only the certain rearrangements of the minimum are left.
    certain_wells: usize,
    /// The image of the crossing point that adds one of these wells.
    pub shared: Option<SharedImage>,
    /// Distance and way of the crossing point from the nearest image that adds a well, where the
    /// crossing point is so far from it that the two may be different ones.
    pub undecided_sharing: Option<(f64, Vec<f64>)>,
    /// The smallest change of a force, over this force, by a rearrangement that would add a well
    /// and counts as making another state, where an error of the forces can be the reason.
    pub undecided_force: Option<f64>,
}

/// How far a crossing point that several wells share is from having their symmetry.
#[derive(Clone, Debug, Default)]
pub struct SharedImage {
    /// Largest distance of an atom from its place in the farthest image, and the way to it.
    pub away: f64,
    pub step: Vec<f64>,
    /// The largest change of the force of a state over this force, where it is so large that the
    /// wells may be different ones.
    pub other_force: Option<f64>,
}

impl Crossings {
    /// Crossing points of a kind for each well that shares them. The Gaussian around a crossing
    /// point holds what all its wells send there, and only one of them is the reactant.
    pub fn ways(&self, kind: &EquivalentCrossings) -> f64 {
        kind.count as f64 / self.wells as f64
    }

    /// The largest energy between two neighbors of the minima that count as one.
    pub fn largest_link(&self) -> f64 {
        self.links.iter().copied().fold(0.0, f64::max)
    }

    /// Logarithm of the most by which the crossings of all these minima make the rate too large,
    /// when the partition function has only the one of the reactant.
    pub fn ln_of_wells(&self, beta: f64) -> f64 {
        ln_of_wells(&self.links, beta)
    }

    /// The same as [`Self::ways`] for the certain rearrangements of the minimum.
    pub fn certain_ways(&self, kind: &EquivalentCrossings) -> f64 {
        kind.certain as f64 / self.certain_wells as f64
    }
}

/// Minima that the operations of a crossing point make of one, when it is `kept` by some of them.
fn wells<'a>(own: &[Rearrangement], kept: impl Iterator<Item = &'a Rearrangement>) -> usize {
    let kept: Vec<_> = kept.collect();
    let mut found: Vec<&Rearrangement> = Vec::new();
    for operation in own {
        let is_known = |other: &&Rearrangement| {
            let between = operation.after_reverse_of(other);
            kept.iter().any(|same| **same == between)
        };
        if !found.iter().any(is_known) {
            found.push(operation);
        }
    }
    found.len()
}

/// What a crossing point and an image of it close by are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pair {
    One,
    Two,
    /// One in the count, and perhaps two.
    Open,
}

/// The slopes and the row-major Hessians of the reactant and the product at a crossing point.
#[derive(Clone, Copy, Debug)]
pub struct CrossingStates<'a> {
    pub gradients: [&'a [f64]; 2],
    pub hessians: [&'a [f64]; 2],
}

/// The crossing point of a file that the calculation has left for a lower one, and the states in
/// the file. At the lowest crossing of the harmonic surfaces no force leads anywhere, so only the
/// forces of the file tell one crossing from two.
#[derive(Clone, Copy, Debug)]
pub struct FileCrossing<'a> {
    pub crossing: &'a [f64],
    pub states: CrossingStates<'a>,
}

/// What a rearrangement of a structure does to vectors there.
struct Turned<'a> {
    operation: &'a Rearrangement,
    /// The way of each atom to the image of the structure.
    step: Vec<f64>,
    /// The images of the three axes.
    axes: [[f64; 3]; 3],
}

impl<'a> Turned<'a> {
    fn new(operation: &'a Rearrangement, x: &[f64]) -> Self {
        // Copies of the structure one bohr along each axis show how it turns. They have no weight.
        let atoms = operation.places.len();
        let shifted = (0..3).flat_map(|axis| {
            let along = move |(k, value): (usize, &f64)| value + f64::from(k % 3 == axis);
            x.iter().enumerate().map(along)
        });
        let all: Vec<f64> = x.iter().copied().chain(shifted).collect();
        let weights = [vec![1.0; atoms], vec![0.0; 3 * atoms]].concat();
        let image = operation.apply_weighted(&all, Some(&weights));
        let axes = [1, 2, 3].map(|copy| {
            let from = 3 * atoms * copy;
            [0, 1, 2].map(|k| image[from + k] - image[k])
        });
        let step = image.iter().zip(x).map(|(a, b)| a - b).collect();
        Self {
            operation,
            step,
            axes,
        }
    }

    /// A vector of the structure at its image.
    fn there(&self, vector: &[f64]) -> Vec<f64> {
        let turn = |place: &usize| {
            let own = &vector[3 * place..3 * place + 3];
            [0, 1, 2].map(|k| {
                (0..3)
                    .map(|axis| own[axis] * self.axes[axis][k])
                    .sum::<f64>()
            })
        };
        self.operation.places.iter().flat_map(turn).collect()
    }

    /// The vector that [`Self::there`] makes this one of.
    fn back(&self, vector: &[f64]) -> Vec<f64> {
        let mut own = vec![0.0; vector.len()];
        for (atom, place) in vector.chunks_exact(3).zip(&self.operation.places) {
            for (axis, image) in self.axes.iter().enumerate() {
                own[3 * place + axis] = image.iter().zip(atom).map(|(a, b)| a * b).sum();
            }
        }
        own
    }

    /// How far the rearranged slope of the state `from` is from the slope of the state `to` at the
    /// image. The mean of the Hessians at both ends takes the slope of `to` there.
    fn change_of_slope(&self, states: &CrossingStates<'_>, from: usize, to: usize) -> f64 {
        let along = |hessian: &[f64], step: &[f64]| -> Vec<f64> {
            let rows = hessian.chunks_exact(step.len());
            rows.map(|row| exact_dot_f64(row, step)).collect()
        };
        let here = along(states.hessians[to], &self.step);
        let image = self.there(&along(states.hessians[from], &self.back(&self.step)));
        let slope = self.there(states.gradients[from]);
        let left: Vec<f64> = (slope.iter().zip(states.gradients[to]))
            .zip(here.iter().zip(&image))
            .map(|((turned, own), (one, other))| turned - own - 0.5 * (one + other))
            .collect();
        blue_norm2(&left)
    }

    /// Whether the rearrangement counts as one that keeps both states, and the largest change of
    /// the force of a state over this force. `None` when it makes other states without a doubt. It
    /// can also exchange the reactant with the product, as in a transfer between two equal halves.
    fn change_of_states(&self, states: &CrossingStates<'_>) -> Option<(bool, f64)> {
        let kept = [0, 1].map(|state| self.change_of_slope(states, state, state));
        if kept[0] > self.change_of_slope(states, 0, 1) {
            return None;
        }
        let far = self.step.chunks_exact(3).map(blue_norm2);
        let steepest = STEEPEST * far.fold(0.0, f64::max).powi(3);
        let (mut is_same, mut largest) = (true, 0.0_f64);
        for (change, gradient) in kept.into_iter().zip(states.gradients) {
            let force = blue_norm2(gradient);
            if change > CERTAINLY_OTHER_FORCE * force + steepest {
                return None;
            }
            is_same &= change <= OTHER_FORCE * force + steepest;
            if change > 0.0 {
                largest = largest.max(change / force);
            }
        }
        Some((is_same, largest))
    }

    /// The largest distance of an atom from its place in the image.
    fn away(&self) -> f64 {
        let atoms = self.step.chunks_exact(3).map(blue_norm2);
        atoms.fold(0.0, f64::max)
    }

    /// Whether the crossing point and its image are one, from the force along the seam. `away` is
    /// the distance that decides where the force does not, and `masses` has one for each atom.
    fn pair(&self, states: &CrossingStates<'_>, masses: &[f64], away: f64) -> Pair {
        let by_distance = if away < SAME_PLACE {
            Pair::One
        } else {
            Pair::Open
        };
        let [one, two] = states.gradients;
        let apart: Vec<f64> = one.iter().zip(two).map(|(a, b)| a - b).collect();
        let weighted = |slope: &[f64]| -> f64 {
            let parts = slope.iter().zip(&apart).enumerate();
            let parts = parts.map(|(k, (a, b))| a * b / masses[k / 3]);
            exact_sum_f64(&parts.collect::<Vec<_>>())
        };
        let share = weighted(one) / weighted(&apart);
        if self.away() < NO_DISTANCE || !share.is_finite() {
            return by_distance;
        }
        let half: Vec<f64> = self.step.iter().map(|x| 0.5 * x).collect();
        let on_seam = |[a, b]: [f64; 2]| (1.0 - share) * a + share * b;
        let force = -on_seam(states.gradients.map(|slope| exact_dot_f64(slope, &half)));
        let stiffness = on_seam(states.hessians.map(|hessian| {
            let rows = hessian.chunks_exact(half.len());
            let along: Vec<f64> = rows.map(|row| exact_dot_f64(row, &half)).collect();
            exact_dot_f64(&along, &half)
        }));
        if stiffness - force < FORCE_ERROR * blue_norm2(&half) {
            by_distance
        } else if stiffness <= 0.0 || force < OTHER_CROSSING * stiffness {
            Pair::Two
        } else if force > SAME_CROSSING * stiffness {
            Pair::One
        } else {
            Pair::Open
        }
    }
}

/// The crossing points around one minimum that are rearrangements of the one at `crossing`.
///
/// A rearrangement that keeps the minimum takes the crossing point to one that the same well
/// reaches as well. It is another one unless it also keeps the crossing point. Close to it the force
/// along the seam decides, because two crossings can be as close as one is to its image after a
/// loose optimization. Isotopes can sit on different places of it, and those crossing points are
/// listed apart. `well` has the structure
/// of the reactant, the minimum of its harmonic surface and the row-major Hessian. That minimum can
/// be far away along a soft turn, where the surface is not harmonic. So a rearrangement that keeps
/// only the structure counts too, but it is not certain. `states` are those at the crossing point,
/// and `file` has the one that it comes from.
pub fn equivalent_crossings(
    elements: &[String],
    masses: &[f64],
    well: (&[f64], &[f64], &[f64]),
    crossing: &[f64],
    states: CrossingStates<'_>,
    file: Option<FileCrossing<'_>>,
) -> Result<Crossings, SiError> {
    let kept = kept_by_reactant(elements, well);
    let pair = |operation: &Rearrangement| {
        let turned = Turned::new(operation, crossing);
        let away = turned.away();
        let found = match file {
            _ if away >= 2.0 * SAME_PLACE => Pair::Two,
            Some(file) => Turned::new(operation, file.crossing).pair(&file.states, masses, away),
            None => turned.pair(&states, masses, away),
        };
        (found, away, turned.step)
    };
    let is_new = |operation: &Rearrangement, known: &[Rearrangement]| {
        let mut between = known.iter().map(|other| operation.after_reverse_of(other));
        between.all(|between| pair(&between).0 != Pair::One)
    };
    let (mut apart, mut first_apart, mut open) = (Vec::new(), Vec::new(), Vec::new());
    let (mut close_images, mut open_images) = (Vec::new(), Vec::new());
    for (operation, _) in &kept {
        let (found, away, step) = pair(operation);
        if found == Pair::Two && away < 2.0 * SAME_PLACE {
            apart.push(operation.clone());
            if is_new(operation, &first_apart) {
                first_apart.push(operation.clone());
                close_images.push(step);
            }
        } else if found == Pair::Open && is_new(operation, &open) {
            open.push(operation.clone());
            open_images.push(away);
        }
    }
    let mut own = rearrangements(elements, None, crossing);
    own.retain(|operation| !apart.contains(operation));
    let mut images: Vec<(&Rearrangement, f64, usize)> = Vec::new();
    let mut found: Vec<EquivalentCrossings> = Vec::new();
    for (operation, energy) in &kept {
        let known = images
            .iter_mut()
            .find(|(other, ..)| pair(&operation.after_reverse_of(other)).0 != Pair::Two);
        if let Some((_, least, _)) = known {
            *least = least.min(*energy);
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
        let kind = found.iter().position(same).unwrap_or(found.len());
        if kind == found.len() {
            found.push(EquivalentCrossings {
                masses: there,
                count: 0,
                certain: 0,
            });
        }
        found[kind].count += 1;
        images.push((operation, *energy, kind));
    }
    if found.is_empty() {
        return Err(SiError::value("the structures have no atoms"));
    }
    for (_, _, kind) in images
        .iter()
        .filter(|(_, energy, _)| *energy < DOUBTFUL_WELL)
    {
        found[*kind].certain += 1;
    }
    let far = images.iter().map(|(operation, ..)| pair(operation));
    let far = far.filter(|(_, away, _)| *away >= 2.0 * SAME_PLACE);
    let far_images = far.map(|(_, _, step)| step).collect();
    let is_kept = |operation: &Rearrangement| kept.iter().any(|(own, _)| own == operation);
    let mut same: Vec<Rearrangement> = Vec::new();
    let mut shared: Option<SharedImage> = None;
    let mut sharing: Option<(f64, Vec<f64>)> = None;
    let mut unlike: Option<f64> = None;
    for (operation, image) in rearrangements_within(2.0 * SAME_PLACE, elements, None, crossing) {
        if apart.contains(&operation) {
            continue;
        }
        let turned = Turned::new(&operation, crossing);
        let Some((is_same, change)) = turned.change_of_states(&states) else {
            continue;
        };
        let (away, step) = (distance(&image, crossing), turned.step);
        let adds_a_well = !is_kept(&operation);
        if !is_same {
            if adds_a_well {
                unlike = Some(unlike.map_or(change, |least| least.min(change)));
            }
        } else if away < SAME_PLACE {
            if adds_a_well {
                let known = shared.get_or_insert_with(SharedImage::default);
                if change > SAME_FORCE {
                    let most = known.other_force.map_or(change, |most| most.max(change));
                    known.other_force = Some(most);
                }
                if away >= known.away {
                    (known.away, known.step) = (away, step);
                }
            }
            same.push(operation);
        } else if adds_a_well && sharing.as_ref().is_none_or(|(nearest, _)| away < *nearest) {
            sharing = Some((away, step));
        }
    }
    let certain = kept.iter().filter(|(_, energy)| *energy < DOUBTFUL_WELL);
    let energy = images.iter().map(|(_, energy, _)| *energy);
    let energy = energy.fold(0.0, f64::max);
    Ok(Crossings {
        kinds: found,
        open_images,
        close_images,
        far_images,
        undecided_minimum: (energy >= DOUBTFUL_WELL).then_some(energy),
        links: links_between(&kept, well),
        wells: wells(&same, kept.iter().map(|(operation, _)| operation)),
        certain_wells: wells(&same, certain.map(|(operation, _)| operation)),
        shared,
        undecided_sharing: sharing,
        undecided_force: unlike,
        apart,
    })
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

    /// The minimum with one spring for each coordinate.
    fn around(minimum: &[f64], spring: f64, masses: &[f64], crossing: &[f64]) -> Crossings {
        let n = minimum.len();
        let hessian: Vec<f64> = (0..n * n)
            .map(|k| if k % (n + 1) == 0 { spring } else { 0.0 })
            .collect();
        let none = vec![0.0; n];
        let flat = vec![0.0; n * n];
        let states = CrossingStates {
            gradients: [&none; 2],
            hessians: [&flat; 2],
        };
        let well = (minimum, minimum, &hessian[..]);
        equivalent_crossings(&elements(), masses, well, crossing, states, None).unwrap()
    }

    fn all_around(hydrogen: [f64; 3], crossing: &[f64]) -> Crossings {
        let minimum = methoxy([(-0.7, 0.0), (-0.7, 120.0), (-0.7, 240.0)]);
        let masses = [&[12.0, 16.0], &hydrogen[..]].concat();
        around(&minimum, 0.3, &masses, crossing)
    }

    fn crossings(hydrogen: [f64; 3], crossing: &[f64]) -> Vec<(Vec<f64>, usize)> {
        let found = all_around(hydrogen, crossing);
        assert_eq!(found.undecided_minimum, None);
        (found.kinds.into_iter())
            .map(|found| (found.masses[2..].to_vec(), found.count))
            .collect()
    }

    /// Wells of the spring constant one on a circle in a plane, against the integral over the lowest
    /// of them.
    #[test]
    fn wells_on_a_circle_hold_no_more_than_the_sum_of_their_parts() {
        for (count, slack) in [(2, 1e-3), (3, 0.08), (6, 0.4)] {
            for radius in [0.02, 0.2, 0.5, 1.0, 2.0, 4.0] {
                let wells: Vec<[f64; 2]> = (0..count)
                    .map(|k| 2.0 * std::f64::consts::PI * k as f64 / count as f64)
                    .map(|angle| [radius * angle.cos(), radius * angle.sin()])
                    .collect();
                let energy =
                    |[a, b]: [f64; 2], [x, y]: [f64; 2]| 0.5 * ((a - x).powi(2) + (b - y).powi(2));
                let (reach, points) = (radius + 6.0, 1200);
                let place = |k: i32| reach * (2.0 * (f64::from(k) + 0.5) / f64::from(points) - 1.0);
                let lowest = |at| {
                    let all = wells.iter().map(|well| energy(*well, at));
                    all.fold(f64::INFINITY, f64::min)
                };
                let sum: f64 = (0..points)
                    .flat_map(|j| (0..points).map(move |k| (j, k)))
                    .map(|(j, k)| (-lowest([place(j), place(k)])).exp())
                    .sum();
                let part = (2.0 * reach / f64::from(points)).powi(2) / (2.0 * std::f64::consts::PI);
                let known = (sum * part).ln();
                let found = ln_of_wells(&vec![energy(wells[0], wells[1]); count - 1], 1.0);
                let all = format!("{count} wells at {radius}: {found} {known}");
                assert!(found > known - 1e-3 && found < known + slack, "{all}");
                assert!(found <= (count as f64).ln() + 1e-12, "{all}");
            }
        }
        assert_eq!(ln_of_wells(&[f64::INFINITY], 1.0), 2.0_f64.ln());
    }

    /// Triangles of three equal atoms with one spring for each coordinate. Three different sides make
    /// six wells.
    #[test]
    fn the_links_between_wells_do_not_depend_on_the_order_of_the_atoms() {
        let elements = ["O"; 3].map(String::from);
        let mut hessian = vec![0.0; 81];
        hessian.iter_mut().step_by(10).for_each(|own| *own = 0.12);
        let triangle = |[a, b, c]: [f64; 3]| {
            let cosine = (a * a + b * b - c * c) / (2.0 * a * b);
            let sine = (1.0 - cosine * cosine).sqrt();
            vec![0.0, 0.0, 0.0, a, 0.0, 0.0, b * cosine, b * sine, 0.0]
        };
        let energies = |sides: [f64; 3]| {
            let minimum = triangle(sides);
            let well = (&minimum[..], &minimum[..], &hessian[..]);
            let mut energies = links_between(&kept_by_reactant(&elements, well), well);
            // With the mirror image of each, which is the same one.
            assert_eq!(energies.len(), 11);
            energies.sort_by(|a, b| b.total_cmp(a));
            energies
        };
        let (a, b, c) = (3.15, 3.1, 3.12);
        let first = energies([a, b, c]);
        assert!(first[4] > 1e-6 && first[5] < 1e-12, "{first:?}");
        for sides in [[a, c, b], [b, a, c], [b, c, a], [c, a, b], [c, b, a]] {
            for (own, other) in first.iter().zip(energies(sides)) {
                assert!((own - other).abs() < 1e-10, "{own} {other}");
            }
        }
        // Two equal sides leave three wells.
        let isosceles = energies([a, b, b]);
        assert!(isosceles[1] > 1e-6 && isosceles[2] < 1e-12, "{isosceles:?}");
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
        let undecided = |height: f64| {
            let crossing = methoxy([(0.3, 0.0), (-0.9 - height, 150.0), (-0.9 + height, 210.0)]);
            let found = all_around([LIGHT; 3], &crossing);
            (found.open_images, found.kinds[0].count)
        };
        assert_eq!(undecided(0.0), (vec![], 3));
        let (images, count) = undecided(0.08);
        assert!(
            matches!(images[..], [away] if (0.1..0.2).contains(&away)),
            "{images:?}"
        );
        assert_eq!(count, 3);
        assert_eq!(undecided(0.3), (vec![], 6));
    }

    /// The first hydrogen atom of the minimum is higher than the others, so only the mirror
    /// plane through it is left. The same distance can be a soft turn or a stiff bond.
    #[test]
    fn the_energy_of_its_image_decides_whether_a_minimum_is_symmetric() {
        let skew = methoxy([(0.3, 0.0), (-1.4, 130.0), (-0.4, 210.0)]);
        let count = |height: f64, spring: f64| {
            let minimum = methoxy([(-0.7 + height, 0.0), (-0.7, 120.0), (-0.7, 240.0)]);
            let masses = [12.0, 16.0, LIGHT, LIGHT, LIGHT];
            let found = around(&minimum, spring, &masses, &skew);
            let kind = &found.kinds[0];
            ((kind.count, kind.certain), found.undecided_minimum)
        };
        assert_eq!(count(0.001, 0.3), ((6, 6), None));
        assert_eq!(count(0.09, 0.8), ((2, 2), None));
        assert_eq!(count(0.25, 1e-3), ((6, 6), None));
        let (counts, energy) = count(0.03, 0.8);
        assert_eq!(counts, (6, 2));
        assert!((DOUBTFUL_WELL..SAME_WELL).contains(&energy.unwrap()));
    }

    /// Molecules along `z`, each atom with its height, its distance from the axis and its angle.
    fn around_a_line(names: &[&str], line: &[f64], crossing: &[(f64, f64, f64)]) -> usize {
        let elements: Vec<String> = names.iter().map(ToString::to_string).collect();
        let minimum: Vec<f64> = line.iter().flat_map(|height| [0.0, 0.0, *height]).collect();
        let bent: Vec<f64> = (crossing.iter())
            .flat_map(|(height, away, degrees)| {
                let (sin, cos) = degrees.to_radians().sin_cos();
                [away * cos, away * sin, *height]
            })
            .collect();
        let n = minimum.len();
        let hessian: Vec<f64> = (0..n * n)
            .map(|k| if k % (n + 1) == 0 { 0.3 } else { 0.0 })
            .collect();
        let masses = vec![LIGHT; names.len()];
        let well = (&minimum[..], &minimum[..], &hessian[..]);
        let none = vec![0.0; n];
        let flat = vec![0.0; n * n];
        let states = CrossingStates {
            gradients: [&none; 2],
            hessians: [&flat; 2],
        };
        let found = equivalent_crossings(&elements, &masses, well, &bent, states, None).unwrap();
        assert_eq!(found.kinds.len(), 1);
        found.kinds[0].count
    }

    /// A turn about the axis is no other crossing, in contrast to an exchange of two different
    /// bonds and to a mirror image without a mirror plane.
    #[test]
    fn a_linear_minimum_has_one_crossing_for_all_turns_about_its_axis() {
        let hcn = [-2.0, 0.0, 2.2];
        let tilted = [(-1.7, 1.0, 0.0), (0.0, 0.0, 0.0), (2.2, 0.0, 0.0)];
        assert_eq!(around_a_line(&["H", "C", "N"], &hcn, &tilted), 1);

        let co2 = |right: f64| {
            let crossing = [(-2.1, 0.8, 0.0), (0.0, 0.0, 0.0), (right, 0.8, 0.0)];
            around_a_line(&["O", "C", "O"], &[-2.2, 0.0, 2.2], &crossing)
        };
        assert_eq!((co2(2.1), co2(2.9)), (1, 2));

        let acetylene = |degrees: f64| {
            let carbon = [(-1.2, 0.0, 0.0), (1.2, 0.0, 0.0)];
            let hydrogen = [(-2.5, 1.5, 0.0), (2.5, 1.5, degrees)];
            let crossing = [carbon, hydrogen].concat();
            around_a_line(
                &["C", "C", "H", "H"],
                &[-1.15, 1.15, -3.15, 3.15],
                &crossing,
            )
        };
        assert_eq!([0.0, 180.0, 90.0].map(acetylene), [1, 1, 2]);
    }

    /// Crossing points around a well, wells at a crossing point and the distance of an image.
    fn shared(
        names: &[&str],
        minimum: &[f64],
        crossing: &[f64],
        gradients: [&[f64]; 2],
    ) -> (usize, usize, Option<f64>) {
        let elements: Vec<String> = names.iter().map(ToString::to_string).collect();
        let n = minimum.len();
        let hessian: Vec<f64> = (0..n * n)
            .map(|k| if k % (n + 1) == 0 { 0.3 } else { 0.0 })
            .collect();
        let masses = vec![LIGHT; names.len()];
        let well = (minimum, minimum, &hessian[..]);
        let flat = vec![0.0; n * n];
        let states = CrossingStates {
            gradients,
            hessians: [&flat; 2],
        };
        let found = equivalent_crossings(&elements, &masses, well, crossing, states, None).unwrap();
        assert_eq!(found.kinds.len(), 1);
        let kind = &found.kinds[0];
        let ways = kind.count as f64 / found.wells as f64;
        assert_eq!((found.ways(kind), found.certain_ways(kind)), (ways, ways));
        let away = found.undecided_sharing.map(|(away, _)| away);
        (kind.count, found.wells, away)
    }

    /// A-B-A with these two bonds and an angle of 100 degrees.
    fn two_bonds(first: f64, second: f64) -> Vec<f64> {
        let (sin, cos) = 100_f64.to_radians().sin_cos();
        vec![
            first,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            second * cos,
            second * sin,
            0.0,
        ]
    }

    #[test]
    fn two_unequal_bonds_share_the_crossing_where_they_are_equal() {
        let names = ["O", "S", "O"];
        let (well, middle) = (two_bonds(2.4, 3.1), two_bonds(2.8, 2.8));
        let none = [&[0.0; 9][..]; 2];
        assert_eq!(shared(&names, &well, &middle, none), (1, 2, None));
        assert_eq!(shared(&names, &middle, &middle, none), (1, 1, None));
        assert_eq!(shared(&names, &middle, &well, none), (2, 1, None));
        assert_eq!(shared(&names, &well, &well, none), (1, 1, None));

        let (_, wells, away) = shared(&names, &well, &two_bonds(2.7, 2.9), none);
        assert_eq!(wells, 1);
        assert!((0.1..0.2).contains(&away.unwrap()), "{away:?}");
    }

    /// The other well of such a transfer is that of the product.
    #[test]
    fn an_exchange_of_the_two_states_makes_no_second_well() {
        let middle = two_bonds(2.8, 2.8);
        let slope = |first: f64, second: f64| {
            let along = |k: usize, size: f64| (0..3).map(move |axis| (k, axis, size));
            let mut gradient = [0.0; 9];
            for (atom, axis, size) in along(0, first).chain(along(2, second)) {
                gradient[3 * atom + axis] = size * middle[3 * atom + axis] / 2.8;
                gradient[3 + axis] -= gradient[3 * atom + axis];
            }
            gradient
        };
        let well = two_bonds(2.4, 3.1);
        let wells = |reactant: [f64; 9], product: [f64; 9]| {
            shared(&["O", "S", "O"], &well, &middle, [&reactant, &product]).1
        };
        assert_eq!(wells(slope(0.1, -0.1), slope(-0.1, 0.1)), 1);
        assert_eq!(wells(slope(0.1, 0.1), slope(-0.1, -0.1)), 2);
    }

    /// Slope and Hessian of a triangle whose three distances each have a spring and a length.
    fn springs(x: &[f64], springs: [(f64, f64); 3]) -> (Vec<f64>, Vec<f64>) {
        let slope = |x: &[f64]| {
            let mut slope = vec![0.0; 9];
            for ((i, j), (spring, length)) in [(0, 1), (0, 2), (1, 2)].into_iter().zip(springs) {
                let between = distance(&x[3 * i..3 * i + 3], &x[3 * j..3 * j + 3]);
                for axis in 0..3 {
                    let part =
                        spring * (between - length) / between * (x[3 * i + axis] - x[3 * j + axis]);
                    slope[3 * i + axis] += part;
                    slope[3 * j + axis] -= part;
                }
            }
            slope
        };
        let row = |k: usize| {
            let sides = [1e-4, -1e-4].map(|step| {
                let mut moved = x.to_vec();
                moved[k] += step;
                slope(&moved)
            });
            let [up, down] = sides;
            up.into_iter().zip(down).map(|(a, b)| (a - b) / 2e-4)
        };
        (slope(x), (0..9).flat_map(row).collect())
    }

    /// The wells at a crossing point between two such states and what is said about its forces.
    /// The minimum has one short and one long side.
    fn wells_of_triangle(
        crossing: [f64; 2],
        states: [[(f64, f64); 3]; 2],
    ) -> (usize, Option<f64>, Option<f64>) {
        let triangle = |[first, second]: [f64; 2]| {
            let (sin, cos) = 60_f64.to_radians().sin_cos();
            vec![
                0.0,
                0.0,
                0.0,
                first,
                0.0,
                0.0,
                second * cos,
                second * sin,
                0.0,
            ]
        };
        let (minimum, crossing) = (triangle([2.9, 3.4]), triangle(crossing));
        let known = states.map(|own| springs(&crossing, own));
        let mut hessian = vec![0.0; 81];
        hessian.iter_mut().step_by(10).for_each(|own| *own = 0.3);
        let elements = ["O"; 3].map(String::from);
        let well = (&minimum[..], &minimum[..], &hessian[..]);
        let states = CrossingStates {
            gradients: known.each_ref().map(|(slope, _)| &slope[..]),
            hessians: known.each_ref().map(|(_, hessian)| &hessian[..]),
        };
        let found =
            equivalent_crossings(&elements, &[LIGHT; 3], well, &crossing, states, None).unwrap();
        assert_eq!(found.shared.is_some(), found.wells > 1);
        let change = found.shared.and_then(|image| image.other_force);
        (found.wells, change, found.undecided_force)
    }

    /// Two sides that differ by 0.005 or 0.06 bohr, with a force that knows one from the other. The
    /// image of the crossing point is as close as that of a loose optimization.
    #[test]
    fn a_swap_that_changes_the_forces_makes_no_second_well() {
        let third = (0.3, 3.2);
        let product = [(0.3, 3.4), (0.3, 3.4), third];
        for crossing in [[3.2, 3.1953], [3.2, 3.139]] {
            let with = |other: f64| {
                let reactant = [(0.3, 2.97), (0.3, other), third];
                wells_of_triangle(crossing, [reactant, product])
            };
            assert_eq!(with(3.15), (1, None, None), "{crossing:?}");
            // An error of the forces can be the reason, and the row says so.
            let (wells, _, change) = with(3.01);
            assert_eq!(wells, 1, "{crossing:?}");
            let change = change.expect("a doubt");
            assert!(
                (OTHER_FORCE..CERTAINLY_OTHER_FORCE).contains(&change),
                "{change}"
            );
            // One of the two states is enough.
            let equal = [(0.3, 2.97), (0.3, 2.97), third];
            let unequal = [(0.3, 3.4), (0.3, 3.45), third];
            assert_eq!(wells_of_triangle(crossing, [equal, unequal]).0, 1);
        }
    }

    /// The same crossing points between states that are equal in the two sides. The force changes
    /// by up to a third there, and the Hessian says so.
    #[test]
    fn a_loose_crossing_of_symmetric_states_is_shared() {
        let third = (0.3, 3.2);
        let (reactant, product) = ([(0.3, 2.97), (0.3, 2.97)], [(0.3, 3.4), (0.3, 3.4)]);
        let states = [reactant, product].map(|[one, other]| [one, other, third]);
        for crossing in [[3.2, 3.2], [3.2, 3.1953], [3.2, 3.139], [3.2, 3.09]] {
            let found = wells_of_triangle(crossing, states);
            assert_eq!(found, (2, None, None), "{crossing:?}");
        }
        // A difference that noise can make.
        let noisy = [(0.3, 2.97), (0.3, 2.98), third];
        let (wells, change, _) = wells_of_triangle([3.2, 3.2], [noisy, states[1]]);
        let change = change.expect("a doubt");
        assert_eq!(wells, 2);
        assert!((SAME_FORCE..OTHER_FORCE).contains(&change), "{change}");
    }

    /// The number of crossings, of close images and of open images for a triangle whose sides to two
    /// equal atoms differ by so much at the crossing point. `part` is the part of the force to equal
    /// sides that is there: all of it is a symmetric crossing, and none is a lowest one itself.
    fn close_to_equal_sides(difference: f64, part: f64) -> [usize; 3] {
        let triangle = |first: f64, second: f64| {
            let (sin, cos) = 60_f64.to_radians().sin_cos();
            vec![
                0.0,
                0.0,
                0.0,
                first,
                0.0,
                0.0,
                second * cos,
                second * sin,
                0.0,
            ]
        };
        let elements = ["S", "O", "O"].map(String::from);
        let minimum = triangle(3.0, 3.0);
        let crossing = triangle(3.2 + 0.5 * difference, 3.2 - 0.5 * difference);
        let third = (0.3, 3.2);
        let (reactant, of_reactant) = springs(&crossing, [(0.3, 3.0), (0.3, 3.0), third]);
        let (even, of_product) = springs(&crossing, [(0.3, 3.4), (0.3, 3.4), third]);
        let both = even.iter().zip(&reactant);
        let product: Vec<f64> = both.map(|(a, b)| part * a - (1.0 - part) * b).collect();
        let states = CrossingStates {
            gradients: [&reactant, &product],
            hessians: [&of_reactant, &of_product],
        };
        let mut stiff = vec![0.0; 81];
        stiff.iter_mut().step_by(10).for_each(|own| *own = 0.3);
        let well = (&minimum[..], &minimum[..], &stiff[..]);
        let found =
            equivalent_crossings(&elements, &[LIGHT; 3], well, &crossing, states, None).unwrap();
        assert_eq!((found.kinds.len(), found.wells), (1, 1));
        let [close, open] = [found.close_images.len(), found.open_images.len()];
        assert_eq!(found.apart.is_empty(), close == 0);
        [found.kinds[0].count, close, open]
    }

    #[test]
    fn the_force_along_the_seam_tells_two_close_crossings_from_one() {
        for difference in [0.02, 0.1, 0.17] {
            assert_eq!(close_to_equal_sides(difference, 0.9), [1, 0, 0]);
            assert_eq!(close_to_equal_sides(difference, 0.5), [1, 0, 1]);
            assert_eq!(close_to_equal_sides(difference, 0.0), [2, 1, 0]);
        }
        // Noise of the forces is as large as what is missing here, so the distance decides.
        assert_eq!(close_to_equal_sides(1e-4, 0.0), [1, 0, 0]);
        assert_eq!(close_to_equal_sides(0.1, 1.0), [1, 0, 0]);
        assert_eq!(close_to_equal_sides(0.17, 1.0), [1, 0, 1]);
        // Farther away the distance is enough.
        assert_eq!(close_to_equal_sides(0.6, 1.0), [2, 0, 0]);
    }

    #[test]
    fn both_hands_share_a_planar_crossing() {
        let chain = |degrees: f64| {
            let (sin, cos) = degrees.to_radians().sin_cos();
            vec![
                0.4,
                2.0,
                0.0,
                0.0,
                0.0,
                0.0,
                2.8,
                0.0,
                0.0,
                3.2,
                2.0 * cos,
                2.0 * sin,
            ]
        };
        let names = ["F", "O", "S", "Cl"];
        let none = [&[0.0; 12][..]; 2];
        for planar in [0.0, 180.0] {
            let both = [chain(110.0), chain(planar)];
            assert_eq!(shared(&names, &both[0], &both[1], none), (1, 2, None));
            assert_eq!(shared(&names, &both[1], &both[0], none), (2, 1, None));
        }
        assert_eq!(
            shared(&names, &chain(110.0), &chain(70.0), none),
            (1, 1, None)
        );
    }
}
