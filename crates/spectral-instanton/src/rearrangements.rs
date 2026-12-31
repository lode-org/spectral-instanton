//! Rearrangements of the atoms of a structure that leave the structure as it is.
//!
//! Atoms of one element trade places, and the structure may be reflected as well. The masses
//! do not count, so the isotopes of an element are equal here.

use std::cmp::Ordering;
use std::collections::HashMap;

use rgsafemath_core::{blue_norm2, exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};

use crate::dft::AMU_TO_AU;
use crate::error::SiError;
use crate::linalg;

mod beside;
pub use beside::{Along, CountBeside, ImageBeside};

/// Largest distance of an atom from the place that a rearrangement gives it, in bohr.
/// Optimized structures are this far from exact.
const SAME_PLACE: f64 = 0.1;
/// The same distance where the surfaces decide, see [`SAME_WELL`] and [`SAME_CROSSING`]. A loose
/// optimization leaves a methyl group turned by up to 0.33 bohr.
const NEAR_PLACE: f64 = 0.4;
/// Largest change of the force of a state between a crossing point and its image where the two are
/// one, in hartree/bohr. In 24 planar crossing points with the noise of real programs it was at most
/// 1e-4 below 0.1 bohr. Two crossing points 0.02 bohr apart change the force by 1.6e-3 or more when
/// the vibrations tell them apart.
const SAME_CROSSING: f64 = 1.5e-3;
/// Largest change of the Hessian by a rearrangement that takes a minimum to itself, over the
/// Hessian. The second number is for each bohr that the rearrangement moves an atom. In 730 images of
/// twelve symmetric molecules after a loose optimization the change was at most 0.73 of the sum.
const SAME_HESSIAN: [f64; 2] = [0.03, 1.0];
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

/// An image of a minimum on the harmonic surface of the minimum.
#[derive(Clone, Copy, Debug)]
struct Image {
    /// Infinite when it is not known.
    energy: f64,
    /// Frequency of the way to the image. Where this way has several vibrations, each one counts
    /// with its share of the energy, and two wells have at most the levels of this one.
    frequency: f64,
    /// Whether the image has another Hessian, so that it is another well whatever its energy is.
    is_other: bool,
}

impl Image {
    const UNKNOWN: Self = Self {
        energy: f64::INFINITY,
        frequency: 0.0,
        is_other: false,
    };

    /// How far it is to the image, as the order in which wells are joined. A well with the same
    /// Hessian is nearer than each one with another Hessian.
    fn way(&self) -> [f64; 2] {
        let same = if self.is_other {
            f64::INFINITY
        } else {
            self.energy
        };
        [same, self.energy]
    }

    fn compare_way(&self, other: &Self) -> Ordering {
        let [own, others] = [self.way(), other.way()];
        (own[0].total_cmp(&others[0])).then(own[1].total_cmp(&others[1]))
    }

    /// `ln` of the partition function of the two wells over that of one of them.
    ///
    /// The surface is the lower one of both at each place. Its levels in the coordinate between
    /// the wells are those of `omega^2 (|y| - a)^2 / 2`, with the energy `2 omega^2 a^2` of the
    /// image. Every other vibration is the same for one well and for two.
    fn ln_of_both(&self, beta: f64) -> f64 {
        let (height, quantum) = (beta * self.energy, beta * self.frequency);
        // From here on the classical value differs by at most 0.001.
        if quantum < 0.3 || height <= 0.0 || height.is_infinite() {
            return ln_certified(1.0 + libm::erf(0.5 * height.max(0.0).sqrt()));
        }
        let Ok(levels) = levels_of_both(height, quantum) else {
            return f64::INFINITY;
        };
        let lowest = levels.iter().copied().fold(f64::INFINITY, f64::min);
        let terms: Vec<f64> = (levels.iter())
            .map(|level| exp_certified(quantum * (lowest - level)))
            .collect();
        let one = 1.0 - exp_certified(-quantum);
        ln_certified(exact_sum_f64(&terms) * one) + quantum * (0.5 - lowest)
    }
}

/// Levels of `(|y| - a)^2 / 2` in units of `omega`, for an image at `height` and a vibration of
/// `quantum`, both over `k_B T`. The even and the odd ones are in cosines and sines on one side, up
/// to 6.5 thermal widths behind the well and 9 widths of the momentum.
fn levels_of_both(height: f64, quantum: f64) -> Result<Vec<f64>, SiError> {
    let width = (0.5 / (0.5 * quantum).tanh()).sqrt();
    // Farther apart the two wells do not meet.
    let a = (0.5 * height / quantum).sqrt().min(8.0 * width);
    let end = a + 6.5 * width;
    let count = (end * 9.0 * width / std::f64::consts::PI).ceil() as usize;
    let wave = |k: usize| std::f64::consts::PI * k as f64 / end;
    // Integral of the surface times the cosine of each wave.
    let surface: Vec<f64> = (0..=2 * count)
        .map(|k| match k {
            0 => ((end - a).powi(3) + a.powi(3)) / 6.0,
            _ if k % 2 == 0 => end / wave(k).powi(2),
            _ => (2.0 * a - end) / wave(k).powi(2),
        })
        .collect();
    let mut levels = Vec::with_capacity(2 * count);
    for (first, sign) in [(0, 1.0), (1, -1.0)] {
        let size = |k: usize| if k == 0 { 0.5_f64.sqrt() } else { 1.0 };
        let matrix: Vec<f64> = (first..first + count)
            .flat_map(|m| (first..first + count).map(move |n| (m, n)))
            .map(|(m, n)| {
                let both = surface[m.abs_diff(n)] + sign * surface[m + n];
                let kinetic = if m == n { 0.5 * wave(m).powi(2) } else { 0.0 };
                size(m) * size(n) * both / end + kinetic
            })
            .collect();
        levels.extend(linalg::eigvalsh(&matrix, count)?);
    }
    Ok(levels)
}

/// The minimum of a harmonic surface with a row-major Hessian. The masses are in amu.
#[derive(Clone, Copy)]
struct Well<'a> {
    minimum: &'a [f64],
    hessian: &'a [f64],
    masses: &'a [f64],
}

impl Well<'_> {
    fn image(&self, place: &[f64]) -> Image {
        let step: Vec<f64> = (place.iter().zip(self.minimum))
            .map(|(a, b)| a - b)
            .collect();
        let rows = self.hessian.chunks_exact(step.len());
        let force: Vec<f64> = rows.map(|row| exact_dot_f64(row, &step)).collect();
        let energy = 0.5 * exact_dot_f64(&force, &step);
        if energy <= 0.0 {
            return Image {
                energy,
                ..Image::UNKNOWN
            };
        }
        let pushed: Vec<f64> = (force.chunks_exact(3).zip(self.masses))
            .map(|(force, mass)| blue_norm2(force).powi(2) / (mass * AMU_TO_AU))
            .collect();
        Image {
            energy,
            frequency: (0.5 * exact_sum_f64(&pushed) / energy).sqrt(),
            is_other: false,
        }
    }

    /// The rearrangements that leave the minimum near its place, each with the image.
    fn near(&self, elements: &[String]) -> Vec<(Rearrangement, Image)> {
        rearrangements_within(NEAR_PLACE, elements, None, self.minimum)
            .into_iter()
            .map(|(operation, place)| (operation, self.image(&place)))
            .collect()
    }
}

/// The rearrangements that count as those of the reactant, see [`equivalent_crossings`], and those
/// that take it to another well close to it. The energy is not known for one that keeps only
/// `structure` and not the minimum of its harmonic surface.
fn kept_by_reactant(
    elements: &[String],
    structure: &[f64],
    well: &Well<'_>,
) -> [Vec<(Rearrangement, Image)>; 2] {
    let is_kept = |(_, image): &(Rearrangement, Image)| image.energy < SAME_WELL;
    let (mut kept, mut other): (Vec<_>, Vec<_>) =
        well.near(elements).into_iter().partition(is_kept);
    if structure != well.minimum {
        let there = Well {
            minimum: structure,
            ..*well
        };
        for (operation, _) in there.near(elements).into_iter().filter(is_kept) {
            if kept.iter().all(|(own, _)| *own != operation) {
                other.retain(|(own, _)| *own != operation);
                kept.push((operation, Image::UNKNOWN));
            }
        }
    }
    [kept, other]
}

/// The way between each minimum that counts as the one of the reactant and its nearest one, so
/// there is one less than there are rearrangements. The second list has the same for the wells
/// that do not count as it, each with the nearest one of all that are there already.
///
/// The surface of a molecule does not change when equal atoms swap or in a mirror. A minimum that
/// is not symmetric then has images, which are wells too. An energy is that of one of them on the
/// harmonic surface of the other, the larger one of both ways. It is zero for two that are the
/// same and infinite when it is not known. The energies do not depend on the order of the atoms.
/// Two in the first list can be different wells with nearly the same energy. Their Hessians show it,
/// which are those of the `structure`.
fn links_between(
    [kept, other]: &[Vec<(Rearrangement, Image)>; 2],
    structure: &[f64],
    well: &Well<'_>,
) -> [Vec<Image>; 2] {
    let known = kept.iter().filter(|(_, image)| image.energy.is_finite());
    let mut images: HashMap<Rearrangement, Image> = known.cloned().collect();
    // The surface around an image is that of the minimum with the atoms in the order of the image.
    let between = |images: &mut HashMap<_, _>, one: &Rearrangement, other: &Rearrangement| {
        let ways = [other.after_reverse_of(one), one.after_reverse_of(other)];
        if !ways.iter().any(|way| images.contains_key(way)) {
            return Image::UNKNOWN;
        }
        let [there, back]: [Image; 2] = ways.map(|way| {
            *(images.entry(way.clone()))
                .or_insert_with(|| well.image(&way.apply(well.minimum, None)))
        });
        Image {
            energy: there.energy.max(back.energy).max(0.0),
            frequency: there.frequency.max(back.frequency),
            is_other: false,
        }
    };
    let mut same: HashMap<Rearrangement, bool> = HashMap::new();
    let mut is_same = |one: &Rearrangement, other: &Rearrangement| {
        let way = other.after_reverse_of(one);
        *(same.entry(way)).or_insert_with_key(|way| has_same_hessian(way, structure, well.hessian))
    };
    let mut linked = Vec::new();
    let own =
        |wells: &'_ [(Rearrangement, Image)]| wells.iter().map(|(own, _)| own.clone()).collect();
    let mut first = join(&mut linked, own(kept), |a, b| Image {
        is_other: !is_same(a, b),
        ..between(&mut images, a, b)
    });
    // The first well has none before it.
    if !first.is_empty() {
        first.remove(0);
    }
    images.extend(other.iter().cloned());
    let mut second = join(&mut linked, own(other), |a, b| between(&mut images, a, b));
    // Two other wells that count as one have the same way between them as two of the kept ones.
    second.retain(|image| image.energy >= SAME_WELL);
    [first, second]
}

/// Moves each open well to the `linked` ones, always the one with the lowest way next, and gives
/// these ways.
fn join(
    linked: &mut Vec<Rearrangement>,
    open: Vec<Rearrangement>,
    mut between: impl FnMut(&Rearrangement, &Rearrangement) -> Image,
) -> Vec<Image> {
    let nearer = |a: Image, b: Image| if b.compare_way(&a).is_lt() { b } else { a };
    let mut open: Vec<(Rearrangement, Image)> = (open.into_iter())
        .map(|own| {
            let ways = linked.iter().map(|last| between(last, &own));
            let least = ways.fold(Image::UNKNOWN, nearer);
            (own, least)
        })
        .collect();
    let mut links = Vec::with_capacity(open.len());
    while !open.is_empty() {
        let next = (0..open.len())
            .min_by(|&a, &b| open[a].1.compare_way(&open[b].1))
            .expect("an open well");
        let (last, image) = open.swap_remove(next);
        links.push(image);
        for (own, least) in &mut open {
            *least = nearer(*least, between(&last, own));
        }
        linked.push(last);
    }
    links
}

/// Whether the Hessian stays the same in a rearrangement, as far as the distance of the image lets
/// it. The distance is that of the structure and not of the minimum behind it: the Hessian belongs to
/// the structure, and a loose optimization of a symmetric molecule changes both.
fn has_same_hessian(operation: &Rearrangement, structure: &[f64], hessian: &[f64]) -> bool {
    let turned = Turned::new(operation, structure);
    let away = turned.step.chunks_exact(3).map(blue_norm2);
    let [least, for_each_bohr] = SAME_HESSIAN;
    let accepted = least + for_each_bohr * away.fold(0.0, f64::max);
    turned.change_of_hessian(hessian) <= accepted * blue_norm2(hessian)
}

/// Logarithm of the most by which wells with these [links](links_between) have a larger partition
/// function together than one of them. It is exact for two wells with the same vibrations and one
/// coordinate between them. Each further one adds what it would add to a single one. A well with
/// another Hessian adds at least itself.
fn ln_of_wells(links: &[Image], beta: f64) -> f64 {
    let own = |image: &Image| {
        let more = exp_certified(image.ln_of_both(beta)) - 1.0;
        if image.is_other {
            more.max(1.0)
        } else {
            more
        }
    };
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
    /// The others of the `count` that are so close to one of them that the vibrations reach both.
    pub beside: Vec<ImageBeside>,
}

impl EquivalentCrossings {
    /// What each of the crossing points counts in a rate, when the path is on the product for the
    /// share `on_product` of the thermal time.
    pub fn count_beside(&self, beta: f64, on_product: f64, along: Along) -> CountBeside {
        beside::count_beside(&self.beside, beta, on_product, along)
    }
}

/// The crossing points around one minimum.
#[derive(Clone, Debug)]
pub struct Crossings {
    pub kinds: Vec<EquivalentCrossings>,
    /// Set when the minimum may be one without the symmetry that the count is for: the largest
    /// energy of an image that adds a crossing, on the harmonic surface of the minimum, in
    /// hartree. Infinite when only the structure beside the minimum has the symmetry.
    pub undecided_minimum: Option<f64>,
    /// The ways between the minima behind these crossings, and those to other wells near them, see
    /// [`links_between`].
    links: [Vec<Image>; 2],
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

    /// For a test whose surfaces break the symmetry of the equal atoms.
    #[cfg(test)]
    pub(crate) fn forget_other_wells(&mut self) {
        self.links = Default::default();
    }

    /// The largest energy between two neighbors of the minima that count as one. Infinite when one
    /// of them is another well for certain.
    pub fn largest_link(&self) -> f64 {
        let energies = self.links[0].iter().map(|image| image.way()[0]);
        energies.fold(0.0, f64::max)
    }

    /// Logarithm of the most by which the crossings of all these minima make the rate too large,
    /// when the partition function has only the one of the reactant.
    pub fn ln_of_wells(&self, beta: f64) -> f64 {
        ln_of_wells(&self.links[0], beta)
    }

    /// Error of the logarithm of the rate from the wells near the reactant that do not count as
    /// it, with the energy of the one that adds most. The rate takes them as separate, so that two
    /// have twice the partition function of one. They have more with a stiff vibration between
    /// them, which lowers their levels, and less where they run into each other.
    pub fn ln_of_other_wells(&self, beta: f64) -> (f64, f64) {
        let more = self.links[1].iter().map(|image| {
            let more = (image.ln_of_both(beta) - std::f64::consts::LN_2).abs();
            (more, image.energy)
        });
        let all: Vec<(f64, f64)> = more.collect();
        let sum = exact_sum_f64(&all.iter().map(|(more, _)| *more).collect::<Vec<_>>());
        let largest = all.iter().max_by(|(a, _), (b, _)| a.total_cmp(b));
        (sum, largest.map_or(0.0, |(_, energy)| *energy))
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

/// The slopes and the row-major Hessians of the reactant and the product at a crossing point.
#[derive(Clone, Copy, Debug)]
pub struct CrossingStates<'a> {
    pub gradients: [&'a [f64]; 2],
    pub hessians: [&'a [f64]; 2],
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

    /// The largest change of the force of a state between the structure and its image, against the
    /// same state in both.
    fn change_of_forces(&self, states: &CrossingStates<'_>) -> f64 {
        let [reactant, product] = [0, 1].map(|state| self.change_of_slope(states, state, state));
        reactant.max(product)
    }

    /// Size of the difference between a row-major Hessian of the structure and its image.
    fn change_of_hessian(&self, hessian: &[f64]) -> f64 {
        let n = self.step.len();
        let transposed = |matrix: &[f64]| -> Vec<f64> {
            (0..n * n).map(|k| matrix[k % n * n + k / n]).collect()
        };
        let rows = |matrix: &[f64]| -> Vec<f64> {
            (matrix.chunks_exact(n))
                .flat_map(|row| self.there(row))
                .collect()
        };
        let image = transposed(&rows(&transposed(&rows(hessian))));
        let change: Vec<f64> = image.iter().zip(hessian).map(|(a, b)| a - b).collect();
        blue_norm2(&change)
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
}

/// How an image of a crossing point differs from it.
enum OtherPlace {
    Same,
    Beside(ImageBeside),
    Far,
}

impl OtherPlace {
    /// `masses` are those of the atoms of the crossing point.
    fn new(
        operation: &Rearrangement,
        crossing: &[f64],
        masses: &[f64],
        states: &CrossingStates<'_>,
    ) -> Self {
        let away = distance(&operation.apply(crossing, None), crossing);
        if away >= NEAR_PLACE {
            return Self::Far;
        }
        if Turned::new(operation, crossing).change_of_forces(states) < SAME_CROSSING {
            return Self::Same;
        }
        let image = ImageBeside::new(operation, away, crossing, masses, states);
        image.map_or(Self::Same, Self::Beside)
    }
}

/// The crossing points around one minimum that are rearrangements of the one at `crossing`.
///
/// A rearrangement that keeps the minimum takes the crossing point to one that the same well
/// reaches as well. It is another one unless it also keeps the crossing point. Isotopes can sit
/// on different places of it, and those crossing points are listed apart. `well` has the structure
/// of the reactant, the minimum of its harmonic surface and the row-major Hessian. That minimum can
/// be far away along a soft turn, where the surface is not harmonic. So a rearrangement that keeps
/// only the structure counts too, but it is not certain. `states` are those at the crossing point.
pub fn equivalent_crossings(
    elements: &[String],
    masses: &[f64],
    well: (&[f64], &[f64], &[f64]),
    crossing: &[f64],
    states: CrossingStates<'_>,
) -> Result<Crossings, SiError> {
    let own = rearrangements(elements, None, crossing);
    let mut images: Vec<(&Rearrangement, f64, usize)> = Vec::new();
    let mut found: Vec<EquivalentCrossings> = Vec::new();
    let (structure, minimum, hessian) = well;
    let well = Well {
        minimum,
        hessian,
        masses,
    };
    let near = kept_by_reactant(elements, structure, &well);
    let kept: Vec<(&Rearrangement, f64)> = (near[0].iter())
        .map(|(operation, image)| (operation, image.energy))
        .collect();
    for (operation, energy) in &kept {
        let known = images.iter_mut().find(|(other, _, kind)| {
            let between = operation.after_reverse_of(other);
            let place = OtherPlace::new(&between, crossing, &found[*kind].masses, &states);
            matches!(place, OtherPlace::Same)
        });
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
                beside: Vec::new(),
            });
        }
        found[kind].count += 1;
        images.push((operation, *energy, kind));
    }
    for (kind, own) in found.iter_mut().enumerate() {
        let first = images.iter().find(|(_, _, other)| *other == kind);
        let Some((first, ..)) = first else { continue };
        let others = images.iter().filter(|(other, ..)| other != first);
        let places = others.map(|(other, ..)| {
            let between = other.after_reverse_of(first);
            OtherPlace::new(&between, crossing, &own.masses, &states)
        });
        let beside = places.filter_map(|place| match place {
            OtherPlace::Beside(image) => Some(image),
            _ => None,
        });
        own.beside = beside.collect();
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
    let is_kept = |operation: &Rearrangement| kept.iter().any(|(own, _)| *own == operation);
    let mut same: Vec<Rearrangement> = Vec::new();
    let mut shared: Option<SharedImage> = None;
    let mut sharing: Option<(f64, Vec<f64>)> = None;
    let mut unlike: Option<f64> = None;
    for (operation, image) in rearrangements_within(2.0 * SAME_PLACE, elements, None, crossing) {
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
        undecided_minimum: (energy >= DOUBTFUL_WELL).then_some(energy),
        links: links_between(&near, structure, &well),
        wells: wells(&same, kept.iter().map(|(operation, _)| *operation)),
        certain_wells: wells(&same, certain.map(|(operation, _)| *operation)),
        shared,
        undecided_sharing: sharing,
        undecided_force: unlike,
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
        equivalent_crossings(&elements(), masses, well, crossing, states).unwrap()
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
                let link = Image {
                    energy: energy(wells[0], wells[1]),
                    ..Image::UNKNOWN
                };
                let found = ln_of_wells(&vec![link; count - 1], 1.0);
                let all = format!("{count} wells at {radius}: {found} {known}");
                assert!(found > known - 1e-3 && found < known + slack, "{all}");
                assert!(found <= (count as f64).ln() + 1e-12, "{all}");
            }
        }
        assert_eq!(ln_of_wells(&[Image::UNKNOWN], 1.0), 2.0_f64.ln());
    }

    /// The place is symmetric, but one hydrogen atom is on another spring than the two others.
    #[test]
    fn a_well_with_another_hessian_counts_whole() {
        let minimum = methoxy([(-0.7, 0.0), (-0.7, 120.0), (-0.7, 240.0)]);
        let elements = elements();
        let found = |spring: f64| {
            let springs = [0.3, 0.3, spring, 0.3, 0.3];
            let mut hessian = vec![0.0; 15 * 15];
            for k in 0..15 {
                hessian[16 * k] = springs[k / 3];
            }
            let well = Well {
                minimum: &minimum,
                hessian: &hessian,
                masses: &[12.0, 16.0, LIGHT, LIGHT, LIGHT],
            };
            let kept = kept_by_reactant(&elements, &minimum, &well);
            let [links, _] = links_between(&kept, &minimum, &well);
            assert_eq!(links.len(), 5);
            ln_of_wells(&links, 1000.0)
        };
        // Three wells, each with a mirror image that is the same.
        assert!((found(0.4) - 3.0_f64.ln()).abs() < 1e-6);
        assert!(found(0.301) < 1e-6);

        // Stiff wells have more than one each.
        let stiff = Image {
            energy: 3.0,
            frequency: 20.0,
            is_other: false,
        };
        let other = Image {
            is_other: true,
            ..stiff
        };
        assert_eq!(ln_of_wells(&[other], 1.0), ln_of_wells(&[stiff], 1.0));
    }

    /// The other values are from second differences on 6001 points.
    #[test]
    fn two_stiff_wells_have_the_levels_of_another_program() {
        for (quantum, height, expected) in [
            (0.5, 1.0, 0.4223),
            (1.0, 0.5, 0.3356),
            (3.0, 3.0, 0.7304),
            (8.0, 0.05, 0.2420),
            (8.0, 0.5, 0.6956),
            (8.0, 15.0, 1.5809),
            (20.0, 3.0, 2.4786),
            (60.0, 15.0, 8.9308),
        ] {
            let image = Image {
                energy: height,
                frequency: quantum,
                is_other: false,
            };
            let found = image.ln_of_both(1.0);
            assert!(
                (found - expected).abs() < 5e-4,
                "{quantum} {height} {found}"
            );
        }
        // The classical value takes over without a step, and far wells are two.
        let at = |quantum: f64, height: f64| {
            let image = Image {
                energy: height,
                frequency: quantum,
                is_other: false,
            };
            image.ln_of_both(1.0)
        };
        assert!((at(0.299_999, 1.0) - at(0.300_001, 1.0)).abs() < 1.2e-3);
        assert!((at(2.0, 1e4) - 2.0_f64.ln()).abs() < 1e-3);
        assert!(at(4000.0, 1e-3).is_finite());
    }

    /// Two wells in two coordinates, with a stiff and a soft vibration on the way between them. The
    /// other values are from the levels on a grid in both coordinates.
    #[test]
    fn a_way_with_two_vibrations_has_no_more_than_the_levels_of_its_frequency() {
        for (share, expected) in [(0.1, 0.484), (0.5, 0.697), (0.9, 0.880)] {
            // Quanta of one and eight, and an image one `k_B T` higher.
            let quanta = [1.0_f64, 8.0];
            let minimum = [0.0; 3];
            let mut place = [0.0; 3];
            let mut hessian = [0.0; 9];
            for (axis, (part, quantum)) in [1.0 - share, share].into_iter().zip(quanta).enumerate()
            {
                place[axis] = (2.0_f64 * part).sqrt() / quantum;
                hessian[4 * axis] = quantum * quantum;
            }
            let well = Well {
                minimum: &minimum,
                hessian: &hessian,
                masses: &[1.0 / AMU_TO_AU],
            };
            let image = well.image(&place);
            assert!((image.energy - 1.0).abs() < 1e-12);
            let found = image.ln_of_both(1.0);
            assert!(
                found > expected && found < expected + 0.07,
                "{share} {found}"
            );
        }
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
            let well = Well {
                minimum: &minimum,
                hessian: &hessian,
                masses: &[LIGHT; 3],
            };
            let [links, _] = links_between(
                &kept_by_reactant(&elements, &minimum, &well),
                &minimum,
                &well,
            );
            let mut energies: Vec<f64> = links.iter().map(|image| image.energy).collect();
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
    fn an_image_with_the_same_forces_is_the_same_crossing() {
        let count = |height: f64| {
            let crossing = methoxy([(0.3, 0.0), (-0.9 - height, 150.0), (-0.9 + height, 210.0)]);
            let found = all_around([LIGHT; 3], &crossing);
            found.kinds[0].count
        };
        assert_eq!([0.0, 0.08, 0.3].map(count), [3, 3, 6]);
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

    /// One hydrogen atom is higher than the two others, so there are two more wells, each with a
    /// mirror image that is the same. Together they have more than twice the partition function of
    /// one when the way between them is stiff, and less when it is soft.
    #[test]
    fn a_well_that_does_not_count_as_the_minimum_has_an_error() {
        let minimum = methoxy([(-0.6, 0.0), (-0.7, 120.0), (-0.7, 240.0)]);
        let masses = [12.0, 16.0, LIGHT, LIGHT, LIGHT];
        let found = around(&minimum, 0.3, &masses, &minimum);
        assert_eq!(found.links[1].len(), 2);
        let image = found.links[1][0];
        assert!(image.energy > SAME_WELL && image.energy < 2.0 * SAME_WELL);
        // The springs hold each atom at its place, so a turn of the molecule moves the heavy ones too.
        let ratio = image.frequency / (0.3 / AMU_TO_AU).sqrt();
        assert!(ratio > 0.8 && ratio < 1.0, "{ratio}");
        let (error, energy) = found.ln_of_other_wells(12.0 / image.frequency);
        assert!(error > 1.0, "{error}");
        assert!((energy / image.energy - 1.0).abs() < 1e-9);
        let same = found.ln_of_wells(12.0 / image.frequency);
        assert!(same < 1e-5, "{same}");

        // Heavy atoms at a high temperature are classical.
        let found = around(&minimum, 0.3, &[1e6; 5], &minimum);
        let (error, _) = found.ln_of_other_wells(1.0 / image.energy);
        let known = 2.0 * (2.0 / (1.0 + libm::erf(0.5))).ln();
        assert!((error - known).abs() < 1e-3, "{error} {known}");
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
        let found = equivalent_crossings(&elements, &masses, well, &bent, states).unwrap();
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
        let found = equivalent_crossings(&elements, &masses, well, crossing, states).unwrap();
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
        let found = equivalent_crossings(&elements, &[LIGHT; 3], well, &crossing, states).unwrap();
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
