//! One Hessian for each geometry that the fluctuation determinant asks about.
//!
//! The sector determinant propagates two blocks of columns over several grids
//! in imaginary time, and multiplies the Hessian by every column at every time.
//! The grids are multiples of one coarse grid and share many of their times,
//! and both blocks visit all of them. [`NodeHessians`] measures the Hessian the
//! first time a geometry is met and answers every later product from it. For a
//! molecule the rigid motions are known from the gradient
//! ([`invariant_hessian`]), so a Hessian takes `d − 6` products and one
//! gradient.
//!
//! Nothing is interpolated: each answer is the surface's own Hessian at that
//! geometry, up to the rounding of the sum.
//!
//! The noise of a stored Hessian is the same wherever it is read. Grids that
//! share it agree with each other and not with the exact surface, so their
//! gaps do not show it. The course of the Hessians along the orbit does, which
//! is smooth without noise ([`noise_in`]). [`Pes::independent_product`]
//! answers from the same Hessians with other noise of that size, and the
//! determinant prices what this changes.
//!
//! The error of a difference step is as smooth as the Hessians, so their course
//! does not show it either. After [`Pes::measure_again`] the independent
//! products come from Hessians that the surface measured in its second way.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::RangeInclusive;

use rgsafemath_core::dot2;

use crate::carried::{invariant_hessian, rigid_basis, rigid_columns, NodalCurvature};
use crate::error::SiError;
use crate::pes::{
    dense_hessian, whole_hessian, BernsteinOrbit, DirectionalProduct, Pes, PesDeriv, Phase,
};
use crate::rigid::RigidSymmetry;

/// Two times that are equal in exact arithmetic give geometries that differ in
/// their last bits. Below this part of the largest coordinate they are one.
///
/// The end of a cold orbit creeps towards the minimum in steps that are not
/// much longer, and the soft eigenvalue of the determinant needs their
/// Hessians apart: with 2^-49 the proton model at 44 K is 6e-6 off.
const SAME_PLACE: f64 = 2.0 * f64::EPSILON;

/// Two times on an orbit that are closer than this part of its half period are
/// one. The legs of the determinant meet at a time that each computes from its
/// own end, and the two geometries there can be further apart than
/// [`SAME_PLACE`]. The nodes of different grids are far further apart.
const SAME_TIME: f64 = 1.0e-13;

/// Points closer than this part of their mean distance count as one when the
/// noise is read. The points of one table are further apart. Those of a table
/// that is matched at a corner stand beside those of the table before it, and the
/// error of an engine can be the same at both.
const PAIR: f64 = 0.1;

/// Largest part of the stiffest curvature of the saddle that a rigid motion may
/// have beside what the gradient says, in a molecule that turns freely.
const RIGID_MISFIT: f64 = 1.0e-4;

fn rounding_of(x: &[f64]) -> f64 {
    SAME_PLACE * x.iter().fold(0.0_f64, |most, value| most.max(value.abs()))
}

fn same_place(a: &[f64], b: &[f64], apart: f64) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() <= apart)
}

/// Whether the Hessian at `x` gives a rigid motion what the gradient there says
/// ([`rigid_columns`]). It takes one product. A surface with an outer field,
/// or one that is no molecule at all, fails this. `stiffest` is the largest
/// mass-weighted curvature of the saddle.
pub(crate) fn rigid_motions_are_free<P: Pes>(
    surface: &mut P,
    masses: &[f64],
    x: &[f64],
    gradient: &[f64],
    stiffest: f64,
) -> Result<bool, SiError> {
    let d = x.len();
    let mut motion = vec![0.0; d];
    let mut image = vec![0.0; d];
    let weights = [1.0, -0.8, 0.6, 0.5, 0.7, -0.9];
    for ((column, turned), weight) in rigid_columns(x, gradient)?.iter().zip(weights) {
        for i in 0..d {
            motion[i] += weight * column[i];
            image[i] += weight * turned[i];
        }
    }
    let product = surface.product(x, &motion)?;
    if product.len() != d {
        return Err(SiError::value("directional product length"));
    }
    let (mut misfit, mut length) = (0.0, 0.0);
    for i in 0..d {
        misfit += (product[i] - image[i]).powi(2) / masses[i];
        length += motion[i] * motion[i] * masses[i];
    }
    Ok(misfit.sqrt() <= RIGID_MISFIT * stiffest * length.sqrt())
}

/// A number that sorts in a map as `f64::total_cmp` does.
#[derive(Clone, Copy)]
struct Sorted(f64);

impl Ord for Sorted {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl PartialOrd for Sorted {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Sorted {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Sorted {}

/// The numbers from `from` to `to`. A map refuses an interval with its ends
/// the wrong way round, which numbers that are not finite can give.
fn between(from: f64, to: f64) -> RangeInclusive<Sorted> {
    if from <= to {
        Sorted(from)..=Sorted(to)
    } else {
        Sorted(from)..=Sorted(from)
    }
}

/// Geometries in the order they came, and where to find one again. A path just
/// below the crossover has ten thousand of them and more.
#[derive(Default)]
struct Places {
    places: Vec<Vec<f64>>,
    /// Their indices by [`Places::mark`].
    by_mark: BTreeMap<Sorted, Vec<usize>>,
}

impl Places {
    /// A sum of the coordinates with weights between a half and one. No two
    /// weights are equal, so it moves along a path on which the plain sum
    /// stays.
    fn mark(x: &[f64]) -> f64 {
        let weights = (1..=x.len()).map(|i| 0.5 + 0.5 * (GOLDEN * i as f64).fract());
        x.iter().zip(weights).map(|(x, weight)| x * weight).sum()
    }

    /// Index of the first place that is `x`.
    fn find(&self, x: &[f64]) -> Option<usize> {
        let apart = rounding_of(x);
        // The difference in each coordinate, and the rounding of both sums.
        let (mark, n) = (Self::mark(x), x.len() as f64);
        let off = 2.0 * n * (n + 1.0) * apart;
        (self.by_mark.range(between(mark - off, mark + off)))
            .flat_map(|(_, indices)| indices)
            .copied()
            .filter(|index| same_place(&self.places[*index], x, apart))
            .min()
    }

    fn push(&mut self, place: Vec<f64>) {
        let (mark, index) = (Sorted(Self::mark(&place)), self.len());
        self.by_mark.entry(mark).or_default().push(index);
        self.places.push(place);
    }

    fn len(&self) -> usize {
        self.places.len()
    }
}

/// The golden ratio without its one.
const GOLDEN: f64 = 0.618_033_988_749_894_8;

/// Hessians by the geometry that they were measured at.
#[derive(Default)]
struct Known {
    at: Places,
    hessians: Vec<Vec<f64>>,
    last: usize,
}

impl Known {
    fn find(&self, x: &[f64]) -> Option<usize> {
        let apart = rounding_of(x);
        // Products come column by column, and the next time follows the last.
        [self.last, self.last + 1]
            .into_iter()
            .find(|index| {
                (self.at.places.get(*index)).is_some_and(|place| same_place(place, x, apart))
            })
            .or_else(|| self.at.find(x))
    }

    fn push(&mut self, place: Vec<f64>, hessian: Vec<f64>) {
        self.at.push(place);
        self.hessians.push(hessian);
    }

    /// `H v` with the Hessian of `index`.
    fn times(&mut self, index: usize, v: &[f64]) -> Vec<f64> {
        self.last = index;
        let rows = self.hessians[index].chunks_exact(v.len());
        rows.map(|row| dot2(row, v)).collect()
    }
}

/// Below this part of the largest entry, what a Hessian keeps of its products
/// is their rounding.
pub(crate) const EXACT: f64 = 64.0 * f64::EPSILON;

/// Standard deviations of a difference of even noise beyond which the noise is
/// uneven. A difference of even noise is beyond it once in 30000 times. One more
/// Hessian is then measured, which does no harm.
const UNEVEN: f64 = 4.0;

/// Highest order of the divided differences in [`Differences`].
const DIFFERENCES: usize = 16;

/// How much larger the noise may be on every second point and still be
/// noise. Without noise it is the course of the Hessians, which half of the
/// points resolve much worse.
const HALF_COURSE: f64 = 3.0;

/// How much smaller the noise has to be beside the corners of a course for them
/// to be corners.
const BESIDE_CORNERS: f64 = 3.0;

/// How much less a course with jumps of its derivatives leaves of the Hessians
/// around a corner than one without, for the place to be a corner.
const SHAPE_OF_A_CORNER: f64 = 10.0;

/// Points on each side of a corner and the degree of the smooth course through
/// them. A wide window is for a course that the points resolve well, and a narrow
/// one keeps other corners out.
const WINDOWS: [(usize, usize); 5] = [(7, 6), (9, 9), (11, 13), (10, 7), (13, 9)];

/// The same for a course on each side of the corner.
const SIDES: [(usize, usize); 3] = [(8, 5), (10, 7), (13, 9)];

/// How much less jumps at a corner leave of the Hessians around it than one
/// wrong Hessian does, for the corner to be none.
const NO_WRONG_POINT: f64 = 5.0;

/// Points by which the place of a corner may be off before its shape is known.
const NEAR: usize = 6;

/// Derivatives of the Hessians that jump at a corner, from the first.
const JUMPS: i32 = 3;

/// With fewer points that no parameter takes a fit explains noise as well, so it
/// has to be [`FAR_BEYOND_NOISE`] times better than one course.
const LEAST_FREE: usize = 4;

/// More than the noise of one engine differs along an orbit, less than a corner
/// of exact Hessians stands out.
const FAR_BEYOND_NOISE: f64 = 1e3;

/// Places tried between the two points of a corner.
const TIMES: usize = 9;

/// Where both sides of a corner fit so many times better than one course across
/// it, they may leave more than the noise beside it: the rest of a fit is not
/// all noise, and noise never fits so well.
const CLEAR_CORNER: f64 = 100.0;

/// How far the largest difference across a corner stands out from the largest one
/// beside it where the noise is not even.
const ABOVE_UNEVEN_NOISE: f64 = 1000.0;

/// How much larger than the median the largest difference of even noise may be.
const EVEN: f64 = 10.0;

/// Most corners that are looked for.
const MOST_CORNERS: usize = 2;

/// More than the rounding of a sum of positive numbers, as a part of it.
const SUM_ROUNDING: f64 = 1e-9;

/// Places that may be a corner or the worst of the noise.
const WORST_PLACES: usize = 6;

/// The mean square without a place that is no worse than the rest, in that with
/// it.
const LITTLE_LESS: f64 = 0.9;

/// A course with as many points shows a corner. In a shorter one the least of
/// the noise passes for what is beside a corner.
pub(crate) const POINTS_FOR_CORNERS: usize = 3 * DIFFERENCES;

/// Noise in the products behind stored Hessians.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Noise {
    pub(crate) size: f64,
    /// Whether the course of the Hessians may be all there is.
    pub(crate) open: bool,
}

/// The divided differences of a course of Hessians, from which its noise is
/// read.
///
/// The orbit turns at `0` and at `half` and runs back as it came, so the course
/// goes on beyond both as its mirror image. Divided differences of order `k`
/// with weights of length one fall with `k` for a smooth course. Those of
/// independent noise keep its variance, so every order gives an estimate and the
/// smallest one has the least of the smooth course in it (Moré and Wild, SIAM J.
/// Sci. Comput. 33, 1292 (2011), for equal steps). Symmetric noise shows here
/// too, and an engine may have made its Hessians symmetric.
struct Differences {
    half: f64,
    /// By order from one: the first and the last time of each difference, and
    /// its sum of squares over the Hessian.
    orders: Vec<Vec<(f64, f64, f64)>>,
}

impl Differences {
    fn new(course: &[(f64, &[f64])], half: f64) -> Self {
        let highest = DIFFERENCES.min(course.len().saturating_sub(1));
        let points = beyond_the_turns(course, half, highest);
        let squares = |order: usize| {
            (points.windows(order + 1))
                .map(|window| (window[0].0, window[order].0, squared_difference(window)))
                .collect()
        };
        Self {
            half,
            orders: (1..=highest).map(squares).collect(),
        }
    }

    /// Whether `(first, last)` reaches over one of `corners` or a mirror image.
    fn crosses(&self, first: f64, last: f64, corners: &[(f64, f64)]) -> bool {
        corners
            .iter()
            .any(|corner| (self.images(*corner).iter()).any(|(a, b)| first < *b && last > *a))
    }

    /// `(a, b)` and its mirror images beyond both turns.
    fn images(&self, (a, b): (f64, f64)) -> [(f64, f64); 3] {
        let end = 2.0 * self.half;
        [(a, b), (-b, -a), (end - b, end - a)]
    }

    /// The least mean square over the orders, without the differences across
    /// `corners`. An order that loses more than half of them does not count.
    fn least(&self, corners: &[(f64, f64)]) -> f64 {
        self.best_order(corners).0
    }

    /// [`Self::least`] and the order that has it.
    fn best_order(&self, corners: &[(f64, f64)]) -> (f64, usize) {
        let (mut least, mut best) = (f64::INFINITY, 0);
        for (at, order) in self.orders.iter().enumerate() {
            let (mut squares, mut count) = (0.0, 0);
            for (first, last, square) in order {
                if !self.crosses(*first, *last, corners) {
                    squares += square;
                    count += 1;
                }
            }
            if 2 * count >= order.len() && count > 0 {
                let mean = squares / count as f64;
                if mean < least {
                    (least, best) = (mean, at);
                }
            }
        }
        (least, best)
    }

    /// The piece of `pieces` without which [`Self::least`] is smallest beside
    /// `corners`, and what it is then. Of equal ones it is the first.
    ///
    /// Just below the crossover the determinant takes ten thousand points and
    /// more, so not every piece can have a sum over all differences of its own.
    /// Sums over blocks leave only the pieces that may be the one.
    fn least_without_one(
        &self,
        pieces: &[(f64, f64)],
        corners: &[(f64, f64)],
    ) -> Option<(f64, usize)> {
        let mut about = vec![f64::INFINITY; pieces.len()];
        for order in &self.orders {
            let blocks = Blocks::new(order.iter().map(|(first, last, square)| {
                (!self.crosses(*first, *last, corners)).then_some(*square)
            }));
            for (about, piece) in about.iter_mut().zip(pieces) {
                let mut across = self.images(*piece).map(|(a, b)| {
                    let from = order.partition_point(|(_, last, _)| *last <= a);
                    (from, order.partition_point(|(first, ..)| *first < b))
                });
                across.sort_unstable();
                let (mut squares, mut count, mut at) = (0.0, 0, 0);
                for (from, to) in across.into_iter().chain([(order.len(), order.len())]) {
                    if at < from {
                        let (sum, some) = blocks.sum(at, from);
                        squares += sum;
                        count += some;
                    }
                    at = at.max(to);
                }
                if 2 * count >= order.len() && count > 0 {
                    *about = about.min(squares / count as f64);
                }
            }
        }
        let limit = about.iter().copied().fold(f64::INFINITY, f64::min) * (1.0 + SUM_ROUNDING);
        (0..pieces.len())
            .filter(|at| about[*at] <= limit)
            .map(|at| (self.least(&[corners, &[pieces[at]]].concat()), at))
            .min_by(|a, b| a.0.total_cmp(&b.0))
    }

    /// Whether `corners` are more than the worst places of noise that is not even.
    ///
    /// The answers of an engine that iterates to a tolerance are much worse on some
    /// pieces of an orbit than on the rest. Without the worst of them the noise is
    /// smaller too, but what is left is as uneven as before. A difference across a
    /// `known` jump says nothing about them.
    fn stand_out(&self, corners: &[(f64, f64)], known: &[(f64, f64)]) -> bool {
        (self.orders.iter())
            .filter_map(|order| {
                let (mut across, mut beside) = (0.0_f64, Vec::new());
                for (first, last, square) in order {
                    if self.crosses(*first, *last, known) {
                        continue;
                    }
                    if self.crosses(*first, *last, corners) {
                        across = across.max(*square);
                    } else {
                        beside.push(*square);
                    }
                }
                beside.sort_by(f64::total_cmp);
                let most = *beside.last()?;
                let mean = beside.iter().sum::<f64>() / beside.len() as f64;
                let even = most <= EVEN * EVEN * beside[beside.len() / 2];
                let above = across > ABOVE_UNEVEN_NOISE * ABOVE_UNEVEN_NOISE * most;
                (2 * beside.len() >= order.len()).then_some((mean, even || above))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .is_some_and(|(_, stands_out)| stands_out)
    }
}

/// Sums over blocks of values, for the sum over any range of them. No sum is
/// taken from another, so a small rest keeps its digits beside large values.
struct Blocks {
    /// `sums[i]` is over the blocks `2i` and `2i + 1`, the values are the second
    /// half.
    sums: Vec<(f64, usize)>,
}

impl Blocks {
    fn new(values: impl ExactSizeIterator<Item = Option<f64>>) -> Self {
        let n = values.len();
        let mut sums = vec![(0.0, 0); n];
        sums.extend(values.map(|value| value.map_or((0.0, 0), |value| (value, 1))));
        for i in (1..n).rev() {
            sums[i] = (
                sums[2 * i].0 + sums[2 * i + 1].0,
                sums[2 * i].1 + sums[2 * i + 1].1,
            );
        }
        Self { sums }
    }

    /// Sum and number of the values from `from` up to `to`.
    fn sum(&self, from: usize, to: usize) -> (f64, usize) {
        let n = self.sums.len() / 2;
        let (mut from, mut to) = (from + n, to + n);
        let (mut sum, mut count) = (0.0, 0);
        while from < to {
            if from % 2 == 1 {
                sum += self.sums[from].0;
                count += self.sums[from].1;
                from += 1;
            }
            if to % 2 == 1 {
                to -= 1;
                sum += self.sums[to].0;
                count += self.sums[to].1;
            }
            from /= 2;
            to /= 2;
        }
        (sum, count)
    }
}

/// `course` and its next `count` points as the orbit runs back.
fn beyond_the_turns<'h>(
    course: &[(f64, &'h [f64])],
    half: f64,
    count: usize,
) -> Vec<(f64, &'h [f64])> {
    let mut points = course.to_vec();
    if course.first().is_some_and(|(time, _)| *time == 0.0) {
        points.extend(course[1..=count].iter().map(|(time, h)| (-time, *h)));
    }
    if course.last().is_some_and(|(time, _)| *time == half) {
        let before = &course[course.len() - 1 - count..course.len() - 1];
        points.extend(before.iter().map(|(time, h)| (2.0 * half - time, *h)));
    }
    points.sort_by(|a, b| a.0.total_cmp(&b.0));
    points
}

/// Sum of the squares of the divided difference over the whole `window`, with
/// weights of length one.
fn squared_difference(window: &[(f64, &[f64])]) -> f64 {
    let weights = difference_weights(window);
    (0..window[0].1.len())
        .map(|ab| {
            let difference: f64 = window
                .iter()
                .zip(&weights)
                .map(|((_, h), w)| h[ab] * w)
                .sum();
            difference * difference
        })
        .sum()
}

/// The weights of the divided difference over the whole `window`, of length one.
fn difference_weights(window: &[(f64, &[f64])]) -> Vec<f64> {
    let length = window[window.len() - 1].0 - window[0].0;
    let mut weights: Vec<f64> = (window.iter().enumerate())
        .map(|(i, (time, _))| {
            let others = window.iter().enumerate().filter(|(j, _)| *j != i);
            let apart = others.map(|(_, (other, _))| 4.0 * (time - other) / length);
            1.0 / apart.product::<f64>()
        })
        .collect();
    let norm = weights.iter().map(|w| w * w).sum::<f64>().sqrt();
    weights.iter_mut().for_each(|weight| *weight /= norm);
    weights
}

/// The places between two points of `course` where it has corners beside those
/// in `known`, if that is what `differences` show in place of noise.
///
/// A surface with an odd power of an absolute value has corners. Its Hessians
/// are exact there, and every grid steps over a corner in its own way, so the
/// gaps between the grids show what it does. Noise is everywhere and a corner is
/// at one place: without the differences across it the rest is much smaller.
///
/// So it is without the worst pieces of an engine that stops at a tolerance and
/// is much less exact on some of an orbit. Each of the worst places is therefore
/// judged by itself, without the differences across the others.
fn corners_in(
    course: &[(f64, &[f64])],
    differences: &Differences,
    known: &[(f64, f64)],
    exact: f64,
) -> Option<Vec<(f64, f64)>> {
    let pieces: Vec<(f64, f64)> = course.windows(2).map(|p| (p[0].0, p[1].0)).collect();
    let mut worst: Vec<usize> = Vec::new();
    let mut without = known.to_vec();
    let mut least = differences.least(known);
    while worst.len() < WORST_PLACES && least > exact {
        let (beside, at) = differences.least_without_one(&pieces, &without)?;
        if beside > LITTLE_LESS * least {
            break;
        }
        worst.push(at);
        without.push(pieces[at]);
        least = beside;
    }
    let mut corners: Vec<usize> = Vec::new();
    for &at in &worst {
        if corners.len() == MOST_CORNERS || corners.iter().any(|near| near.abs_diff(at) <= NEAR) {
            continue;
        }
        let others = worst.iter().filter(|other| other.abs_diff(at) > NEAR);
        let others: Vec<(f64, f64)> = known
            .iter()
            .copied()
            .chain(others.map(|n| pieces[*n]))
            .collect();
        // Without the differences at all the other places few may be left that
        // cross this one.
        let near = |others| corner_near(course, differences, (&pieces, at), [others, known], exact);
        corners.extend(near(&others).or_else(|| near(known)));
    }
    (!corners.is_empty()).then(|| corners.into_iter().map(|at| pieces[at]).collect())
}

/// The piece of `pieces` at `at` or next to it that has a corner, without what
/// is at the `others`. The first of these are `known` to be jumps or corners.
///
/// What is left beside a corner is even, or the corner stands far above it
/// ([`Differences::stand_out`]), and a corner needs its shape: jumps of the first
/// derivatives explain what a smooth course leaves of the Hessians around it.
/// They explain no noise, however much worse it is there than elsewhere. Beside
/// noise the least of the differences leaves the place open by a few points, so
/// the shape is looked for at the nearest ones.
///
/// A wrong Hessian is at one place too, and the grids may share it, so it stays
/// noise. Without its own point the rest is as good as beside it, and a corner
/// is still there. Noise can hide most of a corner in the differences, so then
/// jumps have to explain the points around it much better than another value of
/// any one of them does.
fn corner_near(
    course: &[(f64, &[f64])],
    differences: &Differences,
    (pieces, at): (&[(f64, f64)], usize),
    [others, known]: [&[(f64, f64)]; 2],
    exact: f64,
) -> Option<usize> {
    let far = BESIDE_CORNERS * BESIDE_CORNERS;
    let half = differences.half;
    let everywhere = differences.least(others);
    let beside = |at: usize| differences.least(&[others, &[pieces[at]]].concat());
    if far * beside(at) >= everywhere || !differences.stand_out(&[pieces[at]], others) {
        return None;
    }
    let points = around_the_turns(course, half)?;
    let mut near: Vec<usize> = (0..pieces.len())
        .filter(|other| other.abs_diff(at) <= NEAR)
        .filter(|other| !differences.crosses(pieces[*other].0, pieces[*other].1, known))
        .collect();
    near.sort_by_key(|other| other.abs_diff(at));
    // The worst of even noise is among the others too. It is no corner, and jumps
    // there leave a window too few points.
    let beside_which = [others, known];
    let around = |at: usize, others: usize, sizes| {
        let others = [beside_which[others], known];
        Window::around(&points, half, pieces[at], others, sizes)
    };
    let shaped = near.iter().copied().find(|&at| {
        let noise = beside(at).max(exact);
        let has_the_shape = |others: usize| {
            around(at, others, &WINDOWS).any(|window| window.jumps_explain())
                && around(at, others, &SIDES).any(|window| window.sides_explain(noise))
        };
        (0..beside_which.len()).any(has_the_shape)
    })?;
    let quiet = beside(shaped);
    if far * quiet >= everywhere {
        return None;
    }
    let left = without_a_wrong_one(course, differences, others, at)?;
    if left > far * quiet.max(exact) {
        return Some(shaped);
    }
    let explained = far * left.min(quiet).max(exact);
    let jumps_are_better = |at: usize, others: usize| {
        let left: Vec<(f64, f64)> = around(at, others, &WINDOWS)
            .filter_map(|window| Some((window.left_by_jumps()?.0, window.left_by_wrong_points(1)?)))
            .collect();
        left.iter().all(|(_, wrong)| *wrong > explained)
            && left.iter().any(|(jumps, wrong)| {
                *jumps < explained && *wrong > NO_WRONG_POINT * NO_WRONG_POINT * jumps
            })
    };
    near.into_iter()
        .find(|&at| (0..beside_which.len()).any(|others| jumps_are_better(at, others)))
}

/// The least of `differences` beside `others` without the one point that costs
/// the most, near piece `at` or anywhere.
fn without_a_wrong_one(
    course: &[(f64, &[f64])],
    differences: &Differences,
    others: &[(f64, f64)],
    at: usize,
) -> Option<f64> {
    const POINTS: usize = 5;
    let windows: Vec<(f64, usize)> = (course.windows(POINTS).enumerate())
        .filter(|(_, window)| !differences.crosses(window[0].0, window[POINTS - 1].0, others))
        .map(|(first, window)| (squared_difference(window), first))
        .collect();
    let near = at.saturating_sub(NEAR + POINTS / 2)..=at + NEAR + 1;
    let nearest = windows.iter().filter(|(_, first)| near.contains(first));
    let worst = |a: &&(f64, usize), b: &&(f64, usize)| a.0.total_cmp(&b.0);
    let wrong: BTreeSet<usize> = [windows.iter().max_by(worst), nearest.max_by(worst)]
        .into_iter()
        .flatten()
        .flat_map(|(_, first)| *first..first + POINTS)
        .collect();
    (wrong.into_iter())
        .map(|wrong| {
            let rest = course.iter().enumerate().filter(|(n, _)| *n != wrong);
            let rest: Vec<_> = rest.map(|(_, point)| *point).collect();
            Differences::new(&rest, differences.half).least(others)
        })
        .min_by(f64::total_cmp)
}

/// `course` and as many points beyond its turns as a window takes.
fn around_the_turns<'h>(course: &[(f64, &'h [f64])], half: f64) -> Option<Vec<(f64, &'h [f64])>> {
    let most = (WINDOWS.iter().chain(&SIDES))
        .map(|(side, _)| *side)
        .max()?;
    (course.len() > most).then(|| beyond_the_turns(course, half, most))
}

/// The Hessians around a corner.
struct Window<'c> {
    points: &'c [(f64, &'c [f64])],
    degree: usize,
    /// Between which times the corner is, and one more of them or of their images,
    /// each with the lowest derivative that jumps there.
    corners: Vec<((f64, f64), i32)>,
    /// Orthonormal polynomials up to `degree`.
    smooth: Vec<Vec<f64>>,
    /// What they leave of each entry.
    rest: Vec<Vec<f64>>,
}

impl<'c> Window<'c> {
    /// The windows of `sizes` around a corner in `place`, beside `others`. The
    /// Hessians themselves may jump at those of them that are `known`.
    fn around<'a>(
        points: &'c [(f64, &'c [f64])],
        half: f64,
        place: (f64, f64),
        [others, known]: [&[(f64, f64)]; 2],
        sizes: &'a [(usize, usize)],
    ) -> impl Iterator<Item = Self> + use<'a, 'c> {
        let images: Vec<((f64, f64), i32)> = (others.iter().chain([&place]))
            .flat_map(|other| {
                let (a, b) = *other;
                let lowest = i32::from(!known.contains(other));
                [(a, b), (-b, -a), (2.0 * half - b, 2.0 * half - a)].map(|image| (image, lowest))
            })
            .collect();
        let after = points.partition_point(|(time, _)| *time < place.1);
        sizes.iter().filter_map(move |(side, degree)| {
            let window = points.get(after.checked_sub(*side)?..after + side)?;
            Self::new(window, *degree, &place, &images)
        })
    }

    /// `None` with more than one of `images` beside `corner`.
    fn new(
        points: &'c [(f64, &'c [f64])],
        degree: usize,
        corner: &(f64, f64),
        images: &[((f64, f64), i32)],
    ) -> Option<Self> {
        let (first, last) = (points.first()?.0, points.last()?.0);
        let mut corners = vec![(*corner, 1)];
        corners.extend(
            (images.iter())
                .filter(|(other, _)| other != corner && other.0 < last && other.1 > first)
                .copied(),
        );
        if corners.len() > 2 {
            return None;
        }
        let mut window = Self {
            points,
            degree,
            corners,
            smooth: Vec::new(),
            rest: Vec::new(),
        };
        for k in 0..=degree {
            let polynomial = window.column(|time| window.polynomial(k, time));
            add_direction(&mut window.smooth, polynomial);
        }
        window.rest = (0..points[0].1.len())
            .map(|ab| {
                let mut entry: Vec<f64> = points.iter().map(|(_, h)| h[ab]).collect();
                project_out(&window.smooth, &mut entry);
                entry
            })
            .collect();
        Some(window)
    }

    fn column(&self, of: impl Fn(f64) -> f64) -> Vec<f64> {
        self.points.iter().map(|(time, _)| of(*time)).collect()
    }

    /// From -1 to 1 along the window.
    fn along(&self, time: f64) -> f64 {
        let (first, last) = (self.points[0].0, self.points[self.points.len() - 1].0);
        (2.0 * (time - first) / (last - first) - 1.0).clamp(-1.0, 1.0)
    }

    fn polynomial(&self, k: usize, time: f64) -> f64 {
        (k as f64 * self.along(time).acos()).cos()
    }

    /// Mean square that the polynomials and `more` leave for each point that no
    /// parameter takes, and how many these are.
    fn left(&self, more: impl IntoIterator<Item = Vec<f64>>) -> Option<(f64, usize)> {
        let mut basis = self.smooth.clone();
        for direction in more {
            add_direction(&mut basis, direction);
        }
        let free = self.points.len().checked_sub(basis.len())?;
        let squares: f64 = (self.rest.iter())
            .map(|entry| {
                let mut entry = entry.clone();
                project_out(&basis[self.smooth.len()..], &mut entry);
                entry.iter().map(|r| r * r).sum::<f64>()
            })
            .sum();
        (free > 0).then(|| (squares / free as f64, free))
    }

    /// Jumps of the first derivatives between the two times of a corner.
    fn jumps(&self, ((a, b), lowest): ((f64, f64), i32), at: usize) -> Vec<Vec<f64>> {
        let corner = self.along(a + (b - a) * at as f64 / (TIMES - 1) as f64);
        let beyond = |power: i32| {
            self.column(|time| match self.along(time) - corner {
                beyond if beyond > 0.0 => beyond.powi(power),
                _ => 0.0,
            })
        };
        (lowest..=JUMPS).map(beyond).collect()
    }

    /// The jumps at each place of the other corner. One set of none without it.
    fn jumps_of_the_other(&self) -> Vec<Vec<Vec<f64>>> {
        match self.corners.get(1) {
            Some(other) => (0..TIMES).map(|at| self.jumps(*other, at)).collect(),
            None => vec![Vec::new()],
        }
    }

    /// What is left without the corner, and with values of their own for the `count`
    /// neighbours that cost the most.
    fn left_by_wrong_points(&self, count: usize) -> Option<f64> {
        let alone = |i: usize| -> Vec<f64> {
            let points = 0..self.points.len();
            points.map(|j| f64::from(u8::from(i == j))).collect()
        };
        let mut least: Option<f64> = None;
        for other in self.jumps_of_the_other() {
            for first in 0..=self.points.len().checked_sub(count)? {
                let wrong = (first..first + count).map(alone);
                let left = self.left(other.iter().cloned().chain(wrong))?.0;
                least = Some(least.map_or(left, |least| least.min(left)));
            }
        }
        least
    }

    /// What jumps of the first derivatives leave at the best place. The places are
    /// chosen too, so without more points than that a fit says nothing.
    fn left_by_jumps(&self) -> Option<(f64, usize)> {
        let other = self.jumps_of_the_other();
        (0..TIMES)
            .map(|at| self.jumps(self.corners[0], at))
            .flat_map(|here| {
                (other.iter())
                    .filter_map(|other| self.left(here.iter().chain(other).cloned()))
                    .collect::<Vec<_>>()
            })
            .filter(|(_, free)| *free > self.corners.len())
            .min_by(|a, b| a.0.total_cmp(&b.0))
    }

    /// Whether jumps of the first derivatives leave [`SHAPE_OF_A_CORNER`] times
    /// less than the course does without them. Jumps at the other corner alone
    /// may explain all there is, so they are in both. Two wrong neighbours look
    /// like a corner between them, but values of their own then leave far less.
    fn jumps_explain(&self) -> bool {
        let alone = (self.jumps_of_the_other().into_iter())
            .filter_map(|other| self.left(other))
            .map(|(left, _)| left)
            .min_by(f64::total_cmp);
        match (alone, self.left_by_jumps()) {
            (Some(alone), Some((least, free))) => {
                let better = if free < LEAST_FREE {
                    FAR_BEYOND_NOISE
                } else {
                    SHAPE_OF_A_CORNER
                };
                better * better * least < alone
                    && (self.left_by_wrong_points(2))
                        .is_none_or(|wrong| least <= BESIDE_CORNERS * BESIDE_CORNERS * wrong)
            }
            _ => false,
        }
    }

    /// Points between the two corners. A few that are wrong would pass for a course
    /// of their own.
    fn points_to_the_other(&self) -> usize {
        let Some(other) = self.corners.get(1) else {
            return usize::MAX;
        };
        let ((other, _), (corner, _)) = (other, self.corners[0]);
        let (first, last) = if other.0 < corner.0 {
            (other.1, corner.0)
        } else {
            (corner.1, other.0)
        };
        let between = |(time, _): &&(f64, &[f64])| first <= *time && *time <= last;
        self.points.iter().filter(between).count()
    }

    /// Whether a course of its own on each side of the corner leaves no more than
    /// `noise`, or [`CLEAR_CORNER`] times less than the course does without it.
    fn sides_explain(&self, noise: f64) -> bool {
        if self.points_to_the_other() < self.degree + 2 {
            return false;
        }
        let beyond = |((a, b), _): &((f64, f64), i32)| {
            let middle = 0.5 * (a + b);
            (0..=self.degree)
                .map(|k| {
                    self.column(|time| {
                        if time > middle {
                            self.polynomial(k, time)
                        } else {
                            0.0
                        }
                    })
                })
                .collect::<Vec<_>>()
        };
        let other: Vec<_> = self.corners[1..].iter().flat_map(beyond).collect();
        let both = other.iter().cloned().chain(beyond(&self.corners[0]));
        match (self.left(other.iter().cloned()), self.left(both)) {
            (Some((alone, _)), Some((least, free))) => {
                let few = free < LEAST_FREE;
                let better = if few { FAR_BEYOND_NOISE } else { CLEAR_CORNER };
                (!few && least < BESIDE_CORNERS * BESIDE_CORNERS * noise)
                    || better * better * least < alone
            }
            _ => false,
        }
    }
}

/// `vector` without its parts along the orthonormal `basis`.
fn project_out(basis: &[Vec<f64>], vector: &mut [f64]) {
    for direction in basis.iter().chain(basis) {
        let along: f64 = direction.iter().zip(&*vector).map(|(q, v)| q * v).sum();
        for (v, q) in vector.iter_mut().zip(direction) {
            *v -= along * q;
        }
    }
}

/// Adds what is new in `vector` to the orthonormal `basis`.
fn add_direction(basis: &mut Vec<Vec<f64>>, mut vector: Vec<f64>) {
    let length = |v: &[f64]| v.iter().map(|v| v * v).sum::<f64>().sqrt();
    let whole = length(&vector);
    project_out(basis, &mut vector);
    let new = length(&vector);
    if new > 1e-10 * whole {
        vector.iter_mut().for_each(|v| *v /= new);
        basis.push(vector);
    }
}

/// `course` without the second one of two points that nearly coincide, unless one
/// of the `known` places is between them.
fn without_pairs<'h>(
    course: &[(f64, &'h [f64])],
    known: &[(f64, f64)],
    half: f64,
) -> Vec<(f64, &'h [f64])> {
    let apart = PAIR * half / course.len() as f64;
    let mut kept = course.to_vec();
    kept.dedup_by(|(next, _), (last, _)| {
        let between = known.iter().any(|(a, b)| *last < *b && *next > *a);
        *next - *last < apart && !between
    });
    kept
}

/// The noise in `course`, Hessians in `d` coordinates by their time on the
/// orbit. `None` where the Hessians are exact. No difference is taken across the
/// `known` places of a jump or a corner.
///
/// Of two points that nearly coincide only the first is used ([`PAIR`]).
///
/// Its size `σ` is that of one component of a product along a unit vector. The
/// Hessian is the symmetric part of `products` of them along orthonormal
/// directions, and the sum of its squares then has `σ² products (d + 1)/2`.
pub(crate) fn noise_in(
    course: &[(f64, &[f64])],
    known: &[(f64, f64)],
    half: f64,
    d: usize,
    products: usize,
) -> Option<Noise> {
    let course = &without_pairs(course, known, half)[..];
    let entries = course.iter().flat_map(|(_, h)| h.iter());
    let largest = entries.fold(0.0_f64, |most, h| most.max(h.abs()));
    let of_products = 0.5 * (products * (d + 1)) as f64;
    let exact = (EXACT * largest).powi(2) * of_products;
    let differences = Differences::new(course, half);
    let everywhere = differences.least(known);
    if !everywhere.is_finite() || everywhere <= exact {
        return None;
    }
    let corners = corners_in(course, &differences, known, exact);
    let short = course.len() < POINTS_FOR_CORNERS;
    let maybe_corners = short && corners.is_some();
    let found = corners.filter(|_| !short).unwrap_or_default();
    let corners = [known, &found].concat();
    let square = differences.least(&corners);
    if square <= exact {
        return None;
    }
    let mut every_second: Vec<(f64, &[f64])> = course.iter().copied().step_by(2).collect();
    if course.len() % 2 == 0 {
        every_second.extend(course.last());
    }
    let of_half = Differences::new(&every_second, half).least(&corners);
    Some(Noise {
        size: (square / of_products).sqrt(),
        open: maybe_corners || !(of_half.sqrt() <= HALF_COURSE * square.sqrt()),
    })
}

/// The size of the noise at each time of `course`, from the difference that gives
/// it the most weight, in the order that [`noise_in`] takes the mean of. The other
/// arguments are those of [`noise_in`]. With them the largest size that even
/// noise shows. `None` where no size is above that.
///
/// The square of a difference of even noise has the distribution of `χ²/f` with
/// `f = products (d + 1)/2` times its mean. The noise is uneven where a
/// difference is larger than [`UNEVEN`] standard deviations allow, by the formula
/// of Wilson and Hilferty.
fn uneven_noise(
    course: &[(f64, &[f64])],
    known: &[(f64, f64)],
    half: f64,
    d: usize,
    products: usize,
) -> Option<(Vec<f64>, f64)> {
    let thin = &without_pairs(course, known, half)[..];
    let entries = thin.iter().flat_map(|(_, h)| h.iter());
    let largest = entries.fold(0.0_f64, |most, h| most.max(h.abs()));
    let of_products = 0.5 * (products * (d + 1)) as f64;
    let exact = (EXACT * largest).powi(2) * of_products;
    let differences = Differences::new(thin, half);
    let found = if thin.len() < POINTS_FOR_CORNERS {
        Vec::new()
    } else {
        corners_in(thin, &differences, known, exact).unwrap_or_default()
    };
    let corners = [known, &found].concat();
    let (mean, best) = differences.best_order(&corners);
    if !mean.is_finite() || mean <= exact {
        return None;
    }
    let variance = 2.0 / (9.0 * of_products);
    let even = mean * (1.0 - variance + UNEVEN * variance.sqrt()).powi(3);
    let points = beyond_the_turns(thin, half, differences.orders.len());
    let mut heaviest = vec![(0.0, mean); points.len()];
    for (at, (first, last, square)) in differences.orders[best].iter().enumerate() {
        if differences.crosses(*first, *last, &corners) {
            continue;
        }
        let window = at..=at + best + 1;
        let weights = difference_weights(&points[window.clone()]);
        for (heaviest, weight) in heaviest[window].iter_mut().zip(weights) {
            if weight.abs() > heaviest.0 {
                *heaviest = (weight.abs(), *square);
            }
        }
    }
    let size = |square: f64| (square / of_products).sqrt();
    // A point of a pair that was left out follows the other one of it.
    let sizes: Vec<f64> = (course.iter())
        .map(|(time, _)| {
            let after = points.partition_point(|(other, _)| other <= time);
            size(heaviest[after.saturating_sub(1)].1)
        })
        .collect();
    (sizes.iter().any(|at| *at > size(even))).then_some((sizes, size(even)))
}

/// The points of `course` around each of its corners. None in a course too short
/// to tell a corner from noise.
pub(crate) fn corners_of(course: &[(f64, &[f64])], half: f64, d: usize) -> Vec<(f64, f64)> {
    if course.len() < POINTS_FOR_CORNERS {
        return Vec::new();
    }
    let entries = course.iter().flat_map(|(_, h)| h.iter());
    let largest = entries.fold(0.0_f64, |most, h| most.max(h.abs()));
    let exact = (EXACT * largest).powi(2) * 0.5 * (d * (d + 1)) as f64;
    corners_in(course, &Differences::new(course, half), &[], exact).unwrap_or_default()
}

/// The known Hessians with other noise, as far as they were asked for.
#[derive(Default)]
struct Redrawn {
    draw: u64,
    hessians: Vec<Option<Vec<f64>>>,
}

/// The noise at a Hessian where it is not the same everywhere.
#[derive(Clone, Copy)]
enum Local {
    /// As [`Noise::size`], here.
    Size(f64),
    /// What the second measurement changes.
    Change,
}

/// A surface whose products are those of its second way.
struct SecondWay<'p, P: ?Sized>(&'p mut P);

impl<P: Pes + ?Sized> Pes for SecondWay<'_, P> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.0.evaluate(xs, n_geom, n_dof, deriv)
    }

    fn try_evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<PesDeriv, SiError> {
        self.0.try_evaluate(xs, n_geom, n_dof, deriv)
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        self.0
            .independent_product(x, v)?
            .ok_or_else(|| SiError::runtime("the surface returned no independent Hessian product"))
    }

    fn expect_products(&mut self, pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>) -> bool {
        self.0.expect_independent_products(pairs)
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }
}

/// `size` with a sign that `state` gives.
pub(crate) fn random_sign(state: &mut u64, size: f64) -> f64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut bits = *state;
    bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    if (bits ^ (bits >> 31)) & 1 == 0 {
        size
    } else {
        -size
    }
}

/// `hessian` at `x` plus noise as a measurement with products of noise `size`
/// leaves it. A `molecule` has none along its rigid motions.
pub(crate) fn with_noise(
    hessian: &[f64],
    x: &[f64],
    molecule: bool,
    size: f64,
    mut state: u64,
) -> Result<Vec<f64>, SiError> {
    let d = x.len();
    let mut noise: Vec<f64> = (0..d * d).map(|_| random_sign(&mut state, size)).collect();
    if molecule {
        for q in rigid_basis(x, &vec![0.0; d])? {
            for row in noise.chunks_exact_mut(d) {
                let along = dot2(row, &q.0);
                for (value, q) in row.iter_mut().zip(&q.0) {
                    *value -= along * q;
                }
            }
        }
    }
    Ok((0..d * d)
        .map(|ab| hessian[ab] + 0.5 * (noise[ab] + noise[(ab % d) * d + ab / d]))
        .collect())
}

pub(crate) struct NodeHessians<'p, P: ?Sized> {
    pub(crate) surface: &'p mut P,
    molecule: bool,
    active: bool,
    generation: u64,
    known: Known,
    /// Times of all grids so far, each with the index of its Hessian.
    course: Vec<(f64, usize)>,
    /// The half period that they are in.
    half: f64,
    /// Times on both sides of each jump of the Hessians.
    jumps: Vec<(f64, f64)>,
    /// Whether the surface makes whole Hessians.
    whole: bool,
    /// Noise of the products along `course`.
    noise: Option<Noise>,
    redrawn: Redrawn,
    /// The noise by the index of the Hessian after [`Pes::measure_noisy_points`].
    local: BTreeMap<usize, Local>,
    /// The known Hessians from the second way of the surface, as far as they
    /// were asked for.
    again: Vec<Option<Vec<f64>>>,
    /// Whether [`Pes::independent_product`] reads them, and not `redrawn`.
    measured_again: bool,
    /// Gradients that the measurements took.
    pub(crate) gradients: u64,
    /// Products that the surface answered.
    pub(crate) products: u64,
}

impl<'p, P: Pes + ?Sized> NodeHessians<'p, P> {
    /// With `active` false every call goes to the surface.
    pub(crate) fn new(surface: &'p mut P, molecule: bool, active: bool) -> Self {
        Self {
            generation: surface.generation(),
            surface,
            molecule,
            active,
            known: Known::default(),
            course: Vec::new(),
            half: 0.0,
            jumps: Vec::new(),
            whole: false,
            noise: None,
            redrawn: Redrawn::default(),
            local: BTreeMap::new(),
            again: Vec::new(),
            measured_again: false,
            gradients: 0,
            products: 0,
        }
    }

    /// Whether the products of `surface` are worth keeping. A surface that
    /// answers them without a call has nothing to save, and one with linear
    /// products has a store in the determinant itself. The nodes of the orbit
    /// are measured for the search, so their Hessians have to hold for the
    /// determinant too.
    pub(crate) fn pays(surface: &P) -> bool {
        !surface.linear_product()
            && !surface.curvature_without_surface_calls()
            && !surface.curvature_depends_on_phase()
    }

    /// Whether [`invariant_hessian`] is meant for a system on `surface`. That it
    /// holds is for [`rigid_motions_are_free`] to say.
    pub(crate) fn turns_freely(surface: &P, molecule: bool) -> bool {
        molecule && !surface.periodic() && surface.spatial_dimension().is_none_or(|n| n == 3)
    }

    /// Takes over Hessians that were measured at the nodes of the orbit.
    pub(crate) fn know(&mut self, measured: &NodalCurvature, path: &[f64], masses: &[f64]) {
        let d = masses.len();
        if !self.active {
            return;
        }
        for (place, weighted) in path.chunks_exact(d).zip(&measured.hessians) {
            let hessian = weighted
                .iter()
                .enumerate()
                .map(|(ab, value)| value * (masses[ab / d] * masses[ab % d]).sqrt())
                .collect();
            self.known.push(place.to_vec(), hessian);
        }
    }

    fn forget_an_older_surface(&mut self) {
        let generation = self.surface.generation();
        if generation != self.generation {
            self.known = Known::default();
            self.course = Vec::new();
            self.jumps = Vec::new();
            self.whole = false;
            self.noise = None;
            self.redrawn = Redrawn::default();
            self.local = BTreeMap::new();
            self.again = Vec::new();
            self.generation = generation;
        }
    }

    /// Measures the Hessian at each of `points`, with one call for all their
    /// gradients.
    fn measure(&mut self, points: Vec<Vec<f64>>) -> Result<(), SiError> {
        let mut left = points.into_iter().peekable();
        // The first point tells whether the surface has whole Hessians.
        while let Some(x) = left.peek() {
            let Some(hessian) = whole_hessian(&mut *self.surface, x)? else {
                break;
            };
            self.whole = true;
            self.known.push(x.clone(), hessian);
            left.next();
        }
        let left: Vec<Vec<f64>> = left.collect();
        let Some(d) = left.first().map(Vec::len) else {
            return Ok(());
        };
        if !self.molecule {
            for x in left {
                self.products += d as u64;
                let hessian = dense_hessian(&mut *self.surface, &x)?;
                self.known.push(x, hessian);
            }
            return Ok(());
        }
        self.gradients += left.len() as u64;
        let gradients = self
            .surface
            .try_evaluate(&left.concat(), left.len(), d, 1)?
            .gradient
            .filter(|gradients| gradients.len() == left.len() * d)
            .ok_or_else(|| SiError::runtime("the surface returned no gradient"))?;
        for (x, gradient) in left.into_iter().zip(gradients.chunks_exact(d)) {
            let hessian = invariant_hessian(&mut *self.surface, &x, gradient, &mut self.products)?;
            self.known.push(x, hessian);
        }
        Ok(())
    }

    /// Whether the noise leaves the rigid motions out.
    fn rigid_motions_are_exact(&self) -> bool {
        self.molecule && !self.whole
    }

    /// Coordinates and, for each Hessian, products that have noise.
    fn noisy_products(&self) -> Result<Option<(usize, usize)>, SiError> {
        let Some((_, index)) = self.course.first() else {
            return Ok(None);
        };
        let place = &self.known.at.places[*index];
        let d = place.len();
        let known = if self.rigid_motions_are_exact() {
            rigid_basis(place, &vec![0.0; d])?.len()
        } else {
            0
        };
        Ok(Some((d, d - known)))
    }

    fn measure_noise(&mut self, half: f64) -> Result<(), SiError> {
        self.half = half;
        self.local.clear();
        let Some((d, products)) = self.noisy_products()? else {
            return Ok(());
        };
        let hessians: Vec<(f64, &[f64])> = (self.course.iter())
            .map(|(time, index)| (*time, self.known.hessians[*index].as_slice()))
            .collect();
        self.noise = noise_in(&hessians, &self.jumps, half, d, products);
        Ok(())
    }

    /// Index of the Hessian at `x`, which is measured where it is not known.
    fn index_of(&mut self, x: &[f64], v: &[f64]) -> Result<usize, SiError> {
        if v.len() != x.len() {
            return Err(SiError::value("directional product length"));
        }
        self.forget_an_older_surface();
        if let Some(index) = self.known.find(x) {
            return Ok(index);
        }
        self.measure(vec![x.to_vec()])?;
        Ok(self.known.at.len() - 1)
    }

    /// `H v` with the Hessian of `index` from the second way of the surface.
    fn product_again(&mut self, index: usize, v: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        // Whole Hessians are no differences, whatever the products are.
        if self.whole {
            return Ok(None);
        }
        self.known.last = index;
        if self.again.len() <= index {
            self.again.resize(index + 1, None);
        }
        if self.again[index].is_none() {
            let x = &self.known.at.places[index];
            // A surface without a second way says so to the first question.
            if self.again.iter().all(Option::is_none) {
                if self.surface.independent_product(x, v)?.is_none() {
                    return Ok(None);
                }
                self.products += 1;
            }
            let mut second = SecondWay(&mut *self.surface);
            let hessian = if self.molecule {
                self.gradients += 1;
                let gradient = second
                    .try_evaluate(x, 1, x.len(), 1)?
                    .gradient
                    .filter(|gradient| gradient.len() == x.len())
                    .ok_or_else(|| SiError::runtime("the surface returned no gradient"))?;
                invariant_hessian(&mut second, x, &gradient, &mut self.products)?
            } else {
                self.products += x.len() as u64;
                dense_hessian(&mut second, x)?
            };
            self.again[index] = Some(hessian);
        }
        let rows = self.again[index]
            .iter()
            .flat_map(|h| h.chunks_exact(v.len()));
        Ok(Some(rows.map(|row| dot2(row, v)).collect()))
    }
}

/// [`Pes::products`] keeps its default, which reads the known Hessians.
impl<P: Pes + ?Sized> Pes for NodeHessians<'_, P> {
    fn settled(&mut self, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        self.surface.settled(x)
    }

    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.surface.evaluate(xs, n_geom, n_dof, deriv)
    }

    fn check_orbit(&mut self, at: &dyn Fn(f64) -> Vec<f64>) -> Result<(), SiError> {
        self.surface.check_orbit(at)
    }

    fn lengthen_steps(&mut self, x: &[f64], v: &[f64]) -> Result<bool, SiError> {
        self.surface.lengthen_steps(x, v)
    }

    fn force_differences(
        &mut self,
        x: &[f64],
        v: &[f64],
        widths: &[f64],
    ) -> Result<Option<Vec<crate::pes::ForceDifference>>, SiError> {
        let found = self.surface.force_differences(x, v, widths);
        if let Some(forces) = crate::pes::forces_of_differences(&found, widths.len()) {
            self.gradients += forces as u64;
        }
        found
    }

    fn shorten_a_mixed_step(&mut self) -> Result<bool, SiError> {
        self.surface.shorten_a_mixed_step()
    }

    fn product_step(&self) -> Option<f64> {
        self.surface.product_step()
    }

    fn try_evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<PesDeriv, SiError> {
        self.surface.try_evaluate(xs, n_geom, n_dof, deriv)
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        if !self.active {
            self.products += 1;
            return self.surface.product(x, v);
        }
        let index = self.index_of(x, v)?;
        Ok(self.known.times(index, v))
    }

    fn independent_product(&mut self, x: &[f64], v: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        if !self.active {
            self.products += 1;
            return self.surface.independent_product(x, v);
        }
        let index = self.index_of(x, v)?;
        if self.measured_again {
            return self.product_again(index, v);
        }
        let Some(Noise { size, .. }) = self.noise else {
            return Ok(None);
        };
        self.known.last = index;
        if matches!(self.local.get(&index), Some(Local::Change)) {
            // One call of an engine can fail among thousands.
            let again = self.product_again(index, v);
            again.or_else(|_| self.product_again(index, v))?;
        }
        let exact = self.rigid_motions_are_exact();
        let redrawn = &mut self.redrawn;
        if redrawn.hessians.len() <= index {
            redrawn.hessians.resize(index + 1, None);
        }
        let hessian = match &mut redrawn.hessians[index] {
            Some(hessian) => hessian,
            unknown => {
                let mut state = (redrawn.draw << 32) ^ index as u64;
                let (place, known) = (&self.known.at.places[index], &self.known.hessians[index]);
                let again = self.again.get(index).and_then(Option::as_ref);
                unknown.insert(match (self.local.get(&index), again) {
                    (Some(Local::Change), Some(again)) => {
                        let sign = random_sign(&mut state, 1.0);
                        (known.iter().zip(again))
                            .map(|(known, again)| known + sign * (again - known))
                            .collect()
                    }
                    (Some(Local::Size(size)), _) => with_noise(known, place, exact, *size, state)?,
                    _ => with_noise(known, place, exact, size, state)?,
                })
            }
        };
        let rows = hessian.chunks_exact(v.len());
        Ok(Some(rows.map(|row| dot2(row, v)).collect()))
    }

    fn energies_of_product(&mut self) -> Vec<[f64; 3]> {
        if self.active {
            return Vec::new();
        }
        self.surface.energies_of_product()
    }

    fn redraw_noise(&mut self, draw: u64) -> bool {
        if !self.active {
            return self.surface.redraw_noise(draw);
        }
        self.measured_again = false;
        let noisy = self.noise.is_some();
        if noisy {
            self.redrawn = Redrawn {
                draw,
                hessians: Vec::new(),
            };
        }
        noisy
    }

    fn measure_again(&mut self) {
        if !self.active {
            return self.surface.measure_again();
        }
        self.measured_again = true;
    }

    fn measure_noisy_points(&mut self, share: f64) -> Result<bool, SiError> {
        if !self.active {
            return self.surface.measure_noisy_points(share);
        }
        self.local.clear();
        let (Some(noise), Some((d, products)), true) =
            (self.noise, self.noisy_products()?, share.is_finite())
        else {
            return Ok(false);
        };
        let hessians: Vec<(f64, &[f64])> = (self.course.iter())
            .map(|(time, index)| (*time, self.known.hessians[*index].as_slice()))
            .collect();
        let Some((sizes, even)) = uneven_noise(&hessians, &self.jumps, self.half, d, products)
        else {
            return Ok(false);
        };
        let limit = even.max(share * noise.size);
        let mut noisy = Vec::new();
        for ((_, index), size) in self.course.iter().zip(sizes) {
            let above = size > limit;
            noisy.extend(above.then_some(*index));
            let local = if above {
                Local::Change
            } else {
                Local::Size(size)
            };
            self.local.insert(*index, local);
        }
        let Some(first) = noisy.first() else {
            self.local.clear();
            return Ok(false);
        };
        // A surface without a second way says so to the first question.
        if self.again.iter().all(Option::is_none) {
            let mut unit = vec![0.0; d];
            unit[0] = 1.0;
            let place = &self.known.at.places[*first];
            if self.whole || self.surface.independent_product(place, &unit)?.is_none() {
                self.local.clear();
                return Ok(false);
            }
            self.products += 1;
        }
        eprintln!(
            "sector determinant: {} of {} Hessians have more noise than the others and are measured again where a level takes them",
            noisy.len(),
            self.course.len()
        );
        Ok(true)
    }

    fn expect_products(&mut self, pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>) -> bool {
        !self.active && self.surface.expect_products(pairs)
    }

    fn expect_independent_products(
        &mut self,
        pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>,
    ) -> bool {
        !self.active && self.surface.expect_independent_products(pairs)
    }

    fn expect_hessians(
        &mut self,
        points: &mut dyn Iterator<Item = (f64, Result<Vec<f64>, SiError>)>,
        half: f64,
    ) -> Result<(), SiError> {
        if !self.active {
            return self.surface.expect_hessians(points, half);
        }
        self.forget_an_older_surface();
        let points: Vec<(f64, Vec<f64>)> = points
            .map(|(time, point)| Ok((time, point?)))
            .collect::<Result<_, SiError>>()?;
        let mut unknown = Places::default();
        for (_, x) in &points {
            if unknown.find(x).is_none() && self.known.find(x).is_none() {
                unknown.push(x.clone());
            }
        }
        self.measure(unknown.places)?;
        // One Hessian at two times would pass for one without noise, and two at
        // one time hide what is between the others.
        let mut met: BTreeSet<usize> = self.course.iter().map(|(_, index)| *index).collect();
        let mut times: BTreeSet<Sorted> =
            self.course.iter().map(|(time, _)| Sorted(*time)).collect();
        let same = SAME_TIME * half;
        for (time, x) in &points {
            if times
                .range(between(time - same, time + same))
                .next()
                .is_some()
            {
                continue;
            }
            if let Some(index) = self.known.find(x).filter(|index| met.insert(*index)) {
                times.insert(Sorted(*time));
                self.course.push((*time, index));
            }
        }
        self.course.sort_by(|a, b| a.0.total_cmp(&b.0));
        self.measure_noise(half)
    }

    fn expect_jumps(&mut self, jumps: &[(f64, f64)]) {
        if !self.active {
            return self.surface.expect_jumps(jumps);
        }
        self.jumps = jumps.to_vec();
    }

    fn noise_is_open(&self) -> bool {
        if !self.active {
            return self.surface.noise_is_open();
        }
        self.noise.is_some_and(|noise| noise.open)
    }

    fn products_are_smooth(&self) -> bool {
        !self.active && self.surface.products_are_smooth()
    }

    fn product_noise(&self) -> Option<f64> {
        self.surface.product_noise()
    }

    fn charge_noise(&mut self, noise: f64) {
        self.surface.charge_noise(noise);
    }

    fn whole_hessian(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        self.surface.whole_hessian(x)
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        self.products += 1;
        self.surface.directional(x, v)
    }

    /// The store has no jet, so the determinant reads [`Self::product`].
    fn has_directional_second_derivative(&self) -> bool {
        !self.active && self.surface.has_directional_second_derivative()
    }

    fn curvature_without_surface_calls(&self) -> bool {
        self.surface.curvature_without_surface_calls()
    }

    fn curvature_depends_on_phase(&self) -> bool {
        self.surface.curvature_depends_on_phase()
    }

    fn values_without_surface_calls(&self) -> bool {
        self.surface.values_without_surface_calls()
    }

    fn enclosed_product(
        &mut self,
        x: &[maryada::Interval],
        v: &[maryada::Interval],
    ) -> Result<crate::pes::EnclosedProduct, SiError> {
        self.products += 1;
        self.surface.enclosed_product(x, v)
    }

    fn taylor_jet(
        &mut self,
        x: &[f64],
        v: &[f64],
        order: usize,
    ) -> Result<Vec<maryada::Interval>, crate::pes::TaylorRefusal> {
        self.surface.taylor_jet(x, v, order)
    }

    fn set_phase(&mut self, phase: Phase) {
        self.surface.set_phase(phase);
    }

    fn generation(&self) -> u64 {
        self.surface.generation()
    }

    fn linear_product(&self) -> bool {
        self.surface.linear_product()
    }

    fn spatial_dimension(&self) -> Option<usize> {
        self.surface.spatial_dimension()
    }

    fn periodic(&self) -> bool {
        self.surface.periodic()
    }

    fn rigid_symmetry(&self, x: &[f64], masses: &[f64]) -> Result<RigidSymmetry, SiError> {
        self.surface.rigid_symmetry(x, masses)
    }

    fn certified_bernstein_hessian_bound(
        &mut self,
        orbit: &BernsteinOrbit<'_>,
    ) -> Result<f64, SiError> {
        self.surface.certified_bernstein_hessian_bound(orbit)
    }

    fn certified_real_hessian_bound(&mut self, orbit: &BernsteinOrbit<'_>) -> Result<f64, SiError> {
        self.surface.certified_real_hessian_bound(orbit)
    }

    fn coupled_well_mpfr_v0(&self) -> Result<f64, SiError> {
        self.surface.coupled_well_mpfr_v0()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{FRAC_1_SQRT_2, PI};

    use crate::pes::CallTally;
    use crate::{coupled_masses, CoupledWell};

    /// Three atoms on springs that prefer a bent geometry.
    struct Springs {
        generation: u64,
        stiffness: f64,
    }

    impl Springs {
        fn gradient(&self, x: &[f64]) -> Vec<f64> {
            let mut gradient = vec![0.0; 9];
            for (a, b, rest) in [(0, 1, 1.0), (1, 2, 1.2), (0, 2, 1.7)] {
                let apart: Vec<f64> = (0..3).map(|c| x[3 * a + c] - x[3 * b + c]).collect();
                let r = apart.iter().map(|c| c * c).sum::<f64>().sqrt();
                for (c, along) in apart.iter().enumerate() {
                    let pull = self.stiffness * (r - rest) * along / r;
                    gradient[3 * a + c] += pull;
                    gradient[3 * b + c] -= pull;
                }
            }
            gradient
        }
    }

    impl Pes for Springs {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0],
                gradient: Some(self.gradient(xs)),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let h = 1e-5;
            let moved = |sign: f64| -> Vec<f64> {
                let at: Vec<f64> = x.iter().zip(v).map(|(x, v)| x + sign * h * v).collect();
                self.gradient(&at)
            };
            Ok(moved(1.0)
                .iter()
                .zip(moved(-1.0))
                .map(|(up, down)| (up - down) / (2.0 * h))
                .collect())
        }

        fn generation(&self) -> u64 {
            self.generation
        }
    }

    const BENT: [f64; 9] = [0.1, 0.9, 0.0, 0.0, 0.0, 0.2, 1.1, -0.1, 0.0];

    #[test]
    fn a_molecule_is_measured_once_with_three_products_and_a_gradient() {
        let mut springs = Springs {
            generation: 0,
            stiffness: 0.3,
        };
        let v: Vec<f64> = (0..9).map(|i| (i as f64 - 3.5) / 7.0).collect();
        let asked = springs.product(&BENT, &v).expect("product");
        let mut tally = CallTally::new(&mut springs);
        let mut nodes = NodeHessians::new(&mut tally, true, true);
        // The second geometry is the first one with other rounding.
        let nudged: Vec<f64> = BENT.iter().map(|x| x * (1.0 + f64::EPSILON)).collect();
        for x in [&BENT[..], &nudged] {
            let read = nodes.product(x, &v).expect("product");
            for (a, b) in read.iter().zip(&asked) {
                assert!((a - b).abs() < 1e-9, "{a} {b}");
            }
        }
        assert_eq!((nodes.products, nodes.gradients), (3, 1));
        let mut elsewhere = BENT;
        elsewhere[0] += 1e-14;
        nodes.product(&elsewhere, &v).expect("product");
        assert_eq!((nodes.products, nodes.gradients), (6, 2));
        assert_eq!((tally.products, tally.gradients), (6, 2));
    }

    /// Springs with a second way that is off by a part of the product. It is
    /// missing without that part.
    struct TwoWays(Springs, Option<f64>);

    impl Pes for TwoWays {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
            self.0.evaluate(xs, n, d, deriv)
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            self.0.product(x, v)
        }

        fn independent_product(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<Option<Vec<f64>>, SiError> {
            let Some(part) = self.1 else {
                return Ok(None);
            };
            let product = self.0.product(x, v)?;
            Ok(Some(product.iter().map(|p| p * (1.0 + part)).collect()))
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    #[test]
    fn the_second_way_of_the_surface_is_measured_once_for_each_geometry() {
        let springs = || Springs {
            generation: 0,
            stiffness: 0.3,
        };
        // A stretch of the first two atoms, which no rigid motion is.
        let v = [0.1, 0.9, 0.0, -0.1, -0.9, 0.0, 0.0, 0.0, 0.0];
        let mut surface = TwoWays(springs(), Some(1e-3));
        let mut nodes = NodeHessians::new(&mut surface, false, true);
        let first = nodes.product(&BENT, &v).expect("product");
        assert!(matches!(nodes.independent_product(&BENT, &v), Ok(None)));
        nodes.measure_again();
        assert_eq!(nodes.products, 9);
        for _ in 0..2 {
            let second = nodes.independent_product(&BENT, &v).expect("product");
            for (a, b) in second.expect("a second way").iter().zip(&first) {
                assert!((a - 1.001 * b).abs() < 1e-9, "{a} {b}");
            }
            // One more finds out that there is a second way.
            assert_eq!((nodes.products, nodes.gradients), (19, 0));
        }
        assert!(!nodes.redraw_noise(1));
        assert!(matches!(nodes.independent_product(&BENT, &v), Ok(None)));

        let mut surface = TwoWays(springs(), Some(1e-3));
        let mut nodes = NodeHessians::new(&mut surface, false, true);
        nodes.measure_again();
        nodes.whole = true;
        assert!(matches!(nodes.independent_product(&BENT, &v), Ok(None)));

        let mut surface = TwoWays(springs(), None);
        let mut nodes = NodeHessians::new(&mut surface, true, true);
        nodes.measure_again();
        assert!(matches!(nodes.independent_product(&BENT, &v), Ok(None)));
        assert_eq!((nodes.products, nodes.gradients), (3, 1));
    }

    /// Springs that refuse every gradient after the first one.
    struct OneGradient(TwoWays, bool);

    impl Pes for OneGradient {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
            self.0.evaluate(xs, n, d, deriv)
        }

        fn try_evaluate(
            &mut self,
            xs: &[f64],
            n: usize,
            d: usize,
            deriv: u8,
        ) -> Result<PesDeriv, SiError> {
            if std::mem::replace(&mut self.1, true) {
                return Err(SiError::runtime("no gradient here"));
            }
            Ok(self.0.evaluate(xs, n, d, deriv))
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            self.0.product(x, v)
        }

        fn independent_product(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<Option<Vec<f64>>, SiError> {
            self.0.independent_product(x, v)
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    #[test]
    fn a_refused_gradient_refuses_the_second_hessian() {
        let springs = Springs {
            generation: 0,
            stiffness: 0.3,
        };
        let mut surface = OneGradient(TwoWays(springs, Some(1e-3)), false);
        let mut nodes = NodeHessians::new(&mut surface, true, true);
        let v = [0.1, 0.9, 0.0, -0.1, -0.9, 0.0, 0.0, 0.0, 0.0];
        nodes.product(&BENT, &v).expect("product");
        nodes.measure_again();
        let refused = nodes.independent_product(&BENT, &v).expect_err("a refusal");
        assert!(
            refused.to_string().contains("no gradient here"),
            "{refused}"
        );
    }

    /// The coupled well with noise in each product, the same one for a repeated
    /// question. The last field makes it that of one symmetric matrix for each
    /// geometry, with the squares that the Hessian has from separate products.
    struct Rough(CoupledWell, f64, bool);

    impl Pes for Rough {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
            self.0.evaluate(xs, n, d, deriv)
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let mut product = self.0.product(x, v)?;
            let key: Vec<f64> = if self.2 {
                x.to_vec()
            } else {
                x.iter().chain(v).copied().collect()
            };
            let mut state = key.iter().fold(1_u64, |state, value| {
                (state.rotate_left(7) ^ value.to_bits()).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            });
            let mut noise = [0.0; 3].map(|_| random_sign(&mut state, self.1));
            if self.2 {
                noise[2] *= std::f64::consts::FRAC_1_SQRT_2;
                product[0] += noise[0] * v[0] + noise[2] * v[1];
                product[1] += noise[2] * v[0] + noise[1] * v[1];
            } else {
                product[0] += noise[0];
                product[1] += noise[1];
            }
            Ok(product)
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// Places at equal times from the turning point of an oscillation.
    fn swing(i: usize) -> [f64; 2] {
        let phase = PI * i as f64 / 59.0;
        [phase.cos(), 0.2 * (2.0 * phase).cos()]
    }

    fn expect_swing<P: Pes>(nodes: &mut NodeHessians<'_, P>) {
        let mut points = (0..60).map(|i| (i as f64, Ok(swing(i).to_vec())));
        nodes.expect_hessians(&mut points, 59.0).expect("Hessians");
    }

    /// Two Hessians along an orbit whose curvature has a corner at `corner`.
    fn cornered(times: &[f64], corner: f64, jump: f64) -> Vec<Vec<f64>> {
        (times.iter())
            .map(|time| {
                let phase = PI * time / 60.0;
                let bent = jump * (phase.cos() - (PI * corner / 60.0).cos()).abs();
                vec![
                    phase.cos() + bent,
                    0.3 * phase.cos(),
                    0.3 * phase.cos(),
                    -bent,
                ]
            })
            .collect()
    }

    #[test]
    fn a_corner_of_the_curvature_is_no_noise() {
        // Points of the grids of 10, 20, 30 and 40 panels.
        let mut times: Vec<f64> = [6.0, 3.0, 2.0, 1.5]
            .iter()
            .flat_map(|step| (0..=(60.0 / step) as usize).map(move |n| step * n as f64))
            .collect();
        times.sort_by(f64::total_cmp);
        times.dedup();
        let found = |hessians: &[Vec<f64>]| {
            let course: Vec<(f64, &[f64])> = (times.iter().copied())
                .zip(hessians.iter().map(Vec::as_slice))
                .collect();
            noise_in(&course, &[], 60.0, 2, 2)
        };
        let shaken = |hessians: &[Vec<f64>], size: f64| -> Vec<Vec<f64>> {
            let mut state = 7;
            (hessians.iter())
                .map(|h| {
                    let off = random_sign(&mut state, size) * std::f64::consts::FRAC_1_SQRT_2;
                    let shift = [
                        random_sign(&mut state, size),
                        off,
                        off,
                        random_sign(&mut state, size),
                    ];
                    h.iter().zip(shift).map(|(h, s)| h + s).collect()
                })
                .collect()
        };
        for corner in [30.0, 30.7, 17.2, 4.1, 58.3] {
            for jump in [1e-1, 1e-3] {
                let exact = cornered(&times, corner, jump);
                let noise = found(&exact).map_or(0.0, |noise| noise.size);
                assert!(noise < 1e-4 * jump, "{corner} {jump}: {noise:.3e}");
                let Noise { size, open } = found(&shaken(&exact, 1e-6)).expect("noise");
                // A small corner hides in the noise, and one next to the turn in its mirror
                // image. Both make the noise larger.
                let clear = jump == 1e-1 && corner < 58.0;
                assert!(!(clear && open), "{corner} {jump}");
                let most = if clear { 1.6e-6 } else { 7e-6 };
                assert!(0.6e-6 < size && size < most, "{corner} {jump}: {size:.3e}");
            }
        }
        // One wrong Hessian is an error that the grids share.
        for wrong in [0, 9, times.len() / 2] {
            let mut hessians = cornered(&times, 30.0, 0.0);
            hessians[wrong][0] += 1e-4;
            let noise = found(&hessians).expect("an error");
            assert!(noise.size > 2e-6, "{wrong}: {:.3e}", noise.size);
        }
    }

    /// `hessians` with noise of `size` in every product.
    fn shaken(hessians: &[Vec<f64>], size: f64, seed: u64) -> Vec<Vec<f64>> {
        let mut state = 7919 * seed;
        (hessians.iter())
            .map(|h| {
                let mut draw = || random_sign(&mut state, size);
                let (first, off, last) = (draw(), draw() * FRAC_1_SQRT_2, draw());
                let shift = [first, off, off, last];
                h.iter().zip(shift).map(|(h, s)| h + s).collect()
            })
            .collect()
    }

    fn noise_of(times: &[f64], hessians: &[Vec<f64>]) -> f64 {
        noise_in(&with_times(times, hessians), &[], 60.0, 2, 2).map_or(0.0, |noise| noise.size)
    }

    fn with_times<'h>(times: &[f64], hessians: &'h [Vec<f64>]) -> Vec<(f64, &'h [f64])> {
        (times.iter().copied())
            .zip(hessians.iter().map(Vec::as_slice))
            .collect()
    }

    /// A corner that the noise hides in most of the differences is one all the same.
    #[test]
    fn a_corner_in_strong_noise_is_no_noise() {
        let times = times_of(&[30, 60, 90, 120]);
        for corner in [30.0, 17.2, 41.3] {
            for size in [1e-5, 1e-4] {
                for seed in 1..=3 {
                    let hessians = shaken(&cornered(&times, corner, 1.0), size, seed);
                    let ratio = noise_of(&times, &hessians) / size;
                    assert!(
                        (0.5..3.0).contains(&ratio),
                        "{corner} {size:e} {seed}: {ratio}"
                    );
                }
            }
        }
    }

    /// A few Hessians that are much worse than the rest are elsewhere than the
    /// corner and stay noise.
    #[test]
    fn a_corner_shows_beside_a_piece_of_strong_noise() {
        let times = times_of(&[30, 60, 90, 120]);
        let (corner, size) = (41.3, 1e-6);
        for (first, count, burst) in [(22, 1, 1e-2), (22, 3, 1e-3), (72, 6, 1e-4), (72, 1, 1e-3)] {
            let with_burst = |jump: f64| {
                let mut hessians = shaken(&cornered(&times, corner, jump), size, 1);
                let mut state = 31;
                for hessian in &mut hessians[first..first + count] {
                    hessian[0] += random_sign(&mut state, burst);
                    hessian[3] += random_sign(&mut state, burst);
                }
                hessians
            };
            let hessians = with_burst(1.0);
            let case = format!("{count} of {burst:e} from {first}");
            let corners = corners_of(&with_times(&times, &hessians), 60.0, 2);
            assert!(
                matches!(corners[..], [(a, b)] if a <= corner + 1.0 && corner - 1.0 <= b),
                "{case}: {corners:?}"
            );
            let ratio = noise_of(&times, &hessians) / noise_of(&times, &with_burst(0.0));
            assert!((0.5..2.0).contains(&ratio), "{case}: {ratio}");
        }
    }

    /// The times of grids with as many `panels`.
    fn times_of(panels: &[u32]) -> Vec<f64> {
        let mut times: Vec<f64> = (panels.iter())
            .flat_map(|panels| (0..=*panels).map(move |n| 60.0 * f64::from(n) / f64::from(*panels)))
            .collect();
        times.sort_by(f64::total_cmp);
        times.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
        times
    }

    #[test]
    fn the_worst_pieces_of_uneven_noise_are_no_corners() {
        // The errors of an engine that stops at a tolerance: small, and larger on some pieces.
        // Where these are one or two, the rest is even without them.
        let one = vec![(20.0, 26.0, 1e-6)];
        let two = vec![(4.0, 7.0, 1e-6), (30.0, 34.0, 2e-6)];
        let three = vec![(4.0, 6.0, 4e-6), (19.0, 21.0, 8e-6), (30.0, 32.0, 1e-6)];
        for panels in [&[10, 20, 30, 40][..], &[14, 21, 28, 35, 42]] {
            let times = times_of(panels);
            for (pieces, seed) in [&one, &two, &three]
                .into_iter()
                .flat_map(|pieces| (1..40).map(move |seed| (pieces, seed)))
            {
                let mut state = seed;
                let mut squares = 0.0;
                let hessians: Vec<Vec<f64>> = (times.iter())
                    .map(|time| {
                        let piece = pieces.iter().find(|(a, b, _)| a < time && time < b);
                        let size = piece.map_or(3e-9, |piece| piece.2);
                        squares += size * size / times.len() as f64;
                        let mut noise = || random_sign(&mut state, size);
                        let along = (PI * time / 60.0).cos();
                        let off = 0.3 * along + std::f64::consts::FRAC_1_SQRT_2 * noise();
                        vec![along + noise(), off, off, noise()]
                    })
                    .collect();
                let course: Vec<(f64, &[f64])> = (times.iter().copied())
                    .zip(hessians.iter().map(Vec::as_slice))
                    .collect();
                let noise = noise_in(&course, &[], 60.0, 2, 2).expect("noise");
                let share = noise.size / squares.sqrt();
                assert!(share > 0.3, "{} pieces, {seed}: {share}", pieces.len());
            }
        }
    }

    /// Between two geometries of the orbit another term comes in, with a jump of
    /// the third derivative of the energy at the first and at the last of them.
    #[test]
    fn both_ends_of_a_switching_function_are_corners() {
        for middle in [0.1, 0.0, -0.3] {
            let panels = [30, 45, 60, 75, 90];
            let times = times_of(&panels);
            let hessians: Vec<Vec<f64>> = (times.iter())
                .map(|time| {
                    let along = (PI * time / 60.0).cos();
                    let u = ((along - middle) / 0.6 + 0.5).clamp(0.0, 1.0);
                    let switched = 1e-3 * u * (1.0 - u) * (1.0 - 2.0 * u);
                    vec![along + switched, 0.3 * along, 0.3 * along, -switched]
                })
                .collect();
            let course: Vec<(f64, &[f64])> = (times.iter().copied())
                .zip(hessians.iter().map(Vec::as_slice))
                .collect();
            let noise = noise_in(&course, &[], 60.0, 2, 2).map_or(0.0, |noise| noise.size);
            assert!(noise < 1e-8, "{middle}: {noise:.3e}");
        }
    }

    #[test]
    fn the_noise_of_three_uneven_pieces_is_the_least_difference() {
        let mut times: Vec<f64> = [14, 21, 28, 35, 42]
            .iter()
            .flat_map(|panels| (0..=*panels).map(move |n| 60.0 * f64::from(n) / f64::from(*panels)))
            .collect();
        times.sort_by(f64::total_cmp);
        times.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
        // The errors of an engine that stops at a tolerance: small, and larger on three pieces.
        let pieces = [(4.0, 6.0, 4e-6), (19.0, 21.0, 8e-6), (30.0, 32.0, 1e-6)];
        for seed in 1..40 {
            let mut state = seed;
            let hessians: Vec<Vec<f64>> = (times.iter())
                .map(|time| {
                    let piece = pieces.iter().find(|(a, b, _)| a < time && time < b);
                    let size = piece.map_or(3e-9, |piece| piece.2);
                    let mut noise = || random_sign(&mut state, size);
                    let along = (PI * time / 60.0).cos();
                    let off = 0.3 * along + std::f64::consts::FRAC_1_SQRT_2 * noise();
                    vec![along + noise(), off, off, noise()]
                })
                .collect();
            let course: Vec<(f64, &[f64])> = (times.iter().copied())
                .zip(hessians.iter().map(Vec::as_slice))
                .collect();
            let everywhere = Differences::new(&course, 60.0).least(&[]);
            let noise = noise_in(&course, &[], 60.0, 2, 2).expect("noise");
            assert_eq!(noise.size, (everywhere / 3.0).sqrt(), "{seed}");
        }
    }

    /// Even noise is not taken for uneven more often than now and then, and one
    /// Hessian with more noise is found with few of its neighbours.
    #[test]
    fn a_hessian_with_more_noise_than_the_others_is_found() {
        let times = times_of(&[14, 21, 28, 35, 42]);
        let loud = times.len() / 3;
        let mut taken = 0;
        for seed in 1..=200 {
            let mut state = seed;
            let mut hessians: Vec<Vec<f64>> = (times.iter())
                .map(|time| {
                    let mut noise = || {
                        let sum: f64 = (0..12).map(|_| random_sign(&mut state, 1e-8)).sum();
                        sum / 12.0_f64.sqrt()
                    };
                    let along = (PI * time / 60.0).cos();
                    let off = 0.3 * along + std::f64::consts::FRAC_1_SQRT_2 * noise();
                    vec![along + noise(), off, off, noise()]
                })
                .collect();
            let uneven = |hessians: &[Vec<f64>]| {
                let course: Vec<(f64, &[f64])> = (times.iter().copied())
                    .zip(hessians.iter().map(Vec::as_slice))
                    .collect();
                uneven_noise(&course, &[], 60.0, 2, 2)
            };
            taken += usize::from(uneven(&hessians).is_some());
            hessians[loud][0] += 1e-5;
            let (sizes, even) = uneven(&hessians).expect("one with more noise");
            let above: Vec<usize> = (0..times.len()).filter(|at| sizes[*at] > even).collect();
            assert!(above.contains(&loud) && above.len() <= 7, "{above:?}");
        }
        assert!(taken <= 20, "{taken}");
    }

    /// A well with loud products on a piece of [`swing`], at `loud` times the noise of
    /// the others, and a second way unless it is missing.
    struct Loud {
        quiet: Rough,
        loud: f64,
        second: bool,
        fails: usize,
    }

    impl Loud {
        fn at(&mut self, x: &[f64], v: &[f64], way: f64) -> Result<Vec<f64>, SiError> {
            let part = if (0.35..0.5).contains(&x[0]) {
                self.loud
            } else {
                1.0
            };
            let exact = self.quiet.0.product(x, v)?;
            let noisy = self.quiet.product(x, v)?;
            Ok((exact.iter().zip(noisy))
                .map(|(exact, noisy)| exact + way * part * (noisy - exact))
                .collect())
        }
    }

    impl Pes for Loud {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
            self.quiet.evaluate(xs, n, d, deriv)
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            self.at(x, v, 1.0)
        }

        fn independent_product(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<Option<Vec<f64>>, SiError> {
            if !self.second {
                return Ok(None);
            }
            if self.fails > 0 {
                self.fails -= 1;
                return Err(SiError::runtime("no convergence"));
            }
            self.at(x, v, -2.0).map(Some)
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// Where the noise is uneven, a draw takes what a second measurement changes,
    /// which it asks for once and only where it is.
    #[test]
    fn a_draw_takes_the_measured_change_where_the_noise_is_uneven() {
        let v = [0.4, -0.7];
        let surface = |loud, second| Loud {
            quiet: Rough(CoupledWell::new(1.0), 1e-8, true),
            loud,
            second,
            fails: 0,
        };
        let mut well = surface(1e3, true);
        let mut nodes = NodeHessians::new(&mut well, false, true);
        expect_swing(&mut nodes);
        assert!(nodes.measure_noisy_points(1e-3).expect("no error"));
        // The first question whether there is a second way.
        assert_eq!(nodes.products, 121);
        let known: Vec<Vec<f64>> = (0..60)
            .map(|i| nodes.product(&swing(i), &v).expect("product"))
            .collect();
        let changes: Vec<bool> = (0..60)
            .map(|i| matches!(nodes.local[&i], Local::Change))
            .collect();
        nodes.surface.fails = 1;
        for draw in 1..=2 {
            assert!(nodes.redraw_noise(draw));
            for i in 0..60 {
                let drawn = nodes.independent_product(&swing(i), &v).expect("no error");
                let drawn = drawn.expect("a second way");
                let moved: Vec<f64> = drawn.iter().zip(&known[i]).map(|(a, b)| a - b).collect();
                let size = moved.iter().map(|m| m * m).sum::<f64>().sqrt();
                if changes[i] {
                    let again = nodes.surface.at(&swing(i), &v, -2.0).expect("product");
                    for ((moved, again), known) in moved.iter().zip(&again).zip(&known[i]) {
                        let change = (again - known).abs();
                        assert!((moved.abs() - change).abs() < 1e-12, "{moved} {change}");
                    }
                } else if (0.7..1.0).contains(&swing(i)[0].abs()) {
                    // The smooth part of a low order of the differences is in it.
                    assert!(size < 1e-6, "{i}: {size:.3e}");
                }
            }
        }
        // Two products for each of these Hessians, and the failed one.
        let taken = changes.iter().filter(|change| **change).count() as u64;
        let asked = nodes.products - 121;
        assert!((1..=10).contains(&taken), "{taken}");
        assert!(
            (2 * taken..=2 * taken + 1).contains(&asked),
            "{asked} {taken}"
        );

        // Back to one size everywhere, which needs no measurement.
        let asked = nodes.products;
        assert!(!nodes.measure_noisy_points(f64::INFINITY).expect("no error"));
        assert!(nodes.redraw_noise(1));
        for i in 0..60 {
            nodes.independent_product(&swing(i), &v).expect("no error");
        }
        assert_eq!(nodes.products, asked);
        // Noise that is allowed is not measured again.
        assert!(!nodes.measure_noisy_points(1e3).expect("no error"));

        for mut well in [surface(1.0, true), surface(1e3, false)] {
            let mut nodes = NodeHessians::new(&mut well, false, true);
            expect_swing(&mut nodes);
            assert!(!nodes.measure_noisy_points(1e-3).expect("no error"));
            assert_eq!(nodes.products, 120);
            assert!(nodes.local.is_empty());
        }
    }

    #[test]
    fn noise_shows_along_the_path_and_is_drawn_again_without_a_call() {
        let v = [0.4, -0.7];
        // Symmetric Hessians come from an engine that made them so.
        for symmetric in [false, true] {
            let mut well = Rough(CoupledWell::new(1.0), 1e-6, symmetric);
            let mut nodes = NodeHessians::new(&mut well, false, true);
            expect_swing(&mut nodes);
            let Noise { size, open } = nodes.noise.expect("noise");
            assert!(!open);
            assert!((size / 1e-6 - 1.0).abs() < 0.3, "{symmetric}: {size:.3e}");
            let asked = nodes.products;
            let measured: Vec<Vec<f64>> = (0..60)
                .map(|i| nodes.product(&swing(i), &v).expect("product"))
                .collect();

            let mut draw = |draw: u64| -> Vec<Vec<f64>> {
                assert!(nodes.redraw_noise(draw));
                (0..60)
                    .map(|i| nodes.independent_product(&swing(i), &v))
                    .map(|product| product.expect("no error").expect("a second way"))
                    .collect()
            };
            let (first, other, again) = (draw(1), draw(2), draw(1));
            assert_eq!(first, again);
            assert_ne!(first, other);
            // A draw changes as much as the noise of the measurement did.
            let distance = |a: &[Vec<f64>], b: &[Vec<f64>]| -> f64 {
                let squares = a.iter().flatten().zip(b.iter().flatten());
                squares.map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt()
            };
            let mut smooth = CoupledWell::new(1.0);
            let exact: Vec<Vec<f64>> = (0..60)
                .map(|i| smooth.product(&swing(i), &v).expect("product"))
                .collect();
            let ratio = distance(&first, &measured) / distance(&measured, &exact);
            assert!((ratio - 1.0).abs() < 0.4, "{symmetric}: {ratio}");
            assert_eq!(nodes.products, asked);
            let read = nodes.product(&swing(3), &v).expect("product");
            assert_eq!(read, measured[3]);
        }
    }

    #[test]
    fn exact_products_have_no_noise_to_draw() {
        let mut well = CoupledWell::new(1.0);
        let mut nodes = NodeHessians::new(&mut well, false, true);
        expect_swing(&mut nodes);
        for i in 0..60 {
            let other = nodes.independent_product(&swing(i), &[1.0, 0.0]);
            assert_eq!(other.expect("no error"), None);
        }
        assert!(!nodes.redraw_noise(1));
        assert_eq!(nodes.products, 120);
    }

    /// One oscillation of a sharp jump, once with points that resolve it and
    /// once with too few of them.
    #[test]
    fn a_coarse_course_is_not_called_noise() {
        let mut state = 5;
        let mut noise = |steps: &[u32], size: f64| {
            let mut times: Vec<f64> = (steps.iter())
                .flat_map(|n| (0..=*n).map(move |i| f64::from(i) / f64::from(*n)))
                .collect();
            times.sort_by(f64::total_cmp);
            times.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
            let hessians: Vec<[f64; 1]> = (times.iter())
                .map(|time| {
                    let sech = 1.0 / (1.0 + 63.0 * (PI * time).cos().powi(2));
                    [sech * (2.0 - 3.0 * sech) + random_sign(&mut state, size)]
                })
                .collect();
            let course: Vec<(f64, &[f64])> = times
                .iter()
                .copied()
                .zip(hessians.iter().map(|h| &h[..]))
                .collect();
            noise_in(&course, &[], 1.0, 1, 1)
        };
        let coarse = [20, 30, 40, 50];
        assert!(noise(&coarse, 0.0).is_some_and(|noise| noise.open));
        assert!(noise(&coarse, 1e-7).is_some_and(|noise| noise.open));
        let seen = noise(&coarse, 1e-2).expect("noise");
        assert!(
            !seen.open && (seen.size / 1e-2 - 1.0).abs() < 0.4,
            "{seen:?}"
        );
        let fine = coarse.map(|n| 6 * n);
        assert!(noise(&fine, 0.0).is_none_or(|noise| noise.size < 1e-12));
        let seen = noise(&fine, 1e-7).expect("noise");
        assert!(
            !seen.open && (seen.size / 1e-7 - 1.0).abs() < 0.3,
            "{seen:?}"
        );
    }

    /// An error that two nearly coincident points share keeps its size, and the
    /// points that stand on both sides of a jump stay apart.
    #[test]
    fn two_points_that_share_an_error_do_not_hide_it() {
        let mut state = 11;
        let size = 1e-4;
        let mut times: Vec<f64> = (0..=80).map(|i| f64::from(i) / 80.0).collect();
        let errors: Vec<f64> = times
            .iter()
            .map(|_| random_sign(&mut state, size))
            .collect();
        let beside: Vec<f64> = times[1..80].iter().map(|time| time + 1e-5).collect();
        times.extend(beside);
        times.sort_by(f64::total_cmp);
        let hessians: Vec<[f64; 1]> = (times.iter())
            .map(|time| [(PI * time).cos() + errors[(80.0 * time).round() as usize]])
            .collect();
        let course: Vec<(f64, &[f64])> = (times.iter().copied())
            .zip(hessians.iter().map(|h| &h[..]))
            .collect();
        let seen = noise_in(&course, &[], 1.0, 1, 1).expect("noise");
        assert!(
            !seen.open && (seen.size / size - 1.0).abs() < 0.3,
            "{seen:?}"
        );
        assert_eq!(without_pairs(&course, &[], 1.0).len(), 81);
        let jump = [(times[1], times[2])];
        assert_eq!(without_pairs(&course, &jump, 1.0).len(), 82);
    }

    /// A step in a smooth course is no noise once its place is known, also where
    /// the points are too few to find it, and noise beside it keeps its size.
    #[test]
    fn a_jump_of_the_hessians_is_not_called_noise() {
        let mut state = 5;
        for at in [0.0312, 0.25, 0.4771, 0.9] {
            let mut noise = |jumps: &[(f64, f64)], size: f64| {
                let mut times: Vec<f64> = (0..=40).map(|i| f64::from(i) / 40.0).collect();
                times.extend([at - 1e-6, at + 1e-6]);
                times.sort_by(f64::total_cmp);
                let hessians: Vec<[f64; 1]> = (times.iter())
                    .map(|time| {
                        let step = if *time < at { 0.0 } else { 0.01 };
                        [(PI * time).cos() + step + random_sign(&mut state, size)]
                    })
                    .collect();
                let course: Vec<(f64, &[f64])> = times
                    .iter()
                    .copied()
                    .zip(hessians.iter().map(|h| &h[..]))
                    .collect();
                noise_in(&course, jumps, 1.0, 1, 1)
            };
            let place = [(at - 1e-6, at + 1e-6)];
            assert!(noise(&[], 0.0).is_some_and(|noise| noise.size > 1e-5));
            assert!(noise(&place, 0.0).is_none_or(|noise| noise.size < 1e-12));
            // So few points give the size of the noise to a factor of two.
            let seen = noise(&place, 1e-6).expect("noise");
            assert!(
                !seen.open && 0.5e-6 < seen.size && seen.size < 2e-6,
                "{at}: {seen:?}"
            );
        }
    }

    /// Sums over blocks find the piece that a sum of its own for every piece
    /// finds, also beside places that are left out already, at the turns and with
    /// a corner that is larger than all the rest.
    #[test]
    fn the_worst_piece_is_that_of_a_sum_for_every_piece() {
        for (panels, jump, size) in [
            (&[40, 60, 80][..], 0.0, 1e-9),
            (&[40, 60, 80], 0.3, 1e-9),
            (&[40, 60, 80], 0.3, 0.0),
            (&[7], 0.3, 1e-3),
            (&[199], 0.0, 0.0),
        ] {
            let times = times_of(panels);
            let hessians = shaken(&cornered(&times, 21.3, jump), size, 5);
            let course = with_times(&times, &hessians);
            let differences = Differences::new(&course, 60.0);
            let pieces: Vec<(f64, f64)> = times.windows(2).map(|t| (t[0], t[1])).collect();
            let last = pieces[pieces.len() - 1];
            let known = [vec![], vec![pieces[1]], vec![last, pieces[3]]];
            for known in known {
                let one = |at: usize| differences.least(&[&known[..], &[pieces[at]]].concat());
                let expected = (0..pieces.len())
                    .map(|at| (one(at), at))
                    .min_by(|a, b| a.0.total_cmp(&b.0));
                let found = differences.least_without_one(&pieces, &known);
                assert_eq!(found, expected, "{panels:?} {jump} {size} {known:?}");
            }
        }
    }

    #[test]
    fn a_place_is_found_up_to_its_rounding_and_no_further() {
        let mut places = Places::default();
        for i in 0..1000 {
            let along = 1e-9 * f64::from(i);
            places.push(vec![25.0 + along, 25.0 - along, -3.0]);
        }
        places.push(vec![25.0 + 7e-9, 25.0 - 7e-9, -3.0]);
        for i in [0, 7, 999] {
            let along = 1e-9 * f64::from(i as u32);
            let apart = rounding_of(&[25.0]);
            for off in [0.0, 0.9 * apart, -0.9 * apart] {
                let x = [25.0 + along + off, 25.0 - along + off, -3.0];
                assert_eq!(places.find(&x), Some(i), "{i} {off:e}");
            }
            assert_eq!(
                places.find(&[25.0 + along + 3.0 * apart, 25.0 - along, -3.0]),
                None
            );
        }
        assert_eq!(places.find(&[25.0, 25.0]), None);
        assert_eq!(places.find(&[f64::NAN, 25.0, -3.0]), None);
    }

    #[test]
    fn a_known_jump_is_no_corner_and_hides_none() {
        let (at, near) = (20.3, 1e-6);
        let known = [(at - near, at + near)];
        let mut times = times_of(&[30, 45, 60, 75, 90]);
        times.extend([at - near, at + near]);
        times.sort_by(f64::total_cmp);
        for (corner, jump) in [(30.0, 0.0), (22.7, 1e-2), (30.7, 1e-2), (47.1, 1e-3)] {
            let mut hessians = cornered(&times, corner, jump);
            for (time, h) in times.iter().zip(&mut hessians) {
                h[3] += if *time < at { 0.0 } else { 0.01 };
            }
            let course: Vec<(f64, &[f64])> = (times.iter().copied())
                .zip(hessians.iter().map(Vec::as_slice))
                .collect();
            let found = corners_in(&course, &Differences::new(&course, 60.0), &known, 1e-28);
            for (first, last) in found.into_iter().flatten() {
                assert!(
                    first <= corner && corner <= last,
                    "{corner}: {first} {last}"
                );
            }
            let noise = noise_in(&course, &known, 60.0, 2, 2).map_or(0.0, |noise| noise.size);
            assert!(
                noise < 1e-4 * jump.max(1e-6),
                "{corner} {jump}: {noise:.3e}"
            );
        }
    }

    /// The Hessian from bent to straight, across the length at which the third
    /// rotation is asked of the surface. Its image from the gradient would leave
    /// 1e-16 divided by the distance from the line.
    #[test]
    fn a_molecule_next_to_a_line_keeps_the_digits_of_its_hessian() {
        let springs = Springs {
            generation: 0,
            stiffness: 0.3,
        };
        let turned = |side: f64| -> Vec<f64> {
            let (along, across) = ([0.36, -0.48, 0.8], [0.8, 0.6, 0.0]);
            [(0.0, 0.0), (1.05, side), (2.2, 0.0)]
                .iter()
                .flat_map(|(a, b)| (0..3).map(move |c| 0.3 + a * along[c] + b * across[c]))
                .collect()
        };
        let exact = |x: &[f64]| -> Vec<f64> {
            let mut hessian = vec![0.0; 81];
            for (a, b, rest) in [(0, 1, 1.0), (1, 2, 1.2), (0, 2, 1.7)] {
                let apart: Vec<f64> = (0..3).map(|c| x[3 * a + c] - x[3 * b + c]).collect();
                let r = apart.iter().map(|c| c * c).sum::<f64>().sqrt();
                for (i, j) in (0..9).map(|ij| (ij / 3, ij % 3)) {
                    let across = f64::from(u8::from(i == j)) * (1.0 - rest / r);
                    let value = across + rest * apart[i] * apart[j] / r.powi(3);
                    for (p, q, sign) in [(a, a, 1.0), (b, b, 1.0), (a, b, -1.0), (b, a, -1.0)] {
                        hessian[9 * (3 * p + i) + 3 * q + j] += sign * 0.3 * value;
                    }
                }
            }
            hessian
        };
        let mut asked = Vec::new();
        for side in [
            0.6, 0.1, 0.03, 0.02, 0.01, 6e-3, 3e-3, 1e-4, 1e-6, 1e-9, 1e-13, 0.0,
        ] {
            let x = turned(side);
            let mut surface = ExactSprings(springs.gradient(&x), exact(&x));
            let mut products = 0;
            let gradient = springs.gradient(&x);
            let hessian = invariant_hessian(&mut surface, &x, &gradient, &mut products);
            let hessian = hessian.expect("Hessian");
            let off = (hessian.iter().zip(&surface.1))
                .fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()));
            assert!(off < 1e-13, "{side:e}: {off:.1e}");
            asked.push(products);
        }
        assert_eq!(asked[..4], [3; 4]);
        assert_eq!(asked[4..], [4; 8]);
    }

    /// One geometry with its gradient and its Hessian.
    struct ExactSprings(Vec<f64>, Vec<f64>);

    impl Pes for ExactSprings {
        fn evaluate(&mut self, _: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0],
                gradient: Some(self.0.clone()),
                hessian: None,
            }
        }

        fn product(&mut self, _: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            Ok(self.1.chunks_exact(9).map(|row| dot2(row, v)).collect())
        }
    }

    /// The gradient says what the Hessian does to a rigid motion, so the noise
    /// of the other products leaves that alone.
    #[test]
    fn drawn_noise_leaves_the_rigid_motions_of_a_molecule_out() {
        let noise = with_noise(&[0.0; 81], &BENT, true, 1.0, 7).expect("noise");
        assert!(noise.iter().any(|value| value.abs() > 0.1));
        for (motion, _) in rigid_basis(&BENT, &[0.0; 9]).expect("rigid motions") {
            let left: f64 = (0..9)
                .map(|a| dot2(&noise[9 * a..9 * a + 9], &motion) * motion[a])
                .sum();
            assert!(left.abs() < 1e-14, "{left:e}");
        }
    }

    /// With noisy forces the search may keep a node at the position of an older
    /// path. What is stored goes by the path that the Hessians were measured on.
    #[test]
    fn noisy_nodes_are_known_by_their_path() {
        struct Noisy(CoupledWell);
        impl Pes for Noisy {
            fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
                let mut values = self.0.evaluate(xs, n, d, deriv);
                for value in values.gradient.iter_mut().flatten() {
                    *value = (*value * 1e6).round() / 1e6;
                }
                values
            }
            fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
                self.0.product(x, v)
            }
            fn has_directional_second_derivative(&self) -> bool {
                false
            }
        }
        let masses = coupled_masses();
        let v = [0.4, -0.7];
        let older = [0.3, 0.1, -0.2, 0.05];
        let path = older.map(|x| x + 1e-9);
        let mut well = Noisy(CoupledWell::new(1.0));
        let mut measured = |path: &[f64]| {
            let gradient = well.evaluate(path, 2, 2, 1).gradient.expect("gradient");
            let mut counter = crate::counter::CallCounter::default();
            NodalCurvature::surface(&mut well, &masses, false, path, &gradient, &mut counter)
                .expect("Hessians")
        };
        let mut kept = measured(&path);
        let stale = measured(&older);
        (kept.q, kept.f) = (stale.q, stale.f);

        let asked = well.product(&path[..2], &v).expect("product");
        let mut nodes = NodeHessians::new(&mut well, false, true);
        nodes.know(&kept, &path, &masses);
        let read = nodes.product(&path[..2], &v).expect("product");
        for (a, b) in read.iter().zip(&asked) {
            assert!((a - b).abs() <= 1e-14 * b.abs(), "{a} {b}");
        }
        assert_eq!(nodes.products, 0);
        nodes.product(&older[..2], &v).expect("product");
        assert_eq!(nodes.products, 2);
    }

    #[test]
    fn an_outer_field_shows_in_the_rigid_motions() {
        /// Springs whose first atom is held to a point by a weak spring.
        struct Held(Springs, f64);
        impl Pes for Held {
            fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
                let mut values = self.0.evaluate(xs, n, d, deriv);
                if let Some(gradient) = &mut values.gradient {
                    for c in 0..3 {
                        gradient[c] += self.1 * xs[c];
                    }
                }
                values
            }
            fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
                let mut product = self.0.product(x, v)?;
                for c in 0..3 {
                    product[c] += self.1 * v[c];
                }
                Ok(product)
            }
        }
        for (hold, free) in [(0.0, true), (1e-2, false)] {
            let springs = Springs {
                generation: 0,
                stiffness: 0.3,
            };
            let mut surface = Held(springs, hold);
            let gradient = surface.evaluate(&BENT, 1, 9, 1).gradient.expect("gradient");
            let found = rigid_motions_are_free(&mut surface, &[1.0; 9], &BENT, &gradient, 0.9);
            assert_eq!(found.expect("a product"), free, "{hold}");
        }
    }

    #[test]
    fn announced_geometries_are_measured_together() {
        /// Counts how often gradients are asked for, whatever their number.
        struct Asked(Springs, usize);
        impl Pes for Asked {
            fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, _: u8) -> PesDeriv {
                self.1 += 1;
                let rows = xs.chunks_exact(d);
                PesDeriv {
                    energy: vec![0.0; n],
                    gradient: Some(rows.flat_map(|x| self.0.gradient(x)).collect()),
                    hessian: None,
                }
            }
            fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
                self.0.product(x, v)
            }
        }
        let springs = Springs {
            generation: 0,
            stiffness: 0.3,
        };
        let mut surface = Asked(springs, 0);
        let mut nodes = NodeHessians::new(&mut surface, true, true);
        let moved = |by: f64| -> Vec<f64> {
            let mut x = BENT.to_vec();
            x[0] += by;
            x
        };
        // The third and the last one are known by then.
        let points = [moved(0.0), moved(0.1), moved(0.0), moved(0.2), moved(0.1)];
        nodes
            .expect_hessians(
                &mut (0..).map(f64::from).zip(points.iter().cloned().map(Ok)),
                4.0,
            )
            .expect("Hessians");
        assert_eq!((nodes.products, nodes.gradients), (9, 3));
        for x in &points {
            nodes.product(x, &[1.0; 9]).expect("product");
        }
        assert_eq!((nodes.products, nodes.gradients), (9, 3));
        assert_eq!(surface.1, 1);
    }

    /// Curvatures at the places `0, 1, 2, …` of one coordinate.
    struct Listed(Vec<f64>);

    impl Pes for Listed {
        fn evaluate(&mut self, _: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            unreachable!("only products are asked for")
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            Ok(vec![self.0[x[0] as usize] * v[0]])
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// A curvature that jumps beside a time of the course passes for noise until
    /// the place is known. The determinant tells it through a surface that is
    /// only known as a `dyn Pes`, and through a store that keeps no Hessians.
    #[test]
    fn the_place_of_a_jump_reaches_the_store_behind_a_reference() {
        fn tell<P: Pes>(mut surface: P, jumps: &[(f64, f64)], half: f64, count: usize) {
            surface.expect_jumps(jumps);
            let mut points = (0..count).map(|i| (half * i as f64 / 40.0, Ok(vec![i as f64])));
            surface
                .expect_hessians(&mut points, half)
                .expect("Hessians");
        }
        let half = 2.0;
        let curvature = |i: usize| 1.0 + if i > 13 { 5.0e-3 } else { 0.0 };
        let place = (half * 13.0 / 40.0, half * 14.0 / 40.0);
        let mut surface = Listed((0..=40).map(curvature).collect());
        for (jumps, quiet) in [(&[][..], false), (&[place][..], true)] {
            let mut nodes = NodeHessians::new(&mut surface, false, true);
            tell(&mut nodes as &mut dyn Pes, jumps, half, 41);
            let noise = nodes.noise.map_or(0.0, |noise| noise.size);
            assert_eq!(noise < 1.0e-11, quiet, "{jumps:?}: {noise:e}");
        }
        let mut nodes = NodeHessians::new(&mut surface, false, true);
        NodeHessians::<dyn Pes>::new(&mut nodes, false, false).expect_jumps(&[place]);
        assert_eq!(nodes.jumps, [place]);
    }

    /// A course of several grids along the orbit over
    /// `exp(-x² - |x|³/10)` at three times the crossover. Its curvature is exact
    /// and has a corner in the middle. Five times are in it twice, `1e-16` of the
    /// half period apart, as each leg computes them from its own end.
    #[test]
    fn a_time_that_two_legs_reach_counts_once() {
        let half = 18.0;
        let table: Vec<(f64, f64)> = include_str!("../testdata/corner_course_0p1_at_3.txt")
            .lines()
            .map(|line| {
                let (time, curvature) = line.split_once(' ').expect("two columns");
                let number = |text: &str| text.parse::<f64>().expect("a number");
                (number(time), number(curvature))
            })
            .collect();
        let mut surface = Listed(table.iter().map(|(_, curvature)| *curvature).collect());
        let mut nodes = NodeHessians::new(&mut surface, false, true);
        let points = (table.iter().enumerate()).map(|(i, (time, _))| (*time, vec![i as f64]));
        // The later of the two comes with its own grid or with one after it.
        let (even, odd): (Vec<_>, Vec<_>) = points.partition(|(_, x)| x[0] as usize % 2 == 0);
        for part in [even, odd] {
            let mut points = part.into_iter().map(|(time, x)| (time, Ok(x)));
            nodes.expect_hessians(&mut points, half).expect("Hessians");
        }
        assert_eq!((table.len(), nodes.course.len()), (366, 361));
        let noise = nodes.noise.map_or(0.0, |noise| noise.size);
        assert!(noise < 1e-11, "{noise:e}");
    }

    #[test]
    fn a_new_generation_of_the_surface_is_measured_again() {
        let mut v = [1.0; 9];
        v[0] = -1.0;
        let mut springs = Springs {
            generation: 0,
            stiffness: 0.3,
        };
        let mut nodes = NodeHessians::new(&mut springs, true, true);
        let before = nodes.product(&BENT, &v).expect("product");
        nodes.surface.generation = 1;
        nodes.surface.stiffness = 0.6;
        let after = nodes.product(&BENT, &v).expect("product");
        for (a, b) in before.iter().zip(&after) {
            assert!((2.0 * a - b).abs() < 1e-9, "{a} {b}");
        }
        assert_eq!(nodes.products, 6);
        // The one before may have had whole Hessians.
        nodes.whole = true;
        nodes.surface.generation = 2;
        nodes.product(&BENT, &v).expect("product");
        assert!(nodes.rigid_motions_are_exact());
    }

    #[test]
    fn known_hessians_ask_nothing_and_an_inactive_store_asks_every_time() {
        let masses = coupled_masses();
        let path = [0.3, 0.1, -0.2, 0.05];
        let v = [0.4, -0.7];
        let mut well = CoupledWell::new(1.0);
        let gradient = well.evaluate(&path, 2, 2, 1).gradient.expect("gradient");
        let mut counter = crate::counter::CallCounter::default();
        let measured =
            NodalCurvature::surface(&mut well, &masses, false, &path, &gradient, &mut counter)
                .expect("Hessians");
        let asked = well.product(&path[2..], &v).expect("product");

        let mut nodes = NodeHessians::new(&mut well, false, true);
        nodes.know(&measured, &path, &masses);
        let read = nodes.product(&path[2..], &v).expect("product");
        for (a, b) in read.iter().zip(&asked) {
            assert!((a - b).abs() <= 1e-14 * b.abs(), "{a} {b}");
        }
        assert_eq!(nodes.products, 0);

        let mut plain = NodeHessians::new(&mut well, false, false);
        plain.know(&measured, &path, &masses);
        for _ in 0..2 {
            assert_eq!(plain.product(&path[2..], &v).expect("product"), asked);
        }
        assert_eq!(plain.products, 2);
    }
}
