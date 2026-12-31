//! A crossing point beside its own image.
//!
//! A crossing point that has almost the symmetry of the minimum has an image close to it. The
//! vibrations then reach both, and together they carry more than one of them and less than two.
//! The files have the surfaces at the crossing point only. Around the image they are the same
//! surfaces rearranged, and nothing says how the product goes from one to the other. The count
//! here comes from the coordinate between the two, once with a kink of the product in the middle
//! and once with a smooth double well.

use std::f64::consts::LN_2;

use ndarray::Array2;
use rgsafemath_core::{exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};

use super::{CrossingStates, Rearrangement};
use crate::dft::AMU_TO_AU;

/// Points along the coordinate between a crossing point and its image.
const POINTS: usize = 240;
/// Widths of the Gaussian that these points reach beyond the crossing points.
const REACH: f64 = 7.0;
/// Two crossing points that a swap of equal atoms makes are apart when they count this much.
const APART: f64 = 1.95;

/// An image close to a crossing point. The mass-weighted coordinate between them is zero in the
/// middle and positive on the side of the crossing point.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageBeside {
    /// It takes the crossing point to the image.
    pub operation: Rearrangement,
    /// Largest distance of an atom of the image from its place in the crossing point, in bohr.
    pub away: f64,
    /// Half of the mass-weighted distance.
    half: f64,
    /// Curvatures of the reactant and the product.
    curvatures: [f64; 2],
    /// Slope of the product down to the crossing point, in the middle and without its curvature.
    descent: f64,
}

/// What the crossing points that are close together count in a rate.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CountBeside {
    /// Logarithm of what each of them counts. Zero for one that is alone.
    pub ln_each: f64,
    /// Error of this logarithm.
    pub ln_error: f64,
    /// What all of them together count with a kink and with a smooth product. `None` where the
    /// surfaces do not hold the coordinate.
    pub counts: Option<[f64; 2]>,
}

/// Whether the coordinate between the crossing points has levels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Along {
    Levels,
    Classical,
}

impl ImageBeside {
    /// `None` when the product bends up more than the difference of its slopes asks for, so that
    /// both are on the slope of one well. `masses` are those of the atoms of the crossing point.
    pub(super) fn new(
        operation: &Rearrangement,
        away: f64,
        crossing: &[f64],
        masses: &[f64],
        states: &CrossingStates<'_>,
    ) -> Option<Self> {
        let image = operation.apply(crossing, Some(masses));
        let step: Vec<f64> = crossing.iter().zip(&image).map(|(a, b)| a - b).collect();
        let weighted: Vec<f64> = (step.chunks_exact(3).zip(masses))
            .flat_map(|(atom, mass)| atom.iter().map(move |own| own * mass * AMU_TO_AU))
            .collect();
        let whole = exact_dot_f64(&weighted, &step).sqrt();
        let unit: Vec<f64> = step.iter().map(|own| own / whole).collect();
        let half = 0.5 * whole;
        let slopes = states.gradients.map(|slope| exact_dot_f64(&unit, slope));
        let curvatures = states.hessians.map(|hessian| {
            let rows = hessian.chunks_exact(unit.len());
            let along: Vec<f64> = rows.map(|row| exact_dot_f64(row, &unit)).collect();
            exact_dot_f64(&along, &unit)
        });
        let descent = curvatures[1] * half - slopes[1];
        // The image has the opposite slope, so this is the parabola through both.
        let reactant = Some(slopes[0] / half).filter(|own| *own > 0.0);
        (descent > 0.0).then(|| Self {
            operation: operation.clone(),
            away,
            half,
            curvatures: [reactant.unwrap_or(curvatures[0]), curvatures[1]],
            descent,
        })
    }

    /// Whether it is the crossing of another bond. Behind it the product falls as the file says,
    /// and not into a well that both share.
    fn is_of_another_bond(&self) -> bool {
        let mut places = self.operation.places.iter().enumerate();
        places.any(|(own, place)| own != *place)
    }

    /// Logarithms of the two counts of [`CountBeside`] for this image and the crossing point.
    fn ln_counts(&self, beta: f64, on_product: f64, along: Along) -> Option<[f64; 2]> {
        let [reactant, product] = self.curvatures;
        if along == Along::Levels && !(on_product > 0.0 && on_product < 1.0) {
            return None;
        }
        let curvature = (1.0 - on_product) * reactant + on_product * product.max(0.0);
        if !(curvature > 0.0 && curvature.is_finite()) {
            return None;
        }
        let frequency = curvature.sqrt();
        let width = (1.0 / (beta * curvature) + 0.5 / frequency).sqrt();
        let reach = self.half + REACH * width;
        let step = 2.0 * reach / (POINTS - 1) as f64;
        let places: Vec<f64> = (0..POINTS).map(|k| k as f64 * step - reach).collect();
        let parabola = |curvature: f64, y: f64| 0.5 * curvature * y * y;
        let on = |shape: &dyn Fn(f64) -> f64| -> Vec<f64> {
            let energy = |y: &f64| parabola(product, *y) - self.descent * shape(*y);
            places.iter().map(energy).collect()
        };
        // `|y|` near the crossing points to second order, and smooth in the middle.
        let smooth = |y: f64| {
            let square = (y / self.half).powi(2);
            self.half * (0.375 + 0.75 * square - 0.125 * square * square)
        };
        let products = [on(&|y| y), on(&f64::abs), on(&smooth)];
        let start: Vec<f64> = places.iter().map(|y| parabola(reactant, *y)).collect();
        let times = [(1.0 - on_product) * beta, on_product * beta];
        let logs = match along {
            Along::Levels => {
                let start = Propagator::new(&start, step, times[0]);
                products.map(|own| start.ln_trace(&Propagator::new(&own, step, times[1])))
            }
            Along::Classical => products.map(|own| {
                let energies = start.iter().zip(&own);
                ln_sum(energies.map(|(a, b)| -times[0] * a - times[1] * b))
            }),
        };
        let [kink, smooth] = [logs[1] - logs[0], logs[2] - logs[0]];
        if self.is_of_another_bond() && exp_certified(kink) >= APART {
            // Each of them has its own product, and there are no more than two.
            return Some([kink.min(LN_2); 2]);
        }
        (kink.is_finite() && smooth.is_finite()).then_some([kink, smooth])
    }
}

/// What a crossing point and the `images` beside it count, when the path is on the product for the
/// share `on_product` of the thermal time.
pub fn count_beside(
    images: &[ImageBeside],
    beta: f64,
    on_product: f64,
    along: Along,
) -> CountBeside {
    if images.is_empty() {
        return CountBeside::default();
    }
    let all = ln_certified(1.0 + images.len() as f64);
    let found = images
        .iter()
        .map(|own| own.ln_counts(beta, on_product, along));
    let Some(found) = found.collect::<Option<Vec<_>>>() else {
        return CountBeside {
            ln_each: 0.0,
            ln_error: all,
            counts: None,
        };
    };
    // Each image adds what it does not have in common with the first crossing point.
    let more: Vec<f64> = found
        .iter()
        .map(|[kink, _]| exp_certified(*kink) - 1.0)
        .collect();
    let kink = 1.0 + exact_sum_f64(&more);
    // This is an upper bound. In a lower one every crossing point has the same with the others.
    let common: Vec<f64> = more.iter().map(|own| (1.0 - own).max(0.0)).collect();
    let least = kink - 0.5 * (images.len() as f64 - 1.0) * exact_sum_f64(&common);
    let of_several = ln_certified((kink / least.max(1.0)).max(1.0));
    let apart: Vec<f64> = found.iter().map(|[kink, smooth]| smooth - kink).collect();
    let away: Vec<f64> = apart.iter().map(|own| own.abs()).collect();
    CountBeside {
        ln_each: ln_certified(kink) - all,
        ln_error: exact_sum_f64(&away) + of_several,
        counts: Some([kink, kink * exp_certified(exact_sum_f64(&apart))]),
    }
}

/// `ln` of the sum of the exponentials.
fn ln_sum(logs: impl Iterator<Item = f64> + Clone) -> f64 {
    let largest = logs.clone().fold(f64::NEG_INFINITY, f64::max);
    let parts: Vec<f64> = logs.map(|own| exp_certified(own - largest)).collect();
    largest + ln_certified(exact_sum_f64(&parts))
}

/// `exp(-time H)` between the points of one mass-weighted coordinate, up to a factor.
///
/// All of its entries are positive, so its products lose no digits. The levels of a steep product
/// would: their weights differ by more than a double can hold in the overlaps.
struct Propagator {
    entries: Array2<f64>,
    ln_factor: f64,
}

impl Propagator {
    /// The square of the shortest one, again and again. Its time is between two and four squares
    /// of `step`, because the points do not resolve the motion in a shorter one.
    fn new(surface: &[f64], step: f64, time: f64) -> Self {
        let mut squares = 0;
        let mut short = time;
        while short >= 4.0 * step * step {
            short *= 0.5;
            squares += 1;
        }
        let least = surface.iter().copied().fold(f64::INFINITY, f64::min);
        let half = |energy: &f64| exp_certified(-0.5 * short * (energy - least));
        let weights: Vec<f64> = surface.iter().map(half).collect();
        let moved = |k: usize| exp_certified(-0.5 * (k as f64 * step).powi(2) / short);
        let moves: Vec<f64> = (0..surface.len()).map(moved).collect();
        let mut entries = Array2::from_shape_fn((surface.len(), surface.len()), |(i, j)| {
            weights[i] * weights[j] * moves[i.abs_diff(j)]
        });
        let mut ln_factor = 0.0;
        for _ in 0..squares {
            entries = entries.dot(&entries);
            let largest = entries.iter().copied().fold(0.0, f64::max);
            entries /= largest;
            ln_factor = 2.0 * ln_factor + ln_certified(largest);
        }
        Self {
            entries,
            ln_factor: ln_factor - time * least,
        }
    }

    /// `ln Tr` of the product with `other`, which has the same points.
    fn ln_trace(&self, other: &Self) -> f64 {
        let rows = self.entries.rows().into_iter().zip(other.entries.rows());
        let parts: Vec<f64> = rows.map(|(a, b)| a.dot(&b)).collect();
        self.ln_factor + other.ln_factor + ln_certified(exact_sum_f64(&parts))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(curvatures: [f64; 2], descent: f64, half: f64) -> ImageBeside {
        ImageBeside {
            operation: Rearrangement {
                places: vec![0],
                reflected: true,
            },
            away: 0.1,
            half,
            curvatures,
            descent,
        }
    }

    /// Against matrix exponentials of the same traces from another program.
    #[test]
    fn the_counts_are_those_of_the_traces() {
        let known = [
            (
                ([3.3216306e-6, 1.8684172e-6], 2.5e-5, 12.0),
                (1052.587, 0.3),
                [1.129825, 0.996801],
            ),
            (
                ([2.9894675e-7, 1.6815755e-7], 6e-6, 20.0),
                (4210.349, 0.25),
                [1.178772, 0.985910],
            ),
            (
                ([3.3484112e-7, 3.3484112e-7], 1e-5, 3.0),
                (1578.881, 0.25),
                [1.140936, 0.171329],
            ),
        ];
        for ((curvatures, descent, half), (beta, share), counts) in known {
            let own = image(curvatures, descent, half);
            let found = own
                .ln_counts(beta, share, Along::Levels)
                .unwrap()
                .map(f64::exp);
            for (a, b) in found.iter().zip(counts) {
                assert!((a - b).abs() < 1e-4, "{found:?} {counts:?}");
            }
        }
    }

    /// Heavy atoms have no levels to see, and each crossing point far from the other is whole.
    #[test]
    fn the_counts_have_the_classical_and_the_separate_limit() {
        let heavy = image([1e-10, 0.8e-10], 2e-8, 200.0);
        let [levels, classical] = [Along::Levels, Along::Classical]
            .map(|along| heavy.ln_counts(2000.0, 0.4, along).unwrap().map(f64::exp));
        assert!(
            (levels[0] - classical[0]).abs() < 1e-3,
            "{levels:?} {classical:?}"
        );
        assert!(levels[0] > 1.0 && levels[0] < 1.2, "{levels:?}");

        // Each well of the product is around its own crossing point.
        let [curvature, half] = [3e-6, 80.0];
        let far = image([curvature; 2], curvature * half * 1.5, half);
        let far = far
            .ln_counts(2000.0, 0.5, Along::Levels)
            .unwrap()
            .map(f64::exp);
        assert!((far[0] - 2.0).abs() < 0.01, "{far:?}");
    }

    /// Across a steep product the weights of the levels span more than the digits of a double.
    #[test]
    fn far_crossings_on_a_steep_product_count_as_two() {
        for (half, beta) in [(3.0, 6.0), (4.2, 6.0), (4.5, 10.0), (5.5, 20.0)] {
            let own = image([1.0, 0.0], 2.0 * half, half);
            let found = own
                .ln_counts(beta, 1.0 / 3.0, Along::Levels)
                .unwrap()
                .map(f64::exp);
            assert!((found[0] - 2.0).abs() < 1e-4, "{half} {beta} {found:?}");
        }
    }

    #[test]
    fn a_count_that_is_not_known_has_an_error_of_all_crossings() {
        let own = image([1e-6; 2], 1e-5, 5.0);
        let twice = std::f64::consts::LN_2;
        for (images, share, error) in [
            (vec![own.clone()], 1.3, twice),
            (vec![image([-2e-6, 1e-7], 1e-5, 5.0)], 0.3, twice),
            (vec![own.clone(); 2], -0.2, 3.0_f64.ln()),
        ] {
            let found = count_beside(&images, 1000.0, share, Along::Levels);
            assert_eq!((found.ln_each, found.counts), (0.0, None));
            assert!((found.ln_error - error).abs() < 1e-12);
        }
        assert_eq!(
            count_beside(&[], 1000.0, 0.4, Along::Levels),
            CountBeside::default()
        );
    }

    /// Classically the count is the integral of the largest one of several densities, and the
    /// bounds hold for any of them.
    #[test]
    fn the_error_of_three_crossings_holds_what_they_have_in_common() {
        let (curvature, half, beta) = (1.0, 0.8, 1.0);
        let pair = image([curvature, 0.0], 2.0 * half, half);
        let found = count_beside(&vec![pair; 2], beta, 0.5, Along::Classical);
        // The three corners of a triangle with sides of two halves, in a round Gaussian each.
        let away = 2.0 * half / 3.0_f64.sqrt();
        let corners = [0.0, 1.0, 2.0].map(|k: f64| {
            let angle = 2.0 * std::f64::consts::PI * k / 3.0;
            [away * angle.cos(), away * angle.sin()]
        });
        let (step, width) = (0.02, 0.5 * beta * curvature);
        let mut whole = 0.0;
        for (i, j) in (-400..=400).flat_map(|i| (-400..=400).map(move |j| (i, j))) {
            let place = [i, j].map(|k| f64::from(k) * step);
            let near = corners
                .iter()
                .map(|own| (place[0] - own[0]).powi(2) + (place[1] - own[1]).powi(2));
            whole += (-0.5 * width * near.fold(f64::INFINITY, f64::min)).exp();
        }
        whole *= step * step * width / (2.0 * std::f64::consts::PI);
        let [kink, _] = found.counts.unwrap();
        assert!(
            whole < kink && kink * (-found.ln_error).exp() < whole,
            "{whole} {found:?}"
        );
    }

    /// The other bond of a molecule A-B-A breaks at the image. A mirror image of the same shape
    /// keeps the error, because the product can have a well there.
    #[test]
    fn the_crossings_of_two_bonds_count_in_full_when_they_are_apart() {
        let mut bond = image([1.0, 0.0], 4.0, 2.0);
        let count = |own: &ImageBeside, beta: f64| {
            count_beside(&vec![own.clone(); 2], beta, 1.0 / 3.0, Along::Levels)
        };
        // The smooth product hides the crossing points from each other, and more so for three.
        let hidden = count(&bond, 6.0);
        assert!(hidden.ln_error > 10.0, "{hidden:?}");
        assert!(hidden.counts.unwrap()[1] > 0.0, "{hidden:?}");
        bond.operation.places = vec![1, 0];
        let apart = count(&bond, 6.0);
        assert!(
            apart.ln_each.abs() < 1e-3 && apart.ln_error < 1e-3,
            "{apart:?}"
        );
        bond.half = 0.3;
        bond.descent = 0.6;
        let close = count(&bond, 1.0);
        assert!(close.ln_each < -0.1 && close.ln_error > 0.0, "{close:?}");
    }
}
