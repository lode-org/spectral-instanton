//! What two crossing points leave open that are close to each other.
//!
//! The rate adds the crossings as if none knew of the other. The exact rate of two that are less
//! than two widths of the vibration between them apart has one to two times that of one, and less
//! where the two ways cancel. The limits come from exact rates of two coordinates.

use rgsafemath_core::{exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};

use super::reach::mean_square;
use crate::nonadiabatic_lobatto::RigidSplit;

/// Distances in widths of the vibration from which two crossings have a smaller error, and the
/// error of the logarithm of their rate below it.
const APART: [(f64, f64); 2] = [(4.0, 0.2), (3.0, 0.3)];
/// The distance below which the two are not certain to add.
const TOGETHER: f64 = 1.6;
/// Error below this distance.
const ONE_OR_TWO: f64 = 0.7;
/// The same where the other vibrations hold less than `k_B T` of the barrier, so that the two ways
/// can cancel.
const CANCELLED: f64 = 1.6;

/// Distance in widths of the zero-point vibration from which a far image has no part in the error.
/// The overlap is below 0.05 there.
const NO_OVERLAP: f64 = 5.0;

/// The reactant between a crossing point and its image.
#[derive(Clone, Copy, Debug)]
pub(super) struct CloseImage {
    /// Largest distance of an atom from its place in the image, in bohr.
    pub(super) away: f64,
    /// Square of the mass-weighted way.
    square: f64,
    /// Second derivative of the energy along this way.
    curvature: f64,
    /// Energy in the middle above the minimum.
    middle: f64,
    /// Whether the distance in bohr alone makes the two different crossings.
    pub(super) is_far: bool,
}

/// The error that two close crossings add to the logarithm of the rate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Overlap {
    pub(super) ln_error: f64,
    /// [`CloseImage::away`] and [`CloseImage::is_far`] of the image.
    pub(super) away: f64,
    pub(super) is_far: bool,
    /// Distance in widths of the vibration, where it is known: of the zero-point one for a far
    /// image, and of that at the temperature for the others.
    pub(super) widths: Option<f64>,
    /// Whether it is open how many crossings the rate has.
    pub(super) is_open: bool,
}

impl CloseImage {
    /// From the way to the image, and the energy above the minimum, the gradient and the Hessian
    /// of the reactant at the crossing point. The way also turns and moves the molecule, which
    /// `split` takes out.
    pub(super) fn new(
        step: &[f64],
        masses: &[f64],
        split: &RigidSplit,
        energy: f64,
        gradient: &[f64],
        hessian: &[f64],
    ) -> Self {
        let weighted: Vec<f64> = step.iter().zip(masses).map(|(x, m)| x * m.sqrt()).collect();
        let columns = split.internal.columns().into_iter();
        let parts = columns.map(|column| exact_dot_f64(&column.to_vec(), &weighted).powi(2));
        let square = exact_sum_f64(&parts.collect::<Vec<_>>());
        let rows = hessian.chunks_exact(step.len());
        let along: Vec<f64> = rows.map(|row| exact_dot_f64(row, step)).collect();
        let second = exact_dot_f64(&along, step);
        let atoms = step.chunks_exact(3).map(|x| exact_dot_f64(x, x));
        Self {
            away: atoms.fold(0.0, f64::max).sqrt(),
            square,
            curvature: second / square,
            middle: energy + 0.5 * exact_dot_f64(gradient, step) + 0.125 * second,
            is_far: false,
        }
    }

    /// `None` where the two do not know of each other. That is so for a far image too when the
    /// straight way to it has no vibration, as between two places of a group that turns.
    ///
    /// The error of a far image is the overlap of two packets of the zero-point vibration, one at
    /// each crossing point. It has no number that was fitted. At a high temperature the thermal
    /// width would be the wrong one, because two crossings of a classical vibration simply add.
    fn overlap(&self, beta: f64) -> Option<Overlap> {
        let widths = (self.curvature > 0.0).then(|| {
            let frequency = self.curvature.sqrt();
            let width = if self.is_far {
                0.5 / frequency
            } else {
                mean_square(frequency, beta)
            };
            (self.square / width).sqrt()
        });
        let is_open = widths.is_none_or(|widths| widths < TOGETHER);
        let ln_error = if is_open {
            if widths.is_some() && beta * self.middle >= 1.0 {
                ONE_OR_TWO
            } else {
                CANCELLED
            }
        } else if let (true, Some(widths)) = (self.is_far, widths) {
            exp_certified(-0.125 * widths * widths)
        } else {
            let below = APART.iter().filter(|(from, _)| widths < Some(*from));
            below.map(|(_, error)| *error).last().unwrap_or(0.0)
        };
        let is_apart = self.is_far && widths.is_none_or(|widths| widths >= NO_OVERLAP);
        (!is_apart).then_some(Overlap {
            ln_error,
            away: self.away,
            is_far: self.is_far,
            widths,
            is_open,
        })
    }
}

/// The overlap of a crossing point with all these images, by the one with the largest error.
pub(super) fn overlap(images: &[CloseImage], beta: f64) -> Option<Overlap> {
    let all = images.iter().filter_map(|image| image.overlap(beta));
    let all: Vec<Overlap> = all.collect();
    let more = ln_certified(1.0 + all.len() as f64) / std::f64::consts::LN_2;
    let worst = all
        .into_iter()
        .max_by(|a, b| a.ln_error.total_cmp(&b.ln_error))?;
    Some(Overlap {
        ln_error: more * worst.ln_error,
        ..worst
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The error of A-B-A with springs between B and A at 300 K, with the image so many widths of
    /// the antisymmetric stretch away and this energy in the middle in `k_B T`.
    fn found(widths: f64, middle: f64) -> Overlap {
        let (frequency, beta, outer, center) = (4.556e-3_f64, 1052.6, 29166.0, 365_671.0);
        let masses = [[outer; 3], [center; 3], [outer; 3]].concat();
        let line = [0.0, 0.0, -3.6, 0.0, 0.0, 0.0, 0.0, 0.0, 3.6];
        // The ends move by `far` and the center does not, so the center of mass moves too.
        let reduced = 2.0 * outer * center / (2.0 * outer + center);
        let far = widths * (mean_square(frequency, beta) / reduced).sqrt();
        let step = [0.0, 0.0, far, 0.0, 0.0, 0.0, 0.0, 0.0, far];
        let spring = 0.5 * reduced * frequency * frequency;
        let mut hessian = [0.0; 81];
        for (row, column, sign) in [
            (2, 2, 1.0),
            (2, 5, -1.0),
            (5, 2, -1.0),
            (5, 5, 2.0),
            (5, 8, -1.0),
            (8, 5, -1.0),
            (8, 8, 1.0),
        ] {
            hessian[9 * row + column] = sign * spring;
        }
        let half = 0.5 * spring * far;
        let slope = [0.0, 0.0, -half, 0.0, 0.0, 2.0 * half, 0.0, 0.0, -half];
        let energy = middle / beta + 0.25 * spring * far * far;
        let split = RigidSplit::new(&line, &masses, true).unwrap();
        let image = CloseImage::new(&step, &masses, &split, energy, &slope, &hessian);
        overlap(&[image], beta).unwrap()
    }

    #[test]
    fn the_error_grows_as_two_crossings_come_together() {
        for (widths, middle, error, is_open) in [
            (4.1, 0.0, 0.0, false),
            (3.9, 0.0, 0.2, false),
            (2.9, 0.0, 0.3, false),
            (1.7, 0.0, 0.3, false),
            (1.5, 1.1, 0.7, true),
            (1.5, 0.9, 1.6, true),
            (0.1, 5.0, 0.7, true),
        ] {
            let own = found(widths, middle);
            assert_eq!((own.ln_error, own.is_open), (error, is_open), "{widths}");
            assert!((own.widths.unwrap() - widths).abs() < 1e-9);
        }
    }

    #[test]
    fn three_crossings_have_more_error_than_two() {
        let image = CloseImage {
            away: 0.1,
            square: 1.0,
            curvature: -1.0,
            middle: 1.0,
            is_far: false,
        };
        assert_eq!(overlap(&[], 1.0), None);
        let two = overlap(&[image], 1.0).unwrap();
        assert_eq!((two.ln_error, two.widths, two.is_open), (1.6, None, true));
        let three = overlap(&[image; 2], 1.0).unwrap().ln_error;
        assert!((three - 1.6 * 3.0_f64.log2()).abs() < 1e-12, "{three}");
    }

    #[test]
    fn a_far_image_counts_only_where_the_vibration_reaches_it() {
        // Two widths of the zero-point vibration are less than one thermal width here.
        let (frequency, beta) = (0.01_f64, 20.0);
        let image = |widths: f64, is_far: bool| {
            let width = if is_far {
                0.5 / frequency
            } else {
                mean_square(frequency, beta)
            };
            CloseImage {
                away: 0.3,
                square: widths * widths * width,
                curvature: frequency * frequency,
                middle: 0.0,
                is_far,
            }
        };
        for (widths, error, is_open) in [
            (1.5, CANCELLED, true),
            (2.0, (-0.5_f64).exp(), false),
            (4.0, (-2.0_f64).exp(), false),
        ] {
            let found = overlap(&[image(widths, true)], beta).unwrap();
            assert!((found.ln_error - error).abs() < 1e-12, "{widths}");
            assert_eq!(found.is_open, is_open, "{widths}");
        }
        let flat = CloseImage {
            curvature: -1e-4,
            ..image(2.0, true)
        };
        assert_eq!(overlap(&[image(5.1, true), flat], beta), None);
        let [near, apart] = [image(3.5, false), image(5.1, true)];
        assert_eq!(overlap(&[near, apart], beta), overlap(&[near], beta));
    }
}
