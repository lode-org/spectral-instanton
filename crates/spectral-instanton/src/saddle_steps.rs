//! The vibrations of the saddle from products whose step suits the noise of the forces.
//!
//! Every geometry of the orbit has its own small share in `ln κ`, and the noise of its
//! products averages out over many of them. The saddle is one geometry with a share as
//! large as that of the whole orbit, so its products are measured once more along the
//! vibrations that the first ones gave, each with the step that fits it.
//!
//! The noise of the forces is divided by the step `h`, and the error of a product from four
//! forces grows as `h⁴`. The best step is where the two are equal. Products with `h`, `2h`,
//! `4h` and so on along one direction show both: the first shrinks by half from one to the
//! next, and the second grows by 16.

use crate::cbe::{saddle_log_2sinh, SaddleModes};
use crate::forcegate::LARGEST_ENERGY_JUMP;
use crate::linalg;
use crate::pes::ForceDifference;
use crate::spectral::log_two_sinh;
use crate::workflow::fourth_order;
use crate::{Pes, SiError};

/// Half widths of the first differences of a vibration, by the step of the run. They are
/// those of its products and of one with twice the step.
const FIRST: [f64; 3] = [1.0, 2.0, 4.0];
/// Those that follow where the first ones show that it matters.
const LONGER: [f64; 3] = [8.0, 16.0, 32.0];
/// What twice the step multiplies the error of a product by.
const GROWTH: f64 = 16.0;
/// The same for [`ForceDifference::misfit`].
const MISFIT_GROWTH: f64 = 8.0;
/// Variance of the difference of two products next to each other, by that of the first one,
/// where each force has noise of its own. The two have the forces of one step in common:
/// `(4² + 5²/2² + 1/4²) / (4² + 1/2²)`.
const APART: f64 = 357.0 / 260.0;
/// Standard deviations of the noise in the error of the sum. The noise comes from a few gaps, so
/// two of them leave out more than 5 % of the sums.
const NOISE_ERRORS: f64 = 3.0;

/// The sum over the vibrations with the products of this module.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Steadied {
    /// The curvatures, the unstable one among them.
    pub values: Vec<f64>,
    /// What `Σ ln 2 sinh(βω/2)` changes by.
    pub change: f64,
    /// Error of the sum after that.
    pub error: f64,
}

/// A product with one of the steps.
#[derive(Debug)]
struct Chosen {
    product: Vec<f64>,
    /// Standard deviation of its component along the direction from the noise of the forces.
    noise: f64,
    /// Error of that component from the step.
    step: f64,
}

/// The sum over the vibrations of `saddle` at `x`. There is none where the new products change it
/// by no more than `tol`, so a surface without noise keeps every digit, and none where the
/// products are not differences of forces with a step that the run chooses.
///
/// The rate stands without this, so a call that fails here ends it and is no error.
pub(crate) fn steadied<P: Pes + ?Sized>(
    pes: &mut P,
    x: &[f64],
    masses: &[f64],
    saddle: &SaddleModes,
    beta: f64,
    tol: f64,
) -> Option<Steadied> {
    measured(pes, x, masses, saddle, beta, tol).unwrap_or_default()
}

fn measured<P: Pes + ?Sized>(
    pes: &mut P,
    x: &[f64],
    masses: &[f64],
    saddle: &SaddleModes,
    beta: f64,
    tol: f64,
) -> Result<Option<Steadied>, SiError> {
    let term = |curvature: f64| log_two_sinh(0.5 * beta * curvature.sqrt());
    let directions: Vec<Vec<f64>> = (saddle.vectors.iter())
        .map(|mode| mode.iter().zip(masses).map(|(u, m)| u / m.sqrt()).collect())
        .collect();
    let mut ask = |v: &[f64], widths: &[f64]| {
        let found = pes.force_differences(x, v, widths)?;
        Ok::<_, SiError>(found.unwrap_or_default())
    };

    let mut differences = Vec::with_capacity(directions.len());
    let (mut change, mut apart) = (0.0, 0.0);
    for (v, before) in directions.iter().zip(&saddle.values) {
        let mut first = Vec::with_capacity(FIRST.len() + LONGER.len());
        take_fitting(&mut first, ask(v, &FIRST)?);
        let [near, middle, far] = &first[..] else {
            return Ok(None);
        };
        if *before > 0.0 {
            let here = dot(v, &fourth_order(&near.product, &middle.product));
            let longer = dot(v, &fourth_order(&middle.product, &far.product));
            if here <= 0.0 || longer <= 0.0 {
                // A soft mode whose sign the noise hides.
                apart = f64::INFINITY;
            } else {
                change += term(here)? - term(*before)?;
                apart += (term(longer)? - term(here)?).abs();
            }
        }
        differences.push(first);
    }
    if change.abs() <= tol && apart <= tol {
        return Ok(None);
    }

    let mut chosen = Vec::with_capacity(directions.len());
    for (v, mut all) in directions.iter().zip(differences) {
        for width in LONGER {
            // A geometry far out can be one that the engine does not get through.
            let more = ask(v, &[width]).unwrap_or_default();
            if !take_fitting(&mut all, more) {
                break;
            }
        }
        let products: Vec<Vec<f64>> = all.into_iter().map(|one| one.product).collect();
        chosen.push(choose(v, &products));
    }
    let count = chosen.len();
    let mut projected = vec![0.0; count * count];
    for (column, one) in chosen.iter().enumerate() {
        for (row, v) in directions.iter().enumerate() {
            let half = 0.5 * dot(v, &one.product);
            projected[row * count + column] += half;
            projected[column * count + row] += half;
        }
    }
    let (values, _) = linalg::eigh(&projected, count)?;
    let unstable = |values: &[f64]| values.iter().filter(|value| **value <= 0.0).count();
    if unstable(&values) != unstable(&saddle.values) {
        return Ok(None);
    }
    let (mut squares, mut steps) = (0.0, 0.0);
    for (k, (one, before)) in chosen.iter().zip(&saddle.values).enumerate() {
        if *before <= 0.0 {
            continue;
        }
        let curvature = projected[k * count + k];
        let lowest = curvature - NOISE_ERRORS * one.noise - one.step;
        if lowest <= 0.0 {
            // The noise can be all of this curvature with the best step too.
            return Ok(None);
        }
        // The slope of a term is largest at the lowest curvature.
        let slope =
            (term(curvature)? - term(lowest)?) / (curvature - lowest).max(f64::MIN_POSITIVE);
        squares += (NOISE_ERRORS * slope * one.noise).powi(2);
        steps += slope * one.step;
    }
    let change = saddle_log_2sinh(&values, beta)? - saddle_log_2sinh(&saddle.values, beta)?;
    let error = squares.sqrt() + steps;
    let found = change.abs() > tol && change.is_finite() && error.is_finite();
    Ok(found.then_some(Steadied {
        values,
        change,
        error,
    }))
}

/// Takes those of `found` that come before a jump of the energy to another electronic state, each
/// with twice the step of the one before it. Whether there was one at all.
///
/// Far out the energy misses the integral of the forces on a smooth surface too. That is known
/// from the difference before.
fn take_fitting(all: &mut Vec<ForceDifference>, found: Vec<ForceDifference>) -> bool {
    let before = all.len();
    for one in found {
        let smooth = all.last().map_or(0.0, |last| MISFIT_GROWTH * last.misfit);
        let fits = (one.misfit - smooth).abs() <= LARGEST_ENERGY_JUMP;
        if !fits {
            break;
        }
        all.push(one);
    }
    all.len() > before
}

/// The product along `v` with the step where its noise and the error of the step together are
/// least. `differences` are those with the half widths `1, 2, 4 …`, at least three of them.
fn choose(v: &[f64], differences: &[Vec<f64>]) -> Chosen {
    let mut products: Vec<Vec<f64>> = (differences.windows(2))
        .map(|pair| fourth_order(&pair[0], &pair[1]))
        .collect();
    let gaps: Vec<Vec<f64>> = (products.windows(2))
        .map(|pair| pair[0].iter().zip(&pair[1]).map(|(a, b)| a - b).collect())
        .collect();
    // The noise of a product with the step 1, from what a gap has beside the share of the next
    // one that a smooth surface leaves in it.
    let samples = (gaps.len() - 1).max(1);
    let rest = |at: usize| -> Vec<f64> {
        let next = gaps.get(at + 1);
        let smooth = |a: usize| next.map_or(0.0, |next| next[a] / GROWTH);
        (gaps[at].iter().enumerate())
            .map(|(a, gap)| (gap - smooth(a)) * width(at) / APART.sqrt())
            .collect()
    };
    let size = dot(v, v);
    let (mut of_all, mut along) = (0.0, 0.0);
    for at in 0..samples {
        let rest = rest(at);
        of_all += dot(&rest, &rest) / rest.len() as f64;
        along += dot(v, &rest).powi(2) / size;
    }
    // Noise of the same size in every component has many samples. A jump of the force can be
    // along the direction.
    let noise = (size * of_all.max(along) / samples as f64).sqrt();
    let step = |at: usize| match gaps.get(at) {
        Some(gap) => dot(v, gap).abs() / (GROWTH - 1.0),
        None => dot(v, &gaps[at - 1]).abs() * GROWTH / (GROWTH - 1.0),
    };
    let error = |at: usize| noise / width(at) + step(at);
    let best = (0..products.len())
        .min_by(|a, b| error(*a).total_cmp(&error(*b)))
        .unwrap_or(0);
    Chosen {
        product: products.swap_remove(best),
        noise: noise / width(best),
        step: step(best),
    }
}

/// Half width of the difference `at` by the first one.
fn width(at: usize) -> f64 {
    2.0_f64.powi(at as i32)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pes::PesDeriv;

    const BETA: f64 = 1500.0;
    const TOL: f64 = 5e-5;

    /// A barrier with two vibrations that have terms of higher order, and forces with noise.
    struct Rough {
        noise: f64,
        /// Largest displacement that the surface answers.
        reach: f64,
        differences: bool,
        calls: u64,
    }

    impl Rough {
        fn gradient(&mut self, x: &[f64]) -> Vec<f64> {
            self.calls += 1;
            let smooth = [
                -0.02 * x[0],
                0.05 * x[1] * (1.0 + 0.5 * x[1].powi(2) + 0.3 * x[1].powi(4)),
                0.3 * x[2] * (1.0 + 1.1 * x[2].powi(2) + 0.9 * x[2].powi(4)),
            ];
            let mut state = x.iter().fold(self.calls, |state, x| {
                (state ^ x.to_bits()).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (state >> 29)
            });
            let mut even = || {
                state = state
                    .wrapping_mul(0x5851_f42d_4c95_7f2d)
                    .wrapping_add(0x1405_7b7e_f767);
                (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            };
            // Six even numbers have the variance ½.
            (smooth.into_iter())
                .map(|g| {
                    g + self.noise * std::f64::consts::SQRT_2 * (0..6).map(|_| even()).sum::<f64>()
                })
                .collect()
        }
    }

    impl Pes for Rough {
        fn evaluate(&mut self, _: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            unreachable!("only differences are asked for")
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }

        fn force_differences(
            &mut self,
            x: &[f64],
            v: &[f64],
            widths: &[f64],
        ) -> Result<Option<Vec<ForceDifference>>, SiError> {
            if !self.differences {
                return Ok(None);
            }
            let length = dot(v, v).sqrt();
            let one = |width: &f64| {
                let h = 5e-3 * width;
                if h > self.reach {
                    return Err(SiError::runtime("no convergence"));
                }
                let mut at = |h: f64| {
                    let x: Vec<f64> = x.iter().zip(v).map(|(x, v)| x + h * v / length).collect();
                    self.gradient(&x)
                };
                let (plus, minus) = (at(h), at(-h));
                let both = plus.iter().zip(&minus);
                Ok(ForceDifference {
                    product: both.map(|(a, b)| (a - b) / (2.0 * h) * length).collect(),
                    // As a stiff bond has it: too much for the third difference by itself.
                    misfit: 10.0 * h.powi(3),
                })
            };
            widths.iter().map(one).collect::<Result<_, _>>().map(Some)
        }
    }

    fn rough(noise: f64) -> Rough {
        Rough {
            noise,
            reach: 1.0,
            differences: true,
            calls: 0,
        }
    }

    const MASSES: [f64; 3] = [1800.0, 1800.0, 20_000.0];

    fn exact() -> [f64; 3] {
        [-0.02 / MASSES[0], 0.05 / MASSES[1], 0.3 / MASSES[2]]
    }

    /// The vibrations as products with an error of `noise` in the forces give them.
    fn found(error: [f64; 2]) -> SaddleModes {
        let [unstable, soft, stiff] = exact();
        let axis = |k: usize| (0..3).map(|a| f64::from(u8::from(a == k))).collect();
        SaddleModes {
            mode: axis(0),
            values: vec![unstable, soft * (1.0 + error[0]), stiff * (1.0 + error[1])],
            vectors: (0..3).map(axis).collect(),
            products: 3,
            enclosure: None,
        }
    }

    fn sum(values: &[f64]) -> f64 {
        saddle_log_2sinh(values, BETA).expect("sum")
    }

    #[test]
    fn forces_without_noise_keep_the_sum() {
        let mut pes = rough(0.0);
        let x = [0.0; 3];
        let none = steadied(&mut pes, &x, &MASSES, &found([0.0; 2]), BETA, TOL);
        assert_eq!((none, pes.calls), (None, 18));
        // A surface with products of its own is not asked again.
        pes.differences = false;
        let none = steadied(&mut pes, &x, &MASSES, &found([0.1; 2]), BETA, TOL);
        assert_eq!((none, pes.calls), (None, 18));
    }

    /// The sum gets nearer to the right one, and the error holds what is left. Where the longest
    /// geometries fail, the others do.
    #[test]
    fn longer_steps_take_the_noise_out_of_the_sum() {
        let right = sum(&exact());
        for (noise, reach) in [(1e-8, 1.0), (1e-7, 1.0), (1e-6, 1.0), (1e-6, 0.05)] {
            let (mut before, mut after, mut held, mut rows) = (0.0, 0.0, 0, 0);
            for draw in 0..200 {
                let mut pes = Rough {
                    calls: 1000 * draw,
                    reach,
                    ..rough(noise)
                };
                // What the step of the run leaves in a product.
                let entry = noise * 0.95 / 5e-3;
                let sign = if draw % 2 == 0 { 1.0 } else { -1.0 };
                let modes = found([sign * entry / 0.05, sign * entry / 0.3]);
                let old = sum(&modes.values) - right;
                let new = steadied(&mut pes, &[0.0; 3], &MASSES, &modes, BETA, TOL);
                let Some(new) = new else { continue };
                let left = old + new.change;
                rows += 1;
                before += old * old;
                after += left * left;
                held += usize::from(left.abs() <= new.error);
            }
            assert!(rows > 150, "{noise}: {rows}");
            let gain = f64::sqrt(before / after);
            let least = if reach < 1.0 { 1.5 } else { 2.5 };
            assert!(gain > least, "{noise} {reach}: {gain}");
            assert!(held * 20 >= rows * 19, "{noise}: {held} of {rows}");
        }
    }

    /// The misfit of a smooth surface grows with the cube of the step, that of a jump does not.
    #[test]
    fn only_a_jump_of_the_energy_ends_the_steps() {
        let of = |misfits: &[f64]| {
            let found = misfits.iter().map(|misfit| ForceDifference {
                product: vec![0.0],
                misfit: *misfit,
            });
            let mut all = Vec::new();
            let some = take_fitting(&mut all, found.collect());
            assert_eq!(some, !all.is_empty());
            all.len()
        };
        assert_eq!(of(&[1e-6, 8e-6, 6.4e-5, 5.12e-4, 4.096e-3]), 5);
        assert_eq!(of(&[1e-6, 8e-6, 6.4e-5 + 0.2, 5.12e-4]), 2);
        assert_eq!(of(&[0.2, 0.2, 0.2]), 0);
        assert_eq!(of(&[1e-6, f64::NAN]), 1);
    }

    /// Noise that can be the whole curvature of a mode with every step leaves the sum alone.
    #[test]
    fn a_mode_below_the_noise_keeps_the_sum() {
        let mut pes = rough(3e-2);
        let none = steadied(&mut pes, &[0.0; 3], &MASSES, &found([0.4; 2]), BETA, TOL);
        assert_eq!(none, None);
    }

    /// The step is where the noise and the error of the step meet, and not a fixed one.
    #[test]
    fn the_step_grows_with_the_noise_and_shrinks_with_the_stiffness() {
        let v = [1.0];
        let best = |noise: f64, bend: f64| {
            let differences: Vec<Vec<f64>> = (0..6)
                .map(|at| {
                    let sign = if at % 2 == 0 { 1.0 } else { -1.0 };
                    // The error of a difference of second order that leaves `bend h⁴`.
                    vec![1.0 + sign * noise / width(at) - bend / 4.0 * width(at).powi(4)]
                })
                .collect();
            let chosen = choose(&v, &differences);
            (0..5)
                .find(|at| fourth_order(&differences[*at], &differences[at + 1]) == chosen.product)
                .expect("one of them")
        };
        assert_eq!(best(0.0, 1e-6), 0);
        // The longest product has none after it, and the noise in its gap counts as an error of
        // the step.
        assert_eq!(best(1e-3, 1e-12), 3);
        let steps = [1e-7, 1e-5, 1e-3].map(|noise| best(noise, 1e-6));
        assert!(steps[0] <= steps[1] && steps[1] < steps[2], "{steps:?}");
        assert!(best(1e-4, 1e-4) < best(1e-4, 1e-8));
    }
}
