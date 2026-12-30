//! What the noise of an engine's forces does to a rate.
//!
//! The Hessians of a rate are differences of forces over a short step, so they carry the
//! noise of the forces over that step. The forces along the path and the search for the
//! minimum have it too, without the division by the step.
//!
//! The noise is measured as for the determinant of the `rate` command, by
//! [`Pes::independent_product`]. This gives a few samples of the noise that all components of
//! the forces have in one call. A Hessian with noise of this kind has a mixture of the samples
//! in each column. The rate is put together again with such Hessians, without another call.
//!
//! The same calls give the noise of the energies. A rate takes one energy with its full
//! weight, that of the minimum, which every other energy counts from.

use std::f64::consts::PI;

use rgsafemath_core::{blue_norm2, exact_dot_f64, exact_sum_f64};

use crate::error::SiError;
use crate::pes::Pes;
use crate::workflow::FOUR_CALL_STEP_BOHR;

/// Directions along which a surface gives a product twice, at one geometry.
pub(super) const DIRECTIONS: usize = 8;
/// Noise of a column of [`crate::RgpotGate::checked_hessian`] over that of the difference of
/// the two products of the engine, all with one step `h`.
///
/// For the noise `s` of a force, the central difference over `h` has `s / (sqrt(2) h)`. With
/// `n(h)` for it, the products `(4 n(h) - n(2 h)) / 3` and `(4 n(h/2) - n(h)) / 3` differ by
/// `(5 n(h) - n(2 h) - 4 n(h/2)) / 3`, which has `sqrt(357 / 72) s / h`.
const COLUMN_SHARE: f64 = 0.317_553_7;
/// Parts of the energies at one, two and four steps in which every smooth surface cancels up to
/// the fourth order. The first is for the differences of both sides, the second for their sums.
const ODD: [f64; 3] = [16.0, -10.0, 1.0];
const EVEN: [f64; 3] = [64.0, -20.0, 1.0];
/// Times that a rate is put together again.
pub(super) const DRAWS: usize = 32;
/// Error of `ln k` over the standard deviation of its changes. Three standard errors, since
/// eight directions leave the standard deviation itself uncertain by a quarter.
const NOISE_FACTOR: f64 = 3.0;
/// Share of a normal distribution within [`NOISE_FACTOR`] standard deviations.
const WITHIN: f64 = 0.997_300_203_936_739_8;
/// Largest entry of a drawn Hessian over that of the surface. The change of the rate is
/// taken from smaller noise where the measured one is above this, and is then of first order.
const FIRST_ORDER: f64 = 1e-4;

/// Random signs and numbers, the same in every run.
pub(super) struct Signs(u64);

impl Signs {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next(&mut self) -> f64 {
        if self.bits() & 1 == 0 {
            1.0
        } else {
            -1.0
        }
    }

    /// From a normal distribution of width one.
    pub fn normal(&mut self) -> f64 {
        let [radius, angle] = [0; 2].map(|_| self.share());
        (-2.0 * (1.0 - radius).ln()).sqrt() * (2.0 * PI * angle).cos()
    }

    /// Uniform from 0 to below 1.
    pub fn share(&mut self) -> f64 {
        (self.bits() >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn bits(&mut self) -> u64 {
        // SplitMix64 of Steele, Lea and Flood, doi:10.1145/2714064.2660195.
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut bits = self.0;
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        bits ^ (bits >> 31)
    }
}

/// Noise of the Hessians of one surface.
#[derive(Clone, Debug)]
pub(super) struct HessianNoise {
    /// Samples of the noise in a column.
    pub(super) columns: Vec<Vec<f64>>,
    /// Samples of the noise in an energy.
    pub(super) energies: Vec<f64>,
}

/// Samples of the noise of one energy, from the energies beside one geometry along each
/// direction. Directions with other steps are left out.
fn energy_samples(along: &[[[f64; 3]; 3]]) -> Vec<f64> {
    let Some([[_, reference, _], ..]) = along.first() else {
        return Vec::new();
    };
    let even_steps = |points: &&[[f64; 3]; 3]| {
        let [one, two, four] = points.map(|[step, ..]| step);
        (two / one - 2.0).abs() < 1e-9 && (four / one - 4.0).abs() < 1e-9
    };
    let sample = |points: &[[f64; 3]; 3], parts: [f64; 3], sign: f64| -> f64 {
        let sides = points.map(|[_, up, down]| (up - reference) + sign * (down - reference));
        exact_dot_f64(&sides, &parts) / (2.0_f64.sqrt() * blue_norm2(&parts))
    };
    let used = || along.iter().filter(even_steps);
    let mut samples: Vec<f64> = used().map(|points| sample(points, ODD, -1.0)).collect();
    // The energy in the middle is in all sums. What it leaves is not noise of the others.
    let sums: Vec<f64> = used().map(|points| sample(points, EVEN, 1.0)).collect();
    if sums.len() > 1 {
        let count = sums.len() as f64;
        let mean = exact_sum_f64(&sums) / count;
        let whole = (count / (count - 1.0)).sqrt();
        samples.extend(sums.iter().map(|sum| whole * (sum - mean)));
    }
    samples
}

impl HessianNoise {
    /// Standard deviation of one component of a gradient. A column of a Hessian comes from four
    /// gradients with the weights 8 and 1 over 12 steps.
    pub(super) fn of_a_force(&self) -> f64 {
        let samples: Vec<f64> = self.columns.iter().flatten().copied().collect();
        if samples.is_empty() {
            return 0.0;
        }
        let of_a_column = blue_norm2(&samples) / (samples.len() as f64).sqrt();
        of_a_column * 12.0 * FOUR_CALL_STEP_BOHR / 130.0_f64.sqrt()
    }

    /// `None` for a surface that knows no second way to a product.
    pub fn measure(surface: &mut impl Pes, x: &[f64]) -> Result<Option<Self>, SiError> {
        let mut signs = Signs::new(1);
        let length = 1.0 / (x.len() as f64).sqrt();
        let mut columns = Vec::with_capacity(DIRECTIONS);
        let mut along = Vec::with_capacity(DIRECTIONS);
        for _ in 0..DIRECTIONS {
            let direction: Vec<f64> = x.iter().map(|_| signs.next() * length).collect();
            let Some(again) = surface.independent_product(x, &direction)? else {
                return Ok(None);
            };
            let near = surface.energies_of_product();
            let product = surface.product(x, &direction)?;
            let far = surface.energies_of_product();
            if let (&[one, two], Some(&four)) = (&near[..], far.last()) {
                along.push([one, two, four]);
            }
            let apart = product.iter().zip(again);
            columns.push(apart.map(|(a, b)| COLUMN_SHARE * (a - b)).collect());
        }
        Ok(Some(Self {
            columns,
            energies: energy_samples(&along),
        }))
    }

    /// The samples of two geometries of one surface.
    pub fn with(&self, other: &Self) -> Self {
        Self {
            columns: [&self.columns[..], &other.columns].concat(),
            energies: [&self.energies[..], &other.energies].concat(),
        }
    }

    /// Standard deviation of one energy, zero where it was not measured.
    pub fn of_an_energy(&self) -> f64 {
        blue_norm2(&self.energies) / (self.energies.len().max(1) as f64).sqrt()
    }

    /// Factor below which [`Self::draw`] changes a rate in first order, for a surface with
    /// `hessian`.
    pub fn first_order(&self, hessian: &[f64]) -> f64 {
        let largest = |values: &[f64]| values.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
        let noise = self.columns.iter().map(|column| largest(column));
        let noise = noise.fold(0.0, f64::max) * (self.columns.len() as f64).sqrt();
        (FIRST_ORDER * largest(hessian) / noise).min(1.0)
    }

    /// Noise of one Hessian times `scale`, symmetric as the Hessian.
    pub fn draw(&self, signs: &mut Signs, scale: f64) -> Vec<f64> {
        let d = self.columns[0].len();
        let scale = scale / (self.columns.len() as f64).sqrt();
        let mut noise = vec![0.0; d * d];
        for column in 0..d {
            for sample in &self.columns {
                let share = 0.5 * scale * signs.next();
                for (row, value) in sample.iter().enumerate() {
                    noise[row * d + column] += share * value;
                    noise[column * d + row] += share * value;
                }
            }
        }
        noise
    }
}

/// Root of the mean square of changes that belong to noise times `scale`.
fn deviation(changes: &[f64], scale: f64) -> f64 {
    blue_norm2(changes) / (changes.len() as f64).sqrt() / scale
}

/// Standard deviation from changes that belong to noise times `scale`. It is infinite where
/// the noise leaves no rate, as when it can take away the minimum along a soft mode.
pub(super) fn deviation_of(changes: Result<Vec<f64>, SiError>, scale: f64) -> f64 {
    match changes {
        Ok(changes) => deviation(&changes, scale),
        Err(error) => {
            eprintln!("golden-rule: the noise of the forces leaves the error unknown: {error}");
            f64::INFINITY
        }
    }
}

/// Error of a logarithm from independent standard deviations.
pub(super) fn noise_bar(deviations: &[f64]) -> f64 {
    NOISE_FACTOR * blue_norm2(deviations)
}

/// The same from standard deviations that each come from this number of samples or from more.
pub(super) fn bar_from_samples(samples: usize, deviations: &[f64]) -> f64 {
    factor_from_samples(samples) * blue_norm2(deviations)
}

/// [`NOISE_FACTOR`] for a standard deviation that itself comes from this number of samples.
///
/// A sample is a difference that is zero without noise. The deviation is so taken from zero and
/// not from the mean of the samples, and each of them is a degree of freedom of Student's t.
fn factor_from_samples(samples: usize) -> f64 {
    let (mut low, mut high) = (0.0, 0.5 * PI);
    for _ in 0..60 {
        let middle = 0.5 * (low + high);
        if student_within(middle, samples) < WITHIN {
            low = middle;
        } else {
            high = middle;
        }
    }
    (samples as f64).sqrt() * low.tan()
}

/// Share of Student's t with `n` degrees of freedom within `sqrt(n) tan(angle)`, from the finite
/// sums 26.7.3 and 26.7.4 of Abramowitz and Stegun.
fn student_within(angle: f64, n: usize) -> f64 {
    let (sin, cos) = angle.sin_cos();
    let odd = n % 2;
    let (mut term, mut sum) = (if odd == 1 { cos } else { 1.0 }, 0.0);
    for k in (odd..n.saturating_sub(1)).step_by(2) {
        sum += term;
        term *= cos * cos * (k + 1) as f64 / (k + 2) as f64;
    }
    if odd == 1 {
        2.0 / PI * (angle + sin * sum)
    } else {
        sin * sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pes::PesDeriv;
    use crate::RgpotGate;

    /// Curvature in every coordinate of the surface of the tests.
    const CURVATURE: f64 = 0.3;
    const STEP: f64 = 5.0e-3;

    /// An engine with noise in each call, and its products from four calls.
    struct Noisy {
        signs: Signs,
        shared: Vec<f64>,
    }

    impl Noisy {
        fn force(&mut self, x: &[f64]) -> Vec<f64> {
            // A sum of twelve signs over its standard deviation.
            let scale = 1e-7 / 12.0_f64.sqrt();
            let mut noise = || scale * (0..12).map(|_| self.signs.next()).sum::<f64>();
            x.iter().map(|x| CURVATURE * x + noise()).collect()
        }

        fn central(&mut self, x: &[f64], v: &[f64], step: f64) -> Vec<f64> {
            let [up, down] = [step, -step].map(|step| {
                let moved: Vec<f64> = x.iter().zip(v).map(|(x, v)| x + step * v).collect();
                self.force(&moved)
            });
            let apart = up.into_iter().zip(down);
            apart.map(|(a, b)| (a - b) / (2.0 * step)).collect()
        }
    }

    impl Pes for Noisy {
        fn evaluate(&mut self, _: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            unreachable!("only products are measured")
        }

        fn product(&mut self, _: &[f64], _: &[f64]) -> Result<Vec<f64>, SiError> {
            Ok(self.shared.clone())
        }

        /// Its calls over one step are those of the product too.
        fn independent_product(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<Option<Vec<f64>>, SiError> {
            let [half, one, two] = [0.5, 1.0, 2.0].map(|part| self.central(x, v, part * STEP));
            let fourth = |narrow: &[f64], wide: &[f64]| {
                let pairs = narrow.iter().zip(wide);
                pairs.map(|(a, b)| (4.0 * a - b) / 3.0).collect::<Vec<_>>()
            };
            self.shared = fourth(&one, &two);
            Ok(Some(fourth(&half, &one)))
        }
    }

    /// The drawn Hessians have the size of what the noise does to a Hessian from differences.
    #[test]
    fn a_drawn_hessian_is_as_noisy_as_one_from_differences() {
        let x = [0.2, -0.1, 0.4, 0.0, 0.3, -0.2];
        let mut noisy = Noisy {
            signs: Signs::new(7),
            shared: Vec::new(),
        };
        let (mut taken, mut drawn) = (Vec::new(), Vec::new());
        for _ in 0..40 {
            let mut gate = RgpotGate::new(|x: &[f64]| Ok((0.0, noisy.force(x))));
            let hessian = gate.checked_hessian(&x, STEP).unwrap();
            taken.extend(hessian.iter().enumerate().map(|(k, value)| {
                let exact = if k % (x.len() + 1) == 0 {
                    CURVATURE
                } else {
                    0.0
                };
                value - exact
            }));
            let noise = HessianNoise::measure(&mut noisy, &x).unwrap().unwrap();
            drawn.extend(noise.draw(&mut Signs::new(5), 1.0));
        }
        let size = |values: &[f64]| blue_norm2(values) / (values.len() as f64).sqrt();
        let ratio = size(&drawn) / size(&taken);
        assert!((ratio - 1.0).abs() < 0.15, "{ratio}");
    }

    /// The surface bends more and less along its way, and nothing of that counts as noise.
    #[test]
    fn the_energies_beside_a_geometry_show_their_noise() {
        let mut signs = Signs::new(3);
        let mut points = |noise: f64| -> Vec<[[f64; 3]; 3]> {
            let mut along = |slope: f64| {
                [0.5, 1.0, 2.0].map(|part| {
                    let step = part * STEP;
                    let [up, down] = [step, -step].map(|s| {
                        let smooth = s * (slope + s * (0.3 + s * (0.5 - 0.4 * s)));
                        -76.0 + smooth + noise * signs.normal()
                    });
                    [step, up, down]
                })
            };
            (0..200).map(|k| along(0.01 * f64::from(k % 7))).collect()
        };
        let size = |along: &[[[f64; 3]; 3]]| {
            let energies = energy_samples(along);
            assert_eq!(energies.len(), 400);
            let columns = Vec::new();
            HessianNoise { columns, energies }.of_an_energy()
        };
        let none = size(&points(0.0));
        assert!(none < 1e-13, "{none:e}");
        let mut noisy = points(1e-7);
        let found = size(&noisy);
        assert!((found / 1e-7 - 1.0).abs() < 0.12, "{found:e}");
        // One product that was taken with another step says nothing here.
        noisy[3][2][0] *= 0.9;
        assert_eq!(energy_samples(&noisy).len(), 398);
        assert!(energy_samples(&[]).is_empty());
    }

    #[test]
    fn a_surface_without_a_second_way_has_no_noise() {
        let mut gate = RgpotGate::new(|x: &[f64]| Ok((0.0, x.to_vec())));
        assert!(HessianNoise::measure(&mut gate, &[0.1, 0.2, 0.3])
            .unwrap()
            .is_none());
    }

    #[test]
    fn a_deviation_is_that_of_the_whole_noise() {
        assert!((deviation(&[3e-3, -4e-3], 1e-2) - 12.5_f64.sqrt() * 1e-1).abs() < 1e-12);
        assert!((noise_bar(&[3.0, 4.0]) - 15.0).abs() < 1e-12);
    }

    /// Table G.2 of the Guide to the Expression of Uncertainty in Measurement, at 99.73 %.
    #[test]
    fn few_samples_need_a_larger_factor() {
        let table = [(1, 235.80), (2, 19.21), (3, 9.22), (7, 4.53), (8, 4.28)];
        for (samples, factor) in table.into_iter().chain([(20, 3.42), (50, 3.16)]) {
            let found = factor_from_samples(samples);
            assert!((found - factor).abs() < 0.0051, "{samples}: {found}");
        }
        assert!((factor_from_samples(100_000) - NOISE_FACTOR).abs() < 1e-3);
    }
}
