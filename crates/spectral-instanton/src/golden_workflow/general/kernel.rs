//! Sums over the places of a learned surface, at real and at complex geometries.
//!
//! The paths of the general method need these sums many million times, so they run over
//! eight places at once with an exponential, a sine and a cosine without branches. A
//! processor with wider registers takes the same loops with them.

/// The widest of the loops that this processor has.
macro_rules! dispatch {
    ($self:ident . real_with ($($argument:ident),*)) => {
        dispatch!(@ $self, real_with, real_avx512, real_avx2, $($argument),*)
    };
    ($self:ident . complex_with ($($argument:ident),*)) => {
        dispatch!(@ $self, complex_with, complex_avx512, complex_avx2, $($argument),*)
    };
    (@ $self:ident, $plain:ident, $widest:ident, $wide:ident, $($argument:ident),*) => {{
        #[cfg(target_arch = "x86_64")]
        {
            let fused = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
            let widest = fused
                && is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512dq")
                && is_x86_feature_detected!("avx512vl");
            if widest {
                // SAFETY: the processor has these instructions.
                return unsafe { $self.$widest($($argument),*) };
            }
            if fused {
                // SAFETY: the processor has these instructions.
                return unsafe { $self.$wide($($argument),*) };
            }
        }
        $self.$plain::<false>($($argument),*)
    }};
}

/// Places that are summed together.
const LANES: usize = 8;

type Lane = [f64; LANES];

/// Places of a surface with what each of them adds, one block of [`LANES`] after the other.
#[derive(Clone, Debug, Default)]
pub(super) struct Places {
    pairs: usize,
    blocks: usize,
    /// Of each block: the coordinates, their weights and the scale of the distance.
    data: Vec<Lane>,
    /// Of each block: the weight of the energy.
    heights: Vec<Lane>,
}

/// A sum and the square of the distance to the nearest place.
#[derive(Clone, Copy, Debug)]
pub(super) struct Sum<T> {
    pub value: T,
    pub nearest: f64,
}

impl Places {
    /// `coordinates` and `weights` have `pairs` numbers of each place, both in units of the
    /// lengths of the kernel. `scales` turns a change of a coordinate into a distance.
    pub fn new(
        pairs: usize,
        coordinates: &[f64],
        weights: &[f64],
        scales: &[f64],
        heights: &[f64],
    ) -> Self {
        let places = heights.len();
        let blocks = places.div_ceil(LANES);
        let mut data = vec![[0.0; LANES]; 3 * pairs * blocks];
        let mut tall = vec![[0.0; LANES]; blocks];
        for slot in 0..blocks * LANES {
            // The last block is filled up with places that add nothing.
            let place = slot.min(places - 1);
            let (block, lane) = (slot / LANES, slot % LANES);
            for pair in 0..pairs {
                let at = 3 * (block * pairs + pair);
                data[at][lane] = coordinates[place * pairs + pair];
                if slot < places {
                    data[at + 1][lane] = weights[place * pairs + pair];
                }
                data[at + 2][lane] = scales[place * pairs + pair];
            }
            if slot < places {
                tall[block][lane] = heights[place];
            }
        }
        Self {
            pairs,
            blocks,
            data,
            heights: tall,
        }
    }

    /// `sum_n exp(-z z) (a_n + z b_n)` with `z = u - u_n`, for each geometry `u` of `at`.
    pub fn real(&self, at: &[f64], out: &mut Vec<Sum<f64>>) {
        dispatch!(self.real_with(at, out))
    }

    /// The same at the geometries `u + i v`, whose distance is that of `u`.
    pub fn complex(&self, at: &[[f64; 2]], out: &mut Vec<Sum<[f64; 2]>>) {
        dispatch!(self.complex_with(at, out))
    }

    #[inline(always)]
    fn real_with<const FUSED: bool>(&self, at: &[f64], out: &mut Vec<Sum<f64>>) {
        // A closure would not have the instructions of the caller.
        for u in at.chunks_exact(self.pairs) {
            let (mut sum, mut nearest) = ([0.0; LANES], [f64::INFINITY; LANES]);
            for block in 0..self.blocks {
                let data = &self.data[3 * self.pairs * block..][..3 * self.pairs];
                let (mut power, mut height) = ([0.0; LANES], self.heights[block]);
                let mut far = [0.0; LANES];
                for (u, data) in u.iter().zip(data.chunks_exact(3)) {
                    for k in 0..LANES {
                        let z = u - data[0][k];
                        power[k] = fused::<FUSED>(-z, z, power[k]);
                        height[k] = fused::<FUSED>(z, data[1][k], height[k]);
                        let r = z * data[2][k];
                        far[k] = fused::<FUSED>(r, r, far[k]);
                    }
                }
                for k in 0..LANES {
                    sum[k] = fused::<FUSED>(exp::<FUSED>(power[k]), height[k], sum[k]);
                    nearest[k] = least(nearest[k], far[k]);
                }
            }
            out.push(Sum {
                value: sum.iter().sum(),
                nearest: nearest.into_iter().fold(f64::INFINITY, f64::min),
            });
        }
    }

    #[inline(always)]
    fn complex_with<const FUSED: bool>(&self, at: &[[f64; 2]], out: &mut Vec<Sum<[f64; 2]>>) {
        for u in at.chunks_exact(self.pairs) {
            let mut sum = [[0.0; LANES]; 2];
            let mut nearest = [f64::INFINITY; LANES];
            for block in 0..self.blocks {
                let data = &self.data[3 * self.pairs * block..][..3 * self.pairs];
                let (mut power, mut turn) = ([0.0; LANES], [0.0; LANES]);
                let (mut height, mut depth) = (self.heights[block], [0.0; LANES]);
                let mut far = [0.0; LANES];
                for ([u, v], data) in u.iter().zip(data.chunks_exact(3)) {
                    let square = v * v;
                    for k in 0..LANES {
                        let z = u - data[0][k];
                        power[k] += fused::<FUSED>(-z, z, square);
                        turn[k] = fused::<FUSED>(-2.0 * z, *v, turn[k]);
                        height[k] = fused::<FUSED>(z, data[1][k], height[k]);
                        depth[k] = fused::<FUSED>(*v, data[1][k], depth[k]);
                        let r = z * data[2][k];
                        far[k] = fused::<FUSED>(r, r, far[k]);
                    }
                }
                for k in 0..LANES {
                    let size = exp::<FUSED>(power[k]);
                    let (sin, cos) = sin_cos::<FUSED>(turn[k]);
                    sum[0][k] += size * (cos * height[k] - sin * depth[k]);
                    sum[1][k] += size * (cos * depth[k] + sin * height[k]);
                    nearest[k] = least(nearest[k], far[k]);
                }
            }
            out.push(Sum {
                value: sum.map(|part| part.iter().sum()),
                nearest: nearest.into_iter().fold(f64::INFINITY, f64::min),
            });
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    fn real_avx512(&self, at: &[f64], out: &mut Vec<Sum<f64>>) {
        self.real_with::<true>(at, out);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn real_avx2(&self, at: &[f64], out: &mut Vec<Sum<f64>>) {
        self.real_with::<true>(at, out);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    fn complex_avx512(&self, at: &[[f64; 2]], out: &mut Vec<Sum<[f64; 2]>>) {
        self.complex_with::<true>(at, out);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn complex_avx2(&self, at: &[[f64; 2]], out: &mut Vec<Sum<[f64; 2]>>) {
        self.complex_with::<true>(at, out);
    }
}

#[inline(always)]
fn fused<const FUSED: bool>(a: f64, b: f64, c: f64) -> f64 {
    if FUSED {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

#[inline(always)]
fn least(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// Added to a number below `2^51`, it leaves the nearest integer in the last bits.
const ROUND: f64 = 6_755_399_441_055_744.0;

/// The value of `terms`, from the highest power on.
#[inline(always)]
fn series<const FUSED: bool, const N: usize>(x: f64, terms: [f64; N]) -> f64 {
    let mut sum = terms[0];
    let mut k = 1;
    while k < N {
        sum = fused::<FUSED>(sum, x, terms[k]);
        k += 1;
    }
    sum
}

/// `exp(x)` to a few units in the last place. Below -700 it is that of -700.
#[inline(always)]
fn exp<const FUSED: bool>(x: f64) -> f64 {
    const LN_2: [f64; 2] = [6.931_471_803_691_238e-1, 1.908_214_929_270_587_7e-10];
    let x = if x < -700.0 { -700.0 } else { x };
    let x = if x > 700.0 { 700.0 } else { x };
    let shifted = fused::<FUSED>(x, std::f64::consts::LOG2_E, ROUND);
    let n = shifted - ROUND;
    let r = fused::<FUSED>(-n, LN_2[1], fused::<FUSED>(-n, LN_2[0], x));
    let sum = series::<FUSED, 13>(
        r,
        [
            1.0 / 479_001_600.0,
            1.0 / 39_916_800.0,
            1.0 / 3_628_800.0,
            1.0 / 362_880.0,
            1.0 / 40_320.0,
            1.0 / 5_040.0,
            1.0 / 720.0,
            1.0 / 120.0,
            1.0 / 24.0,
            1.0 / 6.0,
            0.5,
            1.0,
            1.0,
        ],
    );
    f64::from_bits(sum.to_bits().wrapping_add(shifted.to_bits() << 52))
}

/// Sine and cosine of an angle below about `1e6`.
#[inline(always)]
fn sin_cos<const FUSED: bool>(x: f64) -> (f64, f64) {
    const HALF_PI: [f64; 2] = [std::f64::consts::FRAC_PI_2, 6.123_233_995_736_766e-17];
    let shifted = fused::<FUSED>(x, std::f64::consts::FRAC_2_PI, ROUND);
    let (n, turns) = (shifted - ROUND, shifted.to_bits());
    let r = fused::<FUSED>(-n, HALF_PI[1], fused::<FUSED>(-n, HALF_PI[0], x));
    let square = r * r;
    let sin = series::<FUSED, 8>(
        square,
        [
            -1.0 / 1_307_674_368_000.0,
            1.0 / 6_227_020_800.0,
            -1.0 / 39_916_800.0,
            1.0 / 362_880.0,
            -1.0 / 5_040.0,
            1.0 / 120.0,
            -1.0 / 6.0,
            1.0,
        ],
    ) * r;
    let cos = series::<FUSED, 9>(
        square,
        [
            1.0 / 20_922_789_888_000.0,
            -1.0 / 87_178_291_200.0,
            1.0 / 479_001_600.0,
            -1.0 / 3_628_800.0,
            1.0 / 40_320.0,
            -1.0 / 720.0,
            1.0 / 24.0,
            -0.5,
            1.0,
        ],
    );
    let odd = turns & 1 == 1;
    let (s, c) = if odd { (cos, sin) } else { (sin, cos) };
    // A half turn changes both signs, and a quarter turn that of the cosine.
    let flip = |value: f64, on: u64| f64::from_bits(value.to_bits() ^ (on << 63));
    (flip(s, turns >> 1 & 1), flip(c, (turns ^ turns >> 1) & 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_functions_without_branches_are_those_of_the_library() {
        for k in -7000..=7000 {
            let x = 0.0971 * f64::from(k);
            for [found, expected] in [[exp::<true>(x), x.exp()], [exp::<false>(x), x.exp()]] {
                assert!((found / expected - 1.0).abs() < 2e-15, "exp {x}");
            }
            for (sin, cos) in [sin_cos::<true>(x), sin_cos::<false>(x)] {
                let error = (sin - x.sin()).abs().max((cos - x.cos()).abs());
                assert!(error < 3e-13, "sin and cos of {x}: {error:e}");
            }
        }
        assert!(exp::<true>(-1e5) < 1e-300);
    }

    /// Eleven places fill a block and a part of the next.
    #[test]
    fn all_loops_give_the_sum() {
        let (pairs, places) = (3, 11);
        let number = |k: usize| (1.7 * k as f64 + 0.3).sin();
        let part =
            |shift: usize| -> Vec<f64> { (0..pairs * places).map(|k| number(k + shift)).collect() };
        let (u, b, w) = (part(0), part(100), part(200));
        let a: Vec<f64> = (0..places).map(|k| number(k + 300)).collect();
        let sums = Places::new(pairs, &u, &b, &w, &a);
        let at: Vec<[f64; 2]> = (0..2 * pairs)
            .map(|k| [number(k), 0.4 * number(k + 9)])
            .collect();

        let expected = |at: &[[f64; 2]]| {
            let mut sum = Sum {
                value: [0.0; 2],
                nearest: f64::INFINITY,
            };
            for (n, a) in a.iter().enumerate() {
                let (mut power, mut height) = ([0.0; 2], [*a, 0.0]);
                let mut far = 0.0;
                for (p, [x, y]) in at.iter().enumerate() {
                    let k = n * pairs + p;
                    let z = x - u[k];
                    power = [power[0] - z * z + y * y, power[1] - 2.0 * z * y];
                    height = [height[0] + z * b[k], height[1] + y * b[k]];
                    far += (z * w[k]).powi(2);
                }
                let (sin, cos) = power[1].sin_cos();
                let size = power[0].exp();
                sum.value[0] += size * (cos * height[0] - sin * height[1]);
                sum.value[1] += size * (cos * height[1] + sin * height[0]);
                sum.nearest = sum.nearest.min(far);
            }
            sum
        };
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-13, "{a} {b}");
        let mut found = [Vec::new(), Vec::new()];
        sums.complex(&at, &mut found[0]);
        sums.complex_with::<false>(&at, &mut found[1]);
        for found in &found {
            for (found, at) in found.iter().zip(at.chunks(pairs)) {
                let expected = expected(at);
                close(found.value[0], expected.value[0]);
                close(found.value[1], expected.value[1]);
                close(found.nearest, expected.nearest);
            }
        }
        let real: Vec<f64> = at.iter().map(|[x, _]| *x).collect();
        let mut found = [Vec::new(), Vec::new()];
        sums.real(&real, &mut found[0]);
        sums.real_with::<false>(&real, &mut found[1]);
        for found in &found {
            for (found, at) in found.iter().zip(at.chunks(pairs)) {
                let flat: Vec<[f64; 2]> = at.iter().map(|[x, _]| [*x, 0.0]).collect();
                let expected = expected(&flat);
                close(found.value, expected.value[0]);
                close(found.nearest, expected.nearest);
            }
        }
    }
}
