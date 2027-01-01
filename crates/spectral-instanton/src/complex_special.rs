//! Digamma, `ln Γ(1+z)` and the integer zeta used by the odd-action and
//! dissipative-Hill paths.
//!
//! The series and the recurrence are different contracts: the series need
//! `|z| < 1`, and the recurrence needs a positive real part.

use rustfft::num_complex::Complex;

/// Euler-Mascheroni constant, the constant term of the digamma series.
pub(crate) const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

type C = Complex<f64>;

/// `ln Γ(1 + z)` for `|z| < 1` from `-γ z + Σ_{k≥2} ζ(k) (-z)^k / k`,
/// summed until a term no longer changes the sum, and `Σ |term|`.
pub(crate) fn ln_gamma_one_plus(z: C) -> Result<(C, f64), &'static str> {
    if z.norm().is_nan() || z.norm() >= 1.0 {
        return Err("the ln Γ series needs |z| < 1");
    }
    let mut sum = C::new(-EULER_GAMMA, 0.0) * z;
    let mut magnitude = sum.norm();
    let mut power = -z;
    let mut k = 2;
    loop {
        power *= -z;
        let term = power * (zeta(k) / k as f64);
        let next = sum + term;
        magnitude += term.norm();
        if next == sum {
            return Ok((sum, magnitude));
        }
        sum = next;
        k += 1;
    }
}

/// `ψ(1 + z) = -γ + Σ_{k≥2} (-1)^k ζ(k) z^{k-1}` for `|z| < 1`, summed
/// until a term no longer changes the sum.
pub(crate) fn digamma_one_plus(z: C) -> Result<C, &'static str> {
    if z.norm().is_nan() || z.norm() >= 1.0 {
        return Err("the ψ series needs |z| < 1");
    }
    let mut sum = C::new(-EULER_GAMMA, 0.0);
    let mut power = C::new(1.0, 0.0);
    let mut k = 2;
    loop {
        power *= -z;
        let next = sum - power * zeta(k);
        if next == sum {
            return Ok(sum);
        }
        sum = next;
        k += 1;
    }
}

/// `ζ(k)`, `k ≥ 2`, by Euler–Maclaurin at `N = 12` through `B_12`. The first
/// omitted term, `B_14 (k)_{13} / (14! N^{k+13})`, is below `10^{-16} ζ(k)`
/// at `k = 2` and falls with `k`.
pub(crate) fn zeta(k: usize) -> f64 {
    let s = k as f64;
    let n = 12.0f64;
    let mut sum = 0.0;
    for m in 1..12 {
        sum += rgsafemath_core::pow_certified(m as f64, -s);
    }
    sum += rgsafemath_core::pow_certified(n, 1.0 - s) / (s - 1.0)
        + 0.5 * rgsafemath_core::pow_certified(n, -s);
    let bernoulli = [
        1.0 / 6.0,
        -1.0 / 30.0,
        1.0 / 42.0,
        -1.0 / 30.0,
        5.0 / 66.0,
        -691.0 / 2730.0,
    ];
    let mut rising = s;
    let mut factorial = 2.0;
    let mut power = rgsafemath_core::pow_certified(n, -s - 1.0);
    for (j, b) in bernoulli.iter().enumerate() {
        sum += b / factorial * rising * power;
        let next = 2 * j + 2;
        rising *= (s + next as f64 - 1.0) * (s + next as f64);
        factorial *= (next + 1) as f64 * (next + 2) as f64;
        power /= n * n;
    }
    sum
}

/// Real digamma function `ψ(x) = Γ'(x) / Γ(x)` for `x > 0` accurate to `< 1e-15`.
pub fn digamma_real(mut x: f64) -> f64 {
    let mut acc = 0.0;
    while x < 10.0 {
        acc -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    acc + rgsafemath_core::ln_certified(x)
        - 0.5 * inv
        - inv2
            * (1.0 / 12.0
                - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 * (1.0 / 240.0 - inv2 / 132.0))))
}

/// Real and imaginary parts of `ψ(z)` for `z = re + i im` with `re > 0`.
pub(crate) fn digamma_complex(mut re: f64, im: f64) -> (f64, f64) {
    let (mut acc_re, mut acc_im) = (0.0, 0.0);
    while re < 10.0 {
        let denom = re * re + im * im;
        acc_re -= re / denom;
        acc_im += im / denom;
        re += 1.0;
    }
    let r2 = re * re + im * im;
    let ln_re = 0.5 * rgsafemath_core::ln_certified(r2);
    let ln_im = rgsafemath_core::atan2_certified(im, re);
    let cmul = |(a, b): (f64, f64), (c, d): (f64, f64)| (a * c - b * d, a * d + b * c);
    let inv = (re / r2, -im / r2);
    let inv2 = cmul(inv, inv);
    let inv4 = cmul(inv2, inv2);
    let inv6 = cmul(inv4, inv2);
    let inv8 = cmul(inv4, inv4);
    let series_re = -(1.0 / 12.0) * inv2.0 + (1.0 / 120.0) * inv4.0 - (1.0 / 252.0) * inv6.0
        + (1.0 / 240.0) * inv8.0;
    let series_im = -(1.0 / 12.0) * inv2.1 + (1.0 / 120.0) * inv4.1 - (1.0 / 252.0) * inv6.1
        + (1.0 / 240.0) * inv8.1;
    (
        acc_re + ln_re - 0.5 * inv.0 + series_re,
        acc_im + ln_im - 0.5 * inv.1 + series_im,
    )
}
