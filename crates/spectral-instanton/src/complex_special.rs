//! Functions of a complex number: the elementary ones from the kernels of
//! `rgsafemath_core`, and digamma, `ln Γ(1+z)` and the integer zeta.
//!
//! The series and the recurrence are different contracts: the series need
//! `|z| < 1`, and the recurrence needs a positive real part.

use rustfft::num_complex::Complex;
use rgsafemath_core::{
    atan2_certified, exp_certified, hypot_certified, ln_certified, pow_certified, sincos_certified,
    sinhcosh_certified,
};

/// Euler-Mascheroni constant, the constant term of the digamma series.
pub(crate) const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

type C = Complex<f64>;

/// `|z|`.
pub(crate) fn modulus(z: C) -> f64 {
    hypot_certified(z.re, z.im)
}

/// `e^z`.
pub(crate) fn exp(z: C) -> C {
    let magnitude = exp_certified(z.re);
    let (sine, cosine) = sincos_certified(z.im);
    C::new(magnitude * cosine, magnitude * sine)
}

/// The principal square root, with the sign of `Im z` on the branch cut.
pub(crate) fn sqrt(z: C) -> C {
    if z.re == 0.0 && z.im == 0.0 {
        return C::new(0.0, z.im);
    }
    let magnitude = modulus(z);
    if z.re >= 0.0 {
        let real = ((magnitude + z.re) * 0.5).sqrt();
        C::new(real, z.im / (2.0 * real))
    } else {
        let imaginary = ((magnitude - z.re) * 0.5).sqrt().copysign(z.im);
        C::new(z.im / (2.0 * imaginary), imaginary)
    }
}

/// The principal logarithm.
pub(crate) fn ln(z: C) -> C {
    C::new(ln_certified(modulus(z)), atan2_certified(z.im, z.re))
}

/// The principal inverse hyperbolic cosine.
pub(crate) fn acosh(z: C) -> C {
    ln(z + sqrt(z - C::new(1.0, 0.0)) * sqrt(z + C::new(1.0, 0.0)))
}

/// `(sinh z, cosh z)`.
pub(crate) fn sinhcosh(z: C) -> (C, C) {
    let (sine, cosine) = sincos_certified(z.im);
    let (sinh, cosh) = sinhcosh_certified(z.re);
    (
        C::new(sinh * cosine, cosh * sine),
        C::new(cosh * cosine, sinh * sine),
    )
}

/// `(sin z, cos z)`.
pub(crate) fn sincos(z: C) -> (C, C) {
    let (sine, cosine) = sincos_certified(z.re);
    let (sinh, cosh) = sinhcosh_certified(z.im);
    (
        C::new(sine * cosh, cosine * sinh),
        C::new(cosine * cosh, -sine * sinh),
    )
}

/// `ln Γ(1 + z)` for `|z| < 1` from `-γ z + Σ_{k≥2} ζ(k) (-z)^k / k`,
/// summed until a term no longer changes the sum, and `Σ |term|`.
pub(crate) fn ln_gamma_one_plus(z: C) -> Result<(C, f64), &'static str> {
    if modulus(z).is_nan() || modulus(z) >= 1.0 {
        return Err("the ln Γ series needs |z| < 1");
    }
    let mut sum = C::new(-EULER_GAMMA, 0.0) * z;
    let mut magnitude = modulus(sum);
    let mut power = -z;
    let mut k = 2;
    loop {
        power *= -z;
        let term = power * (zeta(k) / k as f64);
        let next = sum + term;
        magnitude += modulus(term);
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
    if modulus(z).is_nan() || modulus(z) >= 1.0 {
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
        sum += pow_certified(m as f64, -s);
    }
    sum += pow_certified(n, 1.0 - s) / (s - 1.0) + 0.5 * pow_certified(n, -s);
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
    let mut power = pow_certified(n, -s - 1.0);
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
    acc + ln_certified(x)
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
    let ln_re = 0.5 * ln_certified(r2);
    let ln_im = atan2_certified(im, re);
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
