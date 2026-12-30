//! The pseudodifferential symbol tail of a Hill determinant, exact and
//! without a peel, a cutoff or a difference step.
//!
//! Above the retained modes the Hill operator `−d²/du² + J²W(u)` contributes,
//! per collocation node, the symbol sum over `k ≥ K` of
//!
//! ```text
//! ln det(I + (π²k² + B)⁻¹ A) − tr((π²k² + B)⁻¹ A)                 (order 2)
//! … + ½ tr([(π²k² + B)⁻¹ A]²)                                      (order 3)
//! ```
//!
//! with `B = J² diag(ω²_α)` the reference in its eigenbasis and `A = J² ΔW`
//! the full projected perturbation in that basis. `A` and `B` do not commute:
//! the off-diagonal entries of `A` enter at second order through
//! `−½ Σ_k tr[(π²k² + B)⁻¹ A (π²k² + B)⁻¹ A]`, so a tail built from the
//! diagonal `A_αα` alone is wrong at the order it claims.
//!
//! With `d_k = π²k²` and `M_k = (d_k + B)^{−1/2} A (d_k + B)^{−1/2}`, the
//! order-`m` tail is `Σ_k Σ_j ℓ_m(μ_j(M_k))`, `ℓ_m(σ) = ln(1 + σ) − Σ_{n<m}
//! (−1)^{n+1} σⁿ/n`, `m = 2, 3`. It is summed over the eigenvalues of `M_k`
//! from `K` to `L − 1`, never as a difference of the spectra of `B` and
//! `B + A`, and in closed form from `L`. There `ln det(1 + (B + A)/d_k) −
//! ln det(1 + B/d_k)` is the series `Σ_t (−1)^{t+1} tr[(B + A)^t − B^t] /
//! (t d_k^t)`, whose words with fewer than `m` letters `A` are exactly the
//! subtracted orders. A recurrence over word length keeps
//!
//! ```text
//! X_{t+1,j} = B X_{t,j} + A X_{t,j−1}   (j < m, words with j letters A),
//! Y_{t+1}   = (B + A) Y_t + A X_{t,m−1}  (words with at least m),
//! ```
//!
//! in units of `π²L²` and of `‖A‖^m`, so a perturbation far below `B`
//! keeps its own scale and no two orders cancel. `Σ_{k≥L} k^{−2t}` is the
//! Hurwitz zeta function `ζ(2t, L)`, from the Euler–Maclaurin formula with
//! `B_{2q}/(2q)! = (−1)^{q+1} 2ζ(2q)/(2π)^{2q}`. With `α = ‖A‖/(π²L²)`,
//! `β = ‖B‖/(π²L²)`, `ρ = α + β ≤ ½`, `‖Y_t‖ ≤ C(t, m) α^m ρ^{t−m}`, and the
//! series stops when that majorant of everything left, summed as a
//! geometric series, is below the rounding of the sum, so a coefficient
//! that vanishes by symmetry does not stop it early. The only condition is
//! that every shifted symbol `d_K + b_i`, `d_K + c_i` is positive;
//! otherwise the call is refused. This is a floating-point evaluation, not
//! an interval enclosure.

use crate::SiError;
use std::f64::consts::PI;
use rgsafemath_core::{ln1p_certified, pow_certified};

/// Second- and third-order tails at one node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SymbolTail {
    pub order2: f64,
    pub order3: f64,
}

/// `Σ_{k≥L} k^{−s}` scaled by `L^s`, for even `s ≥ 2` and `L ≥ 1`.
fn hurwitz_scaled(s: u32, l: u64) -> f64 {
    let sf = f64::from(s);
    let lf = l as f64;
    // Euler–Maclaurin at M ≥ s and 2πM − s ≥ 64. The corrections are
    // asymptotic: their ratio is about ((s + 2q)/(2πM))², so they shrink
    // until q ≈ (2πM − s)/2; with a margin of 64 the smallest, near
    // e^{−(2πM − s)} times a power of M, is below the rounding of the sum.
    let m = l
        .max(u64::from(s))
        .max(((f64::from(s) + 64.0) / (2.0 * PI)).ceil() as u64);
    let mut direct = 0.0;
    for k in l..m {
        direct += pow_certified(lf / k as f64, sf);
    }
    let mf = m as f64;
    let scale = pow_certified(lf / mf, sf);
    let mut tail = mf / (sf - 1.0) + 0.5;
    // Correction q: c_q (s)_{2q−1} M^{1−2q}, c_q = (−1)^{q+1} 2ζ(2q)/(2π)^{2q}.
    let mut rising = sf; // (s)_{1}
    let mut power = 1.0 / mf; // M^{−1}
    let table = bernoulli_table();
    for q in 1..=table.len() as u32 {
        let term = table[q as usize - 1] * rising * power;
        let signed = if q % 2 == 1 { term } else { -term };
        tail += signed;
        if term.abs() <= f64::EPSILON * tail.abs() {
            break;
        }
        let a = sf + f64::from(2 * q - 1);
        rising *= a * (a + 1.0);
        power /= mf * mf;
    }
    direct + scale * tail
}

/// `|B_{2q}|/(2q)! = 2ζ(2q)/(2π)^{2q}` for `q = 1, …, 120`.
fn bernoulli_table() -> &'static [f64] {
    static TABLE: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        (1..=120u32)
            .map(|q| 2.0 * zeta_even(2 * q) / (2.0 * PI).powi(2 * q as i32))
            .collect()
    })
}

/// `ζ(n)` for even `n ≥ 2`, summed until the next term is below rounding.
fn zeta_even(n: u32) -> f64 {
    if n == 2 {
        return PI * PI / 6.0;
    }
    let mut sum = 1.0;
    let mut k = 2.0_f64;
    loop {
        let term = k.powi(-(n as i32));
        sum += term;
        if term <= f64::EPSILON * sum {
            return sum;
        }
        k += 1.0;
    }
}

struct Tail {
    k: u64,
    l: u64,
    /// `π² L²`.
    dl: f64,
}

impl Tail {
    fn new(k_start: usize, extent: f64) -> Result<Self, SiError> {
        if k_start == 0 {
            return Err(SiError::value("the symbol tail starts at k ≥ 1"));
        }
        if !extent.is_finite() {
            return Err(SiError::value("the symbol tail needs finite symbols"));
        }
        let k = k_start as u64;
        let need = (2.0 * extent / (PI * PI)).sqrt().ceil() as u64;
        let l = k.max(need).max(1);
        Ok(Self {
            k,
            l,
            dl: PI * PI * (l as f64) * (l as f64),
        })
    }

    fn d(k: u64) -> f64 {
        PI * PI * (k as f64) * (k as f64)
    }
}

/// `ln(1 + σ) − Σ_{n<n₀} (−1)^{n+1} σⁿ/n` for `n₀ = 2, 3`, by its series
/// on `|σ| < ½`, where it contracts at least geometrically, so no digits
/// are lost to the subtracted terms.
fn log1p_from(sigma: f64, n0: u32) -> f64 {
    if !(sigma.abs() < 0.5) {
        let base = ln1p_certified(sigma) - sigma;
        return if n0 == 3 {
            base + 0.5 * sigma * sigma
        } else {
            base
        };
    }
    let mut sum = 0.0;
    let mut power = sigma.powi(n0 as i32);
    let mut n = n0;
    loop {
        let sign = if n % 2 == 1 { 1.0 } else { -1.0 };
        let term = sign * power / f64::from(n);
        sum += term;
        // Everything left is below |term| |σ| / (1 − |σ|).
        let rest = term.abs() * sigma.abs() / (1.0 - sigma.abs());
        if rest <= f64::EPSILON * sum.abs() || n > 200 {
            return sum;
        }
        power *= sigma;
        n += 1;
    }
}

/// The order-`m` tail from `K` with the perturbation's own scale kept
/// apart: `A` symmetric, `B` diagonal, `‖A‖ = anorm`, `max|B| = bnorm`.
fn word_tail(
    tail: &Tail,
    b: &[f64],
    a: &[f64],
    anorm: f64,
    bnorm: f64,
    m: usize,
) -> Result<f64, SiError> {
    let n = b.len();
    if anorm == 0.0 {
        return Ok(0.0);
    }
    // Modes K..L − 1 over the eigenvalues of M_k.
    let mut prefix = 0.0;
    let mut mk = vec![0.0; n * n];
    for k in tail.k..tail.l {
        let d = Tail::d(k);
        for i in 0..n {
            for j in 0..n {
                mk[i * n + j] = a[i * n + j] / ((d + b[i]) * (d + b[j])).sqrt();
            }
        }
        let mu = if n == 1 {
            vec![mk[0]]
        } else {
            crate::linalg::eigvalsh(&mk, n)?
        };
        for x in mu {
            if !(x > -1.0) {
                return Err(SiError::value(format!(
                    "a shifted symbol is not positive at k = {k}"
                )));
            }
            prefix += log1p_from(x, m as u32);
        }
    }
    let alpha = anorm / tail.dl;
    let rho = alpha + bnorm / tail.dl;
    if !(rho < 1.0) {
        return Err(SiError::value("the symbol series does not contract"));
    }
    // A/‖A‖ and B/(π²L²); X_j carries α^{−j}, Y carries α^{−m}.
    let ax: Vec<f64> = a.iter().map(|x| x / anorm).collect();
    let bx: Vec<f64> = b.iter().map(|x| x / tail.dl).collect();
    let times_a = |x: &[f64], out: &mut [f64]| {
        for i in 0..n {
            for j in 0..n {
                out[i * n + j] = (0..n).map(|k| ax[i * n + k] * x[k * n + j]).sum();
            }
        }
    };
    let mut low = vec![vec![0.0; n * n]; m];
    low[0] = crate::linalg::eye(n);
    let mut high = vec![0.0; n * n];
    let (mut ah, mut al) = (vec![0.0; n * n], vec![0.0; n * n]);
    // Σ_{k≥L} (L/k)^{2t} ≤ 1 + L/(2t − 1) ≤ 1 + L/(2m − 1).
    let zeta_bound = 1.0 + tail.l as f64 / (2 * m - 1) as f64;
    let (mut series, mut scale) = (0.0, 0.0_f64);
    let mut t = 0usize;
    loop {
        t += 1;
        // Y ← (B + A) Y + A X_{m−1}, then X_j ← B X_j + A X_{j−1}, j from the top.
        times_a(&high, &mut ah);
        times_a(&low[m - 1], &mut al);
        for i in 0..n {
            for j in 0..n {
                let z = i * n + j;
                high[z] = bx[i] * high[z] + alpha * ah[z] + al[z];
            }
        }
        for j in (0..m).rev() {
            if j > 0 {
                times_a(&low[j - 1], &mut al);
            }
            for i in 0..n {
                for c in 0..n {
                    let z = i * n + c;
                    low[j][z] = bx[i] * low[j][z] + if j > 0 { al[z] } else { 0.0 };
                }
            }
        }
        if t < m {
            continue;
        }
        let trace: f64 = (0..n).map(|i| high[i * n + i]).sum();
        let sign = if t % 2 == 1 { 1.0 } else { -1.0 };
        let term = sign * trace / t as f64 * hurwitz_scaled(2 * t as u32, tail.l);
        series += term;
        scale = scale.max(term.abs());
        // |term_{t+1}| ≤ n ζ C(t+1, m) ρ^{t+1−m} / (t+1), and successive
        // majorants shrink by at most ρ (t+1)/(t+2−m).
        let next = t + 1;
        let binom = (0..m).fold(1.0, |c, j| c * (next - j) as f64 / (j + 1) as f64);
        let first = n as f64 * zeta_bound * binom / next as f64 * rho.powi((next - m) as i32);
        let ratio = rho * next as f64 / (next + 1 - m) as f64;
        // The leading term's majorant n ζ / m sets the absolute scale, so a
        // series whose traces vanish by symmetry still stops.
        let natural = n as f64 * zeta_bound / m as f64;
        let floor = f64::EPSILON * scale.max(series.abs()).max(natural);
        if ratio < 1.0 && first / (1.0 - ratio) <= floor {
            break;
        }
        if t > 4000 {
            return Err(SiError::runtime("the symbol word series did not settle"));
        }
    }
    let total = prefix + alpha.powi(m as i32) * series;
    if !total.is_finite() {
        return Err(SiError::value("the symbol tail was not finite"));
    }
    Ok(total)
}

/// The exact second- and third-order symbol tails at one node, for `B`
/// diagonal (`reference`, length `n`) and `A` symmetric (`perturbation`,
/// `n × n` row-major), summed over modes `k ≥ k_start`.
pub fn symbol_tail(
    k_start: usize,
    reference: &[f64],
    perturbation: &[f64],
) -> Result<SymbolTail, SiError> {
    let n = reference.len();
    if n == 0 || perturbation.len() != n * n {
        return Err(SiError::value(
            "the symbol tail needs an n × n perturbation",
        ));
    }
    let mut shifted = perturbation.to_vec();
    for i in 0..n {
        for j in 0..i {
            let s = 0.5 * (shifted[i * n + j] + shifted[j * n + i]);
            shifted[i * n + j] = s;
            shifted[j * n + i] = s;
        }
        shifted[i * n + i] += reference[i];
    }
    let shifted_values = if n == 1 {
        vec![shifted[0]]
    } else {
        crate::linalg::eigvalsh(&shifted, n)?
    };
    let mut a = shifted.clone();
    for i in 0..n {
        a[i * n + i] = perturbation[i * n + i];
    }
    if reference.iter().chain(&a).any(|x| !x.is_finite()) {
        return Err(SiError::value("the symbol tail needs finite symbols"));
    }
    // The induced ∞-norm bounds the spectral norm of the symmetric A.
    let anorm = a
        .chunks(n)
        .map(|row| row.iter().map(|x| x.abs()).sum::<f64>())
        .fold(0.0_f64, f64::max);
    let bnorm = reference.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let tail = Tail::new(k_start, anorm + bnorm)?;
    let first = Tail::d(tail.k);
    for v in reference.iter().chain(&shifted_values) {
        if !(first + v > 0.0) {
            return Err(SiError::value(format!(
                "a shifted symbol π²K² + {v:.6e} is not positive at K = {}",
                tail.k
            )));
        }
    }
    Ok(SymbolTail {
        order2: word_tail(&tail, reference, &a, anorm, bnorm, 2)?,
        order3: word_tail(&tail, reference, &a, anorm, bnorm, 3)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Direct summation to `k_end` plus the integral of the leading
    /// remainder, as an independent reference.
    fn brute(k_start: usize, b: &[f64], a: &[f64], k_end: usize) -> (f64, f64) {
        let n = b.len();
        let (mut parts2, mut parts3) = (Vec::new(), Vec::new());
        for k in k_start..k_end {
            let d = PI * PI * (k as f64) * (k as f64);
            // M = (d + B)^{−1/2} A (d + B)^{−1/2}; ln det(I + M) − tr M.
            let mut m = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    m[i * n + j] = a[i * n + j] / ((d + b[i]) * (d + b[j])).sqrt();
                }
            }
            // ln det(I + M) − tr M = Σ_j [ln(1 + μ_j) − μ_j] over the
            // eigenvalues of M, each summed by its series when μ_j is small.
            let mu = if n == 1 {
                vec![m[0]]
            } else {
                crate::linalg::eigvalsh(&m, n).unwrap()
            };
            parts2.push(mu.iter().map(|v| log1p_from(*v, 2)).sum::<f64>());
            parts3.push(mu.iter().map(|v| log1p_from(*v, 3)).sum::<f64>());
        }
        // Smallest terms first and compensated, so the sum's own rounding
        // stays near one ulp.
        let kahan = |parts: &[f64]| {
            let (mut sum, mut carry) = (0.0_f64, 0.0_f64);
            for x in parts.iter().rev() {
                let y = x - carry;
                let t = sum + y;
                carry = (t - sum) - y;
                sum = t;
            }
            sum
        };
        let mut o2 = kahan(&parts2);
        let mut o3 = kahan(&parts3);
        // Remainder beyond k_end: −½ tr(A²)/d² and +⅓ tr(A³)/d³ to leading order.
        let tr2: f64 = a.iter().map(|x| x * x).sum();
        let mut a3 = 0.0;
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    a3 += a[i * n + j] * a[j * n + k] * a[k * n + i];
                }
            }
        }
        let ke = k_end as f64 - 0.5;
        o2 += -0.5 * tr2 / (PI.powi(4) * 3.0 * ke.powi(3));
        o3 += a3 / 3.0 / (PI.powi(6) * 5.0 * ke.powi(5));
        (o2, o3)
    }

    #[test]
    fn the_hurwitz_sum_matches_its_definition() {
        // ζ(2) and ζ(4) in closed form, and the rest against a sum taken
        // from the smallest term up, so its own rounding stays below 1e-15.
        let exact = [(2u32, 1u64, PI * PI / 6.0), (4, 1, PI.powi(4) / 90.0)];
        for (s, l, value) in exact {
            let fast = hurwitz_scaled(s, l);
            assert!(
                (fast - value).abs() <= 4.0 * f64::EPSILON * value,
                "s {s} L {l}: {fast} vs {value}"
            );
        }
        for (s, l) in [(4u32, 7u64), (10, 3), (40, 2), (120, 50)] {
            let terms: Vec<f64> = (l..l + 200_000)
                .map(|k| (l as f64 / k as f64).powf(f64::from(s)))
                .collect();
            let direct: f64 = terms.iter().rev().sum();
            // Σ_{k ≥ l + 200000} (l/k)^s ≤ l^s / ((s − 1)(l + 199999)^{s−1}).
            let lf = l as f64;
            let rest = lf.powf(f64::from(s))
                / (f64::from(s - 1) * (lf + 199_999.0).powf(f64::from(s - 1)));
            let fast = hurwitz_scaled(s, l);
            assert!(
                (fast - direct).abs() <= 1e-14 * fast + rest,
                "s {s} L {l}: {fast} vs {direct}"
            );
        }
    }

    #[test]
    fn the_scalar_tail_matches_direct_summation() {
        for (k, a, b) in [
            (16usize, -18.5, 12.0),
            (4, 30.0, -100.0),
            (12, 1e-6, -150.0),
            (1, 2.0, 0.0),
            (4, -0.9999 * PI * PI * 16.0, 0.0),
        ] {
            let t = symbol_tail(k, &[b], &[a]).unwrap();
            let (o2, o3) = brute(k, &[b], &[a], 400_000);
            assert!(
                (t.order2 - o2).abs() <= 1e-13 * o2.abs().max(1e-12),
                "o2 {k} {a} {b}: {} vs {o2}",
                t.order2
            );
            assert!(
                (t.order3 - o3).abs() <= 1e-12 * o3.abs().max(1e-14),
                "o3 {k} {a} {b}: {} vs {o3}",
                t.order3
            );
        }
    }

    #[test]
    fn noncommuting_symbols_keep_their_off_diagonal_part() {
        let b = [3.0, 40.0, -20.0];
        let a = [-5.0, 7.0, 2.0, 7.0, 12.0, -9.0, 2.0, -9.0, 4.0];
        let t = symbol_tail(6, &b, &a).unwrap();
        let (o2, o3) = brute(6, &b, &a, 200_000);
        assert!(
            (t.order2 - o2).abs() <= 1e-11 * o2.abs(),
            "o2 {} vs {o2}",
            t.order2
        );
        assert!(
            (t.order3 - o3).abs() <= 1e-10 * o3.abs(),
            "o3 {} vs {o3}",
            t.order3
        );
        // The diagonal-only sum misses the coupling at second order.
        let mut diagonal = 0.0;
        for i in 0..3 {
            diagonal += symbol_tail(6, &[b[i]], &[a[i * 3 + i]]).unwrap().order2;
        }
        assert!(
            (diagonal - o2).abs() > 1e-3 * o2.abs(),
            "diagonal {diagonal} vs {o2}"
        );
    }

    #[test]
    fn a_vanishing_series_coefficient_does_not_stop_the_tail() {
        // b = −1, a = 3 from K = 6 has a series coefficient that is exactly
        // zero, and B = diag(−20, 20) with an off-diagonal A shifts the
        // reference in opposite directions; both stopped the old series
        // early. 70-digit references from the gamma-function closed form.
        for (b, a, r2, r3) in [
            (
                vec![-1.0],
                vec![3.0],
                -9.1068824993083321e-5,
                3.5803824900640506e-7,
            ),
            (
                vec![-20.0, 20.0],
                vec![0.0, 8.0, 8.0, 0.0],
                -1.2977391700906845e-3,
                -1.8916374666529517e-7,
            ),
            (
                vec![-20.0, 20.0],
                vec![0.0, 0.01, 0.01, 0.0],
                -2.0274218853742271e-9,
                -4.6169716321455840e-19,
            ),
        ] {
            let t = symbol_tail(6, &b, &a).unwrap();
            assert!(
                (t.order2 - r2).abs() <= 1e-13 * r2.abs(),
                "{b:?} order 2 {} vs {r2}",
                t.order2
            );
            assert!(
                (t.order3 - r3).abs() <= 1e-12 * r3.abs(),
                "{b:?} order 3 {} vs {r3}",
                t.order3
            );
        }
    }

    #[test]
    fn a_small_noncommuting_perturbation_keeps_its_own_scale() {
        // Order 2 is ≤ 0 for a positive shifted symbol; the old difference
        // of spectra returned positive values at these scales.
        let b = [3.0, 40.0, -20.0];
        let a = [-5.0, 7.0, 2.0, 7.0, 12.0, -9.0, 2.0, -9.0, 4.0];
        for (e, r2, r3) in [
            (1e-2, -4.2632559604478671e-7, 6.4844978173478605e-11),
            (1e-6, -4.2639043453593476e-15, 6.4870254235087401e-23),
            (1e-8, -4.2639044095808993e-19, 6.4870256738447728e-29),
            (1e-12, -4.2639044102295370e-27, 6.4870256763731668e-41),
        ] {
            let scaled: Vec<f64> = a.iter().map(|x| x * e).collect();
            let t = symbol_tail(6, &b, &scaled).unwrap();
            assert!(
                (t.order2 - r2).abs() <= 1e-13 * r2.abs(),
                "{e:e} order 2 {} vs {r2}",
                t.order2
            );
            assert!(
                (t.order3 - r3).abs() <= 1e-12 * r3.abs(),
                "{e:e} order 3 {} vs {r3}",
                t.order3
            );
        }
    }

    #[test]
    fn a_nonpositive_symbol_is_refused() {
        assert!(symbol_tail(1, &[-PI * PI * 1.01], &[0.0]).is_err());
        assert!(symbol_tail(2, &[0.0], &[-4.0 * PI * PI]).is_err());
    }
}
