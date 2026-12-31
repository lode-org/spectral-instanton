//! Matched thermal integral across the first crossover.
//!
//! The thermal transform of the resonant blocks, `K = τ Σ_s e^{−τs}[d_s M +
//! ħ Q_s]` with `M(τ) = π/[c sin(πτ/c)]` and `c = 2π/λ`, has poles of order
//! one and three at `τ = c`. A deep aggregate microcanonical expansion
//! `e^{−W(d)/ħ}[A₀(d) + ħA₁(d)]` in the depth `d = V‡ − E` gives the
//! canonical primitive
//!
//! ```text
//! P(τ) = (τ/ħ) ∫₀^{d_max} e^{(τd − W(d))/ħ} [A₀(d) + ħA₁(d)] dd,
//! ```
//!
//! whose endpoint at `d = 0` carries the same principal part. The matched
//! transform is `K_U = P + τ[F − PP(F)]`, where `F = K/τ` and `PP` is its
//! Laurent principal part at `u = c − τ = 0`. The subtraction is done in
//! exact series algebra, and near `u = 0` the regular part is evaluated from
//! its Taylor series, so no nearly equal large terms cancel.
//!
//! The endpoint data must satisfy `W = c d + a d² + …` with `a = cA/λ²`
//! summed over blocks, `A₀(0) = Σ d_s e^{−cs}` and the residues returned by
//! [`principal_part`]; [`endpoint_mismatch`] reports how far a supplied
//! primitive is from them.

use crate::error::SiError;
use crate::golden::gauss_legendre;
use crate::resonant_blocks::ResonantBlock;

const TWO_PI: f64 = 2.0 * std::f64::consts::PI;
/// Lowest power of `u` carried.
const LOW: i32 = -3;
/// Highest power of `u` carried.
const HIGH: i32 = 16;
const LEN: usize = (HIGH - LOW + 1) as usize;

#[derive(Clone, Copy)]
struct Series([f64; LEN]);

impl Series {
    fn zero() -> Self {
        Self([0.0; LEN])
    }
    fn at(&self, p: i32) -> f64 {
        self.0[(p - LOW) as usize]
    }
    fn set(&mut self, p: i32, v: f64) {
        self.0[(p - LOW) as usize] = v;
    }
    fn mul(&self, other: &Self) -> Self {
        let mut out = Self::zero();
        for i in LOW..=HIGH {
            let a = self.at(i);
            if a == 0.0 {
                continue;
            }
            for j in LOW..=HIGH {
                let p = i + j;
                if !(LOW..=HIGH).contains(&p) {
                    continue;
                }
                let b = other.at(j);
                out.0[(p - LOW) as usize] += a * b;
            }
        }
        out
    }
    fn scale(&self, k: f64) -> Self {
        let mut out = *self;
        out.0.iter_mut().for_each(|x| *x *= k);
        out
    }
    fn add(&self, other: &Self) -> Self {
        let mut out = *self;
        for (x, y) in out.0.iter_mut().zip(other.0.iter()) {
            *x += y;
        }
        out
    }
    /// `d/du`.
    fn derivative(&self) -> Self {
        let mut out = Self::zero();
        for p in LOW..=HIGH {
            let q = p - 1;
            if q >= LOW {
                out.set(q, p as f64 * self.at(p));
            }
        }
        out
    }
    fn regular(&self, u: f64) -> f64 {
        let mut acc = 0.0;
        for p in (0..=HIGH).rev() {
            acc = acc * u + self.at(p);
        }
        acc
    }
}

/// Coefficients of `x / sin x = Σ g_k x^{2k}` by series inversion.
fn x_over_sin(terms: usize) -> Vec<f64> {
    let mut s = vec![0.0; terms];
    let mut fact = 1.0;
    for (k, sk) in s.iter_mut().enumerate() {
        if k > 0 {
            fact *= ((2 * k) * (2 * k + 1)) as f64;
        }
        *sk = if k % 2 == 0 { 1.0 } else { -1.0 } / fact;
    }
    let mut g = vec![0.0; terms];
    g[0] = 1.0;
    for k in 1..terms {
        g[k] = -(1..=k).map(|j| s[j] * g[k - j]).sum::<f64>();
    }
    g
}

/// `F = K/τ` as a Laurent series in `u = c − τ`, split into its leading
/// and first-order parts.
fn laurent(blocks: &[ResonantBlock], lambda: f64) -> (Series, Series) {
    let c = TWO_PI / lambda;
    let k = std::f64::consts::PI / c;
    let g = x_over_sin(((HIGH + 2) / 2) as usize + 1);
    let mut m = Series::zero();
    for (j, gj) in g.iter().enumerate() {
        let p = 2 * j as i32 - 1;
        if p <= HIGH {
            m.set(p, gj * k.powi(2 * j as i32));
        }
    }
    let dm = m.derivative();
    // Derivatives in τ = c − u.
    let m1 = dm.scale(-1.0);
    let m2 = dm.derivative();
    let mut tau = Series::zero();
    tau.set(0, c);
    tau.set(1, -1.0);
    let mut f0 = Series::zero();
    let mut f1 = Series::zero();
    for b in blocks {
        let mut boltz = Series::zero();
        let mut term = rgsafemath_core::exp_certified(-c * b.energy);
        for p in 0..=HIGH {
            boltz.set(p, term);
            term *= b.energy / (p + 1) as f64;
        }
        f0 = f0.add(&boltz.mul(&m).scale(b.degeneracy as f64));
        let quad = tau
            .mul(&m2)
            .add(&m1.scale(2.0))
            .scale(b.trace_a / (lambda * lambda));
        let lin = tau.mul(&m1).add(&m).scale(-b.trace_b / lambda);
        let cst = tau.mul(&m).scale(b.trace_d);
        f1 = f1.add(&boltz.mul(&quad.add(&lin).add(&cst)).scale(-1.0));
    }
    (f0, f1)
}

/// Principal part of `F = K/τ` at `τ = c`: the coefficient of `u⁻¹` in the
/// leading part and of `u⁻³, u⁻², u⁻¹` in the first-order part.
pub fn principal_part(blocks: &[ResonantBlock], lambda: f64) -> (f64, [f64; 3]) {
    let (f0, f1) = laurent(blocks, lambda);
    (f0.at(-1), [f1.at(-3), f1.at(-2), f1.at(-1)])
}

/// Deep aggregate microcanonical primitive.
pub struct Primitive<'a> {
    /// Longitudinal action `W(d)`.
    pub action: &'a dyn Fn(f64) -> f64,
    /// Leading amplitude `A₀(d)`.
    pub leading: &'a dyn Fn(f64) -> f64,
    /// First-order amplitude `A₁(d)`.
    pub first: &'a dyn Fn(f64) -> f64,
    /// Upper depth of the integral.
    pub depth: f64,
}

/// Endpoint data of a primitive compared with the block residues:
/// `[A₀(0) − r₀, −2aA₀(0) − r₃, A₀'(0) − r₂, A₁(0) − r₁]`, with `a` and
/// `A₀'(0)` from the supplied second derivative of `W` and first derivative
/// of `A₀` at zero.
pub fn endpoint_mismatch(
    blocks: &[ResonantBlock],
    lambda: f64,
    primitive: &Primitive<'_>,
    action_second: f64,
    leading_slope: f64,
) -> [f64; 4] {
    let (r0, r1) = principal_part(blocks, lambda);
    let a0 = (primitive.leading)(0.0);
    let a = 0.5 * action_second;
    [
        a0 - r0,
        -2.0 * a * a0 - r1[0],
        leading_slope - r1[1],
        (primitive.first)(0.0) - r1[2],
    ]
}

/// Parts of the matched thermal transform.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatchedThermal {
    /// Canonical primitive `P(τ)` through first order.
    pub primitive: f64,
    /// Regular boundary `τ[F − PP(F)]` through first order.
    pub boundary: f64,
    /// `K_U = primitive + boundary`.
    pub total: f64,
    /// Leading-order `K_U` (amplitude `A₀`, boundary of `F₀`).
    pub leading: f64,
}

/// Matched thermal transform `K_U(τ)` for `0 < τ < 2c`, with the primitive
/// integrated on `panels` Gauss–Legendre panels of order 20.
///
/// The poles cancel only when the primitive's endpoint data equal the block
/// residues; this function takes the primitive as given and does not check
/// that. [`endpoint_mismatch`] reports the four residue gaps and is the
/// caller's accuracy certificate. A transform that is not positive is
/// refused.
pub fn matched_thermal(
    blocks: &[ResonantBlock],
    lambda: f64,
    tau: f64,
    hbar: f64,
    primitive: &Primitive<'_>,
    panels: usize,
) -> Result<MatchedThermal, SiError> {
    if !(lambda > 0.0 && lambda.is_finite() && hbar > 0.0 && hbar.is_finite()) {
        return Err(SiError::value(
            "matched thermal transform needs positive λ and ħ",
        ));
    }
    let c = TWO_PI / lambda;
    if !(tau > 0.0 && tau < 2.0 * c) {
        return Err(SiError::value(
            "matched thermal transform covers the first crossover, 0 < τ < 4π/λ",
        ));
    }
    if !(primitive.depth > 0.0 && panels > 0) {
        return Err(SiError::value("matched thermal primitive needs a depth"));
    }
    let (f0, f1) = laurent(blocks, lambda);
    let u = c - tau;
    let (b0, b1) = if u.abs() < 0.1 * c {
        (f0.regular(u), f1.regular(u))
    } else {
        let x = std::f64::consts::PI * tau / c;
        let k = std::f64::consts::PI / c;
        let (sin, cos) = rgsafemath_core::sincos_certified(x);
        let m = k / sin;
        let m1 = -k * k * cos / (sin * sin);
        let m2 = k * k * k * (1.0 + cos * cos) / (sin * sin * sin);
        let (mut d0, mut d1) = (0.0, 0.0);
        for b in blocks {
            let boltz = rgsafemath_core::exp_certified(-tau * b.energy);
            d0 += b.degeneracy as f64 * boltz * m;
            d1 -= boltz
                * (b.trace_a / (lambda * lambda) * (tau * m2 + 2.0 * m1)
                    - b.trace_b / lambda * (tau * m1 + m)
                    + b.trace_d * tau * m);
        }
        let pp0 = f0.at(-1) / u;
        let pp1 = f1.at(-3) / u.powi(3) + f1.at(-2) / (u * u) + f1.at(-1) / u;
        (d0 - pp0, d1 - pp1)
    };
    let quad = gauss_legendre(20)?;
    let width = primitive.depth / panels as f64;
    let mut exps = Vec::with_capacity(panels * 20);
    let mut amps = Vec::with_capacity(panels * 20);
    for p in 0..panels {
        for (phi, w) in quad.phi.iter().zip(&quad.weight) {
            let d = (p as f64 + phi) * width;
            exps.push((tau * d - (primitive.action)(d)) / hbar);
            amps.push((
                w * width * (primitive.leading)(d),
                w * width * (primitive.first)(d),
            ));
        }
    }
    let top = exps.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let (mut lead, mut first) = (0.0, 0.0);
    for (e, (a0, a1)) in exps.iter().zip(&amps) {
        let weight = rgsafemath_core::exp_certified(e - top);
        lead += weight * a0;
        first += weight * a1;
    }
    let scale = tau / hbar * rgsafemath_core::exp_certified(top);
    let primitive_lead = scale * lead;
    let primitive_total = scale * (lead + hbar * first);
    let boundary = tau * (b0 + hbar * b1);
    let total = primitive_total + boundary;
    let leading = primitive_lead + tau * b0;
    if !(total.is_finite() && leading.is_finite()) {
        return Err(SiError::value("matched thermal transform is not finite"));
    }
    if !(total > 0.0 && leading > 0.0) {
        return Err(SiError::value(format!(
            "matched thermal transform is not positive at τ = {tau:.6e}: total {total:.6e}, leading {leading:.6e}"
        )));
    }
    Ok(MatchedThermal {
        primitive: primitive_total,
        boundary,
        total,
        leading,
    })
}

/// First-order microcanonical amplitude from the relative canonical
/// coefficient `Γ₁` at the interior saddle `τ = W'(d)`, removing the
/// Laplace correction of the energy integral:
/// `A₁/A₀ = Γ₁ − γ − A₀''/(2A₀W'') + A₀'W'''/(2A₀W''²)` with
/// `γ = 5W'''²/(24W''³) − W''''/(8W''²)`.
/// `action` holds `W''`, `W'''`, `W''''`; `leading` holds `A₀`, `A₀'`, `A₀''`.
pub fn first_amplitude(gamma1: f64, action: [f64; 3], leading: [f64; 3]) -> f64 {
    let [w2, w3, w4] = action;
    let [a0, a1, a2] = leading;
    let gamma = 5.0 * w3 * w3 / (24.0 * w2 * w2 * w2) - w4 / (8.0 * w2 * w2);
    a0 * (gamma1 - gamma - a2 / (2.0 * a0 * w2) + a1 * w3 / (2.0 * a0 * w2 * w2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qnf::saddle_normal_form;

    const V0: f64 = 1.0;

    fn lambda() -> f64 {
        (2.0 * V0).sqrt()
    }

    fn action(d: f64) -> f64 {
        TWO_PI * 2.0_f64.sqrt() * (V0.sqrt() - (V0 - d).max(0.0).sqrt())
    }

    /// `ln T` of the Eckart barrier `V₀ sech² x`, unit mass.
    fn log_transmission(e: f64, hbar: f64) -> f64 {
        let c = std::f64::consts::PI * (2.0 * e).sqrt() / hbar;
        let b = 0.5 * std::f64::consts::PI * (8.0 * V0 / (hbar * hbar) - 1.0).sqrt();
        let lr = 2.0 * (b - c) + 2.0 * ((-2.0 * b).exp().ln_1p() - (-(-2.0 * c).exp_m1()).ln());
        -(lr.max(0.0) + (-lr.abs()).exp().ln_1p())
    }

    fn exact(tau: f64, hbar: f64) -> f64 {
        let quad = gauss_legendre(20).unwrap();
        let mut total = 0.0;
        for (lo, hi, n) in [(1e-14, V0, 4000), (V0, V0 + 80.0 * hbar / tau, 2000)] {
            let width = (hi - lo) / n as f64;
            for p in 0..n {
                for (phi, w) in quad.phi.iter().zip(&quad.weight) {
                    let e = lo + (p as f64 + phi) * width;
                    total += w * width * (tau * (V0 - e) / hbar + log_transmission(e, hbar)).exp();
                }
            }
        }
        tau / hbar * total
    }

    fn eckart_blocks() -> Vec<ResonantBlock> {
        let nf = saddle_normal_form(lambda(), &[], &[0.0], &[16.0 * V0]).unwrap();
        vec![nf.channel(&[])]
    }

    #[test]
    fn the_series_and_direct_boundaries_agree_where_they_meet() {
        let blocks = vec![
            ResonantBlock {
                energy: 0.45,
                degeneracy: 1,
                trace_a: 0.3,
                trace_b: -0.05,
                trace_d: 0.02,
            },
            ResonantBlock {
                energy: 1.35,
                degeneracy: 2,
                trace_a: 0.7,
                trace_b: 0.04,
                trace_d: -0.1,
            },
        ];
        let lambda = 1.3;
        let c = TWO_PI / lambda;
        let zero = |_: f64| 0.0;
        let prim = Primitive {
            action: &|d| c * d,
            leading: &zero,
            first: &zero,
            depth: 1.0,
        };
        for side in [-1.0, 1.0] {
            let inside =
                matched_thermal(&blocks, lambda, c - side * 0.0999999 * c, 0.1, &prim, 1).unwrap();
            let outside =
                matched_thermal(&blocks, lambda, c - side * 0.1000001 * c, 0.1, &prim, 1).unwrap();
            let gap = (inside.boundary - outside.boundary).abs() / outside.boundary.abs();
            assert!(gap < 1e-6, "{gap:e}");
        }
    }

    #[test]
    fn the_eckart_endpoint_matches_the_normal_form_residues() {
        let blocks = eckart_blocks();
        let first = std::f64::consts::PI / (4.0 * 2.0_f64.sqrt());
        let prim = Primitive {
            action: &action,
            leading: &|_| 1.0,
            first: &|_| first,
            depth: V0,
        };
        // W'' = 2π√2 · ¼ V₀^{-3/2} at d = 0.
        let w2 = TWO_PI * 2.0_f64.sqrt() / 4.0;
        for gap in endpoint_mismatch(&blocks, lambda(), &prim, w2, 0.0) {
            assert!(gap.abs() < 1e-13, "{gap:e}");
        }
    }

    #[test]
    fn the_matched_transform_converges_at_second_order_through_crossover() {
        let blocks = eckart_blocks();
        let first = std::f64::consts::PI / (4.0 * 2.0_f64.sqrt());
        let prim = Primitive {
            action: &action,
            leading: &|_| 1.0,
            first: &|_| first,
            depth: V0 * (1.0 - 1e-12),
        };
        let c = TWO_PI / lambda();
        let mut worst = Vec::new();
        for hbar in [0.16, 0.08, 0.04] {
            let mut w = 0.0_f64;
            for r in [0.8, 0.95, 1.0, 1.05, 1.3] {
                let tau = r * c;
                let k = matched_thermal(&blocks, lambda(), tau, hbar, &prim, 4000).unwrap();
                w = w.max((k.total / exact(tau, hbar) - 1.0).abs());
            }
            worst.push(w);
        }
        for pair in worst.windows(2) {
            let ratio = pair[0] / pair[1];
            assert!(ratio > 3.5 && ratio < 4.5, "{worst:?}");
        }
    }

    #[test]
    fn transverse_channels_match_the_shifted_channel_sum() {
        // V = V₀ sech² x + ω²y²/2: exact K = K_Eckart(τ) Σ_n e^{−τω(n+½)}.
        let omega = 0.9_f64;
        let nf = saddle_normal_form(lambda(), &[omega], &[0.0; 8], &{
            let mut q = [0.0; 16];
            q[0] = 16.0 * V0;
            q
        })
        .unwrap();
        let blocks = nf.blocks(80);
        let root2 = 2.0_f64.sqrt();
        let w1 = |d: f64| std::f64::consts::PI * root2 / (1.0 - d).sqrt();
        let w2 = |d: f64| 0.5 * std::f64::consts::PI * root2 / (1.0 - d).powf(1.5);
        let sum = |t: f64, r: i32| -> f64 {
            (0..200)
                .map(|n| (n as f64 + 0.5).powi(r) * (-t * omega * (n as f64 + 0.5)).exp())
                .sum()
        };
        let first_eckart = std::f64::consts::PI / (4.0 * root2);
        let lead = |d: f64| sum(w1(d), 0);
        let first = |d: f64| lead(d) * first_eckart - 0.5 * w2(d) * omega * omega * sum(w1(d), 2);
        let prim = Primitive {
            action: &action,
            leading: &lead,
            first: &first,
            depth: V0 * (1.0 - 1e-9),
        };
        let slope = -w2(0.0) * omega * sum(w1(0.0), 1);
        for gap in endpoint_mismatch(&blocks, lambda(), &prim, w2(0.0), slope) {
            assert!(gap.abs() < 1e-12, "{gap:e}");
        }
        let c = TWO_PI / lambda();
        let mut worst = Vec::new();
        for hbar in [0.16, 0.08, 0.04] {
            let mut w = 0.0_f64;
            for r in [0.8, 0.95, 1.0, 1.05, 1.3] {
                let tau = r * c;
                let reference = exact(tau, hbar) * sum(tau, 0);
                let k = matched_thermal(&blocks, lambda(), tau, hbar, &prim, 4000).unwrap();
                w = w.max((k.total / reference - 1.0).abs());
            }
            worst.push(w);
        }
        for pair in worst.windows(2) {
            let ratio = pair[0] / pair[1];
            assert!(ratio > 3.3 && ratio < 4.7, "{worst:?}");
        }
    }

    #[test]
    fn the_amplitude_inversion_undoes_the_laplace_correction() {
        // W = 2d² + 0.3d³ + 0.1d⁴ near d = 1, A₀ = 1 + 0.2d + 0.1d², A₁ chosen.
        let w = |d: f64| 2.0 * d * d + 0.3 * d.powi(3) + 0.1 * d.powi(4);
        let a0 = |d: f64| 1.0 + 0.2 * d + 0.1 * d * d;
        let (d0, a1) = (1.0_f64, 0.37);
        let tau = 4.0 * d0 + 0.9 * d0 * d0 + 0.4 * d0.powi(3);
        let w2 = 4.0 + 1.8 * d0 + 1.2 * d0 * d0;
        let w3 = 1.8 + 2.4 * d0;
        let w4 = 2.4;
        let lead = [a0(d0), 0.2 + 0.2 * d0, 0.2];
        // Canonical Γ₁ by the forward Laplace formula, then invert.
        let gamma = 5.0 * w3 * w3 / (24.0 * w2.powi(3)) - w4 / (8.0 * w2 * w2);
        let gamma1 = a1 / lead[0] + gamma + lead[2] / (2.0 * lead[0] * w2)
            - lead[1] * w3 / (2.0 * lead[0] * w2 * w2);
        assert!((first_amplitude(gamma1, [w2, w3, w4], lead) - a1).abs() < 1e-14);
        // And the forward formula is the Laplace expansion: check by quadrature.
        let quad = gauss_legendre(20).unwrap();
        let mut ratios = Vec::new();
        for hbar in [0.02, 0.01, 0.005] {
            let (mut total, n, lo, hi) = (0.0, 4000, 0.0, 2.0);
            let width: f64 = (hi - lo) / n as f64;
            for p in 0..n {
                for (phi, wq) in quad.phi.iter().zip(&quad.weight) {
                    let d = lo + (p as f64 + phi) * width;
                    total += wq
                        * width
                        * ((tau * (d - d0) - (w(d) - w(d0))) / hbar).exp()
                        * (a0(d) + hbar * a1);
                }
            }
            let gauss = (TWO_PI * hbar / w2).sqrt() * a0(d0);
            ratios.push((total / gauss - 1.0 - hbar * gamma1).abs());
        }
        for pair in ratios.windows(2) {
            let r = pair[0] / pair[1];
            assert!(r > 3.5 && r < 4.5, "{ratios:?}");
        }
    }
}
