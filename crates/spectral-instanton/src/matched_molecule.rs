//! The matched thermal transform on a molecular surface.
//!
//! [`crate::matched_thermal`] takes the barrier-top channel blocks and a deep
//! primitive `e^{-W(d)/ħ} A₀(d)`. On a molecule both come from the surface:
//!
//! - the saddle normal form from the third and fourth derivatives of the
//!   surface in mass-weighted normal coordinates, here central differences of
//!   exact Hessian-vector products extrapolated in the step
//!   ([`pes_normal_form`]);
//! - the deep primitive from the family of bounce orbits: the period `τ(d)`
//!   gives `W(d) = ∫₀^d τ`, and each orbit's canonical instanton factor,
//!   inverted through the stationary point of the energy integral, gives
//!   `A₀` at that depth ([`LeadingPrimitive`]).
//!
//! At leading order the block transform is the parabolic factor times the
//! harmonic transverse partition function, `K₀(τ) = τ M(τ) Z(τ)`. The
//! transverse factor is divided out before matching: the deep amplitude of a
//! molecule carries `Z(τ(d))`, whose logarithm changes along the family by
//! more than the barrier action when the transverse zero-point energy exceeds
//! the depth range, as it does for H + CH₄, and that variation would move the
//! stationary point of the energy integral by about the zero-point energy.
//! With `Z(τ)` taken out at the canonical `τ`,
//!
//! ```text
//! κ_U(τ) = τ ∫₀^D e^{τd − W(d)} a(d) dd + τ [M(τ) − 1/u],   u = c − τ,
//! ```
//!
//! where `a(d)` is the instanton factor relative to `Z(τ)`, a ratio of
//! fluctuation factors that varies slowly, `a(0) = 1` is the residue of the
//! parabolic factor, and the expression is exact for a parabolic barrier with
//! harmonic transverse modes. Atomic units, `ħ = 1`.

use crate::cold::{system_motion, ColdSystem};
use crate::golden::gauss_legendre;
use crate::pes::Pes;
use crate::qnf::{saddle_thermal_form, NormalForm, ThermalForm};
use crate::SiError;
use std::f64::consts::PI;

/// The saddle normal form of a surface, with the gaps of its derivative
/// tensors between the step and the doubled step.
#[derive(Debug, Clone)]
pub struct PesNormalForm {
    /// Unstable mass-weighted frequency.
    pub lambda: f64,
    /// Transverse mass-weighted frequencies, ascending.
    pub omegas: Vec<f64>,
    /// The normal form with the reaction-coordinate cubic removed; the
    /// transverse cubic is in `thermal`.
    pub form: NormalForm,
    /// The same form with the transverse cubic kept for the thermal trace,
    /// finite at any transverse resonance.
    pub thermal: ThermalForm,
    /// Smallest `|ω_k ± ω_l ± ω_m|` over transverse cubic couplings that are
    /// not zero, relative to the largest frequency.
    pub cubic_detuning: f64,
    /// Largest Richardson correction of a third derivative.
    pub cubic_gap: f64,
    /// Largest Richardson correction of a fourth derivative.
    pub quartic_gap: f64,
    /// Hessian-vector products spent on the tensors.
    pub products: u64,
}

impl PesNormalForm {
    /// `c = 2π/λ`, the crossover period.
    pub fn crossover(&self) -> f64 {
        2.0 * PI / self.lambda
    }

    /// `W''(0) = 2a` of the classical family, `a = c A / λ²`.
    pub fn action_curvature(&self) -> f64 {
        2.0 * self.crossover() * self.form.a / (self.lambda * self.lambda)
    }

    /// `ln Z(τ)` of the harmonic transverse modes.
    pub fn log_partition(&self, tau: f64) -> Result<f64, SiError> {
        log_partition(&self.omegas, tau)
    }
}

/// `ln ∏ 1/(2 sinh(τω/2))`.
pub fn log_partition(omegas: &[f64], tau: f64) -> Result<f64, SiError> {
    let mut sum = 0.0;
    for &w in omegas {
        sum -= crate::spectral::log_two_sinh(0.5 * tau * w)?;
    }
    Ok(sum)
}

/// Normal form of the saddle `system.x_ts` from step-extrapolated central
/// differences of exact Hessian-vector products along the normal modes.
///
/// `step` is the displacement in mass-weighted normal coordinates. The
/// tensors are formed at `step` and `2 step`, combined as `(4X(h) − X(2h))/3`,
/// and symmetrised over index permutations.
pub fn pes_normal_form<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    step: f64,
) -> Result<PesNormalForm, SiError> {
    if !(step > 0.0 && step.is_finite()) {
        return Err(SiError::value("the normal-form step must be positive"));
    }
    let x = system.x_ts;
    let masses = system.masses;
    let modes = crate::cbe::saddle_modes(pes, x, masses, system_motion(system)?)?;
    let mut order: Vec<usize> = (0..modes.values.len()).collect();
    order.sort_by(|&i, &j| modes.values[i].total_cmp(&modes.values[j]));
    let n = order.len();
    if n < 1 || !(modes.values[order[0]] < 0.0) {
        return Err(SiError::runtime("the saddle has no unstable mode"));
    }
    if n > 1 && !(modes.values[order[1]] > 0.0) {
        return Err(SiError::runtime(
            "the saddle has more than one unstable mode",
        ));
    }
    let lambda = (-modes.values[order[0]]).sqrt();
    let omegas: Vec<f64> = order[1..].iter().map(|&i| modes.values[i].sqrt()).collect();
    // Cartesian images M^{-1/2} q of the normal modes.
    let images: Vec<Vec<f64>> = order
        .iter()
        .map(|&i| {
            modes.vectors[i]
                .iter()
                .zip(masses)
                .map(|(q, m)| q / m.sqrt())
                .collect()
        })
        .collect();
    let mut products = modes.products;
    let mut hessian = |shift: &[(usize, f64)], pes: &mut P| -> Result<Vec<f64>, SiError> {
        let mut y = x.to_vec();
        for &(k, s) in shift {
            for (yi, ci) in y.iter_mut().zip(&images[k]) {
                *yi += s * ci;
            }
        }
        let mut out = vec![0.0; n * n];
        for b in 0..n {
            let hv = pes.product(&y, &images[b])?;
            products += 1;
            for a in 0..n {
                out[a * n + b] = images[a].iter().zip(&hv).map(|(c, h)| c * h).sum();
            }
        }
        Ok(out)
    };
    let mut tensors = |h: f64, pes: &mut P| -> Result<(Vec<f64>, Vec<f64>), SiError> {
        let centre = hessian(&[], pes)?;
        let mut plus = Vec::with_capacity(n);
        let mut minus = Vec::with_capacity(n);
        for k in 0..n {
            plus.push(hessian(&[(k, h)], pes)?);
            minus.push(hessian(&[(k, -h)], pes)?);
        }
        let mut cubic = vec![0.0; n * n * n];
        let mut quartic = vec![0.0; n * n * n * n];
        for k in 0..n {
            for ab in 0..n * n {
                cubic[k * n * n + ab] = (plus[k][ab] - minus[k][ab]) / (2.0 * h);
                quartic[(k * n + k) * n * n + ab] =
                    (plus[k][ab] - 2.0 * centre[ab] + minus[k][ab]) / (h * h);
            }
        }
        for k in 0..n {
            for l in (k + 1)..n {
                let pp = hessian(&[(k, h), (l, h)], pes)?;
                let pm = hessian(&[(k, h), (l, -h)], pes)?;
                let mp = hessian(&[(k, -h), (l, h)], pes)?;
                let mm = hessian(&[(k, -h), (l, -h)], pes)?;
                for ab in 0..n * n {
                    let value = (pp[ab] - pm[ab] - mp[ab] + mm[ab]) / (4.0 * h * h);
                    quartic[(k * n + l) * n * n + ab] = value;
                    quartic[(l * n + k) * n * n + ab] = value;
                }
            }
        }
        Ok((symmetrise3(&cubic, n), symmetrise4(&quartic, n)))
    };
    let (c1, q1) = tensors(step, pes)?;
    let (c2, q2) = tensors(2.0 * step, pes)?;
    let extrapolate = |fine: &[f64], coarse: &[f64]| -> (Vec<f64>, f64) {
        let mut gap = 0.0_f64;
        let out = fine
            .iter()
            .zip(coarse)
            .map(|(f, c)| {
                let correction = (f - c) / 3.0;
                gap = gap.max(correction.abs());
                f + correction
            })
            .collect();
        (out, gap)
    };
    let (cubic, cubic_gap) = extrapolate(&c1, &c2);
    let (quartic, quartic_gap) = extrapolate(&q1, &q2);
    let thermal = saddle_thermal_form(lambda, &omegas, &cubic, &quartic)
        .map_err(|refusal| SiError::runtime(format!("the saddle normal form: {refusal:?}")))?;
    let m = omegas.len();
    let top = omegas.iter().copied().fold(lambda, f64::max);
    let mut cubic_detuning = f64::INFINITY;
    let mut largest = 0.0_f64;
    for t in &thermal.transverse_cubic {
        largest = largest.max(t.abs());
    }
    for k in 0..m {
        for l in 0..m {
            for q in 0..m {
                if thermal.transverse_cubic[(k * m + l) * m + q].abs() <= 1e-9 * largest {
                    continue;
                }
                let (a, b, c) = (omegas[k], omegas[l], omegas[q]);
                for omega in [a + b - c, a - b + c, -a + b + c] {
                    cubic_detuning = cubic_detuning.min(omega.abs() / top);
                }
            }
        }
    }
    Ok(PesNormalForm {
        lambda,
        omegas,
        form: thermal.form.clone(),
        thermal,
        cubic_detuning,
        cubic_gap,
        quartic_gap,
        products,
    })
}

fn symmetrise3(t: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; t.len()];
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let perms = [
                    (i, j, k),
                    (i, k, j),
                    (j, i, k),
                    (j, k, i),
                    (k, i, j),
                    (k, j, i),
                ];
                let mean: f64 = perms
                    .iter()
                    .map(|&(a, b, c)| t[(a * n + b) * n + c])
                    .sum::<f64>()
                    / 6.0;
                out[(i * n + j) * n + k] = mean;
            }
        }
    }
    out
}

fn symmetrise4(t: &[f64], n: usize) -> Vec<f64> {
    let index = |a: usize, b: usize, c: usize, d: usize| ((a * n + b) * n + c) * n + d;
    let mut out = vec![0.0; t.len()];
    let mut perms: Vec<[usize; 4]> = Vec::with_capacity(24);
    for a in 0..4 {
        for b in 0..4 {
            for c in 0..4 {
                for d in 0..4 {
                    if a != b && a != c && a != d && b != c && b != d && c != d {
                        perms.push([a, b, c, d]);
                    }
                }
            }
        }
    }
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                for l in 0..n {
                    let idx = [i, j, k, l];
                    let mean: f64 = perms
                        .iter()
                        .map(|p| t[index(idx[p[0]], idx[p[1]], idx[p[2]], idx[p[3]])])
                        .sum::<f64>()
                        / 24.0;
                    out[index(i, j, k, l)] = mean;
                }
            }
        }
    }
    out
}

/// Cubic spline with end slopes from the quadratic through the end knots.
#[derive(Debug, Clone)]
pub struct ClampedSpline {
    x: Vec<f64>,
    y: Vec<f64>,
    /// Second derivatives at the knots.
    m: Vec<f64>,
    /// `∫_{x₀}^{x_i} y`.
    cumulative: Vec<f64>,
}

impl ClampedSpline {
    pub fn new(x: &[f64], y: &[f64]) -> Result<Self, SiError> {
        let n = x.len();
        if n < 3 || y.len() != n || x.windows(2).any(|w| !(w[1] > w[0])) {
            return Err(SiError::value(
                "a spline needs three increasing knots and as many values",
            ));
        }
        // End slopes from the interpolating polynomial through the four end
        // knots (three when there are three), so cubic data are reproduced.
        let slope = |knots: &[usize], at: usize| -> f64 {
            let t = x[at];
            knots
                .iter()
                .map(|&i| {
                    let mut weight = 0.0;
                    for &j in knots.iter().filter(|&&j| j != i) {
                        let mut term = 1.0 / (x[i] - x[j]);
                        for &k in knots.iter().filter(|&&k| k != i && k != j) {
                            term *= (t - x[k]) / (x[i] - x[k]);
                        }
                        weight += term;
                    }
                    y[i] * weight
                })
                .sum()
        };
        let take = n.min(4);
        let head: Vec<usize> = (0..take).collect();
        let tail: Vec<usize> = (n - take..n).collect();
        let s0 = slope(&head, 0);
        let sn = slope(&tail, n - 1);
        let h: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
        let mut lower = vec![0.0; n];
        let mut diag = vec![0.0; n];
        let mut upper = vec![0.0; n];
        let mut rhs = vec![0.0; n];
        diag[0] = 2.0 * h[0];
        upper[0] = h[0];
        rhs[0] = 6.0 * ((y[1] - y[0]) / h[0] - s0);
        for i in 1..n - 1 {
            lower[i] = h[i - 1];
            diag[i] = 2.0 * (h[i - 1] + h[i]);
            upper[i] = h[i];
            rhs[i] = 6.0 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1]);
        }
        lower[n - 1] = h[n - 2];
        diag[n - 1] = 2.0 * h[n - 2];
        rhs[n - 1] = 6.0 * (sn - (y[n - 1] - y[n - 2]) / h[n - 2]);
        for i in 1..n {
            let w = lower[i] / diag[i - 1];
            diag[i] -= w * upper[i - 1];
            rhs[i] -= w * rhs[i - 1];
        }
        let mut m = vec![0.0; n];
        m[n - 1] = rhs[n - 1] / diag[n - 1];
        for i in (0..n - 1).rev() {
            m[i] = (rhs[i] - upper[i] * m[i + 1]) / diag[i];
        }
        let mut cumulative = vec![0.0; n];
        for i in 0..n - 1 {
            let piece = 0.5 * h[i] * (y[i] + y[i + 1]) - h[i].powi(3) * (m[i] + m[i + 1]) / 24.0;
            cumulative[i + 1] = cumulative[i] + piece;
        }
        if m.iter().chain(&cumulative).any(|v| !v.is_finite()) {
            return Err(SiError::value("the spline was not finite"));
        }
        Ok(Self {
            x: x.to_vec(),
            y: y.to_vec(),
            m,
            cumulative,
        })
    }

    fn piece(&self, t: f64) -> usize {
        let n = self.x.len();
        match self.x.binary_search_by(|v| v.total_cmp(&t)) {
            Ok(i) => i.min(n - 2),
            Err(0) => 0,
            Err(i) => (i - 1).min(n - 2),
        }
    }

    /// Value, first derivative and integral from the first knot.
    pub fn eval(&self, t: f64) -> (f64, f64, f64) {
        let i = self.piece(t);
        let h = self.x[i + 1] - self.x[i];
        let a = (self.x[i + 1] - t) / h;
        let b = (t - self.x[i]) / h;
        let (mi, mj) = (self.m[i], self.m[i + 1]);
        let (yi, yj) = (self.y[i], self.y[i + 1]);
        let value = a * yi + b * yj + ((a * a * a - a) * mi + (b * b * b - b) * mj) * h * h / 6.0;
        let slope =
            (yj - yi) / h - (3.0 * a * a - 1.0) * h * mi / 6.0 + (3.0 * b * b - 1.0) * h * mj / 6.0;
        // ∫_{x_i}^{t} of the piece, in s = t − x_i, with a = 1 − s/h.
        let s = t - self.x[i];
        let a_end = 1.0 - s / h;
        let integral_a = s - s * s / (2.0 * h);
        let integral_b = s * s / (2.0 * h);
        let cubic_a =
            h * h / 6.0 * (-h * a_end.powi(4) / 4.0 + h * a_end * a_end / 2.0 + h / 4.0 - h / 2.0);
        let cubic_b = h * h / 6.0 * (s.powi(4) / (4.0 * h * h * h) - s * s / (2.0 * h));
        let partial = yi * integral_a + yj * integral_b + mi * cubic_a + mj * cubic_b;
        (value, slope, self.cumulative[i] + partial)
    }
}

/// One solved orbit of the family with its canonical instanton factor.
#[derive(Debug, Clone, Copy)]
pub struct FamilyNode {
    /// `d = V‡ − E`.
    pub depth: f64,
    /// Period `τ`.
    pub period: f64,
    /// `ln κ` of the instanton at `β = τ`.
    pub log_kappa: f64,
    /// `S − τV‡` of the same instanton, so that `e^{(τd − W)}` is
    /// `e^{−action}`.
    pub action: f64,
}

/// `e^{−W(d)} a(d)` from the family, `W = ∫₀^d τ`, with `a(0) = 1`.
#[derive(Debug, Clone)]
pub struct LeadingPrimitive {
    pub period: ClampedSpline,
    pub log_amplitude: ClampedSpline,
    pub depth: f64,
    /// `ln a` at each node, as inverted.
    pub node_log_amplitude: Vec<(f64, f64)>,
    /// `τd − W(d)` of the period spline plus the instanton's action, at each
    /// node: the consistency of the family and the instantons.
    pub action_gaps: Vec<f64>,
}

impl LeadingPrimitive {
    /// `ln a(d_i) = ln κ_i − ln τ_i + action_i − ½ ln(2π/τ'(d_i))`, the
    /// stationary-point inversion of `κ = τ∫e^{τd−W}a`, joined to
    /// `ln a(0) = 0`.
    pub fn new(crossover: f64, nodes: &[FamilyNode]) -> Result<Self, SiError> {
        let mut sorted: Vec<FamilyNode> = nodes
            .iter()
            .copied()
            .filter(|n| n.depth > 0.0 && n.period > crossover)
            .collect();
        sorted.sort_by(|a, b| a.depth.total_cmp(&b.depth));
        if sorted.len() < 3 {
            return Err(SiError::value("the primitive needs three solved orbits"));
        }
        let mut d = vec![0.0];
        let mut tau = vec![crossover];
        for node in &sorted {
            d.push(node.depth);
            tau.push(node.period);
        }
        let period = ClampedSpline::new(&d, &tau)?;
        let mut node_log_amplitude = Vec::with_capacity(sorted.len());
        let mut action_gaps = Vec::with_capacity(sorted.len());
        let mut ln_a = vec![0.0];
        for node in &sorted {
            let (_, slope, w) = period.eval(node.depth);
            if !(slope > 0.0) {
                return Err(SiError::runtime(format!(
                    "the period does not grow with depth at d = {:.6e}",
                    node.depth
                )));
            }
            let value = node.log_kappa - rgsafemath_core::ln_certified(node.period) + node.action
                - 0.5 * rgsafemath_core::ln_certified(2.0 * PI / slope);
            node_log_amplitude.push((node.depth, value));
            action_gaps.push((node.period * node.depth - w) + node.action);
            ln_a.push(value);
        }
        let log_amplitude = ClampedSpline::new(&d, &ln_a)?;
        Ok(Self {
            period,
            log_amplitude,
            depth: *d.last().unwrap(),
            node_log_amplitude,
            action_gaps,
        })
    }

    /// `W(d)`.
    pub fn action(&self, d: f64) -> f64 {
        self.period.eval(d).2
    }

    /// `ln a(d)`.
    pub fn log_amplitude(&self, d: f64) -> f64 {
        self.log_amplitude.eval(d).0
    }
}

/// Leading-order matched factor and its parts.
#[derive(Debug, Clone, Copy)]
pub struct MolecularMatched {
    pub tau: f64,
    /// `ln κ_U`.
    pub log_kappa: f64,
    /// `τ ∫ e^{τd − W} a`.
    pub primitive: f64,
    /// `τ [M(τ) − 1/u]`.
    pub boundary: f64,
}

/// `κ_U(τ) = τ∫₀^D e^{τd−W(d)}a(d) dd + τ[M(τ) − 1/u]` for `0 < τ < 2c`,
/// the primitive on `panels` Gauss–Legendre panels of 20 points.
pub fn matched_leading(
    crossover: f64,
    primitive: &LeadingPrimitive,
    tau: f64,
    panels: usize,
) -> Result<MolecularMatched, SiError> {
    let c = crossover;
    if !(tau > 0.0 && tau < 2.0 * c && panels > 0) {
        return Err(SiError::value("the matched transform needs 0 < τ < 2c"));
    }
    let rule = gauss_legendre(20)?;
    let width = primitive.depth / panels as f64;
    let mut terms = Vec::with_capacity(panels * 20);
    for p in 0..panels {
        for (phi, w) in rule.phi.iter().zip(&rule.weight) {
            let d = (p as f64 + phi) * width;
            terms.push((
                tau * d - primitive.action(d) + primitive.log_amplitude(d),
                w * width,
            ));
        }
    }
    let top = terms
        .iter()
        .map(|(e, _)| *e)
        .fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = terms
        .iter()
        .map(|(e, w)| w * rgsafemath_core::exp_certified(e - top))
        .sum();
    let primitive_value = tau * rgsafemath_core::exp_certified(top) * sum;
    // M − 1/u = (π/c)[1/sin x − 1/x], x = πu/c; the series below 1e−2
    // carries every term above rounding.
    let u = c - tau;
    let x = PI * u / c;
    let regular = if x.abs() < 1e-2 {
        (PI / c) * (x / 6.0 + 7.0 * x.powi(3) / 360.0 + 31.0 * x.powi(5) / 15120.0)
    } else {
        (PI / c) * (1.0 / rgsafemath_core::sin_certified(x) - 1.0 / x)
    };
    let boundary = tau * regular;
    let total = primitive_value + boundary;
    if !(total > 0.0 && total.is_finite()) {
        return Err(SiError::runtime(format!(
            "the matched factor was not positive at τ = {tau:.6e}"
        )));
    }
    Ok(MolecularMatched {
        tau,
        log_kappa: rgsafemath_core::ln_certified(total),
        primitive: primitive_value,
        boundary,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_spline_reproduces_a_cubic_and_its_integral() {
        let x: Vec<f64> = (0..9).map(|i| (i as f64 * 0.37).powf(1.3)).collect();
        let f = |t: f64| 1.0 + 2.0 * t - 0.5 * t * t + 0.1 * t * t * t;
        let df = |t: f64| 2.0 - t + 0.3 * t * t;
        let int = |t: f64| t + t * t - t * t * t / 6.0 + 0.025 * t.powi(4);
        let y: Vec<f64> = x.iter().map(|&t| f(t)).collect();
        let s = ClampedSpline::new(&x, &y).unwrap();
        for t in [0.0, 0.11, 0.5, 1.3, 2.0, x[8]] {
            let (v, d, i) = s.eval(t);
            assert!((v - f(t)).abs() < 1e-11, "value at {t}: {v} vs {}", f(t));
            assert!((d - df(t)).abs() < 1e-10, "slope at {t}: {d} vs {}", df(t));
            assert!(
                (i - int(t)).abs() < 1e-11,
                "integral at {t}: {i} vs {}",
                int(t)
            );
        }
    }

    #[test]
    fn the_spline_integral_is_exact_for_knot_data_of_a_quadratic() {
        let x = [0.0, 0.5, 1.2, 2.0, 3.1];
        let y: Vec<f64> = x.iter().map(|t| 3.0 - t + 0.25 * t * t).collect();
        let s = ClampedSpline::new(&x, &y).unwrap();
        for t in [0.3, 1.0, 2.7, 3.1] {
            let exact = 3.0 * t - 0.5 * t * t + t * t * t / 12.0;
            assert!((s.eval(t).2 - exact).abs() < 1e-12, "{t}");
        }
    }

    fn synthetic(c: f64, a: f64, b: f64) -> Vec<FamilyNode> {
        // W = c d + a d², a(d) = e^{b d}, written as instanton data.
        (1..=60)
            .map(|i| {
                let d = 0.004 * (i as f64).powf(1.4);
                let tau = c + 2.0 * a * d;
                let action = -a * d * d;
                let log_kappa = b * d + tau.ln() - action + 0.5 * (2.0 * PI / (2.0 * a)).ln();
                FamilyNode {
                    depth: d,
                    period: tau,
                    log_kappa,
                    action,
                }
            })
            .collect()
    }

    #[test]
    fn the_inversion_recovers_a_known_primitive() {
        let c = 2.0 * PI;
        let (a, b) = (3.0, -0.7);
        let primitive = LeadingPrimitive::new(c, &synthetic(c, a, b)).unwrap();
        for gap in &primitive.action_gaps {
            assert!(gap.abs() < 1e-12, "action gap {gap}");
        }
        for d in [0.0, 0.013, 0.2, 0.9, 1.7] {
            let w = primitive.action(d);
            assert!((w - (c * d + a * d * d)).abs() < 1e-12, "W at {d}: {w}");
            let ln_a = primitive.log_amplitude(d);
            assert!((ln_a - b * d).abs() < 1e-10, "ln a at {d}: {ln_a}");
        }
    }

    #[test]
    fn a_parabolic_family_gives_the_bell_factor_below_crossover() {
        // a ≡ 1 and W = c d up to a vanishing curvature: τ∫₀^D e^{−u d} + τ(M − 1/u)
        // is τM − τe^{−uD}/u, the parabolic factor up to the depth cut.
        let c = 2.0 * PI;
        let a = 1e-9;
        let primitive = LeadingPrimitive::new(c, &synthetic(c, a, 0.0)).unwrap();
        for tau in [0.3 * c, 0.6 * c, 0.9 * c] {
            let m = matched_leading(c, &primitive, tau, 200).unwrap();
            let bell = (0.5 * tau * 2.0 * PI / c) / (0.5 * tau * 2.0 * PI / c).sin();
            let u = c - tau;
            let cut = tau * (-u * primitive.depth).exp() / u;
            assert!(
                (m.log_kappa - (bell - cut).ln()).abs() < 1e-6,
                "τ/c {} matched {} bell {}",
                tau / c,
                m.log_kappa,
                (bell - cut).ln()
            );
        }
    }

    #[test]
    fn the_boundary_is_continuous_at_the_series_switch() {
        let c = 2.0 * PI;
        let primitive = LeadingPrimitive::new(c, &synthetic(c, 3.0, -0.7)).unwrap();
        let switch = 1e-2 / PI;
        for side in [-1.0, 1.0] {
            let inside = c * (1.0 - side * switch * (1.0 - 1e-12));
            let outside = c * (1.0 - side * switch * (1.0 + 1e-12));
            let p = matched_leading(c, &primitive, inside, 400).unwrap();
            let q = matched_leading(c, &primitive, outside, 400).unwrap();
            assert!(
                (p.boundary - q.boundary).abs() <= 1e-10 * p.boundary.abs(),
                "side {side}: {} vs {}",
                p.boundary,
                q.boundary
            );
        }
        assert!(matched_leading(c, &primitive, c, 400)
            .unwrap()
            .log_kappa
            .is_finite());
    }
}
