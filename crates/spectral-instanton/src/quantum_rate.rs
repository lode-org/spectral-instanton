//! Exact thermal transmission through a symmetric Eckart barrier.
//!
//! For `V(x) = V0 sech²(x/a)`, the continuum transmission probability is
//! analytic.  Integrating it over the Boltzmann distribution gives an exact
//! one-dimensional canonical rate reference.  The implementation keeps the
//! exponentially large transition-state normalization in logarithmic form.
//! Its numerical bar is the sum of the nested-midpoint change, the rigorous
//! `P(E) <= 1` tail, and positive-summation roundoff.

use crate::certified_math;
use crate::cold::{cold_ln_kappa_with_options, ColdOptions, ColdSystem};
use crate::counter::CallCounter;
use crate::error::SiError;
use crate::hill::{action_tolerance, LN_KAPPA_TARGET};
use crate::kink_nufft::production_prefactor;
use crate::log_domain::{log_cosh, softplus};
use crate::orbit::{solve_orbit, OrbitFrame, OrbitSeed};
use crate::pes::{DirectionalProduct, Pes, PesDeriv};
use crate::resurgence::StieltjesWitness;
use crate::spectral::{cosine_path, kinetic_integrals, thermal_phase, KB_DEFAULT};
use maryada::{Interval, IntervalOps};
use rgsafemath_core::log_sinh_positive;

#[derive(Clone, Debug)]
pub struct Eckart {
    pub barrier: f64,
    pub width: f64,
    pub mass: f64,
}

impl Eckart {
    pub fn from_opacity(opacity: f64, crossover_temperature: f64) -> Result<Self, SiError> {
        if !(opacity.is_finite() && opacity > 0.5 * std::f64::consts::PI) {
            return Err(SiError::value(
                "Eckart opacity must make the barrier parameter real",
            ));
        }
        if !(crossover_temperature.is_finite() && crossover_temperature > 0.0) {
            return Err(SiError::value("Eckart crossover temperature"));
        }
        let beta_c = 1.0 / (KB_DEFAULT * crossover_temperature);
        let barrier = opacity / beta_c;
        let mass = 1.0;
        let omega = 2.0 * std::f64::consts::PI / beta_c;
        let width = (2.0 * barrier / (mass * omega * omega)).sqrt();
        if !(barrier.is_finite() && barrier > 0.0 && width.is_finite() && width > 0.0) {
            return Err(SiError::value(
                "Eckart barrier and width must be finite and positive",
            ));
        }
        Ok(Self {
            barrier,
            width,
            mass,
        })
    }

    fn local(&self, x: f64) -> (f64, f64, f64) {
        let u = x / self.width;
        let sech = rgsafemath_core::cosh_certified(u).recip();
        let sech2 = sech * sech;
        let tanh = rgsafemath_core::tanh_certified(u);
        let energy = self.barrier * sech2;
        let gradient = -2.0 * self.barrier * sech2 * tanh / self.width;
        let curvature =
            2.0 * self.barrier * sech2 * (3.0 * tanh * tanh - 1.0) / (self.width * self.width);
        (energy, gradient, curvature)
    }

    /// The Stieltjes witness of the static jet at the top, `c = V0 / ε`.
    pub fn top_witness(&self, epsilon: f64) -> Result<StieltjesWitness, SiError> {
        if !(self.barrier > 0.0 && epsilon > 0.0) {
            return Err(SiError::value("the sech² top needs V0 > 0 and ε > 0"));
        }
        let c = Interval::new(self.barrier, self.barrier) / Interval::new(epsilon, epsilon);
        Ok(StieltjesWitness::SechSquaredTop { c })
    }

    pub fn opacity(&self) -> f64 {
        let omega = (2.0 * self.barrier / (self.mass * self.width * self.width)).sqrt();
        2.0 * std::f64::consts::PI * self.barrier / omega
    }
}

impl Pes for Eckart {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        assert_eq!(n_dof, 1, "the Eckart reference is one-dimensional");
        assert_eq!(xs.len(), n_geom, "the Eckart batch length does not match");
        let mut energy = Vec::with_capacity(n_geom);
        let mut gradient = Vec::with_capacity(n_geom);
        for &x in xs {
            let (value, slope, _) = self.local(x);
            energy.push(value);
            if deriv >= 1 {
                gradient.push(slope);
            }
        }
        PesDeriv {
            energy,
            gradient: if deriv >= 1 { Some(gradient) } else { None },
            hessian: None,
        }
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        if x.len() != 1 || v.len() != 1 {
            return Err(SiError::value("Eckart directional-product length"));
        }
        let (_, _, curvature) = self.local(x[0]);
        let value = curvature * v[0];
        let u = x[0] / self.width;
        let tanh = rgsafemath_core::tanh_certified(u);
        let tanh2 = tanh * tanh;
        let sech2 = 1.0 - tanh2;
        let cubic_derivative =
            8.0 * self.barrier * sech2 * tanh * (2.0 - 3.0 * tanh2) / self.width.powi(3);
        let quartic_derivative =
            8.0 * self.barrier * sech2 * (2.0 - 15.0 * tanh2 + 15.0 * tanh2 * tanh2)
                / self.width.powi(4);
        Ok(DirectionalProduct {
            value: vec![value],
            cubic: vec![cubic_derivative * v[0] * v[0]],
            quartic: vec![quartic_derivative * v[0] * v[0] * v[0]],
            ops: 16,
            scale: curvature
                .abs()
                .max(value.abs())
                .max(cubic_derivative.abs())
                .max(quartic_derivative.abs()),
        })
    }
}

/// `V(x) = V0 sech²(x/a) + V∞ / (1 + e^{−2x/a})`, reactants at `x → −∞`.
#[derive(Clone, Debug)]
pub struct AsymmetricEckart {
    pub barrier: f64,
    pub asymptote: f64,
    pub width: f64,
    pub mass: f64,
}

impl AsymmetricEckart {
    /// `V` as a polynomial in `t = tanh(x/a)`, ascending powers.
    fn polynomial(&self) -> Vec<f64> {
        vec![
            0.5 * self.asymptote + self.barrier,
            0.5 * self.asymptote,
            -self.barrier,
        ]
    }

    /// `d/dx` of a polynomial in `t`, which is `(1 − t²) p'(t) / a`.
    fn derivative(&self, p: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; p.len() + 1];
        for (k, c) in p.iter().enumerate().skip(1) {
            let slope = k as f64 * c / self.width;
            out[k - 1] += slope;
            out[k + 1] -= slope;
        }
        out
    }

    /// `[V, V', V'', V''', V'''']` at `x`.
    fn jet(&self, x: f64) -> [f64; 5] {
        let t = rgsafemath_core::tanh_certified(x / self.width);
        let horner = |p: &[f64]| p.iter().rev().fold(0.0, |acc, c| acc * t + c);
        let mut p = self.polynomial();
        let mut out = [0.0; 5];
        for value in out.iter_mut() {
            *value = horner(&p);
            p = self.derivative(&p);
        }
        out
    }

    /// The barrier top `(x‡, V‡)`.
    ///
    /// The barrier, width and mass are finite positive scales, the
    /// asymptote is finite, and `|V∞| < 4 V0`. The coordinate and the
    /// energy returned are finite.
    pub fn top(&self) -> Result<(f64, f64), SiError> {
        if !(self.barrier.is_finite()
            && self.barrier > 0.0
            && self.width.is_finite()
            && self.width > 0.0
            && self.asymptote.is_finite()
            && self.mass.is_finite()
            && self.mass > 0.0)
        {
            return Err(SiError::value(
                "asymmetric Eckart has no interior barrier top",
            ));
        }
        let t = self.asymptote / (4.0 * self.barrier);
        if !(t.is_finite() && t.abs() < 1.0) {
            return Err(SiError::value(
                "asymmetric Eckart has no interior barrier top",
            ));
        }
        let x = self.width * rgsafemath_core::atanh_certified(t);
        let energy = self.jet(x)[0];
        if !(x.is_finite() && energy.is_finite()) {
            return Err(SiError::value(
                "asymmetric Eckart has no interior barrier top",
            ));
        }
        Ok((x, energy))
    }
}

impl Pes for AsymmetricEckart {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        assert_eq!(
            n_dof, 1,
            "the asymmetric Eckart reference is one-dimensional"
        );
        assert_eq!(
            xs.len(),
            n_geom,
            "the asymmetric Eckart batch length does not match"
        );
        let jets: Vec<[f64; 5]> = xs.iter().map(|&x| self.jet(x)).collect();
        PesDeriv {
            energy: jets.iter().map(|j| j[0]).collect(),
            gradient: (deriv >= 1).then(|| jets.iter().map(|j| j[1]).collect()),
            hessian: (deriv >= 2).then(|| jets.iter().map(|j| j[2]).collect()),
        }
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        if x.len() != 1 || v.len() != 1 {
            return Err(SiError::value(
                "asymmetric Eckart directional-product length",
            ));
        }
        let j = self.jet(x[0]);
        Ok(DirectionalProduct {
            value: vec![j[2] * v[0]],
            cubic: vec![j[3] * v[0] * v[0]],
            quartic: vec![j[4] * v[0] * v[0] * v[0]],
            ops: 32,
            scale: j[2..].iter().fold(0.0_f64, |m, d| m.max(d.abs())),
        })
    }
}

#[derive(Clone, Debug)]
pub struct ExactQuantumRate {
    pub log_kappa: f64,
    pub bar: f64,
    pub energy_evaluations: u64,
    pub panels: usize,
    pub upper_scaled_energy: f64,
}

#[derive(Clone, Debug)]
pub struct ShootingRate {
    pub log_kappa: f64,
    pub bar: f64,
    pub qtst_log_kappa: f64,
    pub qtst_bar: f64,
    pub longitudinal_conversion: f64,
    pub energy_saddle_conversion: f64,
    pub action: f64,
    pub log_det: f64,
    pub phase: f64,
    pub forces: u64,
    pub hvps: u64,
    pub products: u64,
    pub nodes: usize,
}

#[derive(Clone, Debug)]
pub struct ColdEckartRate {
    pub log_kappa: f64,
    pub bar: f64,
    pub conversion_bar: f64,
    pub det_bar: f64,
    /// [`ColdRate::continuum_estimate`](crate::ColdRate::continuum_estimate).
    pub continuum_estimate: Option<f64>,
    pub orbit_bar: f64,
    pub roundoff_bar: f64,
    pub symmetry_bar: f64,
    pub qtst_log_kappa: f64,
    pub qtst_bar: f64,
    pub longitudinal_conversion: f64,
    pub energy_saddle_conversion: f64,
    pub action: f64,
    pub log_det: f64,
    pub phase: f64,
    pub forces: u64,
    pub hvps: u64,
    pub saddle_hvps: u64,
    pub orbit_hvps: u64,
    pub det_hvps: u64,
    pub cosines: usize,
    pub rungs: usize,
    pub rejected: usize,
    pub newton_steps: usize,
    pub determinant_levels: usize,
    pub determinant_panels: usize,
}

/// Flops forming `β V0 / opacity()` after [`Eckart::from_opacity`].
///
/// The constructor contributes ten rounded operations: two for `βc`, one
/// for `V0`, two for `ω`, and five for `width` (the square, two products,
/// division, and square root). Reconstructing `opacity` contributes eight:
/// `width²`, two products, division, square root, `2π`, product, division.
/// The new `β` contributes two and `β V0 / α` contributes two. Thus the full
/// round trip has 22 operations. Higham's `γ_n = n ε / (1 − n ε)` bounds
/// that complete chain; using the same count for the opacity-only check is
/// conservative.
const REDUCED_BETA_FLOPS: u32 = 22;

fn formation_gap(value: f64) -> Result<f64, SiError> {
    let steps = f64::from(REDUCED_BETA_FLOPS);
    let unit = f64::EPSILON;
    let gamma = steps * unit / (1.0 - steps * unit);
    let gap = (gamma * value.abs()).next_up();
    if !gap.is_finite() || !gt_positive(gap) {
        return Err(SiError::runtime(
            "the Eckart reduced-temperature bar is not finite",
        ));
    }
    Ok(gap)
}

fn gt_positive(value: f64) -> bool {
    value.partial_cmp(&0.0) == Some(std::cmp::Ordering::Greater)
}

/// Point value of `β V0 / α`, accepted only below crossover.
///
/// `Eckart::from_opacity` stores `width` and `opacity` recomputes it. At
/// `T = Tc` that round trip may put the raw quotient on either side of one.
/// The orbit exists only when `β_red − 1` exceeds the full constructor and
/// reconstruction bound above.
fn reduced_beta_below_crossover(barrier: &Eckart, temperature: f64) -> Result<f64, SiError> {
    let beta = 1.0 / (KB_DEFAULT * temperature);
    let opacity = barrier.opacity();
    let reduced = beta * barrier.barrier / opacity;
    if !reduced.is_finite() {
        return Err(SiError::runtime(
            "the Eckart reduced temperature was not finite",
        ));
    }
    let gap = formation_gap(reduced)?;
    if reduced - 1.0 <= gap {
        return Err(SiError::runtime(
            "the canonical Eckart instanton exists only below crossover",
        ));
    }
    Ok(reduced)
}

/// Analytic steepest-descent instanton result for the symmetric Eckart barrier.
///
/// This has the same one-dimensional scattering normalization as
/// [`exact_eckart_rate`]: `k Q_r` divided by
/// `exp(-beta V0) / (2 pi beta)` at `hbar = 1`.
pub fn semiclassical_eckart_rate(barrier: &Eckart, temperature: f64) -> Result<f64, SiError> {
    if !(temperature > 0.0) {
        return Err(SiError::value("Eckart semiclassical temperature"));
    }
    let opacity = barrier.opacity();
    let reduced_beta = reduced_beta_below_crossover(barrier, temperature)?;
    // ln(2 √(πα / β_red)) = ln 2 + ½(ln π + ln α − ln β_red).
    // α (β_red − 1)² / β_red, as α (β_red − 1) ((β_red − 1) / β_red).
    // Dividing before the second multiply stays finite when (β_red − 1)²
    // overflows, and it does not cancel as β_red → 1⁺.
    let log_prefactor = rgsafemath_core::ln_certified(2.0_f64)
        + 0.5
            * (rgsafemath_core::ln_certified(std::f64::consts::PI)
                + rgsafemath_core::ln_certified(opacity)
                - rgsafemath_core::ln_certified(reduced_beta));
    let gap = reduced_beta - 1.0;
    let log_rate = log_prefactor + opacity * (gap * (gap / reduced_beta));
    if !log_rate.is_finite() {
        return Err(SiError::runtime(
            "the semiclassical Eckart log-rate was not finite",
        ));
    }
    Ok(log_rate)
}

/// Uncertified steepest-descent energy-integral truncation `ln Φ(z)` where
/// `Φ(z) = ½ erfc(−z/√2)` is the standard normal cumulative distribution at
/// the dimensionless barrier-top cutoff `z = (V₀ − E_β) √(W''(E_β)/ℏ)`.
///
/// Truncating the Gaussian energy integral at the barrier top removes the
/// factor-of-two steepest-descent overcount as `T → T_c⁻` (`z → 0⁺`,
/// `ln Φ(0) = −ln 2`), but does not bound above-barrier Kemble reflection or
/// `O(1/α)` anharmonic WKB corrections. Accordingly `certified` is always
/// `false` and `bar` includes `parameter_bar + roundoff_bar + model_bar`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ErrorFunctionTruncation {
    /// Dimensionless barrier-top cutoff `z = (V₀ − E_β) √(W''(E_β)/ℏ)`.
    pub z: f64,
    /// Additive log-rate correction `Δ ln κ = ln Φ(z) = ln(½ erfc(−z/√2))`.
    pub delta_ln_kappa: f64,
    /// Propagated cutoff uncertainty `|d(ln Φ)/dz| σ_z`.
    pub parameter_bar: f64,
    /// Condition-weighted floating-point roundoff `(8 + z²) ε |Δ ln κ|`.
    pub roundoff_bar: f64,
    /// Unbounded semiclassical barrier-top model-error scale `π²/(2α) + ½|Δ ln κ|`.
    pub model_bar: f64,
    /// Total uncertainty bar `base_bar + parameter_bar + roundoff_bar + model_bar`.
    pub bar: f64,
    /// Corrected log rate `base_ln_kappa + delta_ln_kappa`.
    pub log_kappa: f64,
    /// Always `false` because the barrier-top truncation model error is not a
    /// rigorous enclosure.
    pub certified: bool,
}

/// Evaluate the uncertified error-function energy-integral truncation `ln Φ(z)`.
///
/// The upper tail and the density of the normal distribution are those of
/// `rgsafemath_core`, each rounded once.
pub fn error_function_crossover_truncation(
    base_ln_kappa: f64,
    base_bar: f64,
    z: f64,
    sigma_z: f64,
    effective_opacity: f64,
) -> Result<ErrorFunctionTruncation, SiError> {
    if !base_ln_kappa.is_finite()
        || !base_bar.is_finite()
        || base_bar.partial_cmp(&0.0) == Some(std::cmp::Ordering::Less)
        || !z.is_finite()
        || !gt_positive(z)
        || !sigma_z.is_finite()
        || sigma_z.partial_cmp(&0.0) == Some(std::cmp::Ordering::Less)
        || !effective_opacity.is_finite()
        || !gt_positive(effective_opacity)
    {
        return Err(SiError::value(
            "error-function crossover truncation requires finite rate, non-negative bars, and positive z and opacity",
        ));
    }
    let tail_half = rgsafemath_core::normal_sf_certified(z);
    if !tail_half.is_finite()
        || tail_half.partial_cmp(&0.0) == Some(std::cmp::Ordering::Less)
        || tail_half.partial_cmp(&0.5) == Some(std::cmp::Ordering::Greater)
    {
        return Err(SiError::runtime("the normal tail left [0, 1/2]"));
    }
    let phi_cdf = 1.0 - tail_half;
    let delta_ln_kappa = rgsafemath_core::ln1p_certified(-tail_half);
    let normal_pdf = rgsafemath_core::normal_pdf_certified(z);
    let d_ln_phi_dz = normal_pdf / phi_cdf;
    let parameter_bar = (d_ln_phi_dz * sigma_z).abs();
    let roundoff_bar = (8.0 + z * z) * f64::EPSILON * delta_ln_kappa.abs().next_up();
    let model_bar = std::f64::consts::PI * std::f64::consts::PI / (2.0 * effective_opacity)
        + 0.5 * delta_ln_kappa.abs();
    let bar = base_bar + parameter_bar + roundoff_bar + model_bar;
    let log_kappa = base_ln_kappa + delta_ln_kappa;
    if !delta_ln_kappa.is_finite() || !bar.is_finite() || !log_kappa.is_finite() {
        return Err(SiError::runtime(
            "error-function crossover truncation was not finite",
        ));
    }
    Ok(ErrorFunctionTruncation {
        z,
        delta_ln_kappa,
        parameter_bar,
        roundoff_bar,
        model_bar,
        bar,
        log_kappa,
        certified: false,
    })
}

/// Analytic steepest-descent Eckart rate with the uncertified error-function
/// barrier-top energy-integral truncation `ln Φ(z)` at
/// `z = (1 − 1/b²) √(α b³ / 2)`.
pub fn semiclassical_eckart_rate_erf_truncated(
    barrier: &Eckart,
    temperature: f64,
) -> Result<ErrorFunctionTruncation, SiError> {
    let base = semiclassical_eckart_rate(barrier, temperature)?;
    let base_bar = formation_gap(base)?;
    let opacity = barrier.opacity();
    let b = reduced_beta_below_crossover(barrier, temperature)?;
    let z = (1.0 - 1.0 / (b * b)) * (0.5 * opacity * b * b * b).sqrt();
    let sigma_z = formation_gap(z)?;
    error_function_crossover_truncation(base, base_bar, z, sigma_z, opacity)
}

/// Analytic Eckart transmission, the reference for the uniform connection.
pub fn eckart_exact_transmission(barrier: &Eckart, energy: f64) -> Result<f64, SiError> {
    if !(energy > 0.0) {
        return Err(SiError::value("positive scattering energy"));
    }
    let alpha = barrier.opacity();
    let wave = 2.0 * alpha * (energy / barrier.barrier).sqrt();
    let shape = (4.0 * alpha * alpha - std::f64::consts::PI.powi(2)).sqrt();
    // `1/P = 1 + cosh²(shape/2)/sinh²(wave/2)`. This form stays at most 1 when
    // rounded, also far above the barrier, where `P` is 1 to the last bit.
    let log_ratio = 2.0 * (log_cosh(0.5 * shape) - log_sinh_positive(0.5 * wave));
    let probability = rgsafemath_core::exp_certified(-softplus(log_ratio));
    if !(probability >= 0.0 && probability <= 1.0) {
        return Err(SiError::runtime(
            "Eckart transmission left the probability interval",
        ));
    }
    Ok(probability)
}

fn midpoint_integral(
    barrier: &Eckart,
    beta: f64,
    upper: f64,
    panels: usize,
) -> Result<f64, SiError> {
    let integral = gauss_jacobi_quad::midpoint_integral(upper, panels, |scaled| {
        let probability = eckart_exact_transmission(barrier, scaled / beta)?;
        Ok::<f64, SiError>(rgsafemath_core::exp_certified(-scaled) * probability)
    })?;
    if !(integral > 0.0 && integral.is_finite()) {
        return Err(SiError::runtime(
            "the Eckart thermal transmission integral was not positive and finite",
        ));
    }
    Ok(integral)
}

/// Exact canonical `ln(k/k_TST)` for the one-dimensional Eckart barrier.
///
/// The integral is `exp(beta V0) ∫ exp(-u) P(u/beta) du`.  Refinement has no
/// user-tuned cutoff: both the integration tail and the nested-grid change
/// must fit the crate's common `ln kappa` target. The transmission is analytic
/// in `u`, so the midpoint error is a series in the squared step: the value
/// drops its first term, a third of the change that the bar holds in full.
pub fn exact_eckart_rate(barrier: &Eckart, temperature: f64) -> Result<ExactQuantumRate, SiError> {
    if !(temperature > 0.0) {
        return Err(SiError::value("Eckart rate temperature"));
    }
    let beta = 1.0 / (KB_DEFAULT * temperature);
    let mut upper = 1.0_f64;
    let mut panels = 2usize;
    let mut evaluations = 0u64;
    let mut coarse = midpoint_integral(barrier, beta, upper, panels)?;
    evaluations = evaluations
        .checked_add(panels as u64)
        .ok_or_else(|| SiError::runtime("Eckart energy-evaluation count overflowed"))?;
    loop {
        let fine_panels = panels
            .checked_mul(2)
            .ok_or_else(|| SiError::runtime("Eckart quadrature panel count overflowed"))?;
        let fine = midpoint_integral(barrier, beta, upper, fine_panels)?;
        evaluations = evaluations
            .checked_add(fine_panels as u64)
            .ok_or_else(|| SiError::runtime("Eckart energy-evaluation count overflowed"))?;
        let discretization = (fine - coarse).abs();
        let tail = rgsafemath_core::exp_certified(-upper);
        let charged = certified_math::charged_steps(fine_panels)
            .ok_or_else(|| SiError::runtime("Eckart quadrature roundoff count overflowed"))?;
        let accumulation = charged as f64 * f64::EPSILON;
        if !(accumulation < 1.0) {
            return Err(SiError::runtime(
                "Eckart quadrature roundoff bound ceased to be finite",
            ));
        }
        let roundoff = accumulation / (1.0 - accumulation) * fine;
        let relative = (discretization + tail + roundoff) / fine;
        let integral = fine + (fine - coarse) / 3.0;
        let log_kappa = beta * barrier.barrier + rgsafemath_core::ln_certified(integral);
        let final_steps = certified_math::charged_steps(8)
            .ok_or_else(|| SiError::runtime("Eckart final roundoff count overflowed"))?;
        let final_accumulation = final_steps as f64 * f64::EPSILON;
        let final_roundoff =
            final_accumulation / (1.0 - final_accumulation) * (1.0 + log_kappa.abs());
        let bar = (rgsafemath_core::ln1p_certified(relative) + final_roundoff).next_up();
        if bar <= LN_KAPPA_TARGET {
            return Ok(ExactQuantumRate {
                log_kappa,
                bar,
                energy_evaluations: evaluations,
                panels: fine_panels,
                upper_scaled_energy: upper,
            });
        }
        if tail > discretization {
            upper *= 2.0;
            panels = fine_panels;
            coarse = midpoint_integral(barrier, beta, upper, panels)?;
            evaluations = evaluations
                .checked_add(panels as u64)
                .ok_or_else(|| SiError::runtime("Eckart energy-evaluation count overflowed"))?;
        } else {
            panels = fine_panels;
            coarse = fine;
        }
    }
}

/// The crate's stable-shooting instanton rate on the same Eckart barrier.
pub fn shooting_eckart_rate(barrier: &Eckart, temperature: f64) -> Result<ShootingRate, SiError> {
    if !(temperature > 0.0) {
        return Err(SiError::value("Eckart shooting temperature"));
    }
    let reduced_beta = reduced_beta_below_crossover(barrier, temperature)?;
    let beta = 1.0 / (KB_DEFAULT * temperature);
    let x_ts = [0.0_f64];
    let mode = [1.0_f64];
    let masses = [barrier.mass];
    let rayleigh = -2.0 * barrier.barrier / (barrier.width * barrier.width);
    let mut pes = barrier.clone();
    let mut counter = CallCounter::default();
    let orbit = solve_orbit(
        &OrbitSeed::Saddle {
            x_ts: &x_ts,
            rayleigh,
            mode: &mode,
        },
        &OrbitFrame {
            masses: &masses,
            motion: crate::spectral::ExternalMotion::None,
        },
        barrier.barrier,
        beta,
        &mut pes,
        &mut counter,
        action_tolerance(),
    )?;
    let produced = production_prefactor(&orbit.coeff, orbit.k_count, beta, &masses, &mut pes, 1)?;
    let nodes = produced.nodes;
    let tau: Vec<f64> = (0..nodes)
        .map(|index| index as f64 * beta / nodes as f64)
        .collect();
    let path = cosine_path(&orbit.coeff, orbit.k_count, 1, beta, &tau);
    let values = pes.evaluate(&path, nodes, 1, 0);
    counter.add(nodes, 0);
    let potential = values
        .energy
        .iter()
        .map(|energy| energy - barrier.barrier)
        .sum::<f64>()
        * beta
        / nodes as f64;
    let (kinetic, b_int) = kinetic_integrals(&orbit.coeff, orbit.k_count, 1, beta, &masses);
    let action = potential + kinetic;
    let phase = thermal_phase(b_int)?;
    // `production_prefactor` is the molecular k_inst/k_QTST normalization:
    // it retains the primed longitudinal fluctuation determinant.  A 1D
    // scattering rate has no transverse fluctuation.  Division by the
    // reactant translational partition removes that longitudinal factor.
    let qtst_log_kappa = produced.log_det + phase - action;
    let longitudinal_conversion = -produced.log_det;
    // The molecular zero-mode factor uses the path kinetic norm B.  The
    // scattering energy integral instead carries the steepest-descent
    // Jacobian d beta / d E.  On the Eckart orbit their ratio is
    // sqrt(reduced_beta - 1).
    let energy_saddle_conversion = -0.5 * rgsafemath_core::ln_certified(reduced_beta - 1.0);
    let log_kappa = qtst_log_kappa + longitudinal_conversion + energy_saddle_conversion;
    if !log_kappa.is_finite() {
        return Err(SiError::runtime("the Eckart shooting rate was not finite"));
    }
    let hvps = counter
        .hessian
        .checked_add(produced.products)
        .ok_or_else(|| SiError::runtime("Eckart HVP count overflowed"))?;
    let normalized_bar = action_tolerance() + action_tolerance();
    Ok(ShootingRate {
        log_kappa,
        bar: normalized_bar,
        qtst_log_kappa,
        qtst_bar: produced.bar + action_tolerance(),
        longitudinal_conversion,
        energy_saddle_conversion,
        action,
        log_det: produced.log_det,
        phase,
        forces: counter.gradient,
        hvps,
        products: produced.products,
        nodes,
    })
}

/// The chirped cold solver with the one-dimensional scattering normalization.
pub fn cold_eckart_rate(barrier: &Eckart, temperature: f64) -> Result<ColdEckartRate, SiError> {
    cold_eckart_rate_with_options(barrier, temperature, ColdOptions::default())
}

/// The chirped cold solver with explicit solver and certification options.
pub fn cold_eckart_rate_with_options(
    barrier: &Eckart,
    temperature: f64,
    options: ColdOptions<'_>,
) -> Result<ColdEckartRate, SiError> {
    if !(temperature > 0.0) {
        return Err(SiError::value("Eckart cold-solver temperature"));
    }
    let reduced_beta = reduced_beta_below_crossover(barrier, temperature)?;
    let beta = 1.0 / (KB_DEFAULT * temperature);
    let x_ts = [0.0_f64];
    let masses = [barrier.mass];
    let system = ColdSystem {
        masses: &masses,
        x_ts: &x_ts,
        e_ts: barrier.barrier,
        molecule: false,
        periodic: false,
    };
    let mut pes = barrier.clone();
    let rate = cold_ln_kappa_with_options(&mut pes, &system, beta, options)?;
    let qtst_log_kappa = rate.log_kappa;
    let longitudinal_conversion = -rate.log_det;
    let energy_saddle_conversion = -0.5 * rgsafemath_core::ln_certified(reduced_beta - 1.0);
    let log_kappa = qtst_log_kappa + longitudinal_conversion + energy_saddle_conversion;
    if !log_kappa.is_finite() {
        return Err(SiError::runtime(
            "the converted Eckart cold rate was not finite",
        ));
    }
    let omega_b = (2.0 * barrier.barrier / (barrier.mass * barrier.width * barrier.width)).sqrt();
    if !omega_b.is_finite()
        || omega_b.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
        || !rate.b_int.is_finite()
        || rate.b_int.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
    {
        return Err(SiError::runtime(
            "the converted Eckart cold orbit scales were not positive and finite",
        ));
    }
    // The phase `½ ln(2π B)` is first order in the orbit. Its gradient is
    // `∂S_kin/∂c / B`. The dual norm uses the cold path metric, whose weight
    // on modes `k ≥ 1` is `ω_b / 2`.
    let map = crate::chirp::ChirpMap::from_parts(
        rate.map == crate::cold::ColdMap::Plain,
        rate.theta_star,
        rate.sigma,
        rate.amplitude_mode,
        rate.amplitude,
    )?;
    let grid = crate::chirp::ChirpGrid::new(map, beta, crate::galerkin::dealias_m(rate.k_count))?;
    let kin = crate::chirp::kinetic_gradient(&rate.coeff, rate.k_count, &masses, &grid)?;
    let mut phase_dual_sq = 0.0_f64;
    for &g_k in kin.iter().skip(masses.len()) {
        phase_dual_sq += (2.0 / omega_b) * (g_k * g_k / barrier.mass);
    }
    if !phase_dual_sq.is_finite() {
        return Err(SiError::runtime(
            "the Eckart phase dual norm was not finite",
        ));
    }
    let phase_orbit_bar = (phase_dual_sq.sqrt() / rate.b_int) * rate.contraction_diagnostic;
    let action_orbit_bar = rate.residual_norm
        + ((2.0 * rate.k_count as f64) / omega_b).sqrt()
            * rate.residual_norm
            * rate.contraction_diagnostic;
    let conversion_bar = action_tolerance()
        + action_tolerance()
        + phase_orbit_bar
        + action_orbit_bar
        + formation_gap(log_kappa)?;
    if !conversion_bar.is_finite()
        || conversion_bar.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
    {
        return Err(SiError::runtime(
            "the converted Eckart cold bar was not positive and finite",
        ));
    }
    Ok(ColdEckartRate {
        log_kappa,
        bar: rate.bar,
        conversion_bar,
        det_bar: rate.det_bar,
        continuum_estimate: rate.continuum_estimate,
        orbit_bar: rate.orbit_bar,
        roundoff_bar: rate.roundoff_bar,
        symmetry_bar: rate.symmetry_bar,
        qtst_log_kappa,
        qtst_bar: rate.bar,
        longitudinal_conversion,
        energy_saddle_conversion,
        action: rate.action,
        log_det: rate.log_det,
        phase: rate.phase,
        forces: rate.forces,
        hvps: rate.hvps,
        saddle_hvps: rate.saddle_hvps,
        orbit_hvps: rate.orbit_hvps,
        det_hvps: rate.det_hvps,
        cosines: rate.k_count,
        rungs: rate.rungs,
        rejected: rate.rejected,
        newton_steps: rate.newton_steps,
        determinant_levels: rate.det_levels,
        determinant_panels: rate.det_panels,
    })
}

/// [`cold_eckart_rate`] paired with the uncertified error-function barrier-top
/// energy-integral truncation [`ErrorFunctionTruncation`].
pub fn cold_eckart_rate_erf_truncated(
    barrier: &Eckart,
    temperature: f64,
) -> Result<(ColdEckartRate, ErrorFunctionTruncation), SiError> {
    let cold = cold_eckart_rate(barrier, temperature)?;
    let opacity = barrier.opacity();
    let b = reduced_beta_below_crossover(barrier, temperature)?;
    let z = (1.0 - 1.0 / (b * b)) * (0.5 * opacity * b * b * b).sqrt();
    let sigma_z = formation_gap(z)? + cold.conversion_bar;
    let trunc = error_function_crossover_truncation(
        cold.log_kappa,
        cold.conversion_bar,
        z,
        sigma_z,
        opacity,
    )?;
    Ok((cold, trunc))
}

/// Uncertified error-function barrier-top truncation of a converged cold rate.
///
/// In the quadratic-quartic barrier-top expansion, `A = α_eff (b − 1)² / b`
/// and `B = 2 α_eff (b − 1) / b`, giving `z = √(2A) (1 + A / B)` and
/// `α_eff = B (B + 2A) / (4A)`. The cutoff uncertainty sums
/// `|∂z/∂B| (σ_B + rate.bar + formation_gap(B))` and
/// `|∂z/∂A| (rate.bar + formation_gap(A))`.
pub fn cold_rate_erf_truncated(
    rate: &crate::cold::ColdRate,
    sigma_b: f64,
) -> Result<ErrorFunctionTruncation, SiError> {
    let b_int = rate.b_int;
    let neg_action = -rate.action;
    if !b_int.is_finite()
        || !gt_positive(b_int)
        || !neg_action.is_finite()
        || !gt_positive(neg_action)
        || !sigma_b.is_finite()
        || sigma_b.partial_cmp(&0.0) == Some(std::cmp::Ordering::Less)
    {
        return Err(SiError::value(
            "cold_rate_erf_truncated requires b_int > 0, action < 0, and finite non-negative sigma_b",
        ));
    }
    let root_2a = (2.0 * neg_action).sqrt();
    let z = root_2a * (1.0 + neg_action / b_int);
    let effective_opacity = b_int * (b_int + 2.0 * neg_action) / (4.0 * neg_action);
    let dz_db = neg_action * root_2a / (b_int * b_int);
    let dz_da = (1.0 + 3.0 * neg_action / b_int) / root_2a;
    let b_uncert = sigma_b + rate.bar + formation_gap(b_int)?;
    let a_uncert = rate.bar + formation_gap(neg_action)?;
    let sigma_z = dz_db * b_uncert + dz_da * a_uncert + formation_gap(z)?;
    error_function_crossover_truncation(rate.log_kappa, rate.bar, z, sigma_z, effective_opacity)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_mpmath_reference(got: f64, reference: f64) {
        let relative = (got - reference).abs() / reference.abs();
        assert!(
            relative <= 1.0e-12,
            "got {got} mpmath reference {reference} relative {relative}"
        );
    }

    #[test]
    fn semiclassical_eckart_rate_keeps_a_finite_log_rate_at_extreme_cold() {
        let barrier = Eckart::from_opacity(10.0, 300.0).expect("barrier");
        let temperature = 3.0e-198;
        let reduced = (1.0 / (KB_DEFAULT * temperature)) * barrier.barrier / barrier.opacity();
        let gap = reduced - 1.0;
        assert!(
            !(gap * gap).is_finite(),
            "the extreme-cold square must overflow, reduced {reduced}"
        );
        // mpmath reference value from scripts/eckart_log_rate_mpmath.py.
        // The log-prefactor and the −2α piece are below one ulp at this magnitude.
        let overflow = semiclassical_eckart_rate(&barrier, temperature).expect("stable log-rate");
        assert_mpmath_reference(overflow, 9.999999999999999774046485e200);

        // β_red = 10^6. Dropping the log-prefactor moves the closed form by
        // 4.49e-7 relative, and dropping the −2α piece moves it by 2.00e-6.
        // A 1e-12 relative tolerance rejects both.
        let cold = semiclassical_eckart_rate(&barrier, 3.0e-4).expect("cold log-rate");
        assert_mpmath_reference(cold, 9999975.509059392775884562);
    }

    #[test]
    fn semiclassical_eckart_rate_matches_mpmath_just_above_crossover() {
        // mpmath reference values from scripts/eckart_log_rate_mpmath.py.
        let width = 1.0e16 / (std::f64::consts::PI * 2.0_f64.sqrt());
        let explicit = Eckart {
            barrier: 1.0,
            mass: 1.0,
            width,
        };
        assert_eq!(explicit.opacity(), 1.0e16);
        let wide = semiclassical_eckart_rate(&explicit, 3.15775021646317361e-11)
            .expect("opacity 1e16 just above crossover");
        assert_mpmath_reference(wide, 20.68619284028206930143571);

        let built = Eckart::from_opacity(1.0e14, 300.0).expect("barrier");
        let near = semiclassical_eckart_rate(&built, 300.0 / (1.0 + 1.0e-8))
            .expect("opacity 1e14 just above crossover");
        assert_mpmath_reference(near, 17.39360776833323774425045);
    }

    #[test]
    fn semiclassical_eckart_rate_refuses_a_non_finite_log_rate() {
        // Negative barrier and mass keep ω real and α negative, so ln α is
        // NaN. β_red stays finite and above crossover; only the log-rate is not.
        let barrier = Eckart {
            barrier: -10.0,
            width: 1.0,
            mass: -1.0,
        };
        let err = semiclassical_eckart_rate(&barrier, 100.0)
            .expect_err("a non-finite semiclassical log-rate must be refused");
        assert!(
            matches!(err, SiError::Runtime(ref msg) if msg.contains("log-rate was not finite")),
            "{err}"
        );
    }

    #[test]
    fn exact_thermal_rate_has_a_derived_bar() {
        let barrier = Eckart::from_opacity(12.0, 300.0).expect("barrier");
        let rate = exact_eckart_rate(&barrier, 150.0).expect("exact rate");
        let reference: f64 = 8.3647542386;
        let rounding = reference.abs() * 16.0 * f64::EPSILON;
        assert!(
            (rate.log_kappa - reference).abs() <= rate.bar + rounding,
            "{} versus {reference}, bar {}",
            rate.log_kappa,
            rate.bar
        );
        assert!(rate.bar <= LN_KAPPA_TARGET);
        assert!(rate.energy_evaluations >= rate.panels as u64);
    }

    #[test]
    fn exact_thermal_rate_holds_far_above_the_crossover() {
        // `scripts/exact_eckart_crossover.py --opacity .. --ratios ..`
        let cases = [
            (4.0, 10.0, 0.054_360_381_703_415_47),
            (6.0, 1.5, 0.769_336_818_454_758_9),
            (6.0, 3.5, 0.194_180_216_511_887_86),
            (6.0, 50.0, 0.006_100_460_651_882_649),
            (12.0, 1.5, 0.796_556_565_974_661_4),
            (12.0, 2.5, 0.304_608_100_306_108),
            (12.0, 10.0, 0.029_652_969_879_014_506),
        ];
        for (opacity, ratio, reference) in cases {
            let barrier = Eckart::from_opacity(opacity, 300.0).expect("barrier");
            let rate = exact_eckart_rate(&barrier, 300.0 * ratio).expect("exact rate");
            let error = (rate.log_kappa - reference).abs();
            assert!(
                error <= 1.0e-8 && error <= rate.bar,
                "opacity {opacity}, T/Tc {ratio}: {} versus {reference}, bar {}",
                rate.log_kappa,
                rate.bar
            );
        }
    }

    #[test]
    fn transmission_is_a_probability_at_any_energy() {
        for opacity in [2.0, 6.0, 12.0, 24.0] {
            let barrier = Eckart::from_opacity(opacity, 300.0).expect("barrier");
            let mut last = 0.0;
            for step in 1..4000 {
                let energy = barrier.barrier * 1.0e-3 * 1.005_f64.powi(step);
                let probability = eckart_exact_transmission(&barrier, energy).expect("energy");
                assert!(probability >= last - 4.0 * f64::EPSILON && probability <= 1.0);
                last = probability;
            }
            assert_eq!(last, 1.0);
        }
    }

    #[test]
    fn eckart_products_do_not_form_a_hessian() {
        let mut barrier = Eckart::from_opacity(12.0, 300.0).expect("barrier");
        let evaluated = barrier.evaluate(&[0.0], 1, 1, 2);
        assert!(evaluated.hessian.is_none());
        let product = barrier.directional(&[0.0], &[1.0]).expect("product");
        let expected = -2.0 * barrier.barrier / (barrier.width * barrier.width);
        let bar = product.roundoff();
        assert!((product.value[0] - expected).abs() <= bar);
    }

    #[test]
    fn scattering_conversion_matches_the_analytic_instanton() {
        let barrier = Eckart::from_opacity(12.0, 300.0).expect("barrier");
        let shooting = shooting_eckart_rate(&barrier, 100.0).expect("shooting");
        let analytic = semiclassical_eckart_rate(&barrier, 100.0).expect("analytic instanton");
        assert!(
            (shooting.log_kappa - analytic).abs() <= shooting.bar,
            "converted {} analytic {analytic} bar {}",
            shooting.log_kappa,
            shooting.bar
        );
        let reconstructed = shooting.qtst_log_kappa
            + shooting.longitudinal_conversion
            + shooting.energy_saddle_conversion;
        assert_eq!(reconstructed.to_bits(), shooting.log_kappa.to_bits());
    }

    #[test]
    fn cold_scattering_conversion_matches_the_analytic_instanton() {
        let barrier = Eckart::from_opacity(12.0, 300.0).expect("barrier");
        let cold = cold_eckart_rate(&barrier, 100.0).expect("cold solver");
        let analytic = semiclassical_eckart_rate(&barrier, 100.0).expect("analytic instanton");
        assert!(
            (cold.log_kappa - analytic).abs() <= cold.conversion_bar,
            "converted {} analytic {analytic} conversion_bar {}",
            cold.log_kappa,
            cold.conversion_bar
        );
        // On the default route cold.bar is the QTST stopping sum (~5e-5, which
        // includes det_bar even though longitudinal_conversion cancels log_det),
        // while conversion_bar is the scattering-conversion bound (< 2e-7).
        // Pairing against cold.bar would exceed 2 * LN_KAPPA_TARGET by >250x.
        assert!(
            cold.conversion_bar < 2.0 * LN_KAPPA_TARGET,
            "100 K conversion_bar {} exceeded 2 * LN_KAPPA_TARGET",
            cold.conversion_bar
        );
        assert!(
            cold.bar > 2.0 * LN_KAPPA_TARGET,
            "100 K default QTST bar {} must be distinct from conversion_bar {}",
            cold.bar,
            cold.conversion_bar
        );
        let reconstructed =
            cold.qtst_log_kappa + cold.longitudinal_conversion + cold.energy_saddle_conversion;
        assert_eq!(reconstructed.to_bits(), cold.log_kappa.to_bits());

        // At 225 K on the default route, the orbit contraction term puts
        // |cold.log_kappa - analytic| (~2.12e-6) strictly above the strict
        // QTST budget LN_KAPPA_TARGET (1e-7) while staying inside
        // cold.conversion_bar (~2.89e-6). Also verify cold_eckart_rate_erf_truncated
        // folds cold.conversion_bar (not cold.bar) into trunc.bar.
        let (cold_225, trunc_225) =
            cold_eckart_rate_erf_truncated(&barrier, 225.0).expect("cold 225 K");
        let analytic_225 = semiclassical_eckart_rate(&barrier, 225.0).expect("analytic 225 K");
        let gap_225 = (cold_225.log_kappa - analytic_225).abs();
        assert!(
            gap_225 > LN_KAPPA_TARGET && gap_225 <= cold_225.conversion_bar,
            "225 K gap {gap_225} must lie in (LN_KAPPA_TARGET, conversion_bar={}]",
            cold_225.conversion_bar
        );
        let expected_trunc_bar = cold_225.conversion_bar
            + trunc_225.parameter_bar
            + trunc_225.roundoff_bar
            + trunc_225.model_bar;
        assert_eq!(trunc_225.bar.to_bits(), expected_trunc_bar.to_bits());
        let wrong_trunc_bar =
            cold_225.bar + trunc_225.parameter_bar + trunc_225.roundoff_bar + trunc_225.model_bar;
        assert_ne!(trunc_225.bar.to_bits(), wrong_trunc_bar.to_bits());
    }

    #[test]
    fn erf_crossover_truncation_refuses_invalid_inputs() {
        for bad_opacity in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                matches!(
                    error_function_crossover_truncation(2.5, 1.0e-7, 0.8, 1.0e-7, bad_opacity),
                    Err(SiError::Value(_))
                ),
                "invalid effective_opacity {bad_opacity} was accepted"
            );
        }
        for bad_z in [0.0, -0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                matches!(
                    error_function_crossover_truncation(2.5, 1.0e-7, bad_z, 1.0e-7, 12.0),
                    Err(SiError::Value(_))
                ),
                "invalid z {bad_z} was accepted"
            );
        }
        for bad_bar in [-1.0e-9, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                matches!(
                    error_function_crossover_truncation(2.5, bad_bar, 0.8, 1.0e-7, 12.0),
                    Err(SiError::Value(_))
                ),
                "invalid base_bar {bad_bar} was accepted"
            );
            assert!(
                matches!(
                    error_function_crossover_truncation(2.5, 1.0e-7, 0.8, bad_bar, 12.0),
                    Err(SiError::Value(_))
                ),
                "invalid sigma_z {bad_bar} was accepted"
            );
        }
        for bad_rate in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                matches!(
                    error_function_crossover_truncation(bad_rate, 1.0e-7, 0.8, 1.0e-7, 12.0),
                    Err(SiError::Value(_))
                ),
                "invalid base_ln_kappa {bad_rate} was accepted"
            );
        }
        assert!(matches!(
            error_function_crossover_truncation(2.5, f64::MAX, 0.8, f64::MAX, 12.0),
            Err(SiError::Runtime(_))
        ));
        let base_ln_kappa = 2.25;
        let base_bar = 1.25e-5;
        let z = 1.5;
        let sigma_z = 2.5e-4;
        let effective_opacity = 12.0;
        let trunc = error_function_crossover_truncation(
            base_ln_kappa,
            base_bar,
            z,
            sigma_z,
            effective_opacity,
        )
        .expect("valid truncation");
        let expected_tail_half = rgsafemath_core::normal_sf_certified(z);
        let expected_phi = 1.0 - expected_tail_half;
        let expected_delta = (-expected_tail_half).ln_1p();
        let expected_pdf = rgsafemath_core::normal_pdf_certified(z);
        let expected_param_bar = ((expected_pdf / expected_phi) * sigma_z).abs();
        let expected_roundoff_bar = (8.0 + z * z) * f64::EPSILON * expected_delta.abs().next_up();
        let expected_model_bar = std::f64::consts::PI * std::f64::consts::PI
            / (2.0 * effective_opacity)
            + 0.5 * expected_delta.abs();
        let expected_bar =
            base_bar + expected_param_bar + expected_roundoff_bar + expected_model_bar;
        let expected_log_kappa = base_ln_kappa + expected_delta;
        assert_eq!(trunc.z.to_bits(), z.to_bits());
        assert_eq!(trunc.delta_ln_kappa.to_bits(), expected_delta.to_bits());
        assert_eq!(trunc.parameter_bar.to_bits(), expected_param_bar.to_bits());
        assert_eq!(
            trunc.roundoff_bar.to_bits(),
            expected_roundoff_bar.to_bits()
        );
        assert_eq!(trunc.model_bar.to_bits(), expected_model_bar.to_bits());
        assert_eq!(trunc.bar.to_bits(), expected_bar.to_bits());
        assert_eq!(trunc.log_kappa.to_bits(), expected_log_kappa.to_bits());
        assert!(!trunc.certified);
    }

    #[test]
    fn dtn_panels_reach_the_eckart_gate_and_refuse_one_dimension() -> Result<(), SiError> {
        let barrier = Eckart::from_opacity(12.0, 300.0)?;
        let mut dtn = ColdOptions {
            fluctuation: crate::ColdFluctuation::DtnPanels,
            ..ColdOptions::default()
        };
        let mut strict = dtn.reborrow(false);
        strict.certify = crate::CertifyOptions {
            strict: true,
            jacobi_flow: false,
            feast_hill: false,
        };
        assert!(matches!(
            cold_eckart_rate_with_options(&barrier, 100.0, strict),
            Err(SiError::Dtn(crate::DtnRefusal::StrictCertification))
        ));
        let mut log_domain = dtn.reborrow(false);
        log_domain.determinant = crate::ColdDeterminant::ChirpLogDomain;
        assert!(matches!(
            cold_eckart_rate_with_options(&barrier, 100.0, log_domain),
            Err(SiError::Dtn(crate::DtnRefusal::ShootingControls))
        ));
        assert!(matches!(
            cold_eckart_rate_with_options(&barrier, 100.0, dtn),
            Err(SiError::Dtn(crate::DtnRefusal::ZeroModesFillSector))
        ));
        Ok(())
    }

    #[test]
    fn crossover_roundoff_refuses_the_instanton() {
        let refusal = "the canonical Eckart instanton exists only below crossover";
        let mut saw_positive_roundoff = false;
        for crossover in [300.0, crate::spectral::pre_codata_kelvin(300.0), 57.0] {
            let barrier = Eckart::from_opacity(12.0, crossover).expect("barrier");
            let opacity = barrier.opacity();
            let round_trip = (opacity - 12.0).abs();
            let opacity_bar = formation_gap(12.0).expect("opacity formation bar");
            assert!(
                round_trip <= opacity_bar,
                "opacity round trip {round_trip} exceeds {opacity_bar} at {crossover} K"
            );

            let beta = 1.0 / (KB_DEFAULT * crossover);
            let reduced = beta * barrier.barrier / opacity;
            let excess = reduced - 1.0;
            let reduced_bar = formation_gap(reduced).expect("reduced formation bar");
            assert!(
                excess <= reduced_bar,
                "crossover excess {excess} exceeds {reduced_bar} at {crossover} K"
            );
            saw_positive_roundoff |= gt_positive(excess);

            assert_eq!(
                semiclassical_eckart_rate(&barrier, crossover)
                    .expect_err("semiclassical")
                    .to_string(),
                refusal
            );
            assert_eq!(
                shooting_eckart_rate(&barrier, crossover)
                    .expect_err("shooting")
                    .to_string(),
                refusal
            );
            assert_eq!(
                cold_eckart_rate(&barrier, crossover)
                    .expect_err("cold")
                    .to_string(),
                refusal
            );
        }
        assert!(
            saw_positive_roundoff,
            "the crossover sweep did not exercise a positive formation excess"
        );

        let barrier = Eckart::from_opacity(12.0, 300.0).expect("barrier");
        let below = semiclassical_eckart_rate(&barrier, 290.0).expect("below crossover");
        assert!(below.is_finite());
    }

    #[test]
    fn asymmetric_eckart_top_refuses_a_asymptote_at_least_as_large_as_four_barriers() {
        // t = asymptote / (4 barrier) = 10 / 4 = 2.5, |t| >= 1: no interior
        // barrier top exists (the well on the high side never closes).
        let pes = AsymmetricEckart {
            barrier: 1.0,
            asymptote: 10.0,
            width: 1.0,
            mass: 1.0,
        };
        assert!(pes.top().is_err());
    }

    #[test]
    fn asymmetric_eckart_top_refuses_the_asymptote_exactly_at_the_boundary() {
        // t = asymptote / (4 barrier) = 4 / 4 = 1 exactly: the boundary
        // itself is excluded (a strict `< 1`, not `<= 1`).
        let pes = AsymmetricEckart {
            barrier: 1.0,
            asymptote: 4.0,
            width: 1.0,
            mass: 1.0,
        };
        assert!(pes.top().is_err());
    }

    #[test]
    fn asymmetric_eckart_top_accepts_a_asymptote_strictly_inside_the_boundary() {
        let pes = AsymmetricEckart {
            barrier: 1.0,
            asymptote: 3.999,
            width: 1.0,
            mass: 1.0,
        };
        assert!(pes.top().is_ok());
    }

    /// The boundary is `|V∞| < 4 V0`, not `|V∞| < 4` or `|V∞| < V0`: every
    /// other `top()` test above uses `barrier: 1.0`, where `4.0 * barrier`
    /// and the mutant `4.0 / barrier` coincide, so neither could tell the
    /// refusal threshold apart from one that ignores or inverts `barrier`.
    #[test]
    fn asymmetric_eckart_top_boundary_scales_with_the_barrier_not_a_fixed_constant() {
        let refused = AsymmetricEckart {
            barrier: 2.0,
            asymptote: 8.0,
            width: 1.0,
            mass: 1.0,
        };
        assert!(refused.top().is_err());
        let accepted = AsymmetricEckart {
            barrier: 2.0,
            asymptote: 7.999,
            width: 1.0,
            mass: 1.0,
        };
        assert!(accepted.top().is_ok());
    }

    /// Degree-2 Horner factor `γ₄ = 4ε/(1−4ε)` (Higham).
    fn gamma4() -> f64 {
        let unit = 4.0 * f64::EPSILON;
        unit / (1.0 - unit)
    }

    /// Uncancelled addends of `V = V0 sech² + V∞(1+t)/2`:
    /// `|V0|(1+t²) + |V∞|(1+|t|)/2`.
    fn eckart_addends(pes: &AsymmetricEckart, t: f64) -> f64 {
        pes.barrier.abs() * (1.0 + t * t) + pes.asymptote.abs() * (1.0 + t.abs()) * 0.5
    }

    /// One energy evaluation. The jet is a degree-2 Horner step, so its
    /// absolute error is at most `γ₄` times the uncancelled addend sum.
    /// The closed form spends the same operations on those addends.
    fn eckart_energy_roundoff(pes: &AsymmetricEckart, x: f64) -> f64 {
        let t = (x / pes.width).tanh();
        gamma4() * eckart_addends(pes, t)
    }

    /// `γ_{2d} Σ |a_k t^k|` on the order-`derivative` polynomial in `t`.
    fn eckart_derivative_roundoff(pes: &AsymmetricEckart, x: f64, derivative: usize) -> f64 {
        let t = (x / pes.width).tanh();
        let mut coeffs = pes.polynomial();
        for _ in 0..derivative {
            coeffs = pes.derivative(&coeffs);
        }
        let degree = coeffs.len().saturating_sub(1);
        let mut power = 1.0;
        let mut sum = 0.0;
        for coeff in &coeffs {
            sum += (coeff * power).abs();
            power *= t;
        }
        let unit = (2 * degree) as f64 * f64::EPSILON;
        (unit / (1.0 - unit)) * sum
    }

    /// Absolute error of `(left − right) / (2h)`: one ulp of the
    /// subtraction plus the samples' evaluation errors, over the step.
    fn difference_roundoff(
        left: f64,
        right: f64,
        left_error: f64,
        right_error: f64,
        step: f64,
    ) -> f64 {
        (f64::EPSILON * (left.abs() + right.abs()) + left_error + right_error) / (2.0 * step)
    }

    /// Absolute error of `(left − 2 mid + right) / h²`.
    ///
    /// Doubling `mid` is exact in binary64. Each of the two additions
    /// rounds, and each sample carries its own evaluation error. `h²`
    /// rounds once.
    fn second_difference_roundoff(
        left: f64,
        mid: f64,
        right: f64,
        left_error: f64,
        mid_error: f64,
        right_error: f64,
        step: f64,
    ) -> f64 {
        let twice = 2.0 * mid;
        let twice_error = 2.0 * mid_error;
        let first = left - twice;
        let first_error = f64::EPSILON * (left.abs() + twice.abs()) + left_error + twice_error;
        let second = first + right;
        let second_error = f64::EPSILON * (first.abs() + right.abs()) + first_error + right_error;
        let h2 = step * step;
        let h2_error = f64::EPSILON * h2.abs();
        let quot = second / h2;
        second_error / h2.abs() + quot.abs() * h2_error / h2.abs() + f64::EPSILON * quot.abs()
    }

    /// `x‡` and `V‡` from the closed form, not from `top` or `jet`.
    ///
    /// `t = tanh(x/a)` gives `V = V0(1−t²) + V∞(1+t)/2`. An interior
    /// stationary point has `∂V/∂t = V∞/2 − 2 V0 t = 0`, so
    /// `t‡ = V∞/(4 V0)`, `x‡ = a artanh(t‡)` and
    /// `V‡ = V0 + V∞/2 + V∞²/(16 V0)`. The asymmetric rows are those
    /// values at 80 decimal places, rounded to binary64 by
    /// `tests/fixtures/asymmetric_eckart_top_oracle.py`, which does not
    /// call this crate. `top()` and `evaluate()` are each compared with
    /// that pair. The symmetric row is the same formula at `V∞ = 0`:
    /// `x‡ = 0`, `V‡ = V0`.
    #[test]
    fn asymmetric_eckart_top_is_the_stationary_point_its_jet_agrees_it_is() {
        let symmetric = AsymmetricEckart {
            barrier: 1.7,
            asymptote: 0.0,
            width: 0.9,
            mass: 1.0,
        };
        let (x, v) = symmetric.top().expect("symmetric top");
        assert!(x.abs() <= 1.0e-12, "x‡ = {x}, expected 0");
        assert!(
            (v - symmetric.barrier).abs() <= 1.0e-12,
            "V‡ = {v}, expected {}",
            symmetric.barrier
        );
        let at = symmetric.clone().evaluate(&[0.0], 1, 1, 1);
        assert!(
            (at.energy[0] - symmetric.barrier).abs() <= 1.0e-12,
            "V(0) = {}, expected {}",
            at.energy[0],
            symmetric.barrier
        );
        let gradient = at.gradient.unwrap()[0];
        assert!(
            gradient.abs() <= 1.0e-9,
            "V'(0) = {gradient}, expected 0 at the stationary point"
        );

        // barrier, asymptote, width, x‡, V‡.
        let rows: [(f64, f64, f64, f64, f64); 3] = [
            (1.0, 1.5, 1.0, 0.39422868018213508, 1.890625),
            (2.5, -3.0, 0.6, -0.18571176252186702, 1.2250000000000001),
            (0.8, 2.0, 1.4, 1.0264359481553988, 2.1124999999999998),
        ];
        for (barrier, asymptote, width, x_ref, v_ref) in rows {
            let mut pes = AsymmetricEckart {
                barrier,
                asymptote,
                width,
                mass: 1.0,
            };
            let (x, v) = pes.top().expect("interior top");
            let t = asymptote / (4.0 * barrier);
            // A few ulps of `a artanh(t)`. No unit floor.
            let x_tol = 32.0 * f64::EPSILON * (x_ref.abs() + width.abs() * t.abs());
            assert!(
                (x - x_ref).abs() <= x_tol,
                "x‡ = {x}, closed form {x_ref}, residual {}, tol {x_tol}",
                (x - x_ref).abs()
            );
            // One degree-2 evaluation against a correctly rounded literal.
            let energy_tol = 1.0e-10 * v_ref.abs()
                + eckart_energy_roundoff(&pes, x_ref)
                + 0.5 * f64::EPSILON * v_ref.abs();
            assert!(
                (v - v_ref).abs() <= energy_tol,
                "top V‡ = {v}, closed form {v_ref}, residual {}, tol {energy_tol}",
                (v - v_ref).abs()
            );
            let at = pes.evaluate(&[x_ref], 1, 1, 1);
            assert!(
                (at.energy[0] - v_ref).abs() <= energy_tol,
                "V(x‡) = {}, closed form {v_ref}, residual {}, tol {energy_tol}",
                at.energy[0],
                (at.energy[0] - v_ref).abs()
            );
            let gradient = at.gradient.unwrap()[0];
            assert!(
                gradient.abs() <= 1.0e-9,
                "V'(x‡) = {gradient}, expected 0 at the stationary point"
            );
        }
    }

    #[test]
    fn asymmetric_eckart_evaluate_only_returns_the_gradient_when_asked() {
        let mut pes = AsymmetricEckart {
            barrier: 1.0,
            asymptote: -1.0,
            width: 1.0,
            mass: 1.0,
        };
        let no_deriv = pes.evaluate(&[0.3], 1, 1, 0);
        assert!(no_deriv.gradient.is_none());
        assert!(no_deriv.hessian.is_none());

        let first_deriv = pes.evaluate(&[0.3], 1, 1, 1);
        assert!(first_deriv.gradient.is_some());
        assert!(first_deriv.hessian.is_none());

        let second_deriv = pes.evaluate(&[0.3], 1, 1, 2);
        assert!(second_deriv.gradient.is_some());
        assert!(second_deriv.hessian.is_some());
    }

    #[test]
    fn asymmetric_eckart_directional_refuses_a_mismatched_length() {
        let mut pes = AsymmetricEckart {
            barrier: 1.0,
            asymptote: -1.0,
            width: 1.0,
            mass: 1.0,
        };
        assert!(pes.directional(&[0.0, 0.0], &[1.0]).is_err());
        assert!(pes.directional(&[0.0], &[1.0, 1.0]).is_err());
        assert!(pes.directional(&[0.0], &[1.0]).is_ok());
    }

    /// `V(x) = V0 sech²(x/a) + V∞ / (1 + e^{−2x/a})`, independently of the
    /// `polynomial`/`derivative`/Horner machinery `jet` uses to get there:
    /// `sech²(u) = 1 − tanh²(u)` and `1/(1+e^{−2u}) = (1+tanh(u))/2`.
    fn closed_form_energy(pes: &AsymmetricEckart, x: f64) -> f64 {
        let t = (x / pes.width).tanh();
        pes.barrier * (1.0 - t * t) + pes.asymptote * (1.0 + t) / 2.0
    }

    /// `jet`'s energy matches the closed form away from the symmetric
    /// point (where an all-zero or all-constant `polynomial`/`derivative`
    /// could coincide with the right answer by luck). Its gradient agrees
    /// with a central difference of `closed_form_energy`, and its Hessian
    /// with a second central difference of that same closed form. Neither
    /// reference calls `evaluate`, so a bad `polynomial` or `derivative`
    /// cannot write both the value and the reference.
    #[test]
    fn asymmetric_eckart_jet_matches_the_closed_form_and_its_own_finite_difference() {
        for (barrier, asymptote, width) in [
            (1.0, -1.0, 1.0),
            (2.0, 0.3, 0.7),
            (0.5, -3.0, 1.3),
            (1.7, 1.1, 0.4),
        ] {
            let mut pes = AsymmetricEckart {
                barrier,
                asymptote,
                width,
                mass: 1.0,
            };
            for x in [-1.3, -0.4, 0.2, 0.9] {
                let energy = closed_form_energy(&pes, x);
                let at = pes.evaluate(&[x], 1, 1, 2);
                // `1e-10 |V|` plus the jet and the closed form (`2 γ₄ Σ|addends|`).
                let energy_tol = 1.0e-10 * energy.abs() + 2.0 * eckart_energy_roundoff(&pes, x);
                assert!(
                    (at.energy[0] - energy).abs() <= energy_tol,
                    "V({x}) = {energy}, jet gave {}",
                    at.energy[0]
                );
                let gradient = at.gradient.unwrap()[0];
                let hessian = at.hessian.unwrap()[0];

                let h = 1.0e-4;
                let plus = closed_form_energy(&pes, x + h);
                let minus = closed_form_energy(&pes, x - h);
                let fd_gradient = (plus - minus) / (2.0 * h);
                // `1e-6 |V'_fd|` plus the central-difference roundoff of two
                // closed-form energies and `γ_{2d} Σ|a_k t^k|` on the jet's
                // first-derivative polynomial.
                let gradient_tol = 1.0e-6 * fd_gradient.abs()
                    + difference_roundoff(
                        plus,
                        minus,
                        eckart_energy_roundoff(&pes, x + h),
                        eckart_energy_roundoff(&pes, x - h),
                        h,
                    )
                    + eckart_derivative_roundoff(&pes, x, 1);
                assert!(
                    (gradient - fd_gradient).abs() <= gradient_tol,
                    "V'({x}) = {gradient}, closed-form difference gave {fd_gradient}"
                );

                let fd_hessian = (plus - 2.0 * energy + minus) / (h * h);
                // `1e-5 |V''_fd|` plus the second-difference roundoff of the
                // three closed-form energies and the jet's second-derivative
                // Horner bound.
                let hessian_tol = 1.0e-5 * fd_hessian.abs()
                    + second_difference_roundoff(
                        plus,
                        energy,
                        minus,
                        eckart_energy_roundoff(&pes, x + h),
                        eckart_energy_roundoff(&pes, x),
                        eckart_energy_roundoff(&pes, x - h),
                        h,
                    )
                    + eckart_derivative_roundoff(&pes, x, 2);
                assert!(
                    (hessian - fd_hessian).abs() <= hessian_tol,
                    "V''({x}) = {hessian}, closed-form second difference gave {fd_hessian}"
                );
            }
        }
    }

    #[test]
    fn symmetric_eckart_refuses_non_finite_or_non_positive_inputs() {
        let message = |opacity: f64, temperature: f64| {
            Eckart::from_opacity(opacity, temperature)
                .unwrap_err()
                .to_string()
        };
        for bad in [
            0.0,
            -1.0,
            0.5 * std::f64::consts::PI,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let text = message(bad, 300.0);
            assert!(
                text.contains("opacity must make the barrier parameter real"),
                "{bad}: {text}"
            );
        }
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let text = message(12.0, bad);
            assert!(text.contains("crossover temperature"), "{bad}: {text}");
        }
        // Finite inputs whose derived barrier or width overflows or vanishes.
        // `1e-200` keeps `barrier = opacity kT` finite and positive while
        // `ω²` underflows, so the width is non-finite on its own.
        for (opacity, temperature) in [
            (f64::MAX, f64::MAX),
            (12.0, f64::MIN_POSITIVE),
            (12.0, 1.0e-200),
        ] {
            let text = message(opacity, temperature);
            assert!(
                text.contains("barrier and width must be finite and positive"),
                "{opacity} {temperature}: {text}"
            );
        }
        // `2` lies strictly between `π/2` and `1/2 + π`.
        let built = Eckart::from_opacity(2.0, 300.0).unwrap();
        assert!(built.barrier.is_finite() && built.barrier > 0.0);
        assert!(built.width.is_finite() && built.width > 0.0);
        assert_eq!(built.mass, 1.0);
        let built = Eckart::from_opacity(12.0, 300.0).unwrap();
        assert!(built.barrier.is_finite() && built.barrier > 0.0);
        assert!(built.width.is_finite() && built.width > 0.0);
        assert_eq!(built.mass, 1.0);
    }

    #[test]
    fn asymmetric_eckart_top_refuses_non_finite_scales_and_non_finite_outputs() {
        let refuse = |barrier, asymptote, width, mass| {
            AsymmetricEckart {
                barrier,
                asymptote,
                width,
                mass,
            }
            .top()
            .unwrap_err()
            .to_string()
        };
        let scales = [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        for bad in scales {
            for text in [
                refuse(bad, 0.0, 1.0, 1.0),
                refuse(1.0, 0.0, bad, 1.0),
                refuse(1.0, 0.0, 1.0, bad),
            ] {
                assert!(text.contains("no interior barrier top"), "{bad}: {text}");
            }
        }
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let text = refuse(1.0, bad, 1.0, 1.0);
            assert!(text.contains("no interior barrier top"), "{bad}: {text}");
        }
        // Negative width still produces a finite stationary value, so the
        // positive-scale guard is what refuses it.
        let text = refuse(2.0, 0.0, -2.0, 1.0);
        assert!(text.contains("no interior barrier top"), "{text}");
        // Finite scales whose energy overflows.
        let text = refuse(f64::MAX, f64::MAX, 1.0, 1.0);
        assert!(text.contains("no interior barrier top"), "{text}");

        let pes = AsymmetricEckart {
            barrier: 2.0,
            asymptote: 0.0,
            width: 3.0,
            mass: 1.0,
        };
        let (x, energy) = pes.top().unwrap();
        assert_eq!(x, 0.0);
        assert_eq!(energy, 2.0);
    }

    #[test]
    fn erf_crossover_truncation_is_uncertified_and_matches_eckart_across_opacities(
    ) -> Result<(), SiError> {
        for opacity in [8.0, 12.0, 24.0] {
            let barrier = Eckart::from_opacity(opacity, 300.0)?;
            for temp in [297.0, 294.0, 285.0, 270.0, 240.0, 225.0, 150.0, 100.0] {
                let exact = exact_eckart_rate(&barrier, temp)?.log_kappa;
                let sci = semiclassical_eckart_rate(&barrier, temp)?;
                let trunc = semiclassical_eckart_rate_erf_truncated(&barrier, temp)?;
                assert!(
                    !trunc.certified,
                    "error-function truncation must be uncertified"
                );
                assert!(trunc.model_bar > crate::hill::LN_KAPPA_CERTIFICATION_BAR);
                assert!(trunc.bar >= trunc.model_bar + trunc.parameter_bar + trunc.roundoff_bar);
                let err = (trunc.log_kappa - exact).abs();
                assert!(
                    err <= trunc.bar,
                    "opacity {opacity} at {temp} K: |trunc - exact| = {err} exceeds bar {}",
                    trunc.bar
                );
                if temp >= 270.0 {
                    assert!(
                        err < (sci - exact).abs(),
                        "opacity {opacity} at {temp} K: trunc err {err} did not improve sci {}",
                        (sci - exact).abs()
                    );
                }
            }
        }
        let barrier = Eckart::from_opacity(12.0, 300.0)?;
        let exact_285 = exact_eckart_rate(&barrier, 285.0)?.log_kappa;
        let (cold_285, trunc_285) = cold_eckart_rate_erf_truncated(&barrier, 285.0)?;
        assert!(!trunc_285.certified);
        assert!((trunc_285.log_kappa - exact_285).abs() < (cold_285.log_kappa - exact_285).abs());
        assert!((trunc_285.log_kappa - exact_285).abs() <= trunc_285.bar);
        Ok(())
    }

    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn cbe_h_ch4_erf_truncation_propagates_b_uncertainty_and_leaves_default_unchanged(
    ) -> Result<(), SiError> {
        let _serial = crate::cbe::CBE_TEST_LOCK
            .lock()
            .map_err(|err| SiError::runtime(err.to_string()))?;
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let mut pes = crate::cbe::CbePes::open_located()?;
        let raw = std::fs::read(root.join("testdata/cbe_saddle_x.f64"))
            .map_err(|err| SiError::runtime(err.to_string()))?;
        let mut x_ts = Vec::with_capacity(raw.len() / 8);
        for chunk in raw.chunks_exact(8) {
            let bytes: [u8; 8] = chunk
                .try_into()
                .map_err(|_| SiError::runtime("8-byte chunk"))?;
            x_ts.push(f64::from_le_bytes(bytes));
        }
        let masses = crate::cbe::masses();
        let e_ts = pes.evaluate(&x_ts, 1, x_ts.len(), 0).energy[0];
        let system = crate::cold::ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts,
            molecule: true,
            periodic: false,
        };
        let beta_300 = 1.0 / (KB_DEFAULT * 300.0);
        let rate_300 = crate::cold::cold_ln_kappa(&mut pes, &system, beta_300)?;
        let trunc_300_zero = cold_rate_erf_truncated(&rate_300, 0.0)?;
        let trunc_300 = cold_rate_erf_truncated(&rate_300, 1.5e-5)?;
        assert!(!trunc_300.certified);
        assert!(trunc_300.z > 0.0 && trunc_300.delta_ln_kappa < 0.0);
        assert!(
            trunc_300.parameter_bar > trunc_300_zero.parameter_bar,
            "b_uncert must sum sigma_b + rate.bar rather than taking a max"
        );
        assert!(
            trunc_300.parameter_bar > 1.0e-6,
            "300 K CBE parameter_bar {} must cover B and action uncertainty",
            trunc_300.parameter_bar
        );
        assert!(trunc_300.model_bar > crate::hill::LN_KAPPA_CERTIFICATION_BAR);
        assert_eq!(
            trunc_300.log_kappa,
            rate_300.log_kappa + trunc_300.delta_ln_kappa
        );

        let beta_150 = 1.0 / (KB_DEFAULT * 150.0);
        let rate_150 = crate::cold::cold_ln_kappa(&mut pes, &system, beta_150)?;
        let trunc_150 = cold_rate_erf_truncated(&rate_150, 1.5e-5)?;
        assert!(!trunc_150.certified);
        assert!(
            trunc_150.delta_ln_kappa.abs() < 1.0e-3,
            "at 150 K deep tunneling erf truncation {} should be small",
            trunc_150.delta_ln_kappa
        );
        Ok(())
    }
}
