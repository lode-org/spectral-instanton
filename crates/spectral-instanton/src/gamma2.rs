//! First anharmonic correction from third and fourth directional derivatives.
//!
//! The primed fluctuation Green's function is the inverse of the bead action
//! Hessian on the complement of the orbit and rigid collective coordinates.
//! Projection arithmetic is carried into the Green-function enclosure. The Wick
//! contraction of that Green's function with the cubic and quartic jets is
//! the two-loop coefficient: the quartic diagram, the cubic sunset, the cubic
//! tadpole and the time-translation collective diagram. On
//! the quartic double well that coefficient, times the kink action, is `-71/72`.
//! The relative splitting correction is the coefficient over the instanton
//! action. On the symmetric Eckart barrier the first thermal-rate correction
//! is `−½ ln(b−1) + π²/(4γ)`.

use crate::chirp::ChirpMap;
use crate::outward::{add_up, div_down, div_up, mul_down, mul_up, sqrt_down, sqrt_up, sub_down};
use crate::cold::{AmplitudeMode, ColdMap, ColdRate};
use crate::error::{CollectiveGenerator, Gamma2Refusal, SiError};
use crate::linalg;
use crate::log_domain::{log_cosh, softplus};
use crate::pes::Pes;
use crate::spectral::{cosine_at, cosine_path, PI as SPECTRAL_PI};
use rgsafemath_core::log_sinh_positive;
use twofloat::TwoFloat;

const PI: f64 = SPECTRAL_PI;
const GAMMA2_LN_KAPPA_TARGET: f64 = crate::hill::LN_KAPPA_CERTIFICATION_BAR;
fn strictly_positive(value: f64) -> bool {
    value.partial_cmp(&0.0) == Some(std::cmp::Ordering::Greater)
}

fn strictly_greater(left: f64, right: f64) -> bool {
    left.partial_cmp(&right) == Some(std::cmp::Ordering::Greater)
}

/// `-71/72`, the two-loop coefficient of the quartic double well.
pub fn quartic_two_loop() -> f64 {
    -71.0 / 72.0
}

/// Relative splitting correction `-71/12 g` for `H = (g/2) p² + V/g`.
///
/// The diagram coefficient is `-71/72`. The instanton action is `1/(6g)`,
/// and the relative factor is the coefficient over that action.
pub fn quartic_relative(coupling: f64) -> f64 {
    quartic_two_loop() / (1.0 / (6.0 * coupling))
}

/// Next relative splitting correction `-6299/288 g²` for `H = (g/2) p² + V/g`.
///
/// Jentschura and Zinn-Justin, arXiv:math-ph/0103010, eq. (9):
/// `ΔE = 2ξ (1 - 71/12 g - 6299/288 g² + O(g³))`, from the `D` and `A`
/// functions of their eqs. (2)–(4). Opt-in; [`quartic_relative`] is unchanged.
pub fn quartic_relative_second(coupling: f64) -> f64 {
    -6299.0 / 288.0 * coupling * coupling
}

/// `2 m a² V` when that group is a positive normal `f64`.
///
/// The five factors split into integer significands. Those significands
/// multiply exactly, the exponents add, and the product rounds once to
/// nearest-even. A kept group is a positive normal, from `f64::MIN_POSITIVE`
/// through `f64::MAX`. Overflow, a subnormal group, and a zero group are
/// typed refusals. `+width` and `-width` share one group because the product
/// squares the width.
fn eckart_barrier_group(mass: f64, width: f64, height: f64) -> Result<f64, SiError> {
    if !(mass.is_finite() && width.is_finite() && height.is_finite()) {
        return Err(SiError::runtime("the Eckart parameter is not finite"));
    }
    if !(mass > 0.0 && height > 0.0 && width != 0.0) {
        return Err(SiError::runtime("the Eckart parameter is not positive"));
    }
    match exact_normal_group(mass, width.abs(), height) {
        EckartRound::Normal(group) if group.is_normal() && group > 0.0 => Ok(group),
        EckartRound::Overflow => Err(SiError::runtime("the Eckart parameter is not finite")),
        EckartRound::Subnormal => Err(SiError::runtime("the Eckart parameter is not normal")),
        EckartRound::Zero => Err(SiError::runtime("the Eckart parameter is not positive")),
        EckartRound::Normal(_) => Err(SiError::runtime("the Eckart parameter is not positive")),
    }
}

enum EckartRound {
    Normal(f64),
    Overflow,
    Subnormal,
    Zero,
}

/// Exact integer magnitude, five little-endian limbs, enough for five 53-bit
/// significands.
#[derive(Clone, Copy)]
struct EckartMagnitude {
    limb: [u64; 5],
}

impl EckartMagnitude {
    fn one() -> Self {
        Self {
            limb: [1, 0, 0, 0, 0],
        }
    }

    fn mul_u64(&mut self, factor: u64) -> bool {
        let mut carry = 0u128;
        for limb in &mut self.limb {
            let product = u128::from(*limb) * u128::from(factor) + carry;
            *limb = product as u64;
            carry = product >> 64;
        }
        carry == 0
    }

    fn highest_bit(&self) -> Option<i32> {
        for index in (0..5).rev() {
            if self.limb[index] != 0 {
                return Some(index as i32 * 64 + 63 - self.limb[index].leading_zeros() as i32);
            }
        }
        None
    }

    fn bit(&self, index: i32) -> bool {
        if !(0..320).contains(&index) {
            return false;
        }
        let limb = self.limb[(index / 64) as usize];
        ((limb >> (index % 64)) & 1) == 1
    }

    fn sticky_below(&self, end: i32) -> bool {
        if end <= 0 {
            return false;
        }
        let full = (end / 64) as usize;
        for limb in &self.limb[..full.min(5)] {
            if *limb != 0 {
                return true;
            }
        }
        if full >= 5 {
            return false;
        }
        let rem = (end % 64) as u32;
        if rem == 0 {
            return false;
        }
        self.limb[full] & ((1u64 << rem) - 1) != 0
    }
}

fn positive_power(value: f64) -> Option<(u64, i32)> {
    if !(value.is_finite() && value > 0.0) {
        return None;
    }
    let bits = value.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & 0x000f_ffff_ffff_ffff;
    if raw_exp == 0 {
        Some((frac, -1074))
    } else {
        Some(((1u64 << 52) | frac, raw_exp - 1023 - 52))
    }
}

fn reaches_min_normal(magnitude: &EckartMagnitude, exp: i32) -> bool {
    let shift = exp + 1075;
    let Some(top) = magnitude.highest_bit() else {
        return false;
    };
    if shift >= 0 {
        let placed = top + shift;
        if placed > 52 {
            return true;
        }
        if placed < 52 {
            return false;
        }
        (0..=52).all(|bit| magnitude.bit(bit - shift))
    } else {
        let start = -shift;
        if top > start + 52 {
            return true;
        }
        if top < start + 52 {
            return false;
        }
        (0..=52).all(|bit| magnitude.bit(start + bit))
    }
}

fn rounds_through_zero(magnitude: &EckartMagnitude, exp: i32) -> bool {
    let shift = exp + 1075;
    let Some(top) = magnitude.highest_bit() else {
        return true;
    };
    if shift > 0 {
        return false;
    }
    if shift == 0 {
        return top == 0;
    }
    let limit = -shift;
    top < limit || (top == limit && !magnitude.sticky_below(limit))
}

fn round_exact_group(magnitude: &EckartMagnitude, exp: i32) -> EckartRound {
    let Some(top) = magnitude.highest_bit() else {
        return EckartRound::Zero;
    };
    let mut sig = 0u64;
    for offset in 0..53 {
        if magnitude.bit(top - 52 + offset) {
            sig |= 1u64 << offset;
        }
    }
    let round_bit = top >= 53 && magnitude.bit(top - 53);
    let sticky = top >= 53 && magnitude.sticky_below(top - 53);
    if round_bit && (sticky || sig & 1 == 1) {
        sig += 1;
    }
    let mut unbiased = exp + top;
    if sig == 1 << 53 {
        sig >>= 1;
        unbiased += 1;
    }
    if unbiased > 1023 {
        return EckartRound::Overflow;
    }
    if unbiased >= -1022 {
        let frac = sig & ((1u64 << 52) - 1);
        let biased = (unbiased + 1023) as u64;
        return EckartRound::Normal(f64::from_bits((biased << 52) | frac));
    }
    if reaches_min_normal(magnitude, exp) {
        EckartRound::Normal(f64::MIN_POSITIVE)
    } else if rounds_through_zero(magnitude, exp) {
        EckartRound::Zero
    } else {
        EckartRound::Subnormal
    }
}

fn exact_normal_group(mass: f64, width: f64, height: f64) -> EckartRound {
    let mut magnitude = EckartMagnitude::one();
    let mut exp = 0i32;
    for value in [2.0, mass, width, width, height] {
        let Some((sig, power)) = positive_power(value) else {
            return EckartRound::Overflow;
        };
        if !magnitude.mul_u64(sig) {
            return EckartRound::Overflow;
        }
        exp = match exp.checked_add(power) {
            Some(sum) => sum,
            None => return EckartRound::Overflow,
        };
    }
    round_exact_group(&magnitude, exp)
}

/// First correction to the periodic-orbit Eckart rate.
///
/// With `γ = π √(2 m a² V0)` and inverse temperature
/// `β = 2π b/ω`, Laplace expansion of the exact transmission integral gives
/// `−½ ln(b−1) + π²/(4γ) + O(γ⁻³)`.
pub fn eckart_penetration(mass: f64, width: f64, height: f64, b: f64) -> Result<f64, SiError> {
    let gamma = PI * eckart_barrier_group(mass, width, height)?.sqrt();
    if !strictly_positive(gamma) || !strictly_greater(b, 1.0) {
        return Err(SiError::runtime("the Eckart parameter is not positive"));
    }
    let correction = -0.5 * rgsafemath_core::ln_certified(b - 1.0) + PI * PI / (4.0 * gamma);
    if !correction.is_finite() {
        return Err(SiError::runtime(
            "the Eckart penetration correction was not finite",
        ));
    }
    Ok(correction)
}

/// Two-loop coefficient of `V = ½ x² (1 − x)²`, checked by doubling.
///
/// The kink action times `(Γ_kink − Γ_vacuum)` is `-71/72`. The spacing and
/// the window both double until the Richardson estimate covers the known value.
#[cfg(test)]
pub fn quartic_coefficient() -> Result<f64, SiError> {
    Ok(converged_quartic_estimate()?.0)
}

/// Coefficient and the non-rigorous refinement estimate from the last doubling.
#[cfg(test)]
pub fn converged_quartic_estimate() -> Result<(f64, f64), SiError> {
    // The kink `x = 1/(1+e^{−t})` has width 1, from `dx/dt = x(1−x)`.
    let mut half = 1.0_f64;
    let mut points = 16usize;
    let mut previous_step: Option<f64> = None;
    let mut held_half = half;
    loop {
        let coarse = kink_coefficient(half, points)?;
        let fine_points = points
            .checked_mul(2)
            .ok_or_else(|| SiError::runtime("quartic point count overflowed"))?;
        let fine = kink_coefficient(half, fine_points)?;
        let step = (fine - coarse).abs();
        if held_half == half {
            if let Some(old) = previous_step {
                if step > old {
                    return Err(SiError::runtime(
                        "the quartic coefficient stopped improving under refinement",
                    ));
                }
            }
        }
        let wider_points = fine_points
            .checked_mul(2)
            .ok_or_else(|| SiError::runtime("quartic point count overflowed"))?;
        let wider = kink_coefficient(half * 2.0, wider_points)?;
        let window = (wider - fine).abs();
        let scale = fine.abs().max(coarse.abs());
        let roundoff = (fine_points as f64) * f64::EPSILON * scale;
        let extrap = (4.0 * fine - coarse) / 3.0;
        if window > step {
            half *= 2.0;
            points = fine_points;
            held_half = half;
            previous_step = None;
            continue;
        }
        if let Some(old) = previous_step {
            if step > old {
                return Err(SiError::runtime(
                    "the quartic coefficient stopped improving under refinement",
                ));
            }
        }
        let refinement_estimate = step / 3.0 + window + roundoff;
        if (extrap - quartic_two_loop()).abs() <= refinement_estimate {
            return Ok((extrap, refinement_estimate));
        }
        points = fine_points;
        previous_step = Some(step);
    }
}

#[cfg(test)]
fn kink_coefficient(half: f64, points: usize) -> Result<f64, SiError> {
    if points < 4 || !strictly_positive(half) {
        return Err(SiError::value("quartic window"));
    }
    let dt = (half + half) / points as f64;
    let m = points - 2;
    let mut curvature = vec![0.0; m];
    let mut third = vec![0.0; m];
    let mut fourth = vec![0.0; m];
    let mut velocity = vec![0.0; m];
    let mut acceleration = vec![0.0; m];
    for i in 0..m {
        let t = -half + dt * (i as f64 + 1.0);
        let shape = 1.0 / (1.0 + rgsafemath_core::exp_certified(-t));
        let (curve, cube, quad) = quartic_derivatives(shape);
        curvature[i] = curve;
        third[i] = cube;
        fourth[i] = quad;
        let speed = shape * (1.0 - shape);
        velocity[i] = speed;
        acceleration[i] = speed * (1.0 - 2.0 * shape);
    }
    let kink = bead_gamma_1d(
        &curvature,
        &third,
        &fourth,
        dt,
        Some((&velocity, &acceleration)),
    )?;
    let (vacuum_curve, vacuum_third, vacuum_fourth) = quartic_derivatives(0.0);
    let vacuum = bead_gamma_1d(
        &vec![vacuum_curve; m],
        &vec![vacuum_third; m],
        &vec![vacuum_fourth; m],
        dt,
        None,
    )?;
    let mut bead = 0.0;
    for speed in &velocity {
        bead += speed * speed;
    }
    let action = bead * dt;
    let coefficient = (kink - vacuum) * action;
    if !coefficient.is_finite() {
        return Err(SiError::runtime("the quartic coefficient was not finite"));
    }
    Ok(coefficient)
}

/// Bead-action diagrams. `velocity` projects out `ẋ` and adds the Jacobian term.
#[cfg(test)]
fn bead_gamma_1d(
    curvature: &[f64],
    third: &[f64],
    fourth: &[f64],
    dt: f64,
    velocity: Option<(&[f64], &[f64])>,
) -> Result<f64, SiError> {
    let m = curvature.len();
    if third.len() != m || fourth.len() != m || m < 2 || !strictly_positive(dt) {
        return Err(SiError::value("bead gamma"));
    }
    let kin = 1.0 / dt;
    let mut diagonal = vec![0.0; m];
    let mut off = vec![0.0; m - 1];
    for i in 0..m {
        diagonal[i] = 2.0 * kin + curvature[i] * dt;
        if i + 1 < m {
            off[i] = -kin;
        }
    }
    let (evals, evecs) = stevd(&diagonal, &off)?;
    let mut skip = None;
    if let Some((speed, _)) = velocity {
        skip = Some(max_overlap(&evecs, m, speed)?);
    }
    let mut green = vec![0.0; m * m];
    let mut mode_diag = vec![0.0; m];
    for mode in 0..m {
        if Some(mode) == skip {
            continue;
        }
        let lambda = evals[mode];
        if lambda == 0.0 {
            return Err(SiError::runtime("a kept fluctuation eigenvalue vanished"));
        }
        for i in 0..m {
            mode_diag[i] += evecs[i * m + mode] * evecs[i * m + mode] / lambda;
            for j in 0..m {
                green[i * m + j] += evecs[i * m + mode] * evecs[j * m + mode] / lambda;
            }
        }
    }
    let mut quartic = 0.0;
    for i in 0..m {
        quartic += fourth[i] * dt * mode_diag[i] * mode_diag[i];
    }
    quartic *= -0.125;
    let mut weighted = vec![0.0; m];
    for i in 0..m {
        weighted[i] = third[i] * dt * mode_diag[i];
    }
    let mut sunset = 0.0;
    for i in 0..m {
        let mut image = 0.0;
        for j in 0..m {
            let kernel = green[i * m + j];
            image += kernel * kernel * kernel * third[j] * dt;
        }
        sunset += third[i] * dt * image;
    }
    sunset /= 12.0;
    let mut tadpole = 0.0;
    for i in 0..m {
        let mut image = 0.0;
        for j in 0..m {
            image += green[i * m + j] * weighted[j];
        }
        tadpole += weighted[i] * image;
    }
    tadpole *= 0.125;
    let mut collective = 0.0;
    if let Some((speed, acceleration)) = velocity {
        let mut norm = 0.0;
        for value in speed {
            norm += value * value;
        }
        if !strictly_positive(norm) {
            return Err(SiError::runtime("the kink velocity vanished"));
        }
        let mut amplitude = vec![0.0; m];
        for mode in 0..m {
            if Some(mode) == skip {
                continue;
            }
            let mut coeff = 0.0;
            for i in 0..m {
                coeff += evecs[i * m + mode] * acceleration[i];
            }
            let weight = -coeff / norm;
            let lambda = evals[mode];
            for i in 0..m {
                amplitude[i] += evecs[i * m + mode] * weight / lambda;
            }
        }
        for i in 0..m {
            collective += amplitude[i] * mode_diag[i] * third[i] * dt;
        }
        collective *= -0.5;
    }
    Ok(quartic + sunset + tadpole + collective)
}

#[cfg(test)]
fn max_overlap(evecs: &[f64], n: usize, vector: &[f64]) -> Result<usize, SiError> {
    let mut norm = 0.0;
    for value in vector {
        norm += value * value;
    }
    norm = norm.sqrt();
    if !strictly_positive(norm) {
        return Err(SiError::runtime("the projected vector vanished"));
    }
    let mut best = 0.0_f64;
    let mut index = 0usize;
    for mode in 0..n {
        let mut dot = 0.0;
        for i in 0..n {
            dot += evecs[i * n + mode] * vector[i];
        }
        let overlap = dot.abs() / norm;
        if overlap > best {
            best = overlap;
            index = mode;
        }
    }
    Ok(index)
}

#[cfg(test)]
fn stevd(diagonal: &[f64], sub: &[f64]) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    let n = diagonal.len();
    if n == 0 || sub.len() + 1 != n {
        return Err(SiError::value("tridiagonal eigenproblem"));
    }
    let mut evals = diagonal.to_vec();
    let mut off = sub.to_vec();
    let mut vectors = vec![0.0; n * n];
    let mut work = [0.0];
    let mut iwork = [0i32];
    let mut info = 0i32;
    unsafe {
        lapack::dstevd(
            b'V',
            n as i32,
            &mut evals,
            &mut off,
            &mut vectors,
            n as i32,
            &mut work,
            -1,
            &mut iwork,
            -1,
            &mut info,
        );
    }
    let lwork = work[0] as i32;
    let liwork = iwork[0].max(1);
    evals = diagonal.to_vec();
    off = sub.to_vec();
    let mut work = vec![0.0; lwork.max(1) as usize];
    let mut iwork = vec![0i32; liwork as usize];
    info = 0;
    unsafe {
        lapack::dstevd(
            b'V',
            n as i32,
            &mut evals,
            &mut off,
            &mut vectors,
            n as i32,
            &mut work,
            lwork,
            &mut iwork,
            liwork,
            &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!("dstevd info {info}")));
    }
    let mut row_major = vec![0.0; n * n];
    for mode in 0..n {
        for row in 0..n {
            row_major[row * n + mode] = vectors[mode * n + row];
        }
    }
    Ok((evals, row_major))
}

#[cfg(test)]
fn quartic_derivatives(x: f64) -> (f64, f64, f64) {
    let curvature = 1.0 - 6.0 * x + 6.0 * x * x;
    let third = -6.0 + 12.0 * x;
    let fourth = 12.0;
    (curvature, third, fourth)
}

/// Quadrature estimate of thermal `ln κ` for `V = height sech²(x/width)`.
///
/// The upper energy limit is derived from the tail bound
/// `β exp(β height) ∫_{emax}^∞ T(E) exp(−β E) dE ≤ exp(−β (emax − height))`,
/// but the trapezoidal `/3` refinement rule is an estimate, not an enclosure.
pub fn eckart_quadrature_estimate_ln_kappa(
    beta: f64,
    mass: f64,
    width: f64,
    height: f64,
    tol: f64,
) -> Result<f64, SiError> {
    if !strictly_positive(beta)
        || !strictly_positive(mass)
        || !strictly_positive(width)
        || !strictly_positive(height)
        || !strictly_positive(tol)
    {
        return Err(SiError::value("eckart integral"));
    }
    let gamma = PI * eckart_barrier_group(mass, width, height)?.sqrt();
    let thermal_b = beta * height / gamma;
    if !strictly_greater(thermal_b, 1.0) {
        return Err(SiError::value("eckart integral below crossover"));
    }
    let log_t_top = eckart_log_transmission(height, mass, width, height)?;
    if !log_t_top.is_finite() {
        return Err(SiError::runtime("the Eckart barrier transmission vanished"));
    }
    let half_tol = 0.5 * tol;
    let log_tail_ratio = -rgsafemath_core::ln_certified(half_tol) - log_t_top;
    let mut emax = if log_tail_ratio > 0.0 {
        height + log_tail_ratio / beta
    } else {
        height
    };
    let mut panels = 16usize;
    let mut previous_log_integral: Option<f64> = None;
    loop {
        let saddle = 1.0 / thermal_b;
        let upper = (emax / height).sqrt();
        let log_integral = gauss_jacobi_quad::log_composite_trapezoid_by(
            &[(0.0, saddle), (saddle, upper)],
            panels,
            |y, log_spacing, log_weight| {
                let energy = height * y * y;
                let jacobian = 2.0 * height * y;
                if !strictly_positive(jacobian) {
                    return Ok::<Option<f64>, SiError>(None);
                }
                let log_transmission = eckart_log_transmission(energy, mass, width, height)?;
                Ok::<Option<f64>, SiError>(Some(
                    log_spacing
                        + log_weight
                        + rgsafemath_core::ln_certified(jacobian)
                        + log_transmission
                        - beta * energy,
                ))
            },
        )?
        .ok_or_else(|| SiError::runtime("the Eckart quadrature is empty"))?;
        if !log_integral.is_finite() {
            return Err(SiError::runtime("the Eckart rate vanished"));
        }
        let log_kappa = rgsafemath_core::ln_certified(beta) + beta * height + log_integral;
        if let Some(coarse) = previous_log_integral {
            let relative_step = rgsafemath_core::expm1_certified(coarse - log_integral).abs();
            let quad_err = relative_step / 3.0;
            if quad_err <= half_tol {
                let log_tail_bound = -beta * (emax - height) - log_kappa;
                if log_tail_bound <= rgsafemath_core::ln_certified(half_tol) {
                    return Ok(log_kappa);
                }
                emax = height + (-rgsafemath_core::ln_certified(half_tol) - log_kappa) / beta;
                previous_log_integral = None;
                continue;
            }
        }
        previous_log_integral = Some(log_integral);
        panels = panels
            .checked_mul(2)
            .ok_or_else(|| SiError::runtime("Eckart quadrature panels overflowed"))?;
    }
}

fn eckart_log_transmission(
    energy: f64,
    mass: f64,
    width: f64,
    height: f64,
) -> Result<f64, SiError> {
    if energy <= 0.0 {
        return Err(SiError::value("Eckart transmission energy"));
    }
    let wave = (2.0 * mass * energy).sqrt();
    let argument = PI * wave * width;
    let disc = 8.0 * mass * height * width * width;
    let barrier = if disc > 1.0 {
        let z = 0.5 * PI * (disc - 1.0).sqrt();
        log_cosh(z)
    } else {
        return Err(SiError::runtime(
            "the Eckart barrier is below the reflectionless point",
        ));
    };
    let log_ratio = 2.0 * barrier - 2.0 * log_sinh_positive(argument);
    Ok(-softplus(log_ratio))
}

/// Action and kinetic weight of the periodic Eckart instanton.
///
/// Subtracting the barrier action `β V0`, the exact orbit integrals are
/// `S = −γ(b−1)²/b` and `K = 2γ(b−1)/b`.
pub fn eckart_orbit(mass: f64, width: f64, height: f64, b: f64) -> Result<(f64, f64), SiError> {
    let gamma = PI * eckart_barrier_group(mass, width, height)?.sqrt();
    if !strictly_positive(gamma) || !strictly_greater(b, 1.0) {
        return Err(SiError::runtime(
            "the periodic instanton is below the crossover",
        ));
    }
    let gap = b - 1.0;
    // The direct products are kept whenever they are finite, so a moderate
    // `b` is unchanged. `(b-1)^2 / b = b - 2 + 1/b` and
    // `(b-1)/b = 1 - 1/b` are the same values once `b^2` or `b * gamma`
    // leaves the finite range.
    let mut action = -gamma * gap * gap / b;
    let mut kinetic = 2.0 * gamma * gap / b;
    if !action.is_finite() {
        action = -gamma * ((b - 2.0) + (1.0 / b));
    }
    if !kinetic.is_finite() {
        kinetic = 2.0 * gamma * (1.0 - 1.0 / b);
    }
    if !action.is_finite() || !kinetic.is_finite() {
        return Err(SiError::runtime("the Eckart orbit action was not finite"));
    }
    Ok((action, kinetic))
}

struct MatsubaraCache {
    beads: usize,
    k_max: usize,
    sols: Vec<Vec<f64>>,
}

/// Numerical Wick-contraction estimate on a solved cosine orbit.
///
/// Multidimensional Green-function actions use preconditioned matrix-free
/// Krylov solves on the operator applied by `Pes::directional`. The reduced
/// one-dimensional static path instead contracts its complete circulant Green
/// function directly. Dynamical stationarity and the time-translation
/// identity use the orbit's cosine or chirped spectral derivatives. The
/// collocation residual is measured directly on every bead grid. A finite
/// defect is accepted only when it lies inside its pre-cancellation arithmetic
/// enclosure; that backward-error contribution is retained in the summed
/// stopping bar. Larger defects are refused.
/// Collective projection also requires the constrained-pseudoinverse
/// perturbation enclosure to close.
#[derive(Clone, Copy, Debug)]
pub struct Gamma2Estimate {
    pub value: f64,
    /// Heuristic Richardson difference plus propagated inner enclosures.
    ///
    /// Same-sign shrinking gaps and an exact plateau do not bound the omitted
    /// Matsubara tail. This field is a diagnostic. It is not a bar, and the
    /// public Wick entry points refuse to certify it.
    pub refinement_step: f64,
    /// Richardson-propagated stationarity backward-error contribution.
    pub stationarity_error: f64,
    pub hvps: u64,
    pub jets: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct Gamma2System<'a> {
    pub masses: &'a [f64],
    pub reactant_seed: &'a [f64],
}

/// Linear and cumulant forms of one perturbative rate correction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CumulantCorrection {
    pub expansion_parameter: f64,
    pub first_order_factor: f64,
    pub first_order_log: f64,
    pub resummed_factor: f64,
    pub resummed_log: f64,
}

/// Form the first-order and first-cumulant corrections from `Gamma_1`.
///
/// The real logarithmic expansion is accepted only inside `|hbar Gamma_1| < 1`.
pub fn cumulant_resummed_first_order(
    gamma_1: f64,
    hbar: f64,
) -> Result<CumulantCorrection, SiError> {
    if !strictly_positive(hbar) || !gamma_1.is_finite() {
        return Err(SiError::value(
            "the cumulant correction needs finite Gamma_1 and positive hbar",
        ));
    }
    let expansion_parameter = hbar * gamma_1;
    if !expansion_parameter.is_finite() || expansion_parameter.abs() >= 1.0 {
        return Err(SiError::gamma2(Gamma2Refusal::ExpansionParameter {
            value: expansion_parameter,
        }));
    }
    let first_order_factor = 1.0 + expansion_parameter;
    Ok(CumulantCorrection {
        expansion_parameter,
        first_order_factor,
        first_order_log: rgsafemath_core::ln1p_certified(expansion_parameter),
        resummed_factor: rgsafemath_core::exp_certified(expansion_parameter),
        resummed_log: expansion_parameter,
    })
}

/// Form the corrections from a converged spectral Wick estimate.
pub fn cumulant_resummed_estimate(
    estimate: Gamma2Estimate,
    hbar: f64,
) -> Result<CumulantCorrection, SiError> {
    if !estimate.value.is_finite()
        || !estimate.refinement_step.is_finite()
        || !estimate.stationarity_error.is_finite()
        || !strictly_positive(hbar)
    {
        return Err(SiError::value(
            "the cumulant correction needs a finite Gamma2 diagnostic and positive hbar",
        ));
    }
    // A certificate would add this logarithm to a rate. The Richardson step
    // does not dominate the omitted tail, so the request is refused for every
    // finite diagnostic.
    Err(SiError::gamma2(Gamma2Refusal::AsymptoticRate {
        stage: std::borrow::Cow::Borrowed("cumulant_input"),
    }))
}

fn refuse_certified_tail(
    result: Result<Gamma2Estimate, SiError>,
) -> Result<Gamma2Estimate, SiError> {
    match result {
        Ok(_) => Err(SiError::gamma2(Gamma2Refusal::AsymptoticRate {
            stage: std::borrow::Cow::Borrowed("bead_refinement"),
        })),
        Err(error) => Err(error),
    }
}

/// Certificate request for an observed bead series.
///
/// The samples may be a plateau or an oscillation whose Richardson gaps
/// shrink. Those observations are not a tail bound for a general `Pes`, so
/// the request is refused.
#[cfg(test)]
pub(crate) fn certified_observed_tail(values: &[f64]) -> Result<f64, SiError> {
    if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
        return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
            stage: std::borrow::Cow::Borrowed("bead_refinement"),
        }));
    }
    Err(SiError::gamma2(Gamma2Refusal::AsymptoticRate {
        stage: std::borrow::Cow::Borrowed("bead_refinement"),
    }))
}

pub fn orbit_wick_estimate<P: Pes + Send>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    system: Gamma2System<'_>,
    pes: &mut P,
) -> Result<Gamma2Estimate, SiError> {
    refuse_certified_tail(orbit_wick_mapped(
        coeff,
        k_count,
        beta,
        system,
        None,
        CoordinateSystem::Molecular,
        pes,
    ))
}

pub fn orbit_wick_reduced_estimate<P: Pes + Send>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    system: Gamma2System<'_>,
    pes: &mut P,
) -> Result<Gamma2Estimate, SiError> {
    refuse_certified_tail(orbit_wick_mapped(
        coeff,
        k_count,
        beta,
        system,
        None,
        CoordinateSystem::Reduced,
        pes,
    ))
}

/// Wick contraction on a chirped cold-solver orbit.
///
/// The physical-time bead path is evaluated through the rate's map before any
/// fluctuation product is formed. A plain map or an amplitude mode other than
/// [`AmplitudeMode::None`] is refused.
pub fn orbit_wick_chirped_estimate<P: Pes + Send>(
    rate: &ColdRate,
    beta: f64,
    system: Gamma2System<'_>,
    pes: &mut P,
) -> Result<Gamma2Estimate, SiError> {
    let map = chirped_cold_representation(rate)?;
    refuse_certified_tail(orbit_wick_mapped(
        &rate.coeff,
        rate.k_count,
        beta,
        system,
        Some(map),
        CoordinateSystem::Molecular,
        pes,
    ))
}

/// Wick contraction for an explicitly reduced-coordinate chirped orbit.
///
/// Unlike [`orbit_wick_chirped_estimate`], this entry point does not infer Cartesian
/// translation or rotation modes. The path must already exclude them.
pub fn orbit_wick_chirped_reduced_estimate<P: Pes + Send>(
    rate: &ColdRate,
    beta: f64,
    system: Gamma2System<'_>,
    pes: &mut P,
) -> Result<Gamma2Estimate, SiError> {
    let map = chirped_cold_representation(rate)?;
    refuse_certified_tail(orbit_wick_mapped(
        &rate.coeff,
        rate.k_count,
        beta,
        system,
        Some(map),
        CoordinateSystem::Reduced,
        pes,
    ))
}

fn chirped_cold_representation(rate: &ColdRate) -> Result<ChirpMap, SiError> {
    if rate.map != ColdMap::Chirp || rate.amplitude_mode != AmplitudeMode::None {
        return Err(SiError::RouteUnavailable {
            surface: std::borrow::Cow::Borrowed("cold Gamma2"),
            detail: std::borrow::Cow::Borrowed(
                "the chirped Wick route requires a Chirp/None cold representation",
            ),
        });
    }
    ChirpMap::new(rate.theta_star, rate.sigma)
}

#[derive(Clone, Copy)]
enum CoordinateSystem {
    Molecular,
    Reduced,
}

fn first_order_richardson(
    coarse: TwoFloat,
    coarse_inner: f64,
    coarse_stationarity: f64,
    fine: TwoFloat,
    fine_inner: f64,
    fine_stationarity: f64,
) -> Result<(f64, f64, f64), SiError> {
    if !coarse_inner.is_finite()
        || !coarse_stationarity.is_finite()
        || !fine_inner.is_finite()
        || !fine_stationarity.is_finite()
    {
        return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
            stage: std::borrow::Cow::Borrowed("bead_refinement"),
        }));
    }
    let step = precise_value(fine - coarse).abs();
    if !step.is_finite() {
        return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
            stage: std::borrow::Cow::Borrowed("bead_refinement"),
        }));
    }
    // A sharp Matsubara cutoff omits sum_{k>B/2} O(k^-2) = O(B^-1).
    // Doubling B therefore removes the leading term with 2*fine - coarse.
    let extrapolated = precise_value(TwoFloat::from(2.0) * fine - coarse);
    if !extrapolated.is_finite() {
        return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
            stage: std::borrow::Cow::Borrowed("bead_extrapolation"),
        }));
    }
    let propagated_inner = add_up(mul_up(2.0, fine_inner), coarse_inner);
    let refinement_step = add_up(step, propagated_inner);
    let stationarity_error = add_up(mul_up(2.0, fine_stationarity), coarse_stationarity);
    if !refinement_step.is_finite() || !stationarity_error.is_finite() {
        return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
            stage: std::borrow::Cow::Borrowed("bead_refinement"),
        }));
    }
    Ok((extrapolated, refinement_step, stationarity_error))
}

fn orbit_wick_mapped<P: Pes + Send>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    system: Gamma2System<'_>,
    map: Option<ChirpMap>,
    coordinate_system: CoordinateSystem,
    pes: &mut P,
) -> Result<Gamma2Estimate, SiError> {
    let masses = system.masses;
    let reactant_seed = system.reactant_seed;
    let d = masses.len();
    if k_count < 2
        || coeff.len() != k_count * d
        || reactant_seed.len() != d
        || !strictly_positive(beta)
    {
        return Err(SiError::value("orbit wick"));
    }
    let need = k_count
        .checked_mul(2)
        .ok_or_else(|| SiError::runtime("orbit bead count overflowed"))?
        .max(4);
    let mut beads = 4usize;
    while beads < need {
        beads = beads
            .checked_mul(2)
            .ok_or_else(|| SiError::runtime("orbit bead count overflowed"))?;
    }
    let mut previous: Option<(TwoFloat, f64, f64)> = None;
    let mut previous_step: Option<f64> = None;
    let mut prev_inst: Option<MatsubaraCache> = None;
    let mut prev_vac: Option<MatsubaraCache> = None;
    let mut hvps = 0u64;
    let mut jets = 0u64;
    loop {
        let grid = WickGrid {
            coeff,
            k_count,
            beta,
            masses,
            reactant_seed,
            beads,
            map,
            coordinate_system,
        };
        let (gamma, inner_estimate, stationarity_error, used_h, used_j, next_inst, next_vac) =
            gamma_on_beads(&grid, pes, prev_inst.as_ref(), prev_vac.as_ref())?;
        prev_inst = Some(next_inst);
        prev_vac = Some(next_vac);
        hvps = hvps
            .checked_add(used_h)
            .ok_or_else(|| SiError::runtime("orbit wick HVP count wrapped"))?;
        jets = jets
            .checked_add(used_j)
            .ok_or_else(|| SiError::runtime("orbit wick jet count wrapped"))?;
        if let Some((prev, previous_inner_estimate, previous_stationarity_error)) = previous {
            let step = precise_value(gamma - prev).abs();
            let (extrap, refinement_step, propagated_stationarity) = first_order_richardson(
                prev,
                previous_inner_estimate,
                previous_stationarity_error,
                gamma,
                inner_estimate,
                stationarity_error,
            )?;
            if refinement_step <= GAMMA2_LN_KAPPA_TARGET {
                // Diagnostic for the caller inside this module. The public
                // entry points pass this `Ok` through `refuse_certified_tail`:
                // the step is not a modewise tail bound.
                return Ok(Gamma2Estimate {
                    value: extrap,
                    refinement_step,
                    stationarity_error: propagated_stationarity,
                    hvps,
                    jets,
                });
            }
            if !inner_estimate.is_finite()
                || !stationarity_error.is_finite()
                || inner_estimate >= previous_inner_estimate
                || previous_step.is_some_and(|old| step >= old)
            {
                return Err(SiError::gamma2(Gamma2Refusal::NonConverged {
                    stage: std::borrow::Cow::Borrowed("bead_refinement"),
                    error: refinement_step,
                    tolerance: GAMMA2_LN_KAPPA_TARGET,
                }));
            }
            previous_step = Some(step);
        }
        previous = Some((gamma, inner_estimate, stationarity_error));
        beads = beads
            .checked_mul(2)
            .ok_or_else(|| SiError::runtime("orbit bead count overflowed"))?;
    }
}

struct WickGrid<'a> {
    coeff: &'a [f64],
    k_count: usize,
    beta: f64,
    masses: &'a [f64],
    reactant_seed: &'a [f64],
    beads: usize,
    map: Option<ChirpMap>,
    coordinate_system: CoordinateSystem,
}

type BeadGamma = (TwoFloat, f64, f64, u64, u64, MatsubaraCache, MatsubaraCache);

fn gamma_on_beads<P: Pes + Send>(
    grid: &WickGrid<'_>,
    pes: &mut P,
    prev_inst: Option<&MatsubaraCache>,
    prev_vac: Option<&MatsubaraCache>,
) -> Result<BeadGamma, SiError> {
    let WickGrid {
        coeff,
        k_count,
        beta,
        masses,
        reactant_seed,
        beads,
        map,
        coordinate_system,
    } = grid;
    let k_count = *k_count;
    let beta = *beta;
    let beads = *beads;
    let map = *map;
    let coordinate_system = *coordinate_system;
    let d = masses.len();
    if beads < 4 {
        return Err(SiError::value("orbit beads"));
    }
    let dt = beta / beads as f64;
    let tau: Vec<f64> = (0..beads).map(|i| i as f64 * dt).collect();
    let path = if let Some(map) = map {
        let phi: Vec<f64> = tau
            .iter()
            .map(|time| {
                let theta = 2.0 * PI * time / beta;
                map.forward(if theta <= PI { theta } else { 2.0 * PI - theta })
            })
            .collect::<Result<_, _>>()?;
        cosine_at(coeff, k_count, d, &phi)
    } else {
        cosine_path(coeff, k_count, d, beta, &tau)
    };
    let (velocity, acceleration, velocity_error, acceleration_error) =
        orbit_motion(&path, beads, d, dt)?;
    let mut hvps = 0u64;
    let mut jets = 0u64;
    let motion = if coeff[d..].iter().all(|component| *component == 0.0) {
        None
    } else {
        Some((
            velocity.as_slice(),
            acceleration.as_slice(),
            velocity_error,
            acceleration_error,
        ))
    };
    let action_stationarity_error = require_stationary_action(&path, beads, masses, dt, pes)?;
    let inst_tail = KernelInput {
        path: &path,
        beads,
        masses,
        dt,
        motion,
        coordinate_system,
    };
    let inst_certificate = certify_deterministic_tail(&inst_tail, pes, &mut hvps)?;
    // The Cartesian search target is the arithmetic resolution of the force
    // batch at the supplied seed, not a rate-error tolerance.
    let seed_state = pes.evaluate(reactant_seed, 1, d, 1);
    let seed_gradient = seed_state.gradient.ok_or_else(|| {
        SiError::gamma2(Gamma2Refusal::MissingDirectionalDerivatives { order: 1 })
    })?;
    if seed_gradient.len() != d {
        return Err(SiError::gamma2(
            Gamma2Refusal::MissingDirectionalDerivatives { order: 1 },
        ));
    }
    if seed_gradient.iter().any(|value| !value.is_finite()) {
        return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
            stage: std::borrow::Cow::Borrowed("reactant_seed_gradient"),
        }));
    }
    let seed_scale = seed_gradient
        .iter()
        .fold(0.0_f64, |sum, value| add_up(sum, value.abs()));
    let minimum_tolerance = mul_up(
        rounding_gamma(
            d.checked_mul(4)
                .ok_or_else(|| SiError::runtime("reactant operation count wrapped"))?,
        )?,
        seed_scale,
    );
    let minimum = crate::cartesian::canonical_minimum(pes, reactant_seed, minimum_tolerance)?;
    if !minimum.grad_norm.is_finite()
        || !minimum_tolerance.is_finite()
        || minimum.grad_norm > minimum_tolerance
    {
        return Err(SiError::gamma2(Gamma2Refusal::ReactantOptimization {
            gradient: minimum.grad_norm,
            tolerance: minimum_tolerance,
        }));
    }
    let reactant_stationarity_error = add_up(minimum.grad_norm, minimum_tolerance);
    let stationarity_error = add_up(action_stationarity_error, reactant_stationarity_error);
    let reactant = minimum.coords.to_vec();
    let mut held = vec![0.0; beads * d];
    for bead in 0..beads {
        held[bead * d..(bead + 1) * d].copy_from_slice(&reactant);
    }
    let vac_tail = KernelInput {
        path: &held,
        beads,
        masses,
        dt,
        motion: None,
        coordinate_system,
    };
    let vac_certificate = certify_deterministic_tail(&vac_tail, pes, &mut hvps)?;
    match vac_certificate.positive_lower {
        Some(_) => {}
        None => {
            return Err(SiError::gamma2(Gamma2Refusal::ReactantNotMinimum {
                curvature_upper: vac_certificate.low_gap,
            }))
        }
    }
    let vac_input = DiagramInput {
        path: &held,
        beads,
        masses,
        dt,
        motion: None,
        coordinate_system,
        tail: vac_certificate,
    };
    let vac_prep = prepare_path_diagrams(&vac_input, pes, &mut hvps, &mut jets, prev_vac)?;
    let inst_input = DiagramInput {
        path: &path,
        beads,
        masses,
        dt,
        motion,
        coordinate_system,
        tail: inst_certificate,
    };
    let inst_prep = prepare_path_diagrams(&inst_input, pes, &mut hvps, &mut jets, prev_inst)?;
    let vacuum = vac_prep.det_total;
    let instanton = inst_prep.det_total;
    let vacuum_refinement_estimate = vac_prep.refinement_estimate;
    let instanton_refinement_estimate = inst_prep.refinement_estimate;
    let gamma = instanton - vacuum;
    let diagram_refinement = add_up(instanton_refinement_estimate, vacuum_refinement_estimate);
    let refinement_estimate = add_up(diagram_refinement, stationarity_error);
    if !gamma.hi().is_finite() || !gamma.lo().is_finite() {
        return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
            stage: std::borrow::Cow::Borrowed("wick_contraction"),
        }));
    }
    Ok((
        gamma,
        refinement_estimate,
        stationarity_error,
        hvps,
        jets,
        inst_prep.cache,
        vac_prep.cache,
    ))
}

fn require_stationary_action<P: Pes>(
    path: &[f64],
    beads: usize,
    masses: &[f64],
    dt: f64,
    pes: &mut P,
) -> Result<f64, SiError> {
    let d = masses.len();
    let state = pes.evaluate(path, beads, d, 1);
    let Some(gradient) = state.gradient else {
        return Err(SiError::gamma2(
            Gamma2Refusal::MissingDirectionalDerivatives { order: 1 },
        ));
    };
    if gradient.len() != path.len() {
        return Err(SiError::gamma2(
            Gamma2Refusal::MissingDirectionalDerivatives { order: 1 },
        ));
    }
    let mut residual_sq = 0.0;
    let mut scale = 0.0;
    let kinetic_action = kinetic_apply(path, beads, masses, dt)?;
    for bead in 0..beads {
        for axis in 0..d {
            let index = bead * d + axis;
            let potential = dt * gradient[index];
            let kinetic = kinetic_action[index];
            let component = potential + kinetic;
            residual_sq = add_up(residual_sq, mul_up(component, component));
            scale = add_up(scale, add_up(potential.abs(), kinetic.abs()));
        }
    }
    let residual = sqrt_up(residual_sq);
    let operations = path
        .len()
        .checked_mul(8)
        .ok_or_else(|| SiError::runtime("stationarity operation count wrapped"))?;
    let rounding = mul_up(rounding_gamma(operations)?, scale);
    if !residual.is_finite() || !rounding.is_finite() {
        return Err(SiError::gamma2(Gamma2Refusal::NonstationaryAction {
            residual,
            allowance: rounding,
        }));
    }
    if residual <= rounding {
        Ok(add_up(residual, rounding))
    } else {
        Err(SiError::gamma2(Gamma2Refusal::NonstationaryAction {
            residual,
            allowance: rounding,
        }))
    }
}

fn orbit_motion(
    path: &[f64],
    beads: usize,
    d: usize,
    dt: f64,
) -> Result<(Vec<f64>, Vec<f64>, f64, f64), SiError> {
    if path.len() != beads * d || !beads.is_power_of_two() || !strictly_positive(dt) {
        return Err(SiError::value("orbit motion"));
    }
    let beta = dt * beads as f64;
    let omega = 2.0 * PI / beta;
    let mut velocity = vec![0.0; path.len()];
    let mut acceleration = vec![0.0; path.len()];
    let mut velocity_error_sq = 0.0_f64;
    let mut acceleration_error_sq = 0.0_f64;
    let motion_rounding = rounding_gamma_dd(
        beads
            .checked_mul(8)
            .and_then(|count| count.checked_add(12))
            .ok_or_else(|| SiError::runtime("orbit motion operation count wrapped"))?,
    )?;
    let mut re = vec![0.0; beads];
    let mut im = vec![0.0; beads];
    for axis in 0..d {
        for bead in 0..beads {
            re[bead] = path[bead * d + axis];
            im[bead] = 0.0;
        }
        crate::fft::fft_forward_reim(&mut re, &mut im)?;
        let mut first_re = re.clone();
        let mut first_im = im.clone();
        let mut second_re = re.clone();
        let mut second_im = im.clone();
        let mut first_scale = 0.0_f64;
        let mut second_scale = 0.0_f64;
        for mode in 0..beads {
            let signed = if mode <= beads / 2 {
                mode as f64
            } else {
                -((beads - mode) as f64)
            };
            let frequency = omega * signed;
            first_re[mode] = -frequency * im[mode];
            first_im[mode] = frequency * re[mode];
            second_re[mode] = -frequency * frequency * re[mode];
            second_im[mode] = -frequency * frequency * im[mode];
            first_scale = add_up(
                first_scale,
                mul_up(frequency.abs(), add_up(re[mode].abs(), im[mode].abs())),
            );
            second_scale = add_up(
                second_scale,
                mul_up(
                    frequency * frequency,
                    add_up(re[mode].abs(), im[mode].abs()),
                ),
            );
        }
        crate::fft::fft_inverse_reim(&mut first_re, &mut first_im)?;
        crate::fft::fft_inverse_reim(&mut second_re, &mut second_im)?;
        for bead in 0..beads {
            let index = bead * d + axis;
            velocity[index] = first_re[bead];
            acceleration[index] = second_re[bead];
            let velocity_bar = add_up(
                mul_up(motion_rounding, first_scale / beads as f64),
                mul_up(f64::EPSILON, velocity[index].abs()),
            );
            let acceleration_bar = add_up(
                mul_up(motion_rounding, second_scale / beads as f64),
                mul_up(f64::EPSILON, acceleration[index].abs()),
            );
            velocity_error_sq = add_up(velocity_error_sq, mul_up(velocity_bar, velocity_bar));
            acceleration_error_sq = add_up(
                acceleration_error_sq,
                mul_up(acceleration_bar, acceleration_bar),
            );
        }
    }
    Ok((
        velocity,
        acceleration,
        sqrt_up(velocity_error_sq),
        sqrt_up(acceleration_error_sq),
    ))
}

#[derive(Clone, Copy)]
enum TailBlock {
    Complete,
    Truncated {
        high_lower: f64,
        coupling_upper: f64,
    },
}

#[derive(Clone, Copy)]
struct TailCertificate {
    inverse_norm: f64,
    operator_norm_upper: f64,
    low_gap: f64,
    positive_lower: Option<f64>,
    gram_error: f64,
    k_max: usize,
    block: TailBlock,
}

fn tail_block_omission_bound(tail: TailCertificate) -> Result<f64, SiError> {
    if !strictly_positive(tail.low_gap)
        || !strictly_positive(tail.inverse_norm)
        || tail.gram_error < 0.0
        || tail.gram_error >= 1.0
    {
        return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
            stage: std::borrow::Cow::Borrowed("tail_block_inverse"),
        }));
    }
    match tail.block {
        TailBlock::Complete => Ok(0.0),
        TailBlock::Truncated {
            high_lower,
            coupling_upper,
        } => {
            if !strictly_positive(high_lower) || coupling_upper < 0.0 {
                return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
                    stage: std::borrow::Cow::Borrowed("tail_block_inverse"),
                }));
            }
            let ratio = div_up(coupling_upper, high_lower);
            let cross = mul_up(2.0, mul_up(ratio, tail.inverse_norm));
            let high = add_up(
                div_up(1.0, high_lower),
                mul_up(mul_up(ratio, ratio), tail.inverse_norm),
            );
            Ok(add_up(cross, high))
        }
    }
}

fn constrained_pseudoinverse_error(
    gram_error: f64,
    collective_residual: f64,
    inverse_norm: f64,
    operator_norm_upper: f64,
) -> Result<f64, SiError> {
    if gram_error == 0.0 && collective_residual == 0.0 {
        return Ok(0.0);
    }
    if !(0.0..1.0).contains(&gram_error)
        || !collective_residual.is_finite()
        || collective_residual < 0.0
        || !strictly_positive(inverse_norm)
        || !inverse_norm.is_finite()
        || !strictly_positive(operator_norm_upper)
        || !operator_norm_upper.is_finite()
    {
        return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
            stage: std::borrow::Cow::Borrowed("collective_pseudoinverse"),
        }));
    }
    let basis_projector_error = mul_up(
        add_up(1.0, gram_error),
        div_up(gram_error, sub_down(1.0, gram_error)),
    );
    // Davis--Kahan for the approximate collective subspace, with the
    // separation bounded below by 1/inverse_norm - ||L Z||. The factor two
    // converts the enclosed principal-angle sine into a projector bound.
    let residual_product = mul_up(inverse_norm, collective_residual);
    let angle_denominator = sub_down(1.0, residual_product);
    if !strictly_positive(angle_denominator) {
        return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
            stage: std::borrow::Cow::Borrowed("collective_davis_kahan"),
        }));
    }
    let collective_projector_error = mul_up(2.0, div_up(residual_product, angle_denominator));
    let projector_error = add_up(basis_projector_error, collective_projector_error);
    let primed_perturbation = mul_up(
        projector_error,
        add_up(mul_up(2.0, operator_norm_upper), 1.0),
    );
    let inverse_product = mul_up(inverse_norm, primed_perturbation);
    let denominator = sub_down(1.0, inverse_product);
    if !strictly_positive(denominator) {
        return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
            stage: std::borrow::Cow::Borrowed("collective_pseudoinverse"),
        }));
    }
    let true_inverse = div_up(inverse_norm, denominator);
    let resolvent = div_up(
        mul_up(mul_up(inverse_norm, inverse_norm), primed_perturbation),
        denominator,
    );
    let operator_error = add_up(
        mul_up(mul_up(2.0, projector_error), true_inverse),
        resolvent,
    );
    Ok(operator_error)
}

struct KernelInput<'a> {
    path: &'a [f64],
    beads: usize,
    masses: &'a [f64],
    dt: f64,
    motion: Option<(&'a [f64], &'a [f64], f64, f64)>,
    coordinate_system: CoordinateSystem,
}

#[derive(Debug)]
struct KernelBasis {
    vectors: Vec<Vec<f64>>,
    gram_error: f64,
    collective_residual: f64,
}

fn certify_deterministic_tail<P: Pes>(
    input: &KernelInput<'_>,
    pes: &mut P,
    hvps: &mut u64,
) -> Result<TailCertificate, SiError> {
    certify_deterministic_tail_from(input, 0, pes, hvps)
}

fn certify_deterministic_tail_from<P: Pes>(
    input: &KernelInput<'_>,
    initial_k_max: usize,
    pes: &mut P,
    hvps: &mut u64,
) -> Result<TailCertificate, SiError> {
    let KernelInput {
        path,
        beads,
        masses,
        dt,
        ..
    } = input;
    let beads = *beads;
    let dt = *dt;
    let ambient = path.len();
    let kernel = build_kernel(input, pes, hvps)?;
    let potential_bound = potential_frobenius_bound(path, beads, masses.len(), dt, pes, hvps)?;
    let operator = TailOperator {
        path,
        beads,
        masses,
        dt,
        kernel: &kernel.vectors,
    };
    let mut mass_iter = masses.iter().copied();
    let mut min_mass = mass_iter
        .next()
        .ok_or_else(|| SiError::value("gamma2 masses"))?;
    let mut max_mass = min_mass;
    for mass in mass_iter {
        min_mass = min_mass.min(mass);
        max_mass = max_mass.max(mass);
    }
    if !min_mass.is_finite() || min_mass <= 0.0 {
        return Err(SiError::value("gamma2 masses"));
    }
    let operator_norm_upper = add_up(div_up(mul_up(PI * PI, max_mass), dt), potential_bound);
    let mut k_max = initial_k_max;
    loop {
        let modes = fourier_modes(beads, k_max);
        let mut low_basis = Vec::with_capacity(modes.len() * masses.len());
        for mode in &modes {
            for axis in 0..masses.len() {
                let mut vector = vec![0.0; ambient];
                for bead in 0..beads {
                    vector[bead * masses.len() + axis] = mode[bead];
                }
                dgks_reorthogonalize(&mut vector, &low_basis, &kernel.vectors)?;
                let norm = dot_vec(&vector, &vector).sqrt();
                let rounding = rounding_gamma(
                    2usize
                        .checked_mul(ambient)
                        .and_then(|value| {
                            value.checked_mul(low_basis.len() + kernel.vectors.len() + 1)
                        })
                        .ok_or_else(|| SiError::runtime("gamma2 operation count wrapped"))?,
                )? * vectors_scale(&low_basis, &vector)
                    .max(vectors_scale(&kernel.vectors, &vector));
                if norm > rounding {
                    for component in &mut vector {
                        *component /= norm;
                    }
                    low_basis.push(vector);
                }
            }
        }
        let ritz_basis = low_basis;
        let rank = ritz_basis.len();
        let basis_enclosure = enclose_basis_gram(&ritz_basis, ambient, "ritz_basis_gram")?;
        let mut images = Vec::with_capacity(rank);
        let mut image_bars = Vec::with_capacity(rank);
        for vector in &ritz_basis {
            let (image, bar) = bounded_primed_matvec(&operator, vector, pes, hvps)?;
            images.push(image);
            image_bars.push(bar);
        }
        let mut ritz = vec![0.0; rank * rank];
        let mut ritz_error_sq = 0.0_f64;
        for row in 0..rank {
            for column in row..rank {
                let (left, left_rounding) = bounded_dot(&ritz_basis[row], &images[column])?;
                let (right, right_rounding) = bounded_dot(&ritz_basis[column], &images[row])?;
                let value = 0.5 * (left + right);
                let image_error = image_bars[column] * basis_enclosure.norm_upper
                    + image_bars[row] * basis_enclosure.norm_upper;
                let entry_error = add_up(0.5 * (left_rounding + right_rounding), 0.5 * image_error);
                ritz[row * rank + column] = value;
                ritz[column * rank + row] = value;
                ritz_error_sq = add_up(ritz_error_sq, mul_up(entry_error, entry_error));
                if row != column {
                    ritz_error_sq = add_up(ritz_error_sq, mul_up(entry_error, entry_error));
                }
            }
        }
        let ritz_enclosure = bounded_symmetric_spectrum(&ritz, rank)?;
        let ritz_gap = ritz_enclosure.gap;
        let ritz_assembly_error = sqrt_up(ritz_error_sq);

        let mut residual_matrix = vec![0.0; ambient * rank];
        for column in 0..rank {
            let mut residual = images[column].clone();
            for row in 0..rank {
                let coefficient = ritz[row * rank + column];
                for (slot, component) in residual.iter_mut().zip(&ritz_basis[row]) {
                    *slot -= coefficient * component;
                }
            }
            for (row, value) in residual.into_iter().enumerate() {
                residual_matrix[row * rank + column] = value;
            }
        }
        let residual_sq = residual_matrix
            .iter()
            .fold(TwoFloat::from(0.0), |sum, value| {
                let precise = TwoFloat::from(*value);
                sum + precise * precise
            });
        let residual_norm = sqrt_up(add_up(residual_sq.hi().abs(), residual_sq.lo().abs()));
        let image_error = image_bars.iter().fold(TwoFloat::from(0.0), |sum, value| {
            let precise = TwoFloat::from(*value);
            sum + precise * precise
        });
        let image_error = sqrt_up(add_up(image_error.hi().abs(), image_error.lo().abs()));
        let projection_rounding = rounding_gamma(
            ambient
                .checked_mul(rank)
                .and_then(|value| value.checked_mul(rank + 1))
                .ok_or_else(|| SiError::runtime("gamma2 projection count wrapped"))?,
        )? * images
            .iter()
            .flat_map(|image| image.iter())
            .fold(0.0_f64, |scale, value| scale.max(value.abs()));
        let ritz_norm = sqrt_up(
            ritz.iter()
                .fold(0.0_f64, |sum, value| add_up(sum, mul_up(*value, *value))),
        );
        let gram_projection_error = mul_up(
            mul_up(
                basis_enclosure.norm_upper,
                div_up(
                    basis_enclosure.gram_error,
                    sub_down(1.0, basis_enclosure.gram_error),
                ),
            ),
            add_up(ritz_norm, ritz_assembly_error),
        );
        let residual_upper = add_up(
            add_up(residual_norm, image_error),
            add_up(projection_rounding, gram_projection_error),
        );
        let ritz_error = add_up(ritz_assembly_error, image_error);
        let low_gap = div_down(
            sub_down(ritz_gap, ritz_error),
            add_up(1.0, basis_enclosure.gram_error),
        );

        if rank + kernel.vectors.len() == ambient {
            if low_gap <= 0.0 {
                return Err(SiError::gamma2(Gamma2Refusal::CompleteRitzGap {
                    rank,
                    products: *hvps,
                    gap: ritz_gap,
                    uncertainty: ritz_error,
                }));
            }
            return Ok(TailCertificate {
                inverse_norm: div_up(1.0, low_gap),
                operator_norm_upper,
                low_gap,
                positive_lower: Some(div_down(
                    sub_down(ritz_enclosure.minimum, ritz_error),
                    add_up(1.0, basis_enclosure.gram_error),
                ))
                .filter(|lower| *lower > 0.0),
                gram_error: basis_enclosure.gram_error,
                k_max,
                block: TailBlock::Complete,
            });
        }

        let first_omitted = k_max + 1;
        let frequency_lower = div_down(mul_down(2.0 * PI, first_omitted as f64), beads as f64);
        let kinetic_lower = mul_down(
            div_down(min_mass, dt),
            mul_down(frequency_lower, frequency_lower),
        );
        let high_lower = sub_down(kinetic_lower, potential_bound);
        if high_lower > 0.0 {
            if let Some(bounded_gap) = schur_temple_gap(low_gap, high_lower, residual_upper)? {
                let factor = add_up(1.0, div_up(residual_upper, high_lower));
                let inverse_norm = add_up(
                    div_up(mul_up(factor, factor), bounded_gap),
                    div_up(1.0, high_lower),
                );
                if !inverse_norm.is_finite() {
                    return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
                        stage: std::borrow::Cow::Borrowed("inverse_norm"),
                    }));
                }
                return Ok(TailCertificate {
                    inverse_norm,
                    operator_norm_upper,
                    low_gap,
                    positive_lower: schur_temple_gap(
                        div_down(
                            sub_down(ritz_enclosure.minimum, ritz_error),
                            add_up(1.0, basis_enclosure.gram_error),
                        ),
                        high_lower,
                        residual_upper,
                    )?,
                    gram_error: basis_enclosure.gram_error,
                    k_max,
                    block: TailBlock::Truncated {
                        high_lower,
                        coupling_upper: residual_upper,
                    },
                });
            }
        }

        let half = beads / 2;
        k_max = if k_max == 0 {
            1
        } else if k_max < half {
            let next = k_max
                .checked_mul(2)
                .ok_or_else(|| SiError::runtime("gamma2 Ritz rank wrapped"))?;
            next.min(half)
        } else {
            return Err(SiError::gamma2(Gamma2Refusal::SpectralTail {
                rank,
                ambient,
                products: *hvps,
                gap: low_gap,
                residual: residual_upper,
                complement_lower: high_lower,
            }));
        };
    }
}

struct BasisEnclosure {
    gram_error: f64,
    norm_upper: f64,
}

fn bounded_dot(left: &[f64], right: &[f64]) -> Result<(f64, f64), SiError> {
    if left.len() != right.len() {
        return Err(SiError::value("bounded dot dimensions"));
    }
    let mut sum = TwoFloat::from(0.0);
    let mut absolute = 0.0_f64;
    for (a, b) in left.iter().zip(right) {
        sum += TwoFloat::from(*a) * TwoFloat::from(*b);
        absolute = add_up(absolute, mul_up(a.abs(), b.abs()));
    }
    let value = sum.hi() + sum.lo();
    let operations = left
        .len()
        .checked_mul(2)
        .ok_or_else(|| SiError::runtime("bounded dot operation count wrapped"))?;
    let dd_error = mul_up(rounding_gamma_dd(operations)?, absolute);
    let conversion = mul_up(f64::EPSILON, value.abs());
    Ok((value, add_up(dd_error, conversion)))
}

fn enclose_basis_gram(
    basis: &[Vec<f64>],
    ambient: usize,
    stage: &'static str,
) -> Result<BasisEnclosure, SiError> {
    let mut error_sq = 0.0_f64;
    for row in 0..basis.len() {
        if basis[row].len() != ambient {
            return Err(SiError::value("Ritz basis dimensions"));
        }
        for column in 0..basis.len() {
            let (overlap, rounding) = bounded_dot(&basis[row], &basis[column])?;
            let target = if row == column { 1.0 } else { 0.0 };
            let entry = add_up((overlap - target).abs(), rounding);
            error_sq = add_up(error_sq, mul_up(entry, entry));
        }
    }
    let gram_error = sqrt_up(error_sq);
    if !gram_error.is_finite() || gram_error >= 1.0 {
        return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
            stage: stage.into(),
        }));
    }
    Ok(BasisEnclosure {
        gram_error,
        norm_upper: sqrt_up(1.0 + gram_error),
    })
}

fn schur_temple_gap(
    low_gap: f64,
    high_lower: f64,
    coupling_upper: f64,
) -> Result<Option<f64>, SiError> {
    if !low_gap.is_finite() || !high_lower.is_finite() || !coupling_upper.is_finite() {
        return Err(SiError::value("Gamma2 Schur bounds"));
    }
    if low_gap <= 0.0 || high_lower <= 0.0 || coupling_upper < 0.0 {
        return Ok(None);
    }
    let determinant_lower = sub_down(
        mul_down(low_gap, high_lower),
        mul_up(coupling_upper, coupling_upper),
    );
    if determinant_lower <= 0.0 {
        return Ok(None);
    }
    let difference = (high_lower - low_gap).abs().next_up();
    let doubled_coupling = mul_up(2.0, coupling_upper);
    let discriminant_upper = sqrt_up(add_up(
        mul_up(difference, difference),
        mul_up(doubled_coupling, doubled_coupling),
    ));
    let denominator_upper = add_up(add_up(low_gap, high_lower), discriminant_upper);
    if !denominator_upper.is_finite() || denominator_upper <= 0.0 {
        return Ok(None);
    }
    let candidate_lower = div_down(mul_down(2.0, determinant_lower), denominator_upper);
    if candidate_lower <= 0.0 {
        return Ok(None);
    }
    Ok(Some(candidate_lower))
}

fn precise_value(value: TwoFloat) -> f64 {
    value.hi() + value.lo()
}

struct SymmetricSpectrumEnclosure {
    gap: f64,
    minimum: f64,
}

fn bounded_symmetric_spectrum(
    matrix: &[f64],
    n: usize,
) -> Result<SymmetricSpectrumEnclosure, SiError> {
    if n == 0 || matrix.len() != n * n {
        return Err(SiError::value("symmetric gap matrix"));
    }
    let (eigenvalues, eigenvectors) = linalg::eigh(matrix, n)?;
    let approximate_gap = eigenvalues
        .iter()
        .map(|value| value.abs())
        .min_by(f64::total_cmp)
        .ok_or_else(|| SiError::runtime("the Gamma2 Ritz spectrum is empty"))?;
    let approximate_minimum = eigenvalues
        .iter()
        .copied()
        .min_by(f64::total_cmp)
        .ok_or_else(|| SiError::runtime("the Gamma2 Ritz spectrum is empty"))?;
    let mut orthogonality_sq = TwoFloat::from(0.0);
    let mut residual_sq = TwoFloat::from(0.0);
    for left in 0..n {
        for right in 0..n {
            let mut overlap = TwoFloat::from(0.0);
            let mut image = TwoFloat::from(0.0);
            for inner in 0..n {
                overlap += TwoFloat::from(eigenvectors[inner * n + left])
                    * TwoFloat::from(eigenvectors[inner * n + right]);
                image += TwoFloat::from(matrix[left * n + inner])
                    * TwoFloat::from(eigenvectors[inner * n + right]);
            }
            if left == right {
                overlap -= TwoFloat::from(1.0);
            }
            let residual = image
                - TwoFloat::from(eigenvalues[right])
                    * TwoFloat::from(eigenvectors[left * n + right]);
            orthogonality_sq += overlap * overlap;
            residual_sq += residual * residual;
        }
    }
    let scale = matrix
        .iter()
        .fold(0.0_f64, |bound, value| bound.max(value.abs()));
    let operations = n
        .checked_mul(n)
        .and_then(|count| count.checked_mul(4 * n + 8))
        .ok_or_else(|| SiError::runtime("Gamma2 eigensystem operation count wrapped"))?;
    let gamma = rounding_gamma_dd(operations)?;
    let output_rounding = f64::EPSILON * n as f64;
    let orthogonality = add_up(
        sqrt_up(add_up(
            orthogonality_sq.hi().abs(),
            orthogonality_sq.lo().abs(),
        )),
        add_up(mul_up(gamma, n as f64), output_rounding),
    );
    let residual = add_up(
        sqrt_up(add_up(residual_sq.hi().abs(), residual_sq.lo().abs())),
        add_up(
            mul_up(mul_up(gamma, scale), n as f64),
            mul_up(output_rounding, scale),
        ),
    );
    if orthogonality >= 1.0 {
        return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
            stage: std::borrow::Cow::Borrowed("ritz_eigenvectors"),
        }));
    }
    let lower_q = sqrt_down(sub_down(1.0, orthogonality));
    let upper_q = sqrt_up(add_up(1.0, orthogonality));
    let gap = div_down(
        sub_down(mul_down(lower_q, approximate_gap), residual),
        upper_q,
    );
    if gap <= 0.0 {
        return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
            stage: std::borrow::Cow::Borrowed("ritz_gap"),
        }));
    }
    let minimum = div_down(
        sub_down(mul_down(lower_q, approximate_minimum), residual),
        upper_q,
    );
    Ok(SymmetricSpectrumEnclosure { gap, minimum })
}

fn rounding_gamma(operations: usize) -> Result<f64, SiError> {
    let product = operations as f64 * f64::EPSILON;
    if product >= 1.0 {
        return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
            stage: std::borrow::Cow::Borrowed("floating_point_rounding"),
        }));
    }
    Ok(product / (1.0 - product))
}

fn rounding_gamma_dd(operations: usize) -> Result<f64, SiError> {
    let unit = f64::EPSILON * f64::EPSILON;
    let product = operations as f64 * unit;
    if product >= 1.0 {
        return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
            stage: std::borrow::Cow::Borrowed("double_double_rounding"),
        }));
    }
    Ok(product / (1.0 - product))
}

fn dgks_reorthogonalize(
    vector: &mut [f64],
    basis: &[Vec<f64>],
    kernel: &[Vec<f64>],
) -> Result<(), SiError> {
    let scale = vectors_scale(basis, vector).max(vectors_scale(kernel, vector));
    loop {
        let before = dot_vec(vector, vector).sqrt();
        for previous in basis.iter().chain(kernel) {
            let overlap = dot_vec(previous, vector);
            for (component, along) in vector.iter_mut().zip(previous) {
                *component -= overlap * along;
            }
        }
        let after = dot_vec(vector, vector).sqrt();
        let operations = 2usize
            .checked_mul(vector.len())
            .and_then(|value| value.checked_mul(basis.len() + kernel.len() + 1))
            .ok_or_else(|| SiError::runtime("DGKS operation count wrapped"))?;
        let rounding = rounding_gamma(operations)? * scale;
        if after >= before / 2.0_f64.sqrt() || after <= rounding {
            return Ok(());
        }
    }
}

fn potential_frobenius_bound<P: Pes>(
    path: &[f64],
    beads: usize,
    d: usize,
    dt: f64,
    pes: &mut P,
    hvps: &mut u64,
) -> Result<f64, SiError> {
    let mut bead_norm_sq = vec![TwoFloat::from(0.0); beads];
    let mut oracle_bar = 0.0_f64;
    for axis in 0..d {
        let mut direction = vec![0.0; path.len()];
        for bead in 0..beads {
            direction[bead * d + axis] = 1.0;
        }
        let jet = pes.directional(path, &direction)?;
        *hvps = hvps
            .checked_add(beads as u64)
            .ok_or_else(|| SiError::runtime("HVP count wrapped"))?;
        if jet.value.len() != path.len() {
            return Err(SiError::runtime(
                "the potential product has the wrong length",
            ));
        }
        let jet_bar = jet.roundoff();
        if !jet_bar.is_finite() || jet.value.iter().any(|value| !value.is_finite()) {
            return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
                stage: std::borrow::Cow::Borrowed("potential_frobenius"),
            }));
        }
        if jet_bar > oracle_bar {
            oracle_bar = jet_bar;
        }
        for (bead, norm_sq) in bead_norm_sq.iter_mut().enumerate() {
            for output in 0..d {
                let precise = TwoFloat::from(jet.value[bead * d + output]);
                *norm_sq += precise * precise;
            }
        }
    }
    let mut block_bound = 0.0_f64;
    for norm_sq in bead_norm_sq {
        let bound = add_up(
            sqrt_up(add_up(norm_sq.hi().abs(), norm_sq.lo().abs())),
            mul_up(d as f64, oracle_bar),
        );
        if !bound.is_finite() {
            return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
                stage: std::borrow::Cow::Borrowed("potential_frobenius"),
            }));
        }
        if bound > block_bound {
            block_bound = bound;
        }
    }
    Ok(mul_up(dt, block_bound))
}

struct TailOperator<'a> {
    path: &'a [f64],
    beads: usize,
    masses: &'a [f64],
    dt: f64,
    kernel: &'a [Vec<f64>],
}

fn bounded_primed_matvec<P: Pes>(
    operator: &TailOperator<'_>,
    direction: &[f64],
    pes: &mut P,
    hvps: &mut u64,
) -> Result<(Vec<f64>, f64), SiError> {
    let (projected, projection_scale) = project_generators_with_scale(direction, operator.kernel);
    let mut image = kinetic_apply(&projected, operator.beads, operator.masses, operator.dt)?;
    let jet = pes.directional(operator.path, &projected)?;
    *hvps = hvps
        .checked_add(operator.beads as u64)
        .ok_or_else(|| SiError::runtime("HVP count wrapped"))?;
    if jet.value.len() != operator.path.len() {
        return Err(SiError::runtime(
            "the fluctuation product has the wrong length",
        ));
    }
    let mut scale = projection_scale;
    for (slot, potential) in image.iter_mut().zip(&jet.value) {
        let scaled_potential = operator.dt * potential;
        scale = add_up(scale, add_up(slot.abs(), scaled_potential.abs()));
        *slot += scaled_potential;
    }
    let (mut result, image_projection_scale) =
        project_generators_with_scale(&image, operator.kernel);
    scale = add_up(scale, image_projection_scale);
    for index in 0..direction.len() {
        let complement = direction[index] - projected[index];
        scale = add_up(scale, add_up(result[index].abs(), complement.abs()));
        result[index] += complement;
    }
    if !scale.is_finite() || result.iter().any(|value| !value.is_finite()) {
        return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
            stage: std::borrow::Cow::Borrowed("primed_matvec"),
        }));
    }
    let operations = direction
        .len()
        .checked_mul(12 + 4 * operator.kernel.len())
        .ok_or_else(|| SiError::runtime("gamma2 matvec count wrapped"))?;
    let arithmetic = mul_up(rounding_gamma(operations)?, scale);
    let root_n = sqrt_up(direction.len() as f64);
    let oracle = mul_up(mul_up(operator.dt, jet.roundoff()), root_n);
    Ok((result, add_up(arithmetic, oracle)))
}

fn bounded_fluctuation_matvec<P: Pes>(
    path: &[f64],
    beads: usize,
    masses: &[f64],
    dt: f64,
    direction: &[f64],
    pes: &mut P,
    hvps: &mut u64,
) -> Result<(Vec<f64>, f64), SiError> {
    let mut image = kinetic_apply(direction, beads, masses, dt)?;
    let jet = pes.directional(path, direction)?;
    *hvps = hvps
        .checked_add(beads as u64)
        .ok_or_else(|| SiError::runtime("HVP count wrapped"))?;
    if jet.value.len() != path.len() {
        return Err(SiError::runtime(
            "the fluctuation product has the wrong length",
        ));
    }
    let mut scale = 0.0_f64;
    for (slot, potential) in image.iter_mut().zip(&jet.value) {
        let scaled_potential = dt * potential;
        let pre_cancellation = add_up(slot.abs(), scaled_potential.abs());
        *slot += scaled_potential;
        if !slot.is_finite() || !pre_cancellation.is_finite() {
            return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
                stage: std::borrow::Cow::Borrowed("fluctuation_matvec"),
            }));
        }
        if pre_cancellation > scale {
            scale = pre_cancellation;
        }
    }
    let operations = direction
        .len()
        .checked_mul(10)
        .ok_or_else(|| SiError::runtime("fluctuation matvec count wrapped"))?;
    let root_n = sqrt_up(direction.len() as f64);
    let arithmetic = mul_up(mul_up(rounding_gamma(operations)?, scale), root_n);
    let jet_bar = jet.roundoff();
    if !jet_bar.is_finite() {
        return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
            stage: std::borrow::Cow::Borrowed("fluctuation_matvec"),
        }));
    }
    let oracle = mul_up(mul_up(dt, jet_bar), root_n);
    Ok((image, add_up(arithmetic, oracle)))
}

fn bounded_spectral_fluctuation_matvec<P: Pes>(
    path: &[f64],
    beads: usize,
    masses: &[f64],
    dt: f64,
    direction: &[f64],
    pes: &mut P,
    hvps: &mut u64,
) -> Result<(Vec<f64>, f64), SiError> {
    let mut image = kinetic_apply(direction, beads, masses, dt)?;
    let jet = pes.directional(path, direction)?;
    *hvps = hvps
        .checked_add(beads as u64)
        .ok_or_else(|| SiError::runtime("HVP count wrapped"))?;
    if jet.value.len() != path.len() {
        return Err(SiError::runtime(
            "the spectral fluctuation product has the wrong length",
        ));
    }
    let mut scale = 0.0_f64;
    for (slot, potential) in image.iter_mut().zip(&jet.value) {
        let scaled_potential = dt * potential;
        let pre_cancellation = add_up(slot.abs(), scaled_potential.abs());
        *slot += scaled_potential;
        if !slot.is_finite() || !pre_cancellation.is_finite() {
            return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
                stage: std::borrow::Cow::Borrowed("spectral_fluctuation_matvec"),
            }));
        }
        if pre_cancellation > scale {
            scale = pre_cancellation;
        }
    }
    let operations = direction
        .len()
        .checked_mul(24)
        .ok_or_else(|| SiError::runtime("spectral fluctuation operation count wrapped"))?;
    let root_n = sqrt_up(direction.len() as f64);
    let arithmetic = mul_up(mul_up(rounding_gamma(operations)?, scale), root_n);
    let jet_bar = jet.roundoff();
    if !jet_bar.is_finite() {
        return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
            stage: std::borrow::Cow::Borrowed("spectral_fluctuation_matvec"),
        }));
    }
    let oracle = mul_up(mul_up(dt, jet_bar), root_n);
    Ok((image, add_up(arithmetic, oracle)))
}

struct PreparedDiagrams {
    det_total: TwoFloat,
    refinement_estimate: f64,
    cache: MatsubaraCache,
    #[cfg(test)]
    collective: f64,
}

struct DiagramInput<'a> {
    path: &'a [f64],
    beads: usize,
    masses: &'a [f64],
    dt: f64,
    motion: Option<(&'a [f64], &'a [f64], f64, f64)>,
    coordinate_system: CoordinateSystem,
    tail: TailCertificate,
}

fn prepare_path_diagrams<P: Pes>(
    input: &DiagramInput<'_>,
    pes: &mut P,
    hvps: &mut u64,
    jets: &mut u64,
    prev_cache: Option<&MatsubaraCache>,
) -> Result<PreparedDiagrams, SiError> {
    let path = input.path;
    let beads = input.beads;
    let masses = input.masses;
    let dt = input.dt;
    let motion = input.motion;
    let coordinate_system = input.coordinate_system;
    let mut tail = input.tail;
    let green_norm_bound = tail.inverse_norm;
    let d = masses.len();
    let big = beads * d;
    if path.len() != big || beads < 4 {
        return Err(SiError::value("wick path"));
    }
    if let Some((det_total, refinement_estimate)) =
        static_scalar_diagrams(path, beads, masses, dt, pes, jets)?
    {
        return Ok(PreparedDiagrams {
            det_total,
            refinement_estimate,
            cache: MatsubaraCache {
                beads,
                k_max: 0,
                sols: Vec::new(),
            },
            #[cfg(test)]
            collective: 0.0,
        });
    }
    let kernel_input = KernelInput {
        path,
        beads,
        masses,
        dt,
        motion,
        coordinate_system,
    };
    let kernel = build_kernel(&kernel_input, pes, hvps)?;
    let (precond, _h_diag_mean) =
        curvature_shift(path, beads, masses, dt, &kernel.vectors, pes, hvps)?;
    let linear = PrimedSystem {
        operator: TailOperator {
            path,
            beads,
            masses,
            dt,
            kernel: &kernel.vectors,
        },
        precond: &precond,
        inverse_norm: green_norm_bound,
    };

    let mut k_max = tail.k_max;
    let mut time_modes: Vec<Vec<f64>> = Vec::new();
    let mut sols: Vec<Vec<f64>> = Vec::new();
    let mut sol_errors: Vec<f64> = Vec::new();
    let mut probe_raw: Vec<Vec<f64>> = Vec::new();
    let mut probe_errors: Vec<f64> = Vec::new();
    let mut probe_stride = 0usize;
    let mut prev_qt: Option<f64> = None;
    let (
        green_diag,
        quartic,
        source,
        matsubara_refinement_estimate,
        probe_green_error,
        quartic_arithmetic,
    ) = loop {
        let target_modes = fourier_modes(beads, k_max);
        let start_m = time_modes.len();
        for (m_idx, u_m) in target_modes.iter().enumerate().skip(start_m) {
            for axis in 0..d {
                let mut rhs = vec![0.0; big];
                for bead in 0..beads {
                    rhs[bead * d + axis] = u_m[bead];
                }
                let guess = if let Some(cache) = prev_cache {
                    if cache.beads * 2 == beads {
                        let k_of_m = m_idx.div_ceil(2);
                        if k_of_m <= cache.k_max && m_idx < (2 * cache.k_max + 1) {
                            let idx = m_idx * d + axis;
                            match cache.sols.get(idx) {
                                Some(c) => Some(prolongate_vector(c, cache.beads, d)?),
                                None => None,
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                let sol = solve_primed_with_guess(&linear, &rhs, guess.as_deref(), pes, hvps)?;
                sols.push(sol.value);
                sol_errors.push(sol.error_norm);
            }
        }
        time_modes = target_modes;
        let stride = time_modes.len().next_power_of_two().min(beads);

        // Exact (G P_K + P_K G - P_K G P_K)_{bb}
        let mut green_diag = vec![0.0; beads * d * d];
        for (m_idx, u_m) in time_modes.iter().enumerate() {
            for axis in 0..d {
                let ge = &sols[m_idx * d + axis];
                let pge = project_time_modes(ge, &time_modes, beads, d)?;
                for bead in 0..beads {
                    let umb = u_m[bead];
                    let base = bead * d * d;
                    for a in 0..d {
                        green_diag[base + a * d + axis] +=
                            umb * (ge[bead * d + a] - pge[bead * d + a]);
                        green_diag[base + axis * d + a] += umb * ge[bead * d + a];
                    }
                }
            }
        }

        if 2 * k_max < beads {
            if probe_stride == stride && probe_raw.len() == stride * d {
                for c in 0..stride {
                    for axis in 0..d {
                        let gz = &mut probe_raw[c * d + axis];
                        for (m_idx, u_m) in time_modes.iter().enumerate().skip(start_m) {
                            let mut overlap = 0.0;
                            let mut b = c;
                            while b < beads {
                                overlap += u_m[b];
                                b += stride;
                            }
                            if overlap != 0.0 {
                                let sol = &sols[m_idx * d + axis];
                                for i in 0..big {
                                    gz[i] -= overlap * sol[i];
                                }
                                probe_errors[c * d + axis] = add_up(
                                    probe_errors[c * d + axis],
                                    mul_up(overlap.abs(), sol_errors[m_idx * d + axis]),
                                );
                            }
                        }
                    }
                }
            } else {
                probe_raw.clear();
                probe_errors.clear();
                probe_raw.reserve(stride * d);
                probe_errors.reserve(stride * d);
                for c in 0..stride {
                    for axis in 0..d {
                        let mut z = vec![0.0; big];
                        let mut b = c;
                        while b < beads {
                            z[b * d + axis] = 1.0;
                            b += stride;
                        }
                        let z_high = subtract_time_modes(&z, &time_modes, beads, d)?;
                        let gz = solve_primed_with_guess(&linear, &z_high, None, pes, hvps)?;
                        probe_raw.push(gz.value);
                        probe_errors.push(gz.error_norm);
                    }
                }
                probe_stride = stride;
            }
            let mut probe_sols = Vec::with_capacity(stride * d);
            for gz in &probe_raw {
                probe_sols.push(subtract_time_modes(gz, &time_modes, beads, d)?);
            }
            let mut g_high_s = vec![0.0; beads * d * d];
            for c in 0..stride {
                for axis in 0..d {
                    let pgz = &probe_sols[c * d + axis];
                    let mut b = c;
                    while b < beads {
                        for a in 0..d {
                            g_high_s[b * d * d + a * d + axis] += pgz[b * d + a];
                        }
                        b += stride;
                    }
                }
            }
            let mut g_high_half = vec![0.0; beads * d * d];
            if stride >= 2 {
                let half_stride = stride / 2;
                for c in 0..half_stride {
                    for axis in 0..d {
                        let p0 = &probe_sols[c * d + axis];
                        let p1 = &probe_sols[(c + half_stride) * d + axis];
                        let mut b = c;
                        while b < beads {
                            for a in 0..d {
                                g_high_half[b * d * d + a * d + axis] +=
                                    p0[b * d + a] + p1[b * d + a];
                            }
                            b += half_stride;
                        }
                    }
                }
            } else {
                g_high_half.copy_from_slice(&g_high_s);
            }
            for entry in 0..green_diag.len() {
                g_high_half[entry] += green_diag[entry];
                green_diag[entry] += g_high_s[entry];
            }
            symmetrize_blocks(&mut green_diag, beads, d);
            symmetrize_blocks(&mut g_high_half, beads, d);
            let (qs, ss, qs_bar) =
                local_quartic_and_source(path, beads, d, dt, &green_diag, pes, jets)?;
            let (qh, _sh, qh_bar) =
                local_quartic_and_source(path, beads, d, dt, &g_high_half, pes, jets)?;
            let err_q = if stride == beads {
                qs_bar
            } else {
                add_up((qs - qh).abs(), add_up(qs_bar, qh_bar))
            };
            let ms = precond.apply(&ss)?;
            let curr_qt = qs + 0.125 * dot_vec(&ms, &ms);
            let diagram_error = prev_qt.map(|prev_val| {
                let k_step = (curr_qt - prev_val).abs();
                // The omitted sharp Matsubara tail is first order in 1/K.
                err_q + k_step
            });
            // A raw Matsubara-tail estimate can be amplified by the sunset
            // and collective contractions. There is no independent budget
            // split here: retain the estimate only as a convergence
            // diagnostic and complete the finite bead basis. The public gate
            // is applied to the summed final ln-kappa bar.
            let _ = diagram_error;
            prev_qt = Some(curr_qt);
            let next_k = if k_max == 0 {
                1
            } else {
                k_max
                    .checked_mul(2)
                    .ok_or_else(|| SiError::runtime("Matsubara rank wrapped"))?
            };
            if next_k >= beads / 2 {
                k_max = beads / 2;
                tail = certify_deterministic_tail_from(&kernel_input, k_max, pes, hvps)?;
            } else {
                tail = certify_deterministic_tail_from(&kernel_input, next_k, pes, hvps)?;
                k_max = tail.k_max;
            }
        } else {
            symmetrize_blocks(&mut green_diag, beads, d);
            let (q, s, q_bar) =
                local_quartic_and_source(path, beads, d, dt, &green_diag, pes, jets)?;
            break (green_diag, q, s, 0.0, 0.0, q_bar);
        }
    };
    let green_norm_sq = green_diag
        .iter()
        .fold(0.0_f64, |sum, value| add_up(sum, mul_up(*value, *value)));
    let green_norm = sqrt_up(green_norm_sq);
    let krylov_green_error = mul_up(3.0, sol_errors.iter().copied().fold(0.0_f64, add_up));
    // Stewart's resolvent bound encloses the exact orthogonal constrained
    // inverse rather than only a polar-basis congruence.
    let projection_operator_error = constrained_pseudoinverse_error(
        kernel.gram_error,
        kernel.collective_residual,
        tail.inverse_norm,
        tail.operator_norm_upper,
    )?;
    let projection_frobenius_error = mul_up(sqrt_up((beads * d) as f64), projection_operator_error);
    let true_green_norm = add_up(tail.inverse_norm, projection_operator_error);
    let green_error = add_up(
        add_up(krylov_green_error, probe_green_error),
        projection_frobenius_error,
    );
    let fourth_norm = local_fourth_tensor_norm(path, beads, d, pes, jets)?;
    let quartic_green_enclosure = mul_up(
        0.125 * dt,
        mul_up(
            fourth_norm,
            add_up(
                mul_up(mul_up(2.0, green_norm), green_error),
                mul_up(green_error, green_error),
            ),
        ),
    );
    let (_, _, third_norm_sq, third_bar) = local_third_tensor(path, beads, d, pes, jets)?;
    let third_norm = sqrt_up(third_norm_sq);
    let source_error = mul_up(
        dt,
        add_up(
            mul_up(third_norm, green_error),
            mul_up(third_bar, add_up(green_norm, green_error)),
        ),
    );

    // 1 Krylov solve for tadpole and collective diagrams.
    let g_s = solve_primed_with_guess(&linear, &source, None, pes, hvps)?;
    let (source_green, source_green_rounding) = bounded_dot(&source, &g_s.value)?;
    let source_norm = sqrt_up(
        source
            .iter()
            .fold(0.0, |sum, value| add_up(sum, mul_up(*value, *value))),
    );
    let represented_source_green_norm = sqrt_up(
        g_s.value
            .iter()
            .fold(0.0_f64, |sum, value| add_up(sum, mul_up(*value, *value))),
    );
    let tadpole = 0.125 * source_green;
    let source_green_solution_error = add_up(
        add_up(
            g_s.error_norm,
            mul_up(projection_operator_error, source_norm),
        ),
        mul_up(true_green_norm, source_error),
    );
    let tadpole_enclosure = mul_up(
        0.125,
        add_up(
            source_green_rounding,
            add_up(
                mul_up(source_norm, source_green_solution_error),
                mul_up(
                    source_error,
                    add_up(represented_source_green_norm, source_green_solution_error),
                ),
            ),
        ),
    );
    let (collective, collective_enclosure) =
        if let Some((velocity, acceleration, velocity_error, acceleration_error)) = motion {
            let (velocity_norm_sq, velocity_rounding) = bounded_dot(velocity, velocity)?;
            let velocity_norm = sqrt_up(velocity_norm_sq);
            let velocity_norm_error = add_up(
                mul_up(mul_up(2.0, velocity_norm), velocity_error),
                mul_up(velocity_error, velocity_error),
            );
            let velocity_total_error = add_up(velocity_rounding, velocity_norm_error);
            let velocity_lower = sub_down(velocity_norm_sq, velocity_total_error);
            if !strictly_positive(velocity_lower) {
                return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
                    stage: std::borrow::Cow::Borrowed("collective_velocity_norm"),
                }));
            }
            let g_acceleration = solve_primed_with_guess(&linear, acceleration, None, pes, hvps)?;
            let acceleration_norm = sqrt_up(
                acceleration
                    .iter()
                    .fold(0.0_f64, |sum, value| add_up(sum, mul_up(*value, *value))),
            );
            let acceleration_green_error = add_up(
                add_up(
                    g_acceleration.error_norm,
                    mul_up(projection_operator_error, acceleration_norm),
                ),
                mul_up(true_green_norm, acceleration_error),
            );
            let (source_acceleration, source_acceleration_rounding) =
                bounded_dot(&source, &g_acceleration.value)?;
            let numerator_error =
                add_up(
                    source_acceleration_rounding,
                    add_up(
                        mul_up(source_norm, acceleration_green_error),
                        mul_up(
                            source_error,
                            add_up(
                                sqrt_up(g_acceleration.value.iter().fold(0.0_f64, |sum, value| {
                                    add_up(sum, mul_up(*value, *value))
                                })),
                                acceleration_green_error,
                            ),
                        ),
                    ),
                );
            let collective = 0.5 * source_acceleration / velocity_norm_sq;
            let division_error = add_up(
                div_up(numerator_error, velocity_lower),
                div_up(
                    mul_up(source_acceleration.abs(), velocity_total_error),
                    mul_down(velocity_lower, velocity_lower),
                ),
            );
            let acceleration_green_norm = add_up(
                sqrt_up(
                    g_acceleration
                        .value
                        .iter()
                        .fold(0.0_f64, |sum, value| add_up(sum, mul_up(*value, *value))),
                ),
                acceleration_green_error,
            );
            let source_perturbation = div_up(
                mul_up(source_error, acceleration_green_norm),
                velocity_lower,
            );
            (
                collective,
                mul_up(0.5, add_up(division_error, source_perturbation)),
            )
        } else {
            (0.0, 0.0)
        };

    let sunset = SunsetInput {
        path,
        beads,
        masses,
        dt,
        time_modes: &time_modes,
        sols: &sols,
        sol_errors: &sol_errors,
        tail,
        projection_green_error: projection_operator_error,
        true_green_norm,
    };
    let (det_sunset, sunset_enclosure) = sunset_deterministic(&sunset, pes, jets)?;

    let det_total = TwoFloat::from(quartic)
        + TwoFloat::from(det_sunset)
        + TwoFloat::from(tadpole)
        + TwoFloat::from(collective);
    Ok(PreparedDiagrams {
        det_total,
        refinement_estimate: add_up(
            add_up(
                add_up(matsubara_refinement_estimate, quartic_arithmetic),
                quartic_green_enclosure,
            ),
            add_up(
                sunset_enclosure,
                add_up(tadpole_enclosure, collective_enclosure),
            ),
        ),
        cache: MatsubaraCache { beads, k_max, sols },
        #[cfg(test)]
        collective,
    })
}

fn static_scalar_diagrams<P: Pes>(
    path: &[f64],
    beads: usize,
    masses: &[f64],
    dt: f64,
    pes: &mut P,
    jets: &mut u64,
) -> Result<Option<(TwoFloat, f64)>, SiError> {
    if masses.len() != 1 || path[1..].iter().any(|value| *value != path[0]) {
        return Ok(None);
    }
    let direction = vec![1.0; beads];
    let jet = pes.directional(path, &direction)?;
    *jets = jets
        .checked_add(beads as u64)
        .ok_or_else(|| SiError::runtime("jet count wrapped"))?;
    if jet.value.len() != beads || jet.cubic.len() != beads {
        return Err(SiError::gamma2(
            Gamma2Refusal::MissingDirectionalDerivatives { order: 3 },
        ));
    }
    if jet.quartic.len() != beads {
        return Err(SiError::gamma2(
            Gamma2Refusal::MissingDirectionalDerivatives { order: 4 },
        ));
    }
    let curvature = jet.value[0];
    let cubic = jet.cubic[0];
    let quartic = jet.quartic[0];
    if jet.value.iter().any(|value| *value != curvature)
        || jet.cubic.iter().any(|value| *value != cubic)
        || jet.quartic.iter().any(|value| *value != quartic)
        || !strictly_positive(curvature)
    {
        return Ok(None);
    }

    let mut inverse_eigenvalues = Vec::with_capacity(beads);
    for mode in 0..beads {
        let signed = if mode <= beads / 2 {
            mode as f64
        } else {
            -((beads - mode) as f64)
        };
        let frequency = 2.0 * PI * signed / beads as f64;
        let eigenvalue = TwoFloat::from(masses[0]) * TwoFloat::from(frequency * frequency)
            / TwoFloat::from(dt)
            + TwoFloat::from(dt) * TwoFloat::from(curvature);
        let eigenvalue_nearest = precise_value(eigenvalue);
        if !strictly_positive(eigenvalue_nearest) {
            return Err(SiError::gamma2(Gamma2Refusal::ReactantNotMinimum {
                curvature_upper: eigenvalue_nearest,
            }));
        }
        inverse_eigenvalues.push(TwoFloat::from(1.0) / eigenvalue);
    }
    let mut green = Vec::with_capacity(beads);
    for separation in 0..beads {
        let mut sum = TwoFloat::from(0.0);
        for (mode, inverse) in inverse_eigenvalues.iter().enumerate() {
            let angle = 2.0 * PI * (mode * separation) as f64 / beads as f64;
            sum += TwoFloat::from(rgsafemath_core::cos_certified(angle)) * *inverse;
        }
        green.push(sum / TwoFloat::from(beads as f64));
    }
    let g0 = green[0];
    let quartic_diagram =
        -TwoFloat::from(dt) * TwoFloat::from(quartic) * TwoFloat::from(beads as f64) * g0 * g0
            / TwoFloat::from(8.0);
    let tadpole = TwoFloat::from(dt)
        * TwoFloat::from(cubic)
        * TwoFloat::from(cubic)
        * TwoFloat::from(beads as f64)
        * g0
        * g0
        / (TwoFloat::from(8.0) * TwoFloat::from(curvature));
    let cube_sum = green.iter().fold(TwoFloat::from(0.0), |sum, value| {
        sum + *value * *value * *value
    });
    let sunset = TwoFloat::from(dt)
        * TwoFloat::from(dt)
        * TwoFloat::from(cubic)
        * TwoFloat::from(cubic)
        * TwoFloat::from(beads as f64)
        * cube_sum
        / TwoFloat::from(12.0);
    let total = quartic_diagram + tadpole + sunset;
    if !total.hi().is_finite() || !total.lo().is_finite() {
        return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
            stage: std::borrow::Cow::Borrowed("static_scalar_diagrams"),
        }));
    }
    let scale = precise_value(quartic_diagram).abs()
        + precise_value(tadpole).abs()
        + precise_value(sunset).abs();
    let operations = beads
        .checked_mul(beads)
        .and_then(|count| count.checked_mul(8))
        .ok_or_else(|| SiError::runtime("static diagram operation count wrapped"))?;
    let refinement_estimate = add_up(
        mul_up(rounding_gamma_dd(operations)?, scale),
        jet.roundoff(),
    );
    Ok(Some((total, refinement_estimate)))
}

fn symmetrize_blocks(blocks: &mut [f64], beads: usize, d: usize) {
    for bead in 0..beads {
        let base = bead * d * d;
        for a in 0..d {
            for b in a..d {
                let mean = 0.5 * (blocks[base + a * d + b] + blocks[base + b * d + a]);
                blocks[base + a * d + b] = mean;
                blocks[base + b * d + a] = mean;
            }
        }
    }
}

fn local_quartic_and_source<P: Pes>(
    path: &[f64],
    beads: usize,
    d: usize,
    dt: f64,
    green_diag: &[f64],
    pes: &mut P,
    jets: &mut u64,
) -> Result<(f64, Vec<f64>, f64), SiError> {
    let big = beads * d;
    let mut all_evals = Vec::with_capacity(beads * d);
    let mut all_evecs = Vec::with_capacity(beads * d * d);
    for bead in 0..beads {
        let local = &green_diag[bead * d * d..(bead + 1) * d * d];
        let (evals, evecs) = linalg::eigh(local, d)?;
        all_evals.extend(evals);
        all_evecs.extend(evecs);
    }

    let mut source = vec![0.0; big];
    let mut vecs = vec![vec![0.0; big]; d];
    let mut diag_forms = vec![vec![0.0; beads]; d];
    let mut diag_bars = vec![vec![0.0; beads]; d];
    for p in 0..d {
        let vp = &mut vecs[p];
        for bead in 0..beads {
            let ev_base = bead * d * d;
            for a in 0..d {
                vp[bead * d + a] = all_evecs[ev_base + a * d + p];
            }
        }
        let jet = pes.directional(path, vp)?;
        *jets = jets
            .checked_add(beads as u64)
            .ok_or_else(|| SiError::runtime("jet count wrapped"))?;
        if jet.cubic.len() != big {
            return Err(SiError::gamma2(
                Gamma2Refusal::MissingDirectionalDerivatives { order: 3 },
            ));
        }
        if jet.quartic.len() != big {
            return Err(SiError::gamma2(
                Gamma2Refusal::MissingDirectionalDerivatives { order: 4 },
            ));
        }
        for bead in 0..beads {
            let eval_p = all_evals[bead * d + p];
            let mut form = TwoFloat::from(0.0);
            for a in 0..d {
                let idx = bead * d + a;
                form += TwoFloat::from(vp[idx]) * TwoFloat::from(jet.quartic[idx]);
                source[idx] += dt * eval_p * jet.cubic[idx];
            }
            let form_value = precise_value(form);
            diag_forms[p][bead] = form_value;
            diag_bars[p][bead] = add_up(
                mul_up(d as f64, jet.roundoff()),
                mul_up(f64::EPSILON, form_value.abs()),
            );
        }
    }

    let mut total = TwoFloat::from(0.0);
    let mut total_bar = 0.0_f64;
    let mut sum_dir = vec![0.0; big];
    let mut diff_dir = vec![0.0; big];
    for p in 0..d {
        for bead in 0..beads {
            let eval_p = all_evals[bead * d + p];
            let weight = eval_p * eval_p;
            total += TwoFloat::from(weight) * TwoFloat::from(diag_forms[p][bead]);
            total_bar = add_up(total_bar, mul_up(weight.abs(), diag_bars[p][bead]));
        }
        for q in (p + 1)..d {
            let vp = &vecs[p];
            let vq = &vecs[q];
            for i in 0..big {
                sum_dir[i] = vp[i] + vq[i];
                diff_dir[i] = vp[i] - vq[i];
            }
            let jp = pes.directional(path, &sum_dir)?;
            let jm = pes.directional(path, &diff_dir)?;
            *jets = jets
                .checked_add((2 * beads) as u64)
                .ok_or_else(|| SiError::runtime("jet count wrapped"))?;
            if jp.quartic.len() != big || jm.quartic.len() != big {
                return Err(SiError::gamma2(
                    Gamma2Refusal::MissingDirectionalDerivatives { order: 4 },
                ));
            }
            for bead in 0..beads {
                let eval_p = all_evals[bead * d + p];
                let eval_q = all_evals[bead * d + q];
                let mut f_sum = TwoFloat::from(0.0);
                let mut f_diff = TwoFloat::from(0.0);
                for a in 0..d {
                    let idx = bead * d + a;
                    f_sum += TwoFloat::from(sum_dir[idx]) * TwoFloat::from(jp.quartic[idx]);
                    f_diff += TwoFloat::from(diff_dir[idx]) * TwoFloat::from(jm.quartic[idx]);
                }
                let f_sum_value = precise_value(f_sum);
                let f_diff_value = precise_value(f_diff);
                let f_sum_bar = add_up(
                    mul_up(d as f64, jp.roundoff()),
                    mul_up(f64::EPSILON, f_sum_value.abs()),
                );
                let f_diff_bar = add_up(
                    mul_up(d as f64, jm.roundoff()),
                    mul_up(f64::EPSILON, f_diff_value.abs()),
                );
                let (mixed, arithmetic) = enclosed_polarization(
                    &[
                        (1.0, f_sum_value),
                        (1.0, f_diff_value),
                        (-2.0, diag_forms[p][bead]),
                        (-2.0, diag_forms[q][bead]),
                    ],
                    12.0,
                )?;
                let input_bar = div_up(
                    add_up(
                        add_up(f_sum_bar, f_diff_bar),
                        add_up(
                            mul_up(2.0, diag_bars[p][bead]),
                            mul_up(2.0, diag_bars[q][bead]),
                        ),
                    ),
                    12.0,
                );
                let mixed_bar = add_up(arithmetic, input_bar);
                let weight = 2.0 * eval_p * eval_q;
                total += TwoFloat::from(weight) * TwoFloat::from(mixed);
                total_bar = add_up(total_bar, mul_up(weight.abs(), mixed_bar));
            }
        }
    }
    let total_value = precise_value(total);
    total_bar = add_up(total_bar, mul_up(f64::EPSILON, total_value.abs()));
    let scale = 0.125 * dt;
    Ok((-scale * total_value, source, mul_up(scale, total_bar)))
}

fn enclosed_polarization(terms: &[(f64, f64)], divisor: f64) -> Result<(f64, f64), SiError> {
    if !strictly_positive(divisor) {
        return Err(SiError::value("polarization divisor"));
    }
    let mut sum = TwoFloat::from(0.0);
    let mut absolute = 0.0_f64;
    for (coefficient, value) in terms {
        sum += TwoFloat::from(*coefficient) * TwoFloat::from(*value);
        absolute = add_up(absolute, mul_up(coefficient.abs(), value.abs()));
    }
    let divided = sum / TwoFloat::from(divisor);
    let value = precise_value(divided);
    let operations = terms
        .len()
        .checked_mul(2)
        .and_then(|count| count.checked_add(1))
        .ok_or_else(|| SiError::runtime("polarization operation count wrapped"))?;
    let arithmetic = div_up(mul_up(rounding_gamma_dd(operations)?, absolute), divisor);
    let conversion = mul_up(f64::EPSILON, value.abs());
    Ok((value, add_up(arithmetic, conversion)))
}

fn local_fourth_tensor_norm<P: Pes>(
    path: &[f64],
    beads: usize,
    d: usize,
    pes: &mut P,
    jets: &mut u64,
) -> Result<f64, SiError> {
    let big = beads * d;
    let mut tensor = vec![0.0; big * d * d * d];
    let mut tensor_bars = vec![0.0; tensor.len()];
    let mut diagonal = Vec::with_capacity(d);
    let mut diagonal_bars = Vec::with_capacity(d);
    let mut pair_sum = vec![Vec::new(); d * d];
    let mut pair_bars = vec![0.0; d * d];
    for axis in 0..d {
        let mut direction = vec![0.0; big];
        for bead in 0..beads {
            direction[bead * d + axis] = 1.0;
        }
        let jet = pes.directional(path, &direction)?;
        *jets = jets
            .checked_add(beads as u64)
            .ok_or_else(|| SiError::runtime("jet count wrapped"))?;
        if jet.quartic.len() != big {
            return Err(SiError::gamma2(
                Gamma2Refusal::MissingDirectionalDerivatives { order: 4 },
            ));
        }
        for output in 0..big {
            let index = ((output * d + axis) * d + axis) * d + axis;
            tensor[index] = jet.quartic[output];
            tensor_bars[index] = jet.roundoff();
        }
        diagonal_bars.push(jet.roundoff());
        diagonal.push(jet.quartic);
    }
    for left in 0..d {
        for right in (left + 1)..d {
            let mut plus = vec![0.0; big];
            let mut minus = vec![0.0; big];
            for bead in 0..beads {
                plus[bead * d + left] = 1.0;
                plus[bead * d + right] = 1.0;
                minus[bead * d + left] = 1.0;
                minus[bead * d + right] = -1.0;
            }
            let jp = pes.directional(path, &plus)?;
            let jm = pes.directional(path, &minus)?;
            *jets = jets
                .checked_add((2 * beads) as u64)
                .ok_or_else(|| SiError::runtime("jet count wrapped"))?;
            if jp.quartic.len() != big || jm.quartic.len() != big {
                return Err(SiError::gamma2(
                    Gamma2Refusal::MissingDirectionalDerivatives { order: 4 },
                ));
            }
            pair_sum[left * d + right] = jp.quartic.clone();
            pair_bars[left * d + right] = jp.roundoff();
            for output in 0..big {
                let (left_left_right, left_left_bar) = enclosed_polarization(
                    &[
                        (1.0, jp.quartic[output]),
                        (-1.0, jm.quartic[output]),
                        (-2.0, diagonal[right][output]),
                    ],
                    6.0,
                )?;
                let (left_right_right, left_right_bar) = enclosed_polarization(
                    &[
                        (1.0, jp.quartic[output]),
                        (1.0, jm.quartic[output]),
                        (-2.0, diagonal[left][output]),
                    ],
                    6.0,
                )?;
                let left_left_input = div_up(
                    add_up(
                        add_up(jp.roundoff(), jm.roundoff()),
                        mul_up(2.0, diagonal_bars[right]),
                    ),
                    6.0,
                );
                let left_right_input = div_up(
                    add_up(
                        add_up(jp.roundoff(), jm.roundoff()),
                        mul_up(2.0, diagonal_bars[left]),
                    ),
                    6.0,
                );
                let left_left_total = add_up(left_left_bar, left_left_input);
                let left_right_total = add_up(left_right_bar, left_right_input);
                for (a, b, c, value, bar) in [
                    (left, left, right, left_left_right, left_left_total),
                    (left, right, left, left_left_right, left_left_total),
                    (right, left, left, left_left_right, left_left_total),
                    (left, right, right, left_right_right, left_right_total),
                    (right, left, right, left_right_right, left_right_total),
                    (right, right, left, left_right_right, left_right_total),
                ] {
                    let index = ((output * d + a) * d + b) * d + c;
                    tensor[index] = value;
                    tensor_bars[index] = bar;
                }
            }
        }
    }
    for first in 0..d {
        for second in (first + 1)..d {
            for third in (second + 1)..d {
                let mut direction = vec![0.0; big];
                for bead in 0..beads {
                    direction[bead * d + first] = 1.0;
                    direction[bead * d + second] = 1.0;
                    direction[bead * d + third] = 1.0;
                }
                let jet = pes.directional(path, &direction)?;
                *jets = jets
                    .checked_add(beads as u64)
                    .ok_or_else(|| SiError::runtime("jet count wrapped"))?;
                if jet.quartic.len() != big {
                    return Err(SiError::gamma2(
                        Gamma2Refusal::MissingDirectionalDerivatives { order: 4 },
                    ));
                }
                for output in 0..big {
                    let (mixed, arithmetic) = enclosed_polarization(
                        &[
                            (1.0, jet.quartic[output]),
                            (-1.0, pair_sum[first * d + second][output]),
                            (-1.0, pair_sum[first * d + third][output]),
                            (-1.0, pair_sum[second * d + third][output]),
                            (1.0, diagonal[first][output]),
                            (1.0, diagonal[second][output]),
                            (1.0, diagonal[third][output]),
                        ],
                        6.0,
                    )?;
                    let input_bar = div_up(
                        [
                            jet.roundoff(),
                            pair_bars[first * d + second],
                            pair_bars[first * d + third],
                            pair_bars[second * d + third],
                            diagonal_bars[first],
                            diagonal_bars[second],
                            diagonal_bars[third],
                        ]
                        .into_iter()
                        .fold(0.0_f64, add_up),
                        6.0,
                    );
                    let mixed_bar = add_up(input_bar, arithmetic);
                    for (a, b, c) in [
                        (first, second, third),
                        (first, third, second),
                        (second, first, third),
                        (second, third, first),
                        (third, first, second),
                        (third, second, first),
                    ] {
                        let index = ((output * d + a) * d + b) * d + c;
                        tensor[index] = mixed;
                        tensor_bars[index] = mixed_bar;
                    }
                }
            }
        }
    }
    let observed_sq = tensor.iter().fold(TwoFloat::from(0.0), |sum, value| {
        let precise = TwoFloat::from(*value);
        sum + precise * precise
    });
    let observed = sqrt_up(add_up(observed_sq.hi().abs(), observed_sq.lo().abs()));
    let error_sq = tensor_bars
        .iter()
        .fold(0.0_f64, |sum, bar| add_up(sum, mul_up(*bar, *bar)));
    Ok(add_up(observed, sqrt_up(error_sq)))
}

fn local_third_tensor<P: Pes>(
    path: &[f64],
    beads: usize,
    d: usize,
    pes: &mut P,
    jets: &mut u64,
) -> Result<(Vec<f64>, Vec<f64>, f64, f64), SiError> {
    let big = beads * d;
    let mut diagonal = Vec::with_capacity(d);
    let mut diagonal_bars = Vec::with_capacity(d);
    for axis in 0..d {
        let mut direction = vec![0.0; big];
        for bead in 0..beads {
            direction[bead * d + axis] = 1.0;
        }
        let jet = pes.directional(path, &direction)?;
        *jets = jets
            .checked_add(beads as u64)
            .ok_or_else(|| SiError::runtime("jet count wrapped"))?;
        if jet.cubic.len() != big {
            return Err(SiError::gamma2(
                Gamma2Refusal::MissingDirectionalDerivatives { order: 3 },
            ));
        }
        diagonal_bars.push(jet.roundoff());
        diagonal.push(jet.cubic);
    }

    let mut tensor = vec![0.0; beads * d * d * d];
    let mut tensor_bars = vec![0.0; tensor.len()];
    for axis in 0..d {
        for bead in 0..beads {
            for output in 0..d {
                let index = ((bead * d + output) * d + axis) * d + axis;
                tensor[index] = diagonal[axis][bead * d + output];
                tensor_bars[index] = diagonal_bars[axis];
            }
        }
    }
    for left in 0..d {
        for right in (left + 1)..d {
            let mut direction = vec![0.0; big];
            for bead in 0..beads {
                direction[bead * d + left] = 1.0;
                direction[bead * d + right] = 1.0;
            }
            let jet = pes.directional(path, &direction)?;
            *jets = jets
                .checked_add(beads as u64)
                .ok_or_else(|| SiError::runtime("jet count wrapped"))?;
            if jet.cubic.len() != big {
                return Err(SiError::gamma2(
                    Gamma2Refusal::MissingDirectionalDerivatives { order: 3 },
                ));
            }
            let input_error = div_up(
                add_up(
                    jet.roundoff(),
                    add_up(diagonal_bars[left], diagonal_bars[right]),
                ),
                2.0,
            );
            for bead in 0..beads {
                for output in 0..d {
                    let index = bead * d + output;
                    let (mixed, arithmetic) = enclosed_polarization(
                        &[
                            (1.0, jet.cubic[index]),
                            (-1.0, diagonal[left][index]),
                            (-1.0, diagonal[right][index]),
                        ],
                        2.0,
                    )?;
                    let mixed_error = add_up(input_error, arithmetic);
                    let left_index = ((index * d + left) * d) + right;
                    let right_index = ((index * d + right) * d) + left;
                    tensor[left_index] = mixed;
                    tensor[right_index] = mixed;
                    tensor_bars[left_index] = mixed_error;
                    tensor_bars[right_index] = mixed_error;
                }
            }
        }
    }

    let mut symmetric = tensor.clone();
    let mut symmetric_bars = tensor_bars.clone();
    for bead in 0..beads {
        let base = bead * d * d * d;
        for a in 0..d {
            for b in 0..d {
                for c in 0..d {
                    let permutations = [
                        (a, b, c),
                        (a, c, b),
                        (b, a, c),
                        (b, c, a),
                        (c, a, b),
                        (c, b, a),
                    ];
                    let terms: Vec<(f64, f64)> = permutations
                        .iter()
                        .map(|(i, j, k)| (1.0, tensor[base + (i * d + j) * d + k]))
                        .collect();
                    let (value, arithmetic) = enclosed_polarization(&terms, 6.0)?;
                    let input_bar = div_up(
                        permutations
                            .iter()
                            .map(|(i, j, k)| tensor_bars[base + (i * d + j) * d + k])
                            .fold(0.0_f64, add_up),
                        6.0,
                    );
                    let index = base + (a * d + b) * d + c;
                    symmetric[index] = value;
                    symmetric_bars[index] = add_up(input_bar, arithmetic);
                }
            }
        }
    }
    let observed_sq = symmetric.iter().fold(TwoFloat::from(0.0), |sum, value| {
        let precise = TwoFloat::from(*value);
        sum + precise * precise
    });
    let observed_norm = sqrt_up(add_up(observed_sq.hi().abs(), observed_sq.lo().abs()));
    let error_sq = symmetric_bars
        .iter()
        .fold(0.0_f64, |sum, bar| add_up(sum, mul_up(*bar, *bar)));
    let error_norm = sqrt_up(error_sq);
    let upper_norm = add_up(observed_norm, error_norm);
    Ok((
        symmetric,
        symmetric_bars,
        mul_up(upper_norm, upper_norm),
        error_norm,
    ))
}

struct SunsetInput<'a> {
    path: &'a [f64],
    beads: usize,
    masses: &'a [f64],
    dt: f64,
    time_modes: &'a [Vec<f64>],
    sols: &'a [Vec<f64>],
    sol_errors: &'a [f64],
    tail: TailCertificate,
    projection_green_error: f64,
    true_green_norm: f64,
}

fn sunset_deterministic<P: Pes>(
    input: &SunsetInput<'_>,
    pes: &mut P,
    jets: &mut u64,
) -> Result<(f64, f64), SiError> {
    let path = input.path;
    let beads = input.beads;
    let masses = input.masses;
    let dt = input.dt;
    let time_modes = input.time_modes;
    let sols = input.sols;
    let sol_errors = input.sol_errors;
    let tail = input.tail;
    let green_norm_bound = input.true_green_norm;
    let d = masses.len();
    let big = beads * d;
    let total_modes = time_modes.len() * masses.len();
    if path.len() != big || sols.len() != total_modes || sol_errors.len() != total_modes {
        return Err(SiError::value("deterministic sunset dimensions"));
    }
    if !green_norm_bound.is_finite() || green_norm_bound <= 0.0 {
        return Err(SiError::value("deterministic sunset Green bound"));
    }

    let fourier_enclosure = enclose_basis_gram(time_modes, beads, "fourier_basis_gram")?;
    let mut reduced_green = vec![0.0; total_modes * total_modes];
    let mut reduced_errors = vec![0.0; total_modes * total_modes];
    for left_mode in 0..time_modes.len() {
        for left_axis in 0..d {
            let row = left_mode * d + left_axis;
            for column in row..total_modes {
                let right_mode = column / d;
                let right_axis = column % d;
                let (left, left_rounding) =
                    bounded_axis_dot(&time_modes[left_mode], &sols[column], left_axis, d)?;
                let (right, right_rounding) =
                    bounded_axis_dot(&time_modes[right_mode], &sols[row], right_axis, d)?;
                let value = precise_value(
                    (TwoFloat::from(left) + TwoFloat::from(right)) / TwoFloat::from(2.0),
                );
                let left_error = add_up(
                    left_rounding,
                    mul_up(fourier_enclosure.norm_upper, sol_errors[column]),
                );
                let right_error = add_up(
                    right_rounding,
                    mul_up(fourier_enclosure.norm_upper, sol_errors[row]),
                );
                let entry_error = mul_up(0.5, add_up(left_error, right_error));
                reduced_green[row * total_modes + column] = value;
                reduced_green[column * total_modes + row] = value;
                reduced_errors[row * total_modes + column] = entry_error;
                reduced_errors[column * total_modes + row] = entry_error;
            }
        }
    }
    let (weights_raw, eigenvectors_raw) = linalg::eigh(&reduced_green, total_modes)?;
    let mut order: Vec<usize> = (0..total_modes).collect();
    order.sort_by(|left, right| {
        weights_raw[*right]
            .abs()
            .total_cmp(&weights_raw[*left].abs())
    });
    let weights: Vec<f64> = order.iter().map(|index| weights_raw[*index]).collect();
    let coefficient_vectors: Vec<Vec<f64>> = order
        .iter()
        .map(|mode| {
            (0..total_modes)
                .map(|row| eigenvectors_raw[row * total_modes + mode])
                .collect()
        })
        .collect();
    let eigenvector_enclosure = enclose_basis_gram(
        &coefficient_vectors,
        total_modes,
        "reduced_green_eigenvectors",
    )?;
    let reduced_error = reduced_reconstruction_error(
        &reduced_green,
        &reduced_errors,
        &weights,
        &coefficient_vectors,
    )?;

    let mut eigenvectors = Vec::with_capacity(total_modes);
    for coefficients in &coefficient_vectors {
        let mut vector = vec![0.0; big];
        for time_mode in 0..time_modes.len() {
            for axis in 0..d {
                let coefficient = coefficients[time_mode * d + axis];
                for bead in 0..beads {
                    vector[bead * d + axis] += coefficient * time_modes[time_mode][bead];
                }
            }
        }
        eigenvectors.push(vector);
    }

    let (third, third_bars, third_norm_sq, _third_bar) =
        local_third_tensor(path, beads, d, pes, jets)?;
    let largest_weight = weights
        .iter()
        .fold(0.0_f64, |bound, value| bound.max(value.abs()));
    let reduced_norm = mul_up(
        mul_up(
            add_up(1.0, fourier_enclosure.gram_error),
            add_up(1.0, eigenvector_enclosure.gram_error),
        ),
        largest_weight,
    );
    let eta = fourier_enclosure.gram_error;
    let inverse_gram = div_up(1.0, sub_down(1.0, eta));
    let inverse_difference = div_up(eta, sub_down(1.0, eta));
    let one_plus_eta = add_up(1.0, eta);
    let exact_reduced_norm = mul_up(one_plus_eta, green_norm_bound);
    let gram_error = mul_up(
        inverse_difference,
        mul_up(exact_reduced_norm, add_up(inverse_gram, 1.0)),
    );
    let representation_error = mul_up(one_plus_eta, add_up(gram_error, reduced_error));
    let omitted_green = add_up(
        add_up(
            tail_block_omission_bound(tail)?,
            input.projection_green_error,
        ),
        representation_error,
    );
    let fourier_tail_bound = div_up(
        mul_up(
            mul_up(mul_up(dt, dt), third_norm_sq),
            mul_up(
                omitted_green,
                add_up(
                    mul_up(green_norm_bound, green_norm_bound),
                    add_up(
                        mul_up(green_norm_bound, reduced_norm),
                        mul_up(reduced_norm, reduced_norm),
                    ),
                ),
            ),
        ),
        12.0,
    );
    let rank = total_modes;
    let mut represented_green = vec![TwoFloat::from(0.0); big * big];
    for row in 0..big {
        for column in row..big {
            let mut value = TwoFloat::from(0.0);
            for mode in 0..rank {
                value += TwoFloat::from(weights[mode])
                    * TwoFloat::from(eigenvectors[mode][row])
                    * TwoFloat::from(eigenvectors[mode][column]);
            }
            represented_green[row * big + column] = value;
            represented_green[column * big + row] = value;
        }
    }
    let mut first = vec![TwoFloat::from(0.0); d * d * d];
    let mut second = vec![TwoFloat::from(0.0); d * d * d];
    let mut transformed = vec![TwoFloat::from(0.0); d * d * d];
    let mut sunset = TwoFloat::from(0.0);
    for left_bead in 0..beads {
        let left_tensor = &third[left_bead * d * d * d..(left_bead + 1) * d * d * d];
        for right_bead in 0..beads {
            let right_tensor = &third[right_bead * d * d * d..(right_bead + 1) * d * d * d];
            first.fill(TwoFloat::from(0.0));
            second.fill(TwoFloat::from(0.0));
            transformed.fill(TwoFloat::from(0.0));
            for target in 0..d {
                for b in 0..d {
                    for c in 0..d {
                        let mut value = TwoFloat::from(0.0);
                        for a in 0..d {
                            value += represented_green
                                [(left_bead * d + a) * big + right_bead * d + target]
                                * TwoFloat::from(left_tensor[(a * d + b) * d + c]);
                        }
                        first[(target * d + b) * d + c] = value;
                    }
                }
            }
            for target_a in 0..d {
                for target_b in 0..d {
                    for c in 0..d {
                        let mut value = TwoFloat::from(0.0);
                        for b in 0..d {
                            value += represented_green
                                [(left_bead * d + b) * big + right_bead * d + target_b]
                                * first[(target_a * d + b) * d + c];
                        }
                        second[(target_a * d + target_b) * d + c] = value;
                    }
                }
            }
            for target_a in 0..d {
                for target_b in 0..d {
                    for target_c in 0..d {
                        let mut value = TwoFloat::from(0.0);
                        for c in 0..d {
                            value += represented_green
                                [(left_bead * d + c) * big + right_bead * d + target_c]
                                * second[(target_a * d + target_b) * d + c];
                        }
                        transformed[(target_a * d + target_b) * d + target_c] = value;
                    }
                }
            }
            let mut contraction = TwoFloat::from(0.0);
            for index in 0..d * d * d {
                contraction += transformed[index] * TwoFloat::from(right_tensor[index]);
            }
            sunset += contraction;
        }
    }
    let value =
        precise_value(TwoFloat::from(dt) * TwoFloat::from(dt) * sunset / TwoFloat::from(12.0));
    let green_operations = big
        .checked_mul(big)
        .and_then(|count| count.checked_mul(rank))
        .and_then(|count| count.checked_mul(3))
        .ok_or_else(|| SiError::runtime("sunset Green operation count wrapped"))?;
    let d_cubed = d
        .checked_mul(d)
        .and_then(|count| count.checked_mul(d))
        .ok_or_else(|| SiError::runtime("sunset tensor size wrapped"))?;
    let d_fourth = d_cubed
        .checked_mul(d)
        .ok_or_else(|| SiError::runtime("sunset tensor size wrapped"))?;
    let per_pair_operations = d_fourth
        .checked_mul(6)
        .and_then(|count| {
            d_cubed
                .checked_mul(2)
                .and_then(|tail| count.checked_add(tail))
        })
        .ok_or_else(|| SiError::runtime("sunset operation count wrapped"))?;
    let contraction_operations = beads
        .checked_mul(beads)
        .and_then(|count| count.checked_mul(per_pair_operations))
        .ok_or_else(|| SiError::runtime("sunset operation count wrapped"))?;
    let operations = green_operations
        .checked_add(contraction_operations)
        .ok_or_else(|| SiError::runtime("sunset operation count wrapped"))?;
    // Bound the represented contraction bead block by bead block.  The
    // previous global ||T3||_F^2 ||G||_2^3 majorant grows under bead
    // refinement although the Riemann sum is fixed.  Here every block norm
    // is O(1), and dt^2 multiplies the explicit B^2 pair sum.
    let tensor_stride = d * d * d;
    let mut tensor_norms = Vec::with_capacity(beads);
    let mut tensor_error_norms = Vec::with_capacity(beads);
    for bead in 0..beads {
        let start = bead * tensor_stride;
        let end = start + tensor_stride;
        let observed_sq = third[start..end].iter().fold(0.0_f64, |sum, value| {
            add_up(sum, mul_up(value.abs(), value.abs()))
        });
        let error_sq = third_bars[start..end]
            .iter()
            .fold(0.0_f64, |sum, value| add_up(sum, mul_up(*value, *value)));
        tensor_norms.push(sqrt_up(observed_sq));
        tensor_error_norms.push(sqrt_up(error_sq));
    }
    let mut represented_scale = 0.0_f64;
    let mut tensor_error_scale = 0.0_f64;
    for left_bead in 0..beads {
        for right_bead in 0..beads {
            let mut block_sq = 0.0_f64;
            for left_axis in 0..d {
                for right_axis in 0..d {
                    let entry = represented_green
                        [(left_bead * d + left_axis) * big + right_bead * d + right_axis];
                    let magnitude = add_up(entry.hi().abs(), entry.lo().abs());
                    block_sq = add_up(block_sq, mul_up(magnitude, magnitude));
                }
            }
            let block_norm = sqrt_up(block_sq);
            let block_cube = mul_up(mul_up(block_norm, block_norm), block_norm);
            let left_norm = tensor_norms[left_bead];
            let right_norm = tensor_norms[right_bead];
            let left_error = tensor_error_norms[left_bead];
            let right_error = tensor_error_norms[right_bead];
            represented_scale = add_up(
                represented_scale,
                mul_up(
                    mul_up(
                        add_up(left_norm, left_error),
                        add_up(right_norm, right_error),
                    ),
                    block_cube,
                ),
            );
            let tensor_pair_error = add_up(
                add_up(
                    mul_up(left_error, right_norm),
                    mul_up(left_norm, right_error),
                ),
                mul_up(left_error, right_error),
            );
            tensor_error_scale = add_up(tensor_error_scale, mul_up(tensor_pair_error, block_cube));
        }
    }
    let diagram_weight = div_up(mul_up(dt, dt), 12.0);
    let third_error_bound = mul_up(diagram_weight, tensor_error_scale);
    let diagram_scale = mul_up(diagram_weight, represented_scale);
    let arithmetic_bound = add_up(
        mul_up(rounding_gamma_dd(operations)?, diagram_scale),
        third_error_bound,
    );
    Ok((value, add_up(fourier_tail_bound, arithmetic_bound)))
}

fn bounded_axis_dot(
    mode: &[f64],
    vector: &[f64],
    axis: usize,
    dimensions: usize,
) -> Result<(f64, f64), SiError> {
    if vector.len() != mode.len() * dimensions || axis >= dimensions {
        return Err(SiError::value("axis dot dimensions"));
    }
    let selected: Vec<f64> = vector
        .chunks_exact(dimensions)
        .map(|chunk| chunk[axis])
        .collect();
    bounded_dot(mode, &selected)
}

fn reduced_reconstruction_error(
    matrix: &[f64],
    entry_errors: &[f64],
    eigenvalues: &[f64],
    eigenvectors: &[Vec<f64>],
) -> Result<f64, SiError> {
    let n = eigenvalues.len();
    if matrix.len() != n * n || entry_errors.len() != n * n || eigenvectors.len() != n {
        return Err(SiError::value("reduced Green reconstruction dimensions"));
    }
    let mut error_sq = 0.0_f64;
    for row in 0..n {
        for column in 0..n {
            let mut reconstructed = TwoFloat::from(0.0);
            let mut absolute = 0.0_f64;
            for mode in 0..n {
                let term = eigenvectors[mode][row] * eigenvalues[mode] * eigenvectors[mode][column];
                reconstructed += TwoFloat::from(eigenvectors[mode][row])
                    * TwoFloat::from(eigenvalues[mode])
                    * TwoFloat::from(eigenvectors[mode][column]);
                absolute = add_up(absolute, term.abs());
            }
            let difference = TwoFloat::from(matrix[row * n + column]) - reconstructed;
            let operations = n
                .checked_mul(4)
                .ok_or_else(|| SiError::runtime("reduced Green operation count wrapped"))?;
            let arithmetic = mul_up(rounding_gamma_dd(operations)?, absolute);
            let error = add_up(
                add_up(difference.hi().abs(), difference.lo().abs()),
                add_up(entry_errors[row * n + column], arithmetic),
            );
            error_sq = add_up(error_sq, mul_up(error, error));
        }
    }
    let error = sqrt_up(error_sq);
    if !error.is_finite() {
        return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
            stage: std::borrow::Cow::Borrowed("reduced_green_reconstruction"),
        }));
    }
    Ok(error)
}

fn project_time_modes(
    x: &[f64],
    time_modes: &[Vec<f64>],
    beads: usize,
    d: usize,
) -> Result<Vec<f64>, SiError> {
    if time_modes.len() >= beads {
        return Ok(x.to_vec());
    }
    if beads.is_power_of_two() {
        let k_max = (time_modes.len() - 1) / 2;
        let mut out = vec![0.0; beads * d];
        let mut re = vec![0.0; beads];
        let mut im = vec![0.0; beads];
        for a in 0..d {
            for bead in 0..beads {
                re[bead] = x[bead * d + a];
                im[bead] = 0.0;
            }
            crate::fft::fft_forward_reim(&mut re, &mut im)?;
            for k in (k_max + 1)..(beads - k_max) {
                re[k] = 0.0;
                im[k] = 0.0;
            }
            crate::fft::fft_inverse_reim(&mut re, &mut im)?;
            for bead in 0..beads {
                out[bead * d + a] = re[bead];
            }
        }
        return Ok(out);
    }
    let mut out = vec![0.0; beads * d];
    for um in time_modes {
        for a in 0..d {
            let mut coeff = 0.0;
            for bead in 0..beads {
                coeff += um[bead] * x[bead * d + a];
            }
            for bead in 0..beads {
                out[bead * d + a] += coeff * um[bead];
            }
        }
    }
    Ok(out)
}

fn subtract_time_modes(
    x: &[f64],
    time_modes: &[Vec<f64>],
    beads: usize,
    d: usize,
) -> Result<Vec<f64>, SiError> {
    let proj = project_time_modes(x, time_modes, beads, d)?;
    let mut out = x.to_vec();
    for (slot, p) in out.iter_mut().zip(&proj) {
        *slot -= p;
    }
    Ok(out)
}

fn fourier_modes(beads: usize, k_max: usize) -> Vec<Vec<f64>> {
    let mut modes = Vec::new();
    let inv_sqrt_b = 1.0 / (beads as f64).sqrt();
    modes.push(vec![inv_sqrt_b; beads]);
    let scale = (2.0 / beads as f64).sqrt();
    for k in 1..=k_max {
        if 2 * k >= beads {
            if 2 * k == beads {
                let mut v = vec![0.0; beads];
                for (bead, value) in v.iter_mut().enumerate() {
                    *value = if bead % 2 == 0 {
                        inv_sqrt_b
                    } else {
                        -inv_sqrt_b
                    };
                }
                modes.push(v);
            }
            break;
        }
        let mut vc = vec![0.0; beads];
        let mut vs = vec![0.0; beads];
        for bead in 0..beads {
            let angle = 2.0 * PI * (k * bead) as f64 / beads as f64;
            vc[bead] = scale * rgsafemath_core::cos_certified(angle);
            vs[bead] = scale * rgsafemath_core::sin_certified(angle);
        }
        modes.push(vc);
        modes.push(vs);
    }
    modes
}

fn prolongate_vector(coarse: &[f64], coarse_beads: usize, d: usize) -> Result<Vec<f64>, SiError> {
    let fine_beads = 2 * coarse_beads;
    let mut out = vec![0.0; fine_beads * d];
    let mut re_c = vec![0.0; coarse_beads];
    let mut im_c = vec![0.0; coarse_beads];
    let mut re_f = vec![0.0; fine_beads];
    let mut im_f = vec![0.0; fine_beads];
    let scale = 2.0_f64.sqrt();
    for a in 0..d {
        for bead in 0..coarse_beads {
            re_c[bead] = coarse[bead * d + a];
            im_c[bead] = 0.0;
        }
        crate::fft::fft_forward_reim(&mut re_c, &mut im_c)?;
        re_f.fill(0.0);
        im_f.fill(0.0);
        re_f[0] = 2.0 * re_c[0];
        im_f[0] = 2.0 * im_c[0];
        let half = coarse_beads / 2;
        for k in 1..half {
            re_f[k] = 2.0 * re_c[k];
            im_f[k] = 2.0 * im_c[k];
            re_f[fine_beads - k] = 2.0 * re_c[coarse_beads - k];
            im_f[fine_beads - k] = 2.0 * im_c[coarse_beads - k];
        }
        re_f[half] = re_c[half];
        im_f[half] = im_c[half];
        re_f[fine_beads - half] = re_c[half];
        im_f[fine_beads - half] = im_c[half];
        crate::fft::fft_inverse_reim(&mut re_f, &mut im_f)?;
        for bead in 0..fine_beads {
            out[bead * d + a] = scale * re_f[bead];
        }
    }
    Ok(out)
}

fn build_kernel<P: Pes>(
    input: &KernelInput<'_>,
    pes: &mut P,
    hvps: &mut u64,
) -> Result<KernelBasis, SiError> {
    let path = input.path;
    let beads = input.beads;
    let masses = input.masses;
    let dt = input.dt;
    let motion = input.motion;
    let coordinate_system = input.coordinate_system;
    let d = masses.len();
    let big = beads * d;
    let mut generators = Vec::new();
    if matches!(coordinate_system, CoordinateSystem::Molecular) {
        generators.extend(fragment_rigid_generators(
            &path[..d],
            beads,
            masses,
            pes,
            hvps,
        )?);
    }
    let rigid_count = generators.len();
    let orthogonal_velocity_norm = if let Some((velocity, _, _, _)) = motion {
        let projected = project_generators(velocity, &orthonormalize(generators.clone())?);
        Some(sqrt_up(projected.iter().fold(0.0_f64, |sum, value| {
            add_up(sum, mul_up(*value, *value))
        })))
    } else {
        None
    };
    let time_index =
        if let Some((velocity, _acceleration, _velocity_error, _acceleration_error)) = motion {
            let index = generators.len();
            generators.push(velocity.to_vec());
            Some(index)
        } else {
            None
        };
    let kernel = orthonormalize(generators)?;
    let enclosure = enclose_basis_gram(&kernel, big, "collective_basis_gram")?;
    let mut collective_residual = 0.0_f64;
    for (index, generator) in kernel.iter().take(rigid_count).enumerate() {
        let (image, rounding) =
            bounded_fluctuation_matvec(path, beads, masses, dt, generator, pes, hvps)?;
        let residual = sqrt_up(
            image
                .iter()
                .fold(0.0_f64, |sum, value| add_up(sum, mul_up(*value, *value))),
        );
        if !residual.is_finite() || !rounding.is_finite() {
            return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
                stage: std::borrow::Cow::Borrowed("rigid_collective_image"),
            }));
        }
        if residual > rounding {
            return Err(SiError::gamma2(Gamma2Refusal::ApproximateCollectiveMode {
                generator: CollectiveGenerator::RigidBody { index },
                residual,
                allowance: rounding,
            }));
        }
        collective_residual = add_up(collective_residual, add_up(residual, rounding));
    }
    if let Some(index) = time_index {
        let velocity = kernel.get(index).ok_or_else(|| {
            SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
                stage: std::borrow::Cow::Borrowed("time_translation_projection"),
            })
        })?;
        let (image, image_rounding) =
            bounded_spectral_fluctuation_matvec(path, beads, masses, dt, velocity, pes, hvps)?;
        let residual = sqrt_up(
            image
                .iter()
                .fold(0.0_f64, |sum, value| add_up(sum, mul_up(*value, *value))),
        );
        let velocity_norm = orthogonal_velocity_norm.ok_or_else(|| {
            SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
                stage: std::borrow::Cow::Borrowed("time_translation_projection"),
            })
        })?;
        if !strictly_positive(velocity_norm) {
            return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
                stage: std::borrow::Cow::Borrowed("time_translation_projection"),
            }));
        }
        if !residual.is_finite() || !image_rounding.is_finite() {
            return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
                stage: std::borrow::Cow::Borrowed("time_collective_image"),
            }));
        }
        if residual > image_rounding {
            return Err(SiError::gamma2(Gamma2Refusal::ApproximateCollectiveMode {
                generator: CollectiveGenerator::TimeTranslation,
                residual,
                allowance: image_rounding,
            }));
        }
        collective_residual = add_up(collective_residual, add_up(residual, image_rounding));
    }
    Ok(KernelBasis {
        vectors: kernel,
        gram_error: enclosure.gram_error,
        collective_residual,
    })
}

fn fragment_rigid_generators<P: Pes>(
    geom: &[f64],
    beads: usize,
    masses: &[f64],
    pes: &mut P,
    hvps: &mut u64,
) -> Result<Vec<Vec<f64>>, SiError> {
    let d = masses.len();
    // Two or more Cartesian atoms. `rigid_modes` already treats a diatomic
    // as linear, so this cut does not keep a second linearity test.
    let Some(atoms) = crate::spectral::cartesian_atoms(d).filter(|&atoms| atoms >= 2) else {
        return Err(SiError::gamma2(Gamma2Refusal::UnsupportedRigidDimension {
            dimensions: d,
        }));
    };
    // Prim's MST on Euclidean interatomic distances.
    let mut in_tree = vec![false; atoms];
    in_tree[0] = true;
    let mut edges: Vec<(f64, usize, usize)> = Vec::with_capacity(atoms - 1);
    for _ in 1..atoms {
        let mut best: Option<(f64, usize, usize)> = None;
        for u in 0..atoms {
            if !in_tree[u] {
                continue;
            }
            for v in 0..atoms {
                if in_tree[v] {
                    continue;
                }
                let mut dist2 = 0.0;
                for c in 0..3 {
                    let diff = geom[u * 3 + c] - geom[v * 3 + c];
                    dist2 += diff * diff;
                }
                if best.is_none_or(|candidate| dist2 < candidate.0) {
                    best = Some((dist2, u, v));
                }
            }
        }
        let (best_d, best_u, best_v) =
            best.ok_or_else(|| SiError::value("disconnected molecular geometry"))?;
        in_tree[best_v] = true;
        edges.push((best_d.sqrt(), best_u, best_v));
    }
    edges.sort_by(|left, right| right.0.total_cmp(&left.0));

    let mut accepted = Vec::new();
    for cut in 0..atoms {
        let mut adj = vec![Vec::new(); atoms];
        for &(_, u, v) in edges.iter().skip(cut) {
            adj[u].push(v);
            adj[v].push(u);
        }
        let mut seen = vec![false; atoms];
        let mut components = Vec::new();
        for start in 0..atoms {
            if seen[start] {
                continue;
            }
            let mut stack = vec![start];
            seen[start] = true;
            let mut comp = Vec::new();
            while let Some(u) = stack.pop() {
                comp.push(u);
                for &w in &adj[u] {
                    if !seen[w] {
                        seen[w] = true;
                        stack.push(w);
                    }
                }
            }
            components.push(comp);
        }
        let candidate = cluster_rigid_modes(geom, masses, &components)?;
        let mut all_zero = true;
        for v in &candidate {
            let jet = pes.directional(geom, v)?;
            *hvps = hvps
                .checked_add(1)
                .ok_or_else(|| SiError::runtime("HVP count wrapped"))?;
            let hv_norm = dot_vec(&jet.value, &jet.value).sqrt();
            let arithmetic = rounding_gamma(2 * d)?
                * jet
                    .value
                    .iter()
                    .fold(0.0_f64, |scale, value| scale.max(value.abs()))
                * (d as f64).sqrt();
            let zero_bar = (d as f64).sqrt() * jet.roundoff() + arithmetic;
            if !hv_norm.is_finite() || !zero_bar.is_finite() {
                return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
                    stage: std::borrow::Cow::Borrowed("rigid_generator_image"),
                }));
            }
            if hv_norm > zero_bar {
                all_zero = false;
                break;
            }
        }
        if all_zero {
            accepted = candidate;
        } else {
            break;
        }
    }

    let inv_sqrt_b = 1.0 / (beads as f64).sqrt();
    let mut tiled = Vec::with_capacity(accepted.len());
    for v in accepted {
        let mut full = vec![0.0; beads * d];
        for bead in 0..beads {
            for a in 0..d {
                full[bead * d + a] = inv_sqrt_b * v[a];
            }
        }
        tiled.push(full);
    }
    Ok(tiled)
}

fn cluster_rigid_modes(
    geom: &[f64],
    masses: &[f64],
    components: &[Vec<usize>],
) -> Result<Vec<Vec<f64>>, SiError> {
    let d = masses.len();
    let mut raw = Vec::new();
    for comp in components {
        for axis in 0..3 {
            let mut v = vec![0.0; d];
            for &atom in comp {
                v[atom * 3 + axis] = 1.0;
            }
            raw.push((length(&v), v));
        }
        if comp.len() >= 2 {
            let mut com = [0.0; 3];
            let mut mass = 0.0;
            for &atom in comp {
                let weight = masses[atom * 3];
                mass += weight;
                for c in 0..3 {
                    com[c] += weight * geom[atom * 3 + c];
                }
            }
            for coordinate in &mut com {
                *coordinate /= mass;
            }
            let mut turns = Vec::new();
            for axis in 0..3 {
                let mut v = vec![0.0; d];
                for &atom in comp {
                    let mut rel = [0.0; 3];
                    for c in 0..3 {
                        rel[c] = geom[atom * 3 + c] - com[c];
                    }
                    let turned = cross(axis, rel);
                    for c in 0..3 {
                        v[atom * 3 + c] = turned[c];
                    }
                }
                turns.push((length(&v), v));
            }
            // A straight fragment next to an axis hardly moves in the turn about it. That
            // turn is one of the other two but for their rounding, so it comes last and
            // is compared with them.
            turns.sort_by(|a, b| b.0.total_cmp(&a.0));
            let longest = turns[0].0;
            raw.extend(turns.into_iter().map(|(_, turn)| (longest, turn)));
        }
    }
    orthonormalize_against(raw)
}

struct MatsubaraPrecond {
    beads: usize,
    d: usize,
    kernel: Vec<Vec<f64>>,
    inv_sqrt_blocks: Vec<Vec<f64>>,
    sqrt_blocks: Vec<Vec<f64>>,
}

impl MatsubaraPrecond {
    fn build(
        h_mean: &[f64],
        beads: usize,
        masses: &[f64],
        dt: f64,
        kernel: &[Vec<f64>],
    ) -> Result<Self, SiError> {
        let d = masses.len();
        let mut mass_iter = masses.iter().copied();
        let mut min_mass = mass_iter
            .next()
            .ok_or_else(|| SiError::value("Gamma2 preconditioner masses"))?;
        for mass in mass_iter {
            min_mass = min_mass.min(mass);
        }
        let generator_scale = min_mass / dt * (2.0 * PI / beads as f64).powi(2);

        // Extract constant-in-bead zero modes (k = 0) from kernel so A_0 never inverts roundoff.
        let mut k0_raw = Vec::new();
        let inv_sqrt_b = 1.0 / (beads as f64).sqrt();
        for zk in kernel {
            let mut mean = vec![0.0; d];
            let mut rest_sq = 0.0;
            for bead in 0..beads {
                for a in 0..d {
                    mean[a] += inv_sqrt_b * zk[bead * d + a];
                }
            }
            for bead in 0..beads {
                for a in 0..d {
                    let diff = zk[bead * d + a] - inv_sqrt_b * mean[a];
                    rest_sq += diff * diff;
                }
            }
            let rest_bar = rounding_gamma(
                beads
                    .checked_mul(d)
                    .and_then(|count| count.checked_mul(8))
                    .ok_or_else(|| SiError::runtime("rotation operation count wrapped"))?,
            )?;
            if rest_sq <= rest_bar * rest_bar {
                k0_raw.push(mean);
            }
        }
        let k0_basis = orthonormalize(k0_raw)?;

        let half = beads / 2;
        let mut inv_sqrt_blocks = Vec::with_capacity(half + 1);
        let mut sqrt_blocks = Vec::with_capacity(half + 1);
        for k in 0..=half {
            let frequency = 2.0 * PI * k as f64 / beads as f64;
            let s2 = frequency * frequency / dt;
            let mut ak = h_mean.to_vec();
            for a in 0..d {
                ak[a * d + a] += masses[a] * s2;
            }
            if k == 0 && !k0_basis.is_empty() {
                // Deflate k=0 kernel from A_0. The generator block receives the
                // first nonzero free-ring eigenvalue; it is projected away by
                // every Green application and only makes the preconditioner invertible.
                let mut p_mat = vec![0.0; d * d];
                for a in 0..d {
                    p_mat[a * d + a] = 1.0;
                }
                for q in &k0_basis {
                    for a in 0..d {
                        for b in 0..d {
                            p_mat[a * d + b] -= q[a] * q[b];
                        }
                    }
                }
                let mut pap = vec![0.0; d * d];
                for a in 0..d {
                    for b in 0..d {
                        let mut sum = 0.0;
                        for i in 0..d {
                            for j in 0..d {
                                sum += p_mat[a * d + i] * ak[i * d + j] * p_mat[j * d + b];
                            }
                        }
                        pap[a * d + b] = sum;
                    }
                }
                for q in &k0_basis {
                    for a in 0..d {
                        for b in 0..d {
                            pap[a * d + b] += generator_scale * q[a] * q[b];
                        }
                    }
                }
                ak = pap;
            }
            let (evals, evecs) = linalg::eigh(&ak, d)?;
            let mut block_inv = vec![0.0; d * d];
            let mut block_fwd = vec![0.0; d * d];
            for j in 0..d {
                let lam = evals[j].abs();
                if lam == 0.0 {
                    return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
                        stage: std::borrow::Cow::Borrowed("matsubara_preconditioner"),
                    }));
                }
                let sq = lam.sqrt();
                let inv_sq = 1.0 / sq;
                for a in 0..d {
                    let va_inv = evecs[a * d + j] * inv_sq;
                    let va_fwd = evecs[a * d + j] * sq;
                    for b in a..d {
                        let eb = evecs[b * d + j];
                        let val_inv = va_inv * eb;
                        let val_fwd = va_fwd * eb;
                        block_inv[a * d + b] += val_inv;
                        block_fwd[a * d + b] += val_fwd;
                        if a != b {
                            block_inv[b * d + a] += val_inv;
                            block_fwd[b * d + a] += val_fwd;
                        }
                    }
                }
            }
            inv_sqrt_blocks.push(block_inv);
            sqrt_blocks.push(block_fwd);
        }
        Ok(Self {
            beads,
            d,
            kernel: kernel.to_vec(),
            inv_sqrt_blocks,
            sqrt_blocks,
        })
    }

    fn apply_blocks(&self, direction: &[f64], forward_sqrt: bool) -> Result<Vec<f64>, SiError> {
        let beads = self.beads;
        let d = self.d;
        let blocks = if forward_sqrt {
            &self.sqrt_blocks
        } else {
            &self.inv_sqrt_blocks
        };
        let mut out = vec![0.0; beads * d];
        let mut re_all = vec![0.0; beads * d];
        let mut im_all = vec![0.0; beads * d];
        let mut re = vec![0.0; beads];
        let mut im = vec![0.0; beads];
        for axis in 0..d {
            for bead in 0..beads {
                re[bead] = direction[bead * d + axis];
                im[bead] = 0.0;
            }
            crate::fft::fft_forward_reim(&mut re, &mut im)?;
            for k in 0..beads {
                re_all[k * d + axis] = re[k];
                im_all[k * d + axis] = im[k];
            }
        }
        let mut re_out = vec![0.0; beads * d];
        let mut im_out = vec![0.0; beads * d];
        for k in 0..beads {
            let k_sym = k.min(beads - k);
            let block = &blocks[k_sym];
            let rk = &re_all[k * d..(k + 1) * d];
            let ik = &im_all[k * d..(k + 1) * d];
            let rok = &mut re_out[k * d..(k + 1) * d];
            let iok = &mut im_out[k * d..(k + 1) * d];
            for a in 0..d {
                let row = &block[a * d..(a + 1) * d];
                let mut sr = 0.0;
                let mut si = 0.0;
                for b in 0..d {
                    sr += row[b] * rk[b];
                    si += row[b] * ik[b];
                }
                rok[a] = sr;
                iok[a] = si;
            }
        }
        for axis in 0..d {
            for k in 0..beads {
                re[k] = re_out[k * d + axis];
                im[k] = im_out[k * d + axis];
            }
            crate::fft::fft_inverse_reim(&mut re, &mut im)?;
            for bead in 0..beads {
                out[bead * d + axis] = re[bead];
            }
        }
        Ok(out)
    }

    fn apply(&self, direction: &[f64]) -> Result<Vec<f64>, SiError> {
        let perp = project_generators(direction, &self.kernel);
        let scaled = self.apply_blocks(&perp, false)?;
        let mut out = project_generators(&scaled, &self.kernel);
        for i in 0..direction.len() {
            out[i] += direction[i] - perp[i];
        }
        Ok(out)
    }
}

fn curvature_shift<P: Pes>(
    path: &[f64],
    beads: usize,
    masses: &[f64],
    dt: f64,
    kernel: &[Vec<f64>],
    pes: &mut P,
    hvps: &mut u64,
) -> Result<(MatsubaraPrecond, Vec<f64>), SiError> {
    let d = masses.len();
    let mut h_mean = vec![0.0; d * d];
    let mut h_diag_mean = vec![0.0; d];
    for axis in 0..d {
        let mut unit = vec![0.0; beads * d];
        for bead in 0..beads {
            unit[bead * d + axis] = 1.0;
        }
        let jet = pes.directional(path, &unit)?;
        *hvps = hvps
            .checked_add(beads as u64)
            .ok_or_else(|| SiError::runtime("HVP count wrapped"))?;
        if jet.value.len() != beads * d {
            return Err(SiError::runtime(
                "the curvature product has the wrong length",
            ));
        }
        for b in 0..d {
            let mut sum = 0.0;
            for bead in 0..beads {
                sum += dt * jet.value[bead * d + b];
            }
            h_mean[b * d + axis] = sum / beads as f64;
        }
        h_diag_mean[axis] = h_mean[axis * d + axis];
    }
    for a in 0..d {
        for b in (a + 1)..d {
            let sym = 0.5 * (h_mean[a * d + b] + h_mean[b * d + a]);
            h_mean[a * d + b] = sym;
            h_mean[b * d + a] = sym;
        }
    }
    let precond = MatsubaraPrecond::build(&h_mean, beads, masses, dt, kernel)?;
    Ok((precond, h_diag_mean))
}

struct PrimedSystem<'a> {
    operator: TailOperator<'a>,
    precond: &'a MatsubaraPrecond,
    inverse_norm: f64,
}

struct GreenSolution {
    value: Vec<f64>,
    error_norm: f64,
}

fn solve_primed_with_guess<P: Pes>(
    system: &PrimedSystem<'_>,
    rhs: &[f64],
    guess: Option<&[f64]>,
    pes: &mut P,
    hvps: &mut u64,
) -> Result<GreenSolution, SiError> {
    let operator = &system.operator;
    let rhs_proj = project_generators(rhs, operator.kernel);
    let big = rhs_proj.len();
    let bnorm = dot_vec(&rhs_proj, &rhs_proj).sqrt();
    let tol = rounding_gamma(
        64usize
            .checked_mul(big)
            .ok_or_else(|| SiError::runtime("linear solve operation count wrapped"))?,
    )?;
    let (x0, effective_rhs, eff_tol) = if let Some(g) = guess {
        let g_proj = project_generators(g, operator.kernel);
        let ag = primed_matvec(operator, &g_proj, pes, hvps)?;
        let mut residual = vec![0.0; big];
        for i in 0..big {
            residual[i] = rhs_proj[i] - ag[i];
        }
        let rnorm = dot_vec(&residual, &residual).sqrt();
        if rnorm <= tol * bnorm {
            return enclose_green_solution(system, &rhs_proj, g_proj, pes, hvps);
        }
        let scaled_tol = if rnorm > 0.0 {
            tol * bnorm / rnorm
        } else {
            tol
        };
        (Some(g_proj), residual, scaled_tol)
    } else {
        (None, rhs_proj.clone(), tol)
    };
    let outcome = crate::galerkin::minres_open_scaled(
        |direction| primed_matvec(operator, direction, pes, hvps),
        &effective_rhs,
        eff_tol,
        |direction| system.precond.apply(direction),
    )?;
    let mut solution = match outcome {
        crate::galerkin::MinresOutcome::Converged(value)
        | crate::galerkin::MinresOutcome::ZeroRhs(value) => value,
        crate::galerkin::MinresOutcome::OnTrustBoundary(_) => {
            return Err(SiError::gamma2(Gamma2Refusal::InsufficientRefinement {
                stage: std::borrow::Cow::Borrowed("green_trust_boundary"),
            }));
        }
        crate::galerkin::MinresOutcome::Breakdown { residual, .. } => {
            return Err(SiError::gamma2(Gamma2Refusal::LinearSolve {
                stage: std::borrow::Cow::Borrowed("green_breakdown"),
                residual,
            }));
        }
        crate::galerkin::MinresOutcome::Exhausted { residual, .. } => {
            return Err(SiError::gamma2(Gamma2Refusal::LinearSolve {
                stage: std::borrow::Cow::Borrowed("green_exhausted"),
                residual,
            }));
        }
    };
    if let Some(g_proj) = x0 {
        for i in 0..big {
            solution[i] += g_proj[i];
        }
    }
    let projected = project_generators(&solution, operator.kernel);
    enclose_green_solution(system, &rhs_proj, projected, pes, hvps)
}

fn enclose_green_solution<P: Pes>(
    system: &PrimedSystem<'_>,
    rhs: &[f64],
    value: Vec<f64>,
    pes: &mut P,
    hvps: &mut u64,
) -> Result<GreenSolution, SiError> {
    let (image, image_error) = bounded_primed_matvec(&system.operator, &value, pes, hvps)?;
    let mut residual_sq = 0.0_f64;
    for (target, observed) in rhs.iter().zip(&image) {
        let difference = TwoFloat::from(*target) - TwoFloat::from(*observed);
        let component = add_up(difference.hi().abs(), difference.lo().abs());
        residual_sq = add_up(residual_sq, mul_up(component, component));
    }
    let residual = add_up(sqrt_up(residual_sq), image_error);
    let error_norm = mul_up(system.inverse_norm, residual);
    if !error_norm.is_finite() {
        return Err(SiError::gamma2(Gamma2Refusal::NumericalEnclosure {
            stage: std::borrow::Cow::Borrowed("green_solution"),
        }));
    }
    Ok(GreenSolution { value, error_norm })
}

fn apply_fluctuation<P: Pes>(
    path: &[f64],
    beads: usize,
    masses: &[f64],
    dt: f64,
    direction: &[f64],
    pes: &mut P,
    hvps: &mut u64,
) -> Result<Vec<f64>, SiError> {
    let d = masses.len();
    let mut image = kinetic_apply(direction, beads, masses, dt)?;
    let jet = pes.directional(path, direction)?;
    *hvps = hvps
        .checked_add(beads as u64)
        .ok_or_else(|| SiError::runtime("HVP count wrapped"))?;
    if jet.value.len() != beads * d {
        return Err(SiError::runtime(
            "the fluctuation product has the wrong length",
        ));
    }
    for (slot, value) in image.iter_mut().zip(&jet.value) {
        *slot += dt * value;
    }
    Ok(image)
}

fn primed_matvec<P: Pes>(
    operator: &TailOperator<'_>,
    direction: &[f64],
    pes: &mut P,
    hvps: &mut u64,
) -> Result<Vec<f64>, SiError> {
    let projected = project_generators(direction, operator.kernel);
    let image = apply_fluctuation(
        operator.path,
        operator.beads,
        operator.masses,
        operator.dt,
        &projected,
        pes,
        hvps,
    )?;
    let mut result = project_generators(&image, operator.kernel);
    for i in 0..direction.len() {
        result[i] += direction[i] - projected[i];
    }
    Ok(result)
}

fn kinetic_apply(
    direction: &[f64],
    beads: usize,
    masses: &[f64],
    dt: f64,
) -> Result<Vec<f64>, SiError> {
    let d = masses.len();
    let beta = dt * beads as f64;
    let omega = 2.0 * PI / beta;
    let mut out = vec![0.0; direction.len()];
    let mut re = vec![0.0; beads];
    let mut im = vec![0.0; beads];
    for axis in 0..d {
        for bead in 0..beads {
            re[bead] = direction[bead * d + axis];
            im[bead] = 0.0;
        }
        crate::fft::fft_forward_reim(&mut re, &mut im)?;
        for mode in 0..beads {
            let signed = if mode <= beads / 2 {
                mode as f64
            } else {
                -((beads - mode) as f64)
            };
            let eigenvalue = dt * masses[axis] * (omega * signed).powi(2);
            re[mode] *= eigenvalue;
            im[mode] *= eigenvalue;
        }
        crate::fft::fft_inverse_reim(&mut re, &mut im)?;
        for bead in 0..beads {
            out[bead * d + axis] = re[bead];
        }
    }
    Ok(out)
}

fn cross(axis: usize, relative: [f64; 3]) -> [f64; 3] {
    match axis {
        0 => [0.0, -relative[2], relative[1]],
        1 => [relative[2], 0.0, -relative[0]],
        _ => [-relative[1], relative[0], 0.0],
    }
}

/// A vector of which less than this share is new is rounding, such as the turn of a
/// straight fragment about its own axis.
const SMALLEST_NEW_SHARE: f64 = 1e-10;

fn orthonormalize(vectors: Vec<Vec<f64>>) -> Result<Vec<Vec<f64>>, SiError> {
    orthonormalize_against(vectors.into_iter().map(|v| (length(&v), v)).collect())
}

/// Each vector comes with the length that its new part is a share of.
fn orthonormalize_against(vectors: Vec<(f64, Vec<f64>)>) -> Result<Vec<Vec<f64>>, SiError> {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for (whole, mut vector) in vectors {
        // Twice, for a vector that is almost dependent on those before it.
        for _ in 0..2 {
            for previous in &basis {
                let dot = dot_vec(previous, &vector);
                for (component, along) in vector.iter_mut().zip(previous) {
                    *component -= dot * along;
                }
            }
        }
        let norm = length(&vector);
        if norm <= SMALLEST_NEW_SHARE * whole {
            continue;
        }
        for component in &mut vector {
            *component /= norm;
        }
        basis.push(vector);
    }
    Ok(basis)
}

fn length(vector: &[f64]) -> f64 {
    dot_vec(vector, vector).sqrt()
}

fn vectors_scale(basis: &[Vec<f64>], vector: &[f64]) -> f64 {
    let mut scale = 0.0_f64;
    for value in vector {
        scale = scale.max(value.abs());
    }
    for previous in basis {
        for value in previous {
            scale = scale.max(value.abs());
        }
    }
    scale
}

fn dot_vec(left: &[f64], right: &[f64]) -> f64 {
    let value = left
        .iter()
        .zip(right)
        .fold(TwoFloat::from(0.0), |sum, (a, b)| {
            sum + TwoFloat::from(*a) * TwoFloat::from(*b)
        });
    precise_value(value)
}

fn project_generators(vector: &[f64], generators: &[Vec<f64>]) -> Vec<f64> {
    let mut out = vector.to_vec();
    for generator in generators {
        let overlap = dot_vec(generator, &out);
        for (component, along) in out.iter_mut().zip(generator) {
            *component -= overlap * along;
        }
    }
    out
}

fn project_generators_with_scale(vector: &[f64], generators: &[Vec<f64>]) -> (Vec<f64>, f64) {
    let mut out = vector.to_vec();
    let mut scale = 0.0_f64;
    for generator in generators {
        let overlap = dot_vec(generator, &out);
        let overlap_scale = generator
            .iter()
            .zip(&out)
            .fold(0.0_f64, |sum, (along, component)| {
                add_up(sum, mul_up(along.abs(), component.abs()))
            });
        for (component, along) in out.iter_mut().zip(generator) {
            let projection = overlap * along;
            scale = add_up(
                scale,
                add_up(
                    component.abs(),
                    add_up(mul_up(overlap_scale, along.abs()), projection.abs()),
                ),
            );
            *component -= projection;
        }
    }
    (out, scale)
}

/// Semiclassical `ln κ` from the orbit's action and kinetic weight.
pub fn eckart_semiclassical(mass: f64, width: f64, height: f64, b: f64) -> Result<f64, SiError> {
    let (action, kinetic) = eckart_orbit(mass, width, height, b)?;
    if !strictly_positive(kinetic) {
        return Err(SiError::runtime("the Eckart orbit has no kinetic weight"));
    }
    let phase = 0.5 * rgsafemath_core::ln_certified(2.0 * PI * kinetic);
    let rate = phase - action;
    if !rate.is_finite() {
        return Err(SiError::runtime(
            "the Eckart semiclassical rate was not finite",
        ));
    }
    Ok(rate)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Rational(i128, i128);

    impl Rational {
        fn new(p: i128, q: i128) -> Self {
            fn gcd(a: i128, b: i128) -> i128 {
                if b == 0 {
                    a.abs()
                } else {
                    gcd(b, a % b)
                }
            }
            assert_ne!(q, 0, "a rational needs a nonzero denominator");
            let g = gcd(p, q) * q.signum();
            Rational(p / g, q / g)
        }
        fn add(self, o: Self) -> Self {
            Self::new(self.0 * o.1 + o.0 * self.1, self.1 * o.1)
        }
        fn mul(self, o: Self) -> Self {
            Self::new(self.0 * o.0, self.1 * o.1)
        }
        fn neg(self) -> Self {
            Self::new(-self.0, self.1)
        }
    }

    /// Power series in `g` through `g²`.
    type G2 = [Rational; 3];

    fn g2_mul(a: G2, b: G2) -> G2 {
        let zero = Rational::new(0, 1);
        let mut out = [zero; 3];
        for i in 0..3 {
            for j in 0..3 - i {
                out[i + j] = out[i + j].add(a[i].mul(b[j]));
            }
        }
        out
    }

    #[test]
    fn jentschura_zinn_justin_d_and_a_give_the_printed_splitting_series() {
        // math-ph/0103010 eqs. (3)–(4) through g²:
        // D = E + g(3E² + 1/4) + g²(35E³ + 25E/4),
        // A = 1/(3g) + g(17E² + 19/12) + g²(227E³ + 187E/4).
        // The ground pair sits at D(E₀) = 1/2, and ΔE ∝ e^{-A(E₀)/2} / ∂_E D(E₀).
        let r = Rational::new;
        let zero = r(0, 1);
        // E₀ = 1/2 + e₁ g + e₂ g²: order g gives e₁ + 3/4 + 1/4 = 0; order g² gives
        // e₂ + 6 (1/2) e₁ + 35/8 + 25/8 = 0.
        let e1 = r(-1, 1);
        let e2 = r(3, 1).neg().mul(e1).add(r(-60, 8));
        assert_eq!(e2, r(-9, 2));
        let e: G2 = [r(1, 2), e1, e2];
        let e_sq = g2_mul(e, e);
        let e_cu = g2_mul(e_sq, e);
        // D(E₀) = 1/2 through g².
        let d = [
            e[0],
            e[1].add(r(3, 1).mul(e_sq[0])).add(r(1, 4)),
            e[2].add(r(3, 1).mul(e_sq[1]))
                .add(r(35, 1).mul(e_cu[0]))
                .add(r(25, 4).mul(e[0])),
        ];
        assert_eq!(d, [r(1, 2), zero, zero]);
        // ∂_E D = 1 + 6 g E + g² (105 E² + 25/4).
        let slope: G2 = [
            r(1, 1),
            r(6, 1).mul(e[0]),
            r(6, 1).mul(e[1]).add(r(105, 1).mul(e_sq[0])).add(r(25, 4)),
        ];
        // A/2 - 1/(6g) = a₁ g + a₂ g².
        let a1 = r(1, 2).mul(r(17, 1).mul(e_sq[0]).add(r(19, 12)));
        let a2 = r(1, 2).mul(
            r(17, 1)
                .mul(e_sq[1])
                .add(r(227, 1).mul(e_cu[0]))
                .add(r(187, 4).mul(e[0])),
        );
        // e^{-a₁ g - a₂ g²} and 1/(∂_E D) through g².
        let exponential: G2 = [r(1, 1), a1.neg(), a1.mul(a1).mul(r(1, 2)).add(a2.neg())];
        let inverse: G2 = [
            r(1, 1),
            slope[1].neg(),
            slope[1].mul(slope[1]).add(slope[2].neg()),
        ];
        let series = g2_mul(exponential, inverse);
        assert_eq!(series, [r(1, 1), r(-71, 12), r(-6299, 288)]);
        assert!((quartic_relative(0.1) + 71.0 / 120.0).abs() < 1.0e-15);
        // The derived g² coefficient against the function; each side rounds
        // a quotient and two products.
        let second = series[2].0 as f64 / series[2].1 as f64;
        for g in [0.004, 0.01, 0.1, 1.0] {
            let derived = second * g * g;
            let got = quartic_relative_second(g);
            assert!(
                (got - derived).abs() <= 6.0 * f64::EPSILON * derived.abs(),
                "g {g}: quartic_relative_second {got:e}, derived {derived:e}"
            );
        }
    }

    /// `1/d` to double-double: one Newton step from the `f64` reciprocal.
    /// `TwoFloat / TwoFloat` in twofloat 0.8.4 forms `1 - d_hi t` without an
    /// FMA and is only good to about one `f64` ulp.
    fn reciprocal(d: TwoFloat) -> TwoFloat {
        let x = TwoFloat::from(1.0 / d.hi());
        x + x * (TwoFloat::from(1.0) - d * x)
    }

    /// Parity mismatch at `q = 1/2` of the Numerov solution of
    /// `ψ'' = (2/g)(V/g - E) ψ` from `q = -0.9`, normalised in the well.
    fn parity_mismatch(g: f64, energy: TwoFloat, steps: usize, odd: bool) -> TwoFloat {
        let one = TwoFloat::from(1.0);
        let left = TwoFloat::from(-0.9);
        let h = (TwoFloat::from(0.5) - left) / steps as f64;
        let h2 = h * h / 12.0;
        let f = |k: usize| {
            let q = left + h * k as f64;
            let v = q * q * (one - q) * (one - q) * 0.5;
            (v / g - energy) / g * 2.0
        };
        let mut psi = vec![TwoFloat::from(0.0), TwoFloat::from(1.0e-30)];
        let mut fs = vec![f(0), f(1)];
        for k in 1..=steps {
            fs.push(f(k + 1));
            let next = (psi[k] * 2.0 * (one + h2 * fs[k] * 5.0)
                - psi[k - 1] * (one - h2 * fs[k - 1]))
                * reciprocal(one - h2 * fs[k + 1]);
            psi.push(next);
        }
        let well = reciprocal(psi[(0.9 / f64::from(h)).round() as usize].abs());
        if odd {
            psi[steps] * well
        } else {
            (psi[steps + 1] - psi[steps - 1]) * well
        }
    }

    /// Bisection of a sign-changing `TwoFloat` bracket to the last midpoint that
    /// is strictly inside the bracket. It stays separate: the other searches
    /// use `f64`, a fixed step count, a three-way class, or a predicate.
    fn bisect(
        mut a: TwoFloat,
        mut b: TwoFloat,
        mut f: impl FnMut(TwoFloat) -> TwoFloat,
    ) -> TwoFloat {
        let fa = f64::from(f(a));
        let fb = f64::from(f(b));
        assert!(
            fa * fb < 0.0,
            "the bracket [{:e}, {:e}] has no sign change",
            f64::from(a),
            f64::from(b)
        );
        loop {
            let c = (a + b) * 0.5;
            if !(c > a && c < b) {
                return c;
            }
            if f64::from(f(c)) * fa > 0.0 {
                a = c;
            } else {
                b = c;
            }
        }
    }

    #[test]
    fn quartic_double_well_splitting_shows_the_g_squared_term() {
        // Parity shooting of H = -(g/2) ∂² + V/g, V = ½ q² (1 - q)², about
        // q = 1/2 in double-double, Richardson over the Numerov step, against
        // ΔE₀ = (2/√(π g)) e^{-1/(6g)} (1 - 71/12 g + c₂ g² + c₃ g³ + …).
        let splitting = |g: f64, steps: usize| -> TwoFloat {
            let lead = 2.0 / (PI * g).sqrt() * (-1.0 / (6.0 * g)).exp();
            let guess = 0.5 - g - 4.5 * g * g;
            let even = bisect(
                TwoFloat::from(guess - 0.3 * g),
                TwoFloat::from(guess + 0.3 * g),
                |e| parity_mismatch(g, e, steps, false),
            );
            let odd = bisect(
                even + TwoFloat::from(0.1 * lead),
                even + TwoFloat::from(10.0 * lead),
                |e| parity_mismatch(g, e, steps, true),
            );
            odd - even
        };
        let couplings: [f64; 6] = [0.004, 0.005, 0.006, 0.007, 0.008, 0.01];
        let mut residuals = Vec::new();
        for g in couplings {
            let steps = (1.4 / (0.02 * g.sqrt())) as usize;
            let coarse = splitting(g, steps);
            let fine = splitting(g, 2 * steps);
            let extrapolated = fine + (fine - coarse) / 15.0;
            let lead = 2.0 / (PI * g).sqrt() * (-1.0 / (6.0 * g)).exp();
            let ratio = f64::from(extrapolated) / lead;
            let change = f64::from(fine - coarse) / f64::from(fine);
            assert!(
                change.abs() < 1.0e-5,
                "g {g}: Numerov step change {change:e}, coarse {:e} fine {:e}",
                f64::from(coarse),
                f64::from(fine)
            );
            residuals.push((ratio - 1.0 - quartic_relative(g)) / (g * g));
            eprintln!(
                "g {g}: ΔE {:.15e} step change {change:.1e} (R - 1 + 71/12 g)/g² {:.9}",
                f64::from(extrapolated),
                residuals.last().unwrap()
            );
        }
        // (R - 1 + 71g/12)/g² = c₂ + c₃ g + …, least squares through g³ and
        // through g²; the change in c₂ between the two is its truncation.
        let fit = |terms: usize| -> Vec<f64> {
            let scale = couplings[0];
            let mut normal = vec![0.0; terms * terms];
            let mut rhs = vec![0.0; terms];
            for (g, y) in couplings.iter().zip(&residuals) {
                let basis: Vec<f64> = (0..terms).map(|k| (g / scale).powi(k as i32)).collect();
                for a in 0..terms {
                    rhs[a] += basis[a] * y;
                    for b in 0..terms {
                        normal[a * terms + b] += basis[a] * basis[b];
                    }
                }
            }
            let sol = linalg::solve(&normal, terms, &rhs).expect("fit");
            (0..terms).map(|k| sol[k] / scale.powi(k as i32)).collect()
        };
        let cubic = fit(4);
        let quadratic = fit(3);
        let truncation = (cubic[0] - quadratic[0]).abs();
        eprintln!(
            "fitted c₂ {:.6} (through g²: {:.6}, truncation {truncation:.2e}) c₃ {:.3}",
            cubic[0], quadratic[0], cubic[1]
        );
        for g in couplings {
            let shot = cubic[0] * g * g;
            let got = quartic_relative_second(g);
            eprintln!("g {g}: shooting c₂ g² {shot:.9e} quartic_relative_second {got:.9e}");
            assert!(
                (got - shot).abs() <= truncation * g * g,
                "g {g}: quartic_relative_second {got:e} against shooting {shot:e} ± {:e}",
                truncation * g * g
            );
        }
    }
    use crate::pes::{DirectionalProduct, PesDeriv};

    #[test]
    fn directed_rounding_zero_shortcuts_do_not_swallow_nonfinite_inputs() {
        assert!(mul_up(0.0, f64::NAN).is_nan());
        assert!(mul_up(f64::INFINITY, 0.0).is_nan());
        assert!(div_up(0.0, 0.0).is_nan());
        assert!(div_up(0.0, f64::NAN).is_nan());
        assert_eq!(mul_up(0.0, 2.0), 0.0);
        assert_eq!(div_up(0.0, 2.0), 0.0);
    }

    #[test]
    fn cumulant_resummation_uses_the_first_log_cumulant() {
        let correction = cumulant_resummed_first_order(-0.25, 1.0).expect("convergent correction");
        assert_eq!(correction.expansion_parameter, -0.25);
        assert_eq!(correction.first_order_factor, 0.75);
        assert_eq!(correction.first_order_log, 0.75_f64.ln());
        assert_eq!(correction.resummed_factor, (-0.25_f64).exp());
        assert_eq!(correction.resummed_log, -0.25);
    }

    #[test]
    fn cumulant_refuses_an_unresolved_gamma2_estimate() {
        let estimate = Gamma2Estimate {
            value: 0.1,
            refinement_step: 1.0,
            stationarity_error: 0.0,
            hvps: 0,
            jets: 0,
        };
        assert!(matches!(
            cumulant_resummed_estimate(estimate, 1.0),
            Err(SiError::Gamma2(Gamma2Refusal::AsymptoticRate {
                stage: std::borrow::Cow::Borrowed("cumulant_input"),
            }))
        ));
    }

    #[test]
    fn cumulant_refuses_a_finite_sub_target_estimate() {
        let estimate = Gamma2Estimate {
            value: 0.1,
            refinement_step: 0.0,
            stationarity_error: 0.0,
            hvps: 0,
            jets: 0,
        };
        assert!(estimate.refinement_step <= GAMMA2_LN_KAPPA_TARGET);
        assert!(matches!(
            cumulant_resummed_estimate(estimate, 1.0),
            Err(SiError::Gamma2(Gamma2Refusal::AsymptoticRate {
                stage: std::borrow::Cow::Borrowed("cumulant_input"),
            }))
        ));
    }

    #[test]
    fn logarithmic_convergence_disk_is_a_typed_refusal() {
        for gamma_1 in [-1.0, 1.0, 2.0] {
            assert!(matches!(
                cumulant_resummed_first_order(gamma_1, 1.0),
                Err(SiError::Gamma2(
                    Gamma2Refusal::ExpansionParameter { value }
                )) if value == gamma_1
            ));
        }
    }

    #[test]
    fn sharp_cutoff_richardson_uses_first_order_tail() {
        let (value, refinement, stationarity) = first_order_richardson(
            TwoFloat::from(1.0),
            10.0,
            2.0,
            TwoFloat::from(2.0),
            20.0,
            3.0,
        )
        .expect("finite Richardson estimate");
        assert_eq!(value, 3.0);
        assert!(refinement >= 51.0);
        assert!(stationarity >= 8.0);
    }

    fn integer_power(base: f64, exp: u32) -> f64 {
        let mut value = 1.0_f64;
        for _ in 0..exp {
            value *= base;
        }
        value
    }

    #[test]
    fn an_oscillatory_tail_is_refused_when_a_certificate_is_requested() {
        let scale = 1.0e-4;
        let samples: Vec<f64> = (0..4)
            .map(|n| scale * (integer_power(0.42, n) + 0.05 * integer_power(-0.05, n)))
            .collect();
        let extrapolant = |coarse: f64, fine: f64| 2.0 * fine - coarse;
        let oldest = extrapolant(samples[0], samples[1]);
        let middle = extrapolant(samples[1], samples[2]);
        let newest = extrapolant(samples[2], samples[3]);
        let first_gap = (middle - oldest).abs();
        let second_gap = (newest - middle).abs();
        let first_step = middle - oldest;
        let second_step = newest - middle;
        assert!(first_gap > 0.0 && second_gap < first_gap);
        assert_eq!(first_step.signum(), second_step.signum());
        let ratio_first = (samples[2] - samples[1]) / (samples[1] - samples[0]);
        let ratio_second = (samples[3] - samples[2]) / (samples[2] - samples[1]);
        assert!((ratio_first - 0.5).abs() <= 0.125);
        assert!((ratio_second - 0.5).abs() <= 0.125);
        assert!((ratio_first - ratio_second).abs() <= 0.125);
        let charged = first_gap / (1.0 - second_gap / first_gap);
        let true_error = oldest.abs();
        assert!(charged < true_error);
        assert!(charged < GAMMA2_LN_KAPPA_TARGET);
        assert!(matches!(
            certified_observed_tail(&samples),
            Err(SiError::Gamma2(Gamma2Refusal::AsymptoticRate {
                stage: std::borrow::Cow::Borrowed("bead_refinement"),
            }))
        ));
    }

    #[test]
    fn a_constant_plateau_is_refused_when_a_certificate_is_requested() {
        let samples = [1.0_f64, 1.0, 1.0, 1.0];
        let (value, refinement, stationarity) = first_order_richardson(
            TwoFloat::from(samples[2]),
            0.0,
            0.0,
            TwoFloat::from(samples[3]),
            0.0,
            0.0,
        )
        .expect("a finite plateau diagnostic");
        assert_eq!(value, 1.0);
        assert_eq!(refinement, 0.0);
        assert_eq!(stationarity, 0.0);
        assert!(refinement <= GAMMA2_LN_KAPPA_TARGET);
        assert!(matches!(
            certified_observed_tail(&samples),
            Err(SiError::Gamma2(Gamma2Refusal::AsymptoticRate {
                stage: std::borrow::Cow::Borrowed("bead_refinement"),
            }))
        ));
    }

    struct PrescribedGradient {
        nonfinite: bool,
    }

    impl Pes for PrescribedGradient {
        fn evaluate(&mut self, _xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let mut gradient: Vec<f64> = (0..n_geom)
                .flat_map(|bead| {
                    let value = if bead % 2 == 0 { 1.0 } else { -1.0 };
                    std::iter::repeat_n(value, n_dof)
                })
                .collect();
            if self.nonfinite {
                gradient[0] = f64::NAN;
            }
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: (deriv >= 1).then_some(gradient),
                hessian: None,
            }
        }

        fn directional(
            &mut self,
            _x: &[f64],
            _direction: &[f64],
        ) -> Result<DirectionalProduct, SiError> {
            Err(SiError::runtime("unused prescribed-gradient HVP"))
        }
    }

    #[test]
    fn stationarity_measures_collocation_components_outside_the_cosine_adjoint() {
        let mut pes = PrescribedGradient { nonfinite: false };
        assert!(matches!(
            require_stationary_action(&[0.0; 8], 8, &[1.0], 1.0, &mut pes),
            Err(SiError::Gamma2(
                Gamma2Refusal::NonstationaryAction { residual, .. }
            )) if residual >= 8.0_f64.sqrt()
        ));

        let mut nonfinite = PrescribedGradient { nonfinite: true };
        assert!(matches!(
            require_stationary_action(&[0.0; 8], 8, &[1.0], 1.0, &mut nonfinite),
            Err(SiError::Gamma2(Gamma2Refusal::NonstationaryAction { .. }))
        ));
    }

    #[test]
    fn stationarity_accepts_an_exact_inverted_harmonic_orbit() {
        struct InvertedHarmonic;

        impl Pes for InvertedHarmonic {
            fn evaluate(
                &mut self,
                xs: &[f64],
                _n_geom: usize,
                n_dof: usize,
                deriv: u8,
            ) -> PesDeriv {
                assert_eq!(n_dof, 1);
                PesDeriv {
                    energy: xs
                        .iter()
                        .map(|coordinate| -0.5 * coordinate * coordinate)
                        .collect(),
                    gradient: (deriv >= 1).then(|| xs.iter().map(|value| -*value).collect()),
                    hessian: None,
                }
            }
        }

        let beads = 64;
        let beta = 2.0 * PI;
        let dt = beta / beads as f64;
        let tau: Vec<f64> = (0..beads).map(|bead| bead as f64 * dt).collect();
        let path = cosine_path(&[0.0, 1.0], 2, 1, beta, &tau);
        let contribution =
            require_stationary_action(&path, beads, &[1.0], dt, &mut InvertedHarmonic)
                .expect("the exact orbit lies inside its arithmetic enclosure");
        assert!(contribution > 0.0);
        assert!(contribution < GAMMA2_LN_KAPPA_TARGET);
    }

    #[test]
    fn nonfinite_potential_products_fail_closed() {
        struct NonfiniteProduct;

        impl Pes for NonfiniteProduct {
            fn evaluate(
                &mut self,
                xs: &[f64],
                n_geom: usize,
                _n_dof: usize,
                deriv: u8,
            ) -> PesDeriv {
                PesDeriv {
                    energy: vec![0.0; n_geom],
                    gradient: (deriv >= 1).then(|| vec![0.0; xs.len()]),
                    hessian: None,
                }
            }

            fn directional(
                &mut self,
                _x: &[f64],
                direction: &[f64],
            ) -> Result<DirectionalProduct, SiError> {
                Ok(DirectionalProduct::quadratic(
                    vec![f64::NAN; direction.len()],
                    direction.len() as u64,
                    f64::NAN,
                ))
            }
        }

        let mut hvps = 0u64;
        assert!(matches!(
            potential_frobenius_bound(&[0.0; 8], 4, 2, 0.25, &mut NonfiniteProduct, &mut hvps),
            Err(SiError::Gamma2(Gamma2Refusal::NumericalEnclosure {
                stage: std::borrow::Cow::Borrowed("potential_frobenius")
            }))
        ));
    }

    #[test]
    fn fourth_order_polarization_encloses_its_own_arithmetic() {
        let (value, bar) = enclosed_polarization(
            &[(1.0, 1.0e16), (-1.0, 1.0e16), (1.0, 1.0), (-1.0, 0.5)],
            6.0,
        )
        .expect("enclosed polarization");
        let exact = 1.0 / 12.0;
        assert!(bar > 0.0);
        assert!((value - exact).abs() <= bar);
    }

    struct RankOneAnharmonic;

    impl Pes for RankOneAnharmonic {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let mut energy = vec![0.0; n_geom];
            let mut gradient = vec![0.0; xs.len()];
            for bead in 0..n_geom {
                let q = xs[bead * n_dof..(bead + 1) * n_dof].iter().sum::<f64>();
                energy[bead] = q.powi(4) / 24.0
                    + 0.5
                        * xs[bead * n_dof..(bead + 1) * n_dof]
                            .iter()
                            .map(|value| value * value)
                            .sum::<f64>();
                for axis in 0..n_dof {
                    gradient[bead * n_dof + axis] = q.powi(3) / 6.0 + xs[bead * n_dof + axis];
                }
            }
            PesDeriv {
                energy,
                gradient: (deriv >= 1).then_some(gradient),
                hessian: None,
            }
        }

        fn directional(
            &mut self,
            x: &[f64],
            direction: &[f64],
        ) -> Result<DirectionalProduct, SiError> {
            let d = 2usize;
            let beads = x.len() / d;
            let mut value = vec![0.0; x.len()];
            let mut cubic = vec![0.0; x.len()];
            let mut quartic = vec![0.0; x.len()];
            let mut scale = 0.0_f64;
            for bead in 0..beads {
                let q = x[bead * d] + x[bead * d + 1];
                let along = direction[bead * d] + direction[bead * d + 1];
                for axis in 0..d {
                    let index = bead * d + axis;
                    value[index] = 0.5 * q * q * along + direction[index];
                    cubic[index] = q * along * along;
                    quartic[index] = along * along * along;
                    scale = scale
                        .max(value[index].abs())
                        .max(cubic[index].abs())
                        .max(quartic[index].abs());
                }
            }
            Ok(DirectionalProduct {
                value,
                cubic,
                quartic,
                ops: (18 * x.len()) as u64,
                scale,
            })
        }
    }

    #[test]
    fn multidimensional_local_jets_match_rank_one_contractions() {
        let beads = 4usize;
        let d = 2usize;
        let dt = 0.25;
        let path = [0.2, 0.1, -0.1, 0.3, 0.4, -0.2, -0.3, -0.1];
        let mut pes = RankOneAnharmonic;
        let mut jets = 0u64;
        let fourth =
            local_fourth_tensor_norm(&path, beads, d, &mut pes, &mut jets).expect("fourth norm");
        let exact_fourth = 4.0 * (beads as f64).sqrt();
        assert!(fourth >= exact_fourth);

        let (third, third_bars, third_norm_sq, third_bar) =
            local_third_tensor(&path, beads, d, &mut pes, &mut jets).expect("third tensor");
        assert_eq!(third_bars.len(), third.len());
        let mut exact_third_norm_sq = 0.0_f64;
        for bead in 0..beads {
            let q = path[bead * d] + path[bead * d + 1];
            exact_third_norm_sq += 8.0 * q * q;
            for entry in &third[bead * d * d * d..(bead + 1) * d * d * d] {
                assert!((*entry - q).abs() <= third_bar);
            }
        }
        assert!(exact_third_norm_sq <= third_norm_sq);

        let mut green_diag = vec![0.0; beads * d * d];
        for bead in 0..beads {
            green_diag[bead * d * d] = 0.3;
            green_diag[bead * d * d + 3] = 0.7;
        }
        let (quartic, source, quartic_bar) =
            local_quartic_and_source(&path, beads, d, dt, &green_diag, &mut pes, &mut jets)
                .expect("local contractions");
        let expected_quartic = -dt * beads as f64 / 8.0;
        assert!((quartic - expected_quartic).abs() <= quartic_bar);
        for bead in 0..beads {
            let expected_source = dt * (path[bead * d] + path[bead * d + 1]);
            let source_bar = mul_up(f64::EPSILON, expected_source.abs());
            assert!((source[bead * d] - expected_source).abs() <= source_bar);
            assert!((source[bead * d + 1] - expected_source).abs() <= source_bar);
        }
    }

    #[test]
    fn approximate_spectral_translation_mode_is_refused() {
        let beads = 4usize;
        let dt = 1.0;
        let omega = 2.0 * PI / (beads as f64 * dt);
        let path = [1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0];
        let velocity = [0.0, 0.0, -omega, 0.0, 0.0, 0.0, omega, 0.0];
        let acceleration = [-omega * omega, 0.0, 0.0, 0.0, omega * omega, 0.0, 0.0, 0.0];
        let masses = [1.0, 1.0];
        let mut pes = RankOneAnharmonic;
        let mut hvps = 0u64;
        let motion = Some((velocity.as_slice(), acceleration.as_slice(), 0.0, 0.0));
        let kernel_input = KernelInput {
            path: &path,
            beads,
            masses: &masses,
            dt,
            motion,
            coordinate_system: CoordinateSystem::Reduced,
        };
        assert!(matches!(
            certify_deterministic_tail(&kernel_input, &mut pes, &mut hvps),
            Err(SiError::Gamma2(Gamma2Refusal::ApproximateCollectiveMode {
                generator: CollectiveGenerator::TimeTranslation,
                ..
            }))
        ));
    }

    #[test]
    fn production_collective_diagram_uses_the_propagated_mode_error() {
        struct EnclosedCollective;

        impl Pes for EnclosedCollective {
            fn evaluate(
                &mut self,
                xs: &[f64],
                n_geom: usize,
                _n_dof: usize,
                deriv: u8,
            ) -> PesDeriv {
                PesDeriv {
                    energy: vec![0.0; n_geom],
                    gradient: (deriv >= 1).then(|| vec![0.0; xs.len()]),
                    hessian: None,
                }
            }

            fn directional(
                &mut self,
                _x: &[f64],
                direction: &[f64],
            ) -> Result<DirectionalProduct, SiError> {
                let beads = 4usize;
                let masses = [1.0, 1.0];
                let dt = 0.25;
                let kinetic = kinetic_apply(direction, beads, &masses, dt)?;
                let mut zero_mode = vec![0.0; direction.len()];
                for bead in 0..beads {
                    zero_mode[2 * bead] = if bead % 2 == 0 { 0.5 } else { -0.5 };
                }
                let along = dot_vec(&zero_mode, direction);
                let mut value = Vec::with_capacity(direction.len());
                let mut cubic = Vec::with_capacity(direction.len());
                let mut quartic = Vec::with_capacity(direction.len());
                let mut scale = 0.0_f64;
                for index in 0..direction.len() {
                    let complement = direction[index] - along * zero_mode[index];
                    let desired = 2.0 * complement + f64::EPSILON * along * zero_mode[index];
                    let hv = (desired - kinetic[index]) / dt;
                    value.push(hv);
                    cubic.push(direction[index] * direction[index]);
                    quartic.push(direction[index] * direction[index] * direction[index]);
                    scale = scale
                        .max(hv.abs())
                        .max(cubic[index].abs())
                        .max(quartic[index].abs());
                }
                Ok(DirectionalProduct {
                    value,
                    cubic,
                    quartic,
                    ops: (64 * direction.len()) as u64,
                    scale,
                })
            }
        }

        let beads = 4usize;
        let masses = [1.0, 1.0];
        let path = [0.0; 8];
        let velocity = [1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0];
        let acceleration = [0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0];
        let motion = Some((velocity.as_slice(), acceleration.as_slice(), 0.0, 0.0));
        let kernel_input = KernelInput {
            path: &path,
            beads,
            masses: &masses,
            dt: 0.25,
            motion,
            coordinate_system: CoordinateSystem::Reduced,
        };
        let mut pes = EnclosedCollective;
        let mut hvps = 0u64;
        let tail = certify_deterministic_tail(&kernel_input, &mut pes, &mut hvps)
            .expect("collective tail certificate");
        let input = DiagramInput {
            path: &path,
            beads,
            masses: &masses,
            dt: 0.25,
            motion,
            coordinate_system: CoordinateSystem::Reduced,
            tail,
        };
        let mut jets = 0u64;
        let prepared = prepare_path_diagrams(&input, &mut pes, &mut hvps, &mut jets, None)
            .expect("production collective diagrams");
        assert!(prepared.collective.is_finite());
        assert!(prepared.refinement_estimate.is_finite());
    }

    struct HarmonicBond(f64);

    impl Pes for HarmonicBond {
        fn evaluate(&mut self, _xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn directional(
            &mut self,
            _x: &[f64],
            direction: &[f64],
        ) -> Result<DirectionalProduct, SiError> {
            if direction.len() % 6 != 0 {
                return Err(SiError::value("harmonic bond direction"));
            }
            let mut value = vec![0.0; direction.len()];
            for (input, output) in direction.chunks_exact(6).zip(value.chunks_exact_mut(6)) {
                let stretch = self.0 * (input[3] - input[0]);
                output[0] = -stretch;
                output[3] = stretch;
            }
            let scale = value
                .iter()
                .chain(direction)
                .fold(0.0_f64, |bound, value| bound.max(value.abs()));
            Ok(DirectionalProduct::quadratic(
                value,
                direction.len() as u64,
                scale,
            ))
        }
    }

    struct Isotropic(f64);

    impl Pes for Isotropic {
        fn evaluate(&mut self, _xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn directional(
            &mut self,
            _x: &[f64],
            direction: &[f64],
        ) -> Result<DirectionalProduct, SiError> {
            let value: Vec<f64> = direction.iter().map(|entry| self.0 * entry).collect();
            let scale = value
                .iter()
                .fold(0.0_f64, |bound, entry| bound.max(entry.abs()));
            Ok(DirectionalProduct::quadratic(
                value,
                direction.len() as u64,
                scale,
            ))
        }
    }

    struct StaticAnharmonic;

    impl Pes for StaticAnharmonic {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            assert_eq!(n_dof, 1);
            assert_eq!(xs.len(), n_geom);
            let energy = xs
                .iter()
                .map(|x| x.powi(4) / 4.0 - 4.0 * x.powi(3) / 3.0 + 1.5 * x * x)
                .collect();
            let gradient =
                (deriv >= 1).then(|| xs.iter().map(|x| x * (x - 1.0) * (x - 3.0)).collect());
            PesDeriv {
                energy,
                gradient,
                hessian: None,
            }
        }

        fn directional(
            &mut self,
            x: &[f64],
            direction: &[f64],
        ) -> Result<DirectionalProduct, SiError> {
            if x.len() != direction.len() {
                return Err(SiError::value("static anharmonic direction"));
            }
            let mut value = Vec::with_capacity(x.len());
            let mut cubic = Vec::with_capacity(x.len());
            let mut quartic = Vec::with_capacity(x.len());
            for (point, along) in x.iter().zip(direction) {
                value.push((3.0 * point * point - 8.0 * point + 3.0) * along);
                cubic.push((6.0 * point - 8.0) * along * along);
                quartic.push(6.0 * along * along * along);
            }
            Ok(DirectionalProduct {
                value,
                cubic,
                quartic,
                ops: 0,
                scale: 0.0,
            })
        }
    }

    struct StaticAnharmonic2d;

    impl Pes for StaticAnharmonic2d {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            assert_eq!(n_dof, 2);
            assert_eq!(xs.len(), 2 * n_geom);
            let mut energy = Vec::with_capacity(n_geom);
            let mut gradient = Vec::with_capacity(xs.len());
            for point in xs.chunks_exact(2) {
                let x = point[0];
                let y = point[1];
                energy.push(x.powi(4) / 4.0 - 4.0 * x.powi(3) / 3.0 + 1.5 * x * x + 2.0 * y * y);
                gradient.push(x * (x - 1.0) * (x - 3.0));
                gradient.push(4.0 * y);
            }
            PesDeriv {
                energy,
                gradient: (deriv >= 1).then_some(gradient),
                hessian: None,
            }
        }

        fn directional(
            &mut self,
            x: &[f64],
            direction: &[f64],
        ) -> Result<DirectionalProduct, SiError> {
            if x.len() != direction.len() || x.len() % 2 != 0 {
                return Err(SiError::value("static anharmonic 2D direction"));
            }
            let mut value = Vec::with_capacity(x.len());
            let mut cubic = Vec::with_capacity(x.len());
            let mut quartic = Vec::with_capacity(x.len());
            for (point, along) in x.chunks_exact(2).zip(direction.chunks_exact(2)) {
                value.push((3.0 * point[0] * point[0] - 8.0 * point[0] + 3.0) * along[0]);
                value.push(4.0 * along[1]);
                cubic.push((6.0 * point[0] - 8.0) * along[0] * along[0]);
                cubic.push(0.0);
                quartic.push(6.0 * along[0] * along[0] * along[0]);
                quartic.push(0.0);
            }
            Ok(DirectionalProduct {
                value,
                cubic,
                quartic,
                ops: 0,
                scale: 0.0,
            })
        }
    }

    struct MissingJets;

    impl Pes for MissingJets {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            assert_eq!(xs.len(), n_geom * n_dof);
            PesDeriv {
                energy: xs.iter().map(|value| 0.5 * value * value).collect(),
                gradient: (deriv >= 1).then(|| xs.to_vec()),
                hessian: None,
            }
        }

        fn directional(
            &mut self,
            _x: &[f64],
            direction: &[f64],
        ) -> Result<DirectionalProduct, SiError> {
            Ok(DirectionalProduct {
                value: direction.to_vec(),
                cubic: Vec::new(),
                quartic: Vec::new(),
                ops: direction.len() as u64,
                scale: 0.0,
            })
        }
    }

    struct InvertedHarmonic;

    impl Pes for InvertedHarmonic {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            assert_eq!(xs.len(), n_geom * n_dof);
            PesDeriv {
                energy: xs.iter().map(|value| -0.5 * value * value).collect(),
                gradient: (deriv >= 1).then(|| xs.iter().map(|value| -*value).collect()),
                hessian: None,
            }
        }

        fn directional(
            &mut self,
            _x: &[f64],
            direction: &[f64],
        ) -> Result<DirectionalProduct, SiError> {
            Ok(DirectionalProduct::quadratic(
                direction.iter().map(|value| -*value).collect(),
                direction.len() as u64,
                0.0,
            ))
        }
    }

    fn linear_diatomic_path(beads: usize) -> Vec<f64> {
        let mut path = Vec::with_capacity(6 * beads);
        for _ in 0..beads {
            path.extend_from_slice(&[-1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        }
        path
    }

    fn tiny_factored_green<P: Pes>(
        path: &[f64],
        beads: usize,
        masses: &[f64],
        dt: f64,
        kernel: &[Vec<f64>],
        pes: &mut P,
        hvps: &mut u64,
    ) -> Result<Vec<f64>, SiError> {
        let d = masses.len();
        let big = beads * d;
        assert!(
            big <= 64,
            "the factored Green's function is a tiny test oracle only"
        );
        let mut hessian = vec![0.0; big * big];
        for column in 0..big {
            let mut direction = vec![0.0; big];
            direction[column] = 1.0;
            let image = kinetic_apply(&direction, beads, masses, dt)?;
            for row in 0..big {
                hessian[row * big + column] = image[row];
            }
        }
        for bead in 0..beads {
            let geom = &path[bead * d..(bead + 1) * d];
            for a in 0..d {
                let mut direction = vec![0.0; d];
                direction[a] = 1.0;
                let jet = pes.directional(geom, &direction)?;
                *hvps += 1;
                for b in 0..d {
                    hessian[(bead * d + b) * big + (bead * d + a)] += dt * jet.value[b];
                }
            }
        }
        for row in 0..big {
            for col in row..big {
                let mean = 0.5 * (hessian[row * big + col] + hessian[col * big + row]);
                hessian[row * big + col] = mean;
                hessian[col * big + row] = mean;
            }
        }
        // Deflate kernel
        for k in kernel {
            for col in 0..big {
                let mut dot = 0.0;
                for row in 0..big {
                    dot += hessian[row * big + col] * k[row];
                }
                for row in 0..big {
                    hessian[row * big + col] -= dot * k[row];
                }
            }
            for row in 0..big {
                let mut dot = 0.0;
                for col in 0..big {
                    dot += hessian[row * big + col] * k[col];
                }
                for col in 0..big {
                    hessian[row * big + col] -= dot * k[col];
                }
            }
        }
        let (evals, evecs) = linalg::eigh(&hessian, big)?;
        let mut score = vec![0.0; big];
        for mode in 0..big {
            for g in kernel {
                let mut dot = 0.0;
                for i in 0..big {
                    dot += evecs[i * big + mode] * g[i];
                }
                score[mode] += dot * dot;
            }
        }
        let mut order: Vec<usize> = (0..big).collect();
        order.sort_by(|&l, &r| score[r].total_cmp(&score[l]));
        let mut skip = vec![false; big];
        for &m in order.iter().take(kernel.len()) {
            skip[m] = true;
        }
        let mut green = vec![0.0; big * big];
        for mode in 0..big {
            if skip[mode] {
                continue;
            }
            let lam = evals[mode];
            for row in 0..big {
                for col in 0..big {
                    green[col * big + row] +=
                        evecs[row * big + mode] * evecs[col * big + mode] / lam;
                }
            }
        }
        Ok(green)
    }

    #[test]
    fn the_quartic_wick_coefficient_meets_the_two_loop_value() {
        let (value, refinement_estimate) = converged_quartic_estimate().expect("quartic");
        let target = quartic_two_loop();
        let gap = (value - target).abs();
        assert!(
            gap <= refinement_estimate,
            "wick {value} differs by {gap}, estimate {refinement_estimate}, target {target}"
        );
    }

    #[test]
    fn the_eckart_correction_agrees_with_independent_boltzmann_quadrature() {
        let width = 1.0;
        let scale = 128.0_f64;
        let mass = scale;
        let height = scale;
        let independent: [(f64, f64); 4] = [
            (1.2, 0.809_057_716_884_589),
            (1.5, 0.350_912_351_424_814),
            (2.5, -0.198_393_792_909_241),
            (3.0, -0.342_234_829_135_131),
        ];
        let requested_accuracy = 2.0_f64.powi(-32);
        let gamma = PI * (2.0 * mass * width * width * height).sqrt();
        for (b, expected) in independent {
            let beta = b * gamma / height;
            let exact =
                eckart_quadrature_estimate_ln_kappa(beta, mass, width, height, requested_accuracy)
                    .expect("Boltzmann quadrature");
            let semiclassical =
                eckart_semiclassical(mass, width, height, b).expect("semiclassical rate");
            let correction = exact - semiclassical;
            assert!(
                (correction - expected).abs()
                    <= requested_accuracy * (1.0 + correction.abs() + expected.abs()),
                "b={b}: quadrature correction {correction} differs from mpmath {expected}"
            );
            let asymptotic =
                eckart_penetration(mass, width, height, b).expect("asymptotic correction");
            assert!((asymptotic - correction).abs() <= gamma.powi(-2));
        }
    }

    #[test]
    fn krylov_green_matches_the_factored_bead_operator() {
        use crate::pes::{DirectionalProduct, PesDeriv};
        struct Axis {
            curvature: Vec<f64>,
        }
        impl Pes for Axis {
            fn evaluate(
                &mut self,
                xs: &[f64],
                n_geom: usize,
                n_dof: usize,
                _deriv: u8,
            ) -> PesDeriv {
                let _ = (xs, n_dof);
                PesDeriv {
                    energy: vec![0.0; n_geom],
                    gradient: None,
                    hessian: None,
                }
            }
            fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
                let d = self.curvature.len();
                if x.len() != v.len() || x.is_empty() || x.len() % d != 0 {
                    return Err(SiError::value("axis jet"));
                }
                let n = x.len() / d;
                let mut value = vec![0.0; v.len()];
                let mut scale = 0.0_f64;
                for g in 0..n {
                    for a in 0..d {
                        let slot = self.curvature[a] * v[g * d + a];
                        value[g * d + a] = slot;
                        scale = scale.max(slot.abs());
                    }
                }
                Ok(DirectionalProduct::quadratic(value, v.len() as u64, scale))
            }
        }
        let d = 6usize;
        let beads = 4usize;
        let big = beads * d;
        let masses = vec![2.0; d];
        let dt = 0.25;
        let path: Vec<f64> = (0..big).map(|i| 0.01 * (i as f64 + 1.0)).collect();
        let curvature = vec![0.4, -0.3, 1.1, 0.7, 0.2, 1.5];
        let kernel = Vec::new();
        let mut dense_pes = Axis {
            curvature: curvature.clone(),
        };
        let mut dense_hvps = 0u64;
        let dense = tiny_factored_green(
            &path,
            beads,
            &masses,
            dt,
            &kernel,
            &mut dense_pes,
            &mut dense_hvps,
        )
        .expect("factored green");
        let mut krylov_pes = Axis { curvature };
        let mut krylov_hvps = 0u64;
        let (precond, _) = curvature_shift(
            &path,
            beads,
            &masses,
            dt,
            &kernel,
            &mut krylov_pes,
            &mut krylov_hvps,
        )
        .unwrap();
        let linear = PrimedSystem {
            operator: TailOperator {
                path: &path,
                beads,
                masses: &masses,
                dt,
                kernel: &kernel,
            },
            precond: &precond,
            inverse_norm: dense.iter().map(|value| value * value).sum::<f64>().sqrt(),
        };
        let mut krylov = vec![0.0; big * big];
        for col in 0..big {
            let mut rhs = vec![0.0; big];
            rhs[col] = 1.0;
            let sol =
                solve_primed_with_guess(&linear, &rhs, None, &mut krylov_pes, &mut krylov_hvps)
                    .expect("solve");
            for row in 0..big {
                krylov[col * big + row] = sol.value[row];
            }
        }
        let mut gap = 0.0_f64;
        let mut scale = 0.0_f64;
        for (left, right) in dense.iter().zip(&krylov) {
            gap = gap.max((left - right).abs());
            scale = scale.max(left.abs()).max(right.abs());
        }
        let bar = rounding_gamma(64 * big * big).expect("Green comparison count") * scale;
        assert!(scale > 0.0);
        assert!(gap <= bar, "krylov green gap {gap} exceeds {bar}");
    }

    #[test]
    fn krylov_green_matches_the_factor_with_a_zero_mode_removed() {
        use crate::pes::{DirectionalProduct, PesDeriv};
        struct Axis {
            curvature: Vec<f64>,
        }
        impl Pes for Axis {
            fn evaluate(
                &mut self,
                xs: &[f64],
                n_geom: usize,
                n_dof: usize,
                _deriv: u8,
            ) -> PesDeriv {
                let _ = (xs, n_dof);
                PesDeriv {
                    energy: vec![0.0; n_geom],
                    gradient: None,
                    hessian: None,
                }
            }
            fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
                let d = self.curvature.len();
                if x.len() != v.len() || x.is_empty() || x.len() % d != 0 {
                    return Err(SiError::value("axis jet"));
                }
                let n = x.len() / d;
                let mut value = vec![0.0; v.len()];
                let mut scale = 0.0_f64;
                for g in 0..n {
                    for a in 0..d {
                        let slot = self.curvature[a] * v[g * d + a];
                        value[g * d + a] = slot;
                        scale = scale.max(slot.abs());
                    }
                }
                Ok(DirectionalProduct::quadratic(value, v.len() as u64, scale))
            }
        }
        let d = 6usize;
        let beads = 4usize;
        let big = beads * d;
        let masses = vec![2.0; d];
        let dt = 0.25;
        let path: Vec<f64> = (0..big).map(|i| 0.02 * ((i % d) as f64 + 1.0)).collect();
        let curvature = vec![0.0, 0.8, -0.4, 1.2, 0.5, 0.3];
        let mut generator = vec![0.0; big];
        for bead in 0..beads {
            generator[bead * d] = 1.0;
        }
        let kernel = orthonormalize(vec![generator]).expect("kernel");
        let mut dense_pes = Axis {
            curvature: curvature.clone(),
        };
        let mut hvps = 0u64;
        let dense = tiny_factored_green(
            &path,
            beads,
            &masses,
            dt,
            &kernel,
            &mut dense_pes,
            &mut hvps,
        )
        .expect("factored green");
        let mut krylov_pes = Axis { curvature };
        let mut krylov_hvps = 0u64;
        let (precond, _) = curvature_shift(
            &path,
            beads,
            &masses,
            dt,
            &kernel,
            &mut krylov_pes,
            &mut krylov_hvps,
        )
        .unwrap();
        let linear = PrimedSystem {
            operator: TailOperator {
                path: &path,
                beads,
                masses: &masses,
                dt,
                kernel: &kernel,
            },
            precond: &precond,
            inverse_norm: dense.iter().map(|value| value * value).sum::<f64>().sqrt(),
        };
        let mut krylov = vec![0.0; big * big];
        for col in 0..big {
            let mut rhs = vec![0.0; big];
            rhs[col] = 1.0;
            let sol =
                solve_primed_with_guess(&linear, &rhs, None, &mut krylov_pes, &mut krylov_hvps)
                    .expect("solve");
            for row in 0..big {
                krylov[col * big + row] = sol.value[row];
            }
        }
        let mut gap = 0.0_f64;
        let mut scale = 0.0_f64;
        for (left, right) in dense.iter().zip(&krylov) {
            gap = gap.max((left - right).abs());
            scale = scale.max(left.abs()).max(right.abs());
        }
        let bar = rounding_gamma(64 * big * big).expect("Green comparison count") * scale;
        assert!(scale.is_finite() && scale > 0.0);
        assert!(gap <= bar, "deflated krylov green gap {gap} exceeds {bar}");
    }

    #[test]
    fn a_straight_fragment_has_five_rigid_motions_in_every_direction() {
        let count = |atoms: &[[f64; 3]]| {
            let masses: Vec<f64> = [12.0, 1.0, 16.0].iter().flat_map(|m| [*m; 3]).collect();
            let modes = cluster_rigid_modes(&atoms.concat(), &masses, &[vec![0, 1, 2]]);
            modes.expect("modes").len()
        };
        let straight = |axis: [f64; 3]| {
            let size = dot_vec(&axis, &axis).sqrt();
            [-1.3, 0.2, 1.7].map(|along| axis.map(|part| along * part / size))
        };
        for turn in 0..200 {
            let angle = 0.7 + 0.3 * f64::from(turn);
            let height = (0.01 * f64::from(turn) - 1.0) * 0.99;
            let around = (1.0 - height * height).sqrt();
            let axis = [around * angle.cos(), around * angle.sin(), height];
            assert_eq!(count(&straight(axis)), 5, "{axis:?}");
            // Next to each axis, in every size that rounding can hide.
            let tilt = 10.0_f64.powf(-0.1 * f64::from(turn));
            for first in 0..3 {
                let mut near = [tilt * angle.cos(), tilt * angle.sin(), 1.0];
                near.rotate_left(first);
                assert_eq!(count(&straight(near)), 5, "{near:?}");
            }
        }
        for axis in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
            let mut bent = straight(axis);
            assert_eq!(count(&bent), 5, "{axis:?}");
            bent[1] = bent[1].map(|value| value + 1.0e-6);
            assert_eq!(count(&bent), 6, "{axis:?}");
        }
    }

    #[test]
    fn dgks_reorthogonalizes_against_the_collective_kernel() {
        let kernel = vec![vec![1.0, 0.0, 0.0, 0.0]];
        let basis = vec![vec![0.0, 1.0, 0.0, 0.0]];
        let mut vector = vec![0.44, -0.31, 0.5, -0.5];
        dgks_reorthogonalize(&mut vector, &basis, &kernel).expect("DGKS");
        let scale = dot_vec(&vector, &vector).sqrt();
        let bar = 64.0 * f64::EPSILON * scale;
        assert!(dot_vec(&vector, &kernel[0]).abs() <= bar);
        assert!(dot_vec(&vector, &basis[0]).abs() <= bar);
    }

    #[test]
    fn schur_temple_gap_survives_adversarial_two_by_two_blocks() {
        let coupling = 0.5_f64.sqrt();
        let reviewed = schur_temple_gap(1.0, 2.0, coupling)
            .expect("reviewed Schur bounds")
            .unwrap();
        let true_gap = 0.633_974_596_215_561_3_f64;
        assert!(reviewed <= true_gap);
        assert!(reviewed > 0.0);
        assert!(0.75 > true_gap, "the rejected r^2/h bound must overshoot");

        let mut state = 0x6a09_e667_f3bc_c909_u64;
        for _ in 0..20_000 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((state >> 11) as f64) * 2.0_f64.powi(-53);
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let v = ((state >> 11) as f64) * 2.0_f64.powi(-53);
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let w = ((state >> 11) as f64) * 2.0_f64.powi(-53);
            let low = 10.0_f64.powf(4.0 * u - 2.0);
            let high = 10.0_f64.powf(4.0 * v - 2.0);
            let off_diagonal = w * 0.999 * (low * high).sqrt();
            let bound = schur_temple_gap(low, high, off_diagonal)
                .expect("finite adversarial bounds")
                .expect("positive adversarial determinant");
            let determinant = low * high - off_diagonal * off_diagonal;
            let exact = 2.0 * determinant / (low + high + (high - low).hypot(2.0 * off_diagonal));
            assert!(
                bound <= exact,
                "{bound} exceeded {exact} for ({low}, {high}, {off_diagonal})"
            );
            assert!(bound > 0.0);
        }
    }

    #[test]
    fn nonorthogonal_ritz_gram_is_enclosed() {
        let overlap = 0.25_f64;
        let basis = vec![
            vec![1.0, 0.0],
            vec![overlap, (1.0 - overlap * overlap).sqrt()],
        ];
        let enclosure = enclose_basis_gram(&basis, 2, "test_ritz_basis").expect("Gram enclosure");
        let exact_frobenius = (2.0_f64).sqrt() * overlap;
        assert!(enclosure.gram_error >= exact_frobenius);
        assert!(enclosure.norm_upper >= (1.0 + overlap).sqrt());
    }

    #[test]
    fn constrained_pseudoinverse_uses_a_resolvent_bound() {
        let eta = 0.01;
        let bound = constrained_pseudoinverse_error(eta, 0.0, 1.0, 3.0).expect("Stewart bound");
        let represented = eta * eta / (1.0 + eta + 2.0 * eta * eta);
        assert!(represented <= bound);
        assert!(matches!(
            constrained_pseudoinverse_error(0.5, 0.0, 1.0, 3.0),
            Err(SiError::Gamma2(Gamma2Refusal::NumericalEnclosure {
                stage: std::borrow::Cow::Borrowed("collective_pseudoinverse")
            }))
        ));
    }

    #[test]
    fn truncated_ritz_tail_bounds_a_fourier_diagonal_operator() {
        let beads = 8usize;
        let path = linear_diatomic_path(beads);
        let mut pes = Isotropic(0.4);
        let mut hvps = 0u64;
        let input = KernelInput {
            path: &path,
            beads,
            masses: &[1.0; 6],
            dt: 0.25,
            motion: None,
            coordinate_system: CoordinateSystem::Reduced,
        };
        certify_deterministic_tail(&input, &mut pes, &mut hvps).expect("truncated tail");
        let ambient = beads * 6;
        assert!(hvps < (ambient * ambient) as u64, "tail used {hvps} HVPs");
    }

    #[test]
    fn complete_ritz_space_has_a_success_path() {
        let beads = 4usize;
        let path = linear_diatomic_path(beads);
        let mut pes = Isotropic(100.0);
        let mut hvps = 0u64;
        let input = KernelInput {
            path: &path,
            beads,
            masses: &[1.0; 6],
            dt: 0.25,
            motion: None,
            coordinate_system: CoordinateSystem::Reduced,
        };
        certify_deterministic_tail(&input, &mut pes, &mut hvps).expect("complete Ritz certificate");
    }

    #[test]
    fn nonnull_time_translation_is_a_typed_refusal() {
        let beads = 4usize;
        let path = linear_diatomic_path(beads);
        let mut velocity = vec![0.0; path.len()];
        for bead in 0..beads {
            velocity[bead * 6] = if bead % 2 == 0 { 1.0 } else { -1.0 };
        }
        let acceleration = vec![0.0; path.len()];
        let mut pes = HarmonicBond(0.4);
        let mut hvps = 0u64;
        let input = KernelInput {
            path: &path,
            beads,
            masses: &[1.0; 6],
            dt: 0.25,
            motion: Some((&velocity, &acceleration, 0.0, 0.0)),
            coordinate_system: CoordinateSystem::Molecular,
        };
        let static_input = KernelInput {
            path: &path,
            beads,
            masses: &[1.0; 6],
            dt: 0.25,
            motion: None,
            coordinate_system: CoordinateSystem::Molecular,
        };
        let static_kernel =
            build_kernel(&static_input, &mut pes, &mut hvps).expect("rigid projection");
        let refusal = build_kernel(&input, &mut pes, &mut hvps)
            .expect_err("nonnull time translation must be refused");
        assert!(matches!(
            refusal,
            SiError::Gamma2(Gamma2Refusal::ApproximateCollectiveMode {
                generator: CollectiveGenerator::TimeTranslation,
                ..
            })
        ));
        assert!(!static_kernel.vectors.is_empty());
        assert!(static_kernel.collective_residual > 0.0);
    }

    #[test]
    fn collective_enclosure_with_positive_radius_is_propagated() {
        struct AlmostSymmetric;

        impl Pes for AlmostSymmetric {
            fn evaluate(
                &mut self,
                xs: &[f64],
                n_geom: usize,
                _n_dof: usize,
                deriv: u8,
            ) -> PesDeriv {
                PesDeriv {
                    energy: vec![0.0; n_geom],
                    gradient: (deriv >= 1).then(|| vec![0.0; xs.len()]),
                    hessian: None,
                }
            }

            fn directional(
                &mut self,
                _x: &[f64],
                direction: &[f64],
            ) -> Result<DirectionalProduct, SiError> {
                let kinetic = kinetic_apply(direction, 4, &[1.0], 0.25)?;
                let value: Vec<f64> = kinetic.iter().map(|entry| -*entry / 0.25).collect();
                let scale = value
                    .iter()
                    .fold(0.0_f64, |bound, entry| bound.max(entry.abs()));
                Ok(DirectionalProduct::quadratic(
                    value,
                    direction.len() as u64,
                    scale,
                ))
            }
        }

        let path = [0.0; 4];
        let velocity = [1.0, -1.0, 1.0, -1.0];
        let acceleration = [0.0; 4];
        let input = KernelInput {
            path: &path,
            beads: 4,
            masses: &[1.0],
            dt: 0.25,
            motion: Some((&velocity, &acceleration, 0.0, 0.0)),
            coordinate_system: CoordinateSystem::Reduced,
        };
        let mut hvps = 0u64;
        let kernel = build_kernel(&input, &mut AlmostSymmetric, &mut hvps)
            .expect("a rounding-sized collective image is enclosed");
        assert!(kernel.collective_residual > 0.0);
        let error = constrained_pseudoinverse_error(
            kernel.gram_error,
            kernel.collective_residual,
            1.0,
            10.0,
        )
        .expect("Davis-Kahan collective enclosure");
        assert!(error > 0.0);
    }

    #[test]
    fn every_molecular_rigid_generator_is_checked_on_all_beads() {
        struct BeadBrokenRigid;

        impl Pes for BeadBrokenRigid {
            fn evaluate(
                &mut self,
                xs: &[f64],
                n_geom: usize,
                _n_dof: usize,
                deriv: u8,
            ) -> PesDeriv {
                PesDeriv {
                    energy: vec![0.0; n_geom],
                    gradient: (deriv >= 1).then(|| vec![0.0; xs.len()]),
                    hessian: None,
                }
            }

            fn directional(
                &mut self,
                x: &[f64],
                direction: &[f64],
            ) -> Result<DirectionalProduct, SiError> {
                let mut value = vec![0.0; x.len()];
                if x.len() > 6 {
                    value[6..12].copy_from_slice(&direction[6..12]);
                }
                Ok(DirectionalProduct {
                    value,
                    cubic: vec![0.0; x.len()],
                    quartic: vec![0.0; x.len()],
                    ops: x.len() as u64,
                    scale: 1.0,
                })
            }
        }

        let beads = 4usize;
        let path = linear_diatomic_path(beads);
        let input = KernelInput {
            path: &path,
            beads,
            masses: &[1.0; 6],
            dt: 0.25,
            motion: None,
            coordinate_system: CoordinateSystem::Molecular,
        };
        let mut hvps = 0u64;
        let refusal = build_kernel(&input, &mut BeadBrokenRigid, &mut hvps)
            .expect_err("a rigid generator broken away from bead zero must be refused");
        assert!(matches!(
            refusal,
            SiError::Gamma2(Gamma2Refusal::ApproximateCollectiveMode {
                generator: CollectiveGenerator::RigidBody { .. },
                ..
            })
        ));
    }

    #[test]
    fn deterministic_sunset_matches_the_dense_green_oracle() {
        use crate::pes::{DirectionalProduct, PesDeriv};
        struct Cubic {
            curvature: f64,
            third: f64,
        }
        impl Pes for Cubic {
            fn evaluate(
                &mut self,
                _xs: &[f64],
                n_geom: usize,
                _n_dof: usize,
                _deriv: u8,
            ) -> PesDeriv {
                PesDeriv {
                    energy: vec![0.0; n_geom],
                    gradient: None,
                    hessian: None,
                }
            }

            fn directional(
                &mut self,
                x: &[f64],
                direction: &[f64],
            ) -> Result<DirectionalProduct, SiError> {
                let value: Vec<f64> = x
                    .iter()
                    .zip(direction)
                    .map(|(coordinate, along)| (self.curvature + self.third * coordinate) * along)
                    .collect();
                let cubic: Vec<f64> = direction
                    .iter()
                    .map(|along| self.third * along * along)
                    .collect();
                let scale = value
                    .iter()
                    .chain(cubic.iter())
                    .fold(0.0_f64, |bound, value| bound.max(value.abs()));
                Ok(DirectionalProduct {
                    value,
                    cubic,
                    quartic: vec![0.0; x.len()],
                    ops: (4 * x.len()) as u64,
                    scale,
                })
            }
        }

        let beads = 4usize;
        let masses = [1.0];
        let dt = 0.4;
        let path = [-0.2, -0.1, 0.1, 0.2];
        let kernel = Vec::new();
        let mut dense_pes = Cubic {
            curvature: 2.0,
            third: 0.75,
        };
        let mut hvps = 0u64;
        let green = tiny_factored_green(
            &path,
            beads,
            &masses,
            dt,
            &kernel,
            &mut dense_pes,
            &mut hvps,
        )
        .expect("dense green");
        let time_modes = fourier_modes(beads, beads / 2);
        let mut sols = Vec::with_capacity(beads);
        for mode in &time_modes {
            let mut solution = vec![0.0; beads];
            for row in 0..beads {
                for column in 0..beads {
                    solution[row] += green[column * beads + row] * mode[column];
                }
            }
            sols.push(solution);
        }
        for column in 0..beads {
            let mut image = vec![0.0; beads];
            for (mode, solution) in time_modes.iter().zip(&sols) {
                for row in 0..beads {
                    image[row] += mode[column] * solution[row];
                }
            }
            for row in 0..beads {
                let gap = (image[row] - green[column * beads + row]).abs();
                assert!(gap <= 64.0 * f64::EPSILON, "Green column gap {gap}");
            }
        }

        let mut expected_pes = Cubic {
            curvature: 2.0,
            third: 0.75,
        };
        let mut third = vec![0.0; beads];
        for bead in 0..beads {
            third[bead] = expected_pes
                .directional(&path[bead..bead + 1], &[1.0])
                .expect("third derivative")
                .cubic[0];
        }
        let mut expected = TwoFloat::from(0.0);
        for left in 0..beads {
            for right in 0..beads {
                let element = green[right * beads + left];
                expected += TwoFloat::from(third[left] * third[right] * element.powi(3));
            }
        }
        let expected = dt * dt * precise_value(expected) / 12.0;

        let mut sunset_pes = Cubic {
            curvature: 2.0,
            third: 0.75,
        };
        let mut jets = 0u64;
        let sol_errors = vec![0.0; sols.len()];
        let complete_tail = TailCertificate {
            inverse_norm: 100.0,
            operator_norm_upper: 10.0,
            low_gap: 0.01,
            positive_lower: Some(0.01),
            gram_error: 0.0,
            k_max: beads / 2,
            block: TailBlock::Complete,
        };
        let input = SunsetInput {
            path: &path,
            beads,
            masses: &masses,
            dt,
            time_modes: &time_modes,
            sols: &sols,
            sol_errors: &sol_errors,
            tail: complete_tail,
            projection_green_error: 0.0,
            true_green_norm: complete_tail.inverse_norm,
        };
        let (value, bar) =
            sunset_deterministic(&input, &mut sunset_pes, &mut jets).expect("deterministic sunset");
        let gap = (value - expected).abs();
        assert!(gap <= bar, "{value} vs {expected}, gap {gap}, bar {bar}");

        let truncated = SunsetInput {
            path: &path,
            beads,
            masses: &masses,
            dt,
            time_modes: &time_modes[..beads - 1],
            sols: &sols[..beads - 1],
            sol_errors: &sol_errors[..beads - 1],
            tail: TailCertificate {
                k_max: beads / 2 - 1,
                block: TailBlock::Truncated {
                    high_lower: 0.01,
                    coupling_upper: 0.0,
                },
                ..complete_tail
            },
            projection_green_error: 0.0,
            true_green_norm: complete_tail.inverse_norm,
        };
        let (truncated_value, truncated_bar) =
            sunset_deterministic(&truncated, &mut sunset_pes, &mut jets)
                .expect("bounded truncated Fourier tail");
        let truncated_gap = (truncated_value - expected).abs();
        assert!(truncated_bar > 0.0);
        assert!(
            truncated_gap <= truncated_bar,
            "truncated gap {truncated_gap} exceeds {truncated_bar}"
        );

        let mut perturbed_sols = sols.clone();
        let declared_error = 1.0e-8;
        for solution in &mut perturbed_sols {
            solution[0] += declared_error;
        }
        let perturbed_errors = vec![declared_error; perturbed_sols.len()];
        let perturbed = SunsetInput {
            path: &path,
            beads,
            masses: &masses,
            dt,
            time_modes: &time_modes,
            sols: &perturbed_sols,
            sol_errors: &perturbed_errors,
            tail: complete_tail,
            projection_green_error: 0.0,
            true_green_norm: complete_tail.inverse_norm,
        };
        let (perturbed_value, perturbed_bound) =
            sunset_deterministic(&perturbed, &mut sunset_pes, &mut jets)
                .expect("enclosed reduced Green");
        assert!((perturbed_value - expected).abs() <= perturbed_bound);
    }

    #[test]
    fn orbit_wick_is_zero_on_a_harmonic_six_dimensional_path() {
        use crate::pes::{DirectionalProduct, PesDeriv};

        struct Harmonic;
        impl Pes for Harmonic {
            fn evaluate(
                &mut self,
                xs: &[f64],
                _n_geom: usize,
                n_dof: usize,
                _deriv: u8,
            ) -> PesDeriv {
                PesDeriv {
                    energy: xs
                        .chunks_exact(n_dof)
                        .map(|point| 0.5 * point.iter().map(|x| x * x).sum::<f64>())
                        .collect(),
                    gradient: Some(xs.to_vec()),
                    hessian: None,
                }
            }

            fn directional(
                &mut self,
                _x: &[f64],
                direction: &[f64],
            ) -> Result<DirectionalProduct, SiError> {
                Ok(DirectionalProduct::quadratic(
                    direction.to_vec(),
                    direction.len() as u64,
                    1.0,
                ))
            }
        }

        let masses = [1.0; 6];
        let seed = [0.0; 6];
        let k_count = 3;
        let coeff = vec![0.0; k_count * masses.len()];
        let system = Gamma2System {
            masses: &masses,
            reactant_seed: &seed,
        };
        let estimate = orbit_wick_mapped(
            &coeff,
            k_count,
            1.0,
            system,
            None,
            CoordinateSystem::Reduced,
            &mut Harmonic,
        )
        .expect("harmonic Wick diagnostic");
        assert!(
            estimate.value.abs() <= estimate.refinement_step,
            "{} exceeds its diagnostic step {}",
            estimate.value,
            estimate.refinement_step
        );
        assert!(matches!(
            orbit_wick_reduced_estimate(&coeff, k_count, 1.0, system, &mut Harmonic),
            Err(SiError::Gamma2(Gamma2Refusal::AsymptoticRate {
                stage: std::borrow::Cow::Borrowed("bead_refinement"),
            }))
        ));
        let mut nonstationary = coeff;
        nonstationary[0] = 1.0;
        let refusal = orbit_wick_reduced_estimate(
            &nonstationary,
            k_count,
            1.0,
            Gamma2System {
                masses: &masses,
                reactant_seed: &[0.0; 6],
            },
            &mut Harmonic,
        )
        .expect_err("a nonstationary path must be refused");
        assert!(matches!(
            refusal,
            SiError::Gamma2(Gamma2Refusal::NonstationaryAction { .. })
        ));
        let mut dynamical = vec![0.0; k_count * masses.len()];
        dynamical[masses.len()] = 0.1;
        let refusal = orbit_wick_reduced_estimate(
            &dynamical,
            k_count,
            1.0,
            Gamma2System {
                masses: &masses,
                reactant_seed: &[0.0; 6],
            },
            &mut Harmonic,
        )
        .expect_err("a dynamical nonstationary path must be refused");
        assert!(matches!(
            refusal,
            SiError::Gamma2(Gamma2Refusal::NonstationaryAction { .. })
        ));
    }

    #[test]
    fn exact_two_dimensional_orbit_reaches_the_public_collective_path() {
        use crate::pes::{DirectionalProduct, PesDeriv};

        struct ParabolicOrbit;

        impl Pes for ParabolicOrbit {
            fn evaluate(
                &mut self,
                xs: &[f64],
                n_geom: usize,
                n_dof: usize,
                _deriv: u8,
            ) -> PesDeriv {
                assert_eq!(n_dof, 2);
                let mut energy = Vec::with_capacity(n_geom);
                let mut gradient = Vec::with_capacity(xs.len());
                for point in xs.chunks_exact(2) {
                    let x = point[0];
                    let y = point[1];
                    if x > 2.0 && y > 2.0 {
                        energy.push(0.5 * ((x - 3.0).powi(2) + (y - 3.0).powi(2)));
                        gradient.push(x - 3.0);
                        gradient.push(y - 3.0);
                    } else {
                        let normal = y - 2.0 * x * x + 1.0;
                        energy.push(-0.5 * x * x - 2.0 * y * y + normal * normal);
                        gradient.push(-x - 8.0 * x * normal);
                        gradient.push(-4.0 * y + 2.0 * normal);
                    }
                }
                PesDeriv {
                    energy,
                    gradient: Some(gradient),
                    hessian: None,
                }
            }

            fn directional(
                &mut self,
                coordinates: &[f64],
                direction: &[f64],
            ) -> Result<DirectionalProduct, SiError> {
                let mut value = Vec::with_capacity(direction.len());
                let mut cubic = Vec::with_capacity(direction.len());
                let mut quartic = Vec::with_capacity(direction.len());
                let mut scale = 0.0_f64;
                for (point, tangent) in coordinates.chunks_exact(2).zip(direction.chunks_exact(2)) {
                    let x = point[0];
                    let y = point[1];
                    let vx = tangent[0];
                    let vy = tangent[1];
                    let (hx, hy, cx, cy, qx, qy) = if x > 2.0 && y > 2.0 {
                        (vx, vy, 0.0, 0.0, 0.0, 0.0)
                    } else {
                        let normal = y - 2.0 * x * x + 1.0;
                        (
                            (-1.0 - 8.0 * normal + 32.0 * x * x) * vx - 8.0 * x * vy,
                            -8.0 * x * vx - 2.0 * vy,
                            96.0 * x * vx * vx - 16.0 * vx * vy,
                            -8.0 * vx * vx,
                            96.0 * vx * vx * vx,
                            0.0,
                        )
                    };
                    for entry in [hx, hy] {
                        value.push(entry);
                    }
                    for entry in [cx, cy] {
                        cubic.push(entry);
                    }
                    for entry in [qx, qy] {
                        quartic.push(entry);
                    }
                    for entry in [hx, hy, cx, cy, qx, qy] {
                        scale = add_up(scale, entry.abs());
                    }
                    for entry in [vx, vy] {
                        scale = add_up(scale, entry.abs());
                    }
                }
                Ok(DirectionalProduct {
                    value,
                    cubic,
                    quartic,
                    ops: (40 * direction.len()) as u64,
                    scale,
                })
            }
        }

        // x(tau)=cos(tau), y(tau)=cos(2 tau) lies on y=2x^2-1.
        // The normal penalty isolates the orbit while leaving
        // grad V=(-x,-4y) on it.
        let beads = 64;
        let beta = 2.0 * PI;
        let dt = beta / beads as f64;
        let tau: Vec<f64> = (0..beads).map(|bead| bead as f64 * dt).collect();
        let path = cosine_path(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0], 3, 2, beta, &tau);
        let mut pes = ParabolicOrbit;
        let stationarity = require_stationary_action(&path, beads, &[1.0, 1.0], dt, &mut pes)
            .expect("the exact orbit lies inside its arithmetic enclosure");
        assert!(stationarity > 0.0);
        let (velocity, acceleration, velocity_error, acceleration_error) =
            orbit_motion(&path, beads, 2, dt).expect("spectral orbit motion");
        let input = KernelInput {
            path: &path,
            beads,
            masses: &[1.0, 1.0],
            dt,
            motion: Some((&velocity, &acceleration, velocity_error, acceleration_error)),
            coordinate_system: CoordinateSystem::Reduced,
        };
        let mut hvps = 0u64;
        let kernel = build_kernel(&input, &mut pes, &mut hvps)
            .expect("the real orbit reaches the collective gate");
        assert!(kernel.collective_residual > 0.0);
        let refusal = orbit_wick_reduced_estimate(
            &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            3,
            beta,
            Gamma2System {
                masses: &[1.0, 1.0],
                reactant_seed: &[3.0, 3.0],
            },
            &mut ParabolicOrbit,
        )
        .expect_err("the summed bar honestly exceeds the target");
        assert!(matches!(
            refusal,
            SiError::Gamma2(Gamma2Refusal::NonConverged {
                stage: std::borrow::Cow::Borrowed("bead_refinement"),
                ..
            })
        ));
    }

    #[test]
    fn static_anharmonic_gamma2_matches_the_independent_mpmath_value() {
        let k_count = 33;
        let mut coeff = vec![0.0; k_count];
        coeff[0] = 3.0;
        let masses = [1.0];
        let seed = [0.0];
        let system = Gamma2System {
            masses: &masses,
            reactant_seed: &seed,
        };
        let estimate = orbit_wick_mapped(
            &coeff,
            k_count,
            0.005,
            system,
            None,
            CoordinateSystem::Reduced,
            &mut StaticAnharmonic,
        )
        .expect("static anharmonic diagnostic");
        assert!(matches!(
            orbit_wick_reduced_estimate(&coeff, k_count, 0.005, system, &mut StaticAnharmonic),
            Err(SiError::Gamma2(Gamma2Refusal::AsymptoticRate {
                stage: std::borrow::Cow::Borrowed("bead_refinement"),
            }))
        ));
        let independent = -66.975_655_864_804_52_f64;
        let comparison_rounding = mul_up(
            rounding_gamma(4).expect("comparison operation count"),
            add_up(estimate.value.abs(), independent.abs()),
        );
        let ulps = estimate.value.to_bits().abs_diff(independent.to_bits());
        assert!(
            ulps <= 1,
            "{} is {ulps} ulps from {independent}",
            estimate.value
        );
        assert_eq!(
            estimate.value.to_bits(),
            independent.to_bits(),
            "the compensated contraction must round to the mpmath reference"
        );
        assert!(
            (estimate.value - independent).abs()
                <= add_up(estimate.refinement_step, comparison_rounding),
            "{} differs from independent {} beyond step {}",
            estimate.value,
            independent,
            estimate.refinement_step
        );
    }

    #[test]
    fn perturbed_static_anharmonic_paths_are_nonstationary_refusals() {
        for delta in [1.0e-4, 1.0e-3, 1.0e-2] {
            let mut coeff = vec![0.0; 33];
            coeff[0] = 3.0 + delta;
            let refusal = orbit_wick_reduced_estimate(
                &coeff,
                33,
                0.005,
                Gamma2System {
                    masses: &[1.0],
                    reactant_seed: &[0.0],
                },
                &mut StaticAnharmonic,
            )
            .expect_err("a perturbed static path is not stationary");
            assert!(matches!(
                refusal,
                SiError::Gamma2(Gamma2Refusal::NonstationaryAction { .. })
            ));
        }
    }

    #[test]
    fn perturbed_multidimensional_krylov_path_is_a_nonstationary_refusal() {
        let mut coeff = vec![0.0; 8];
        coeff[0] = 3.001;
        let refusal = orbit_wick_reduced_estimate(
            &coeff,
            4,
            0.005,
            Gamma2System {
                masses: &[1.0, 1.0],
                reactant_seed: &[0.0, 0.0],
            },
            &mut StaticAnharmonic2d,
        )
        .expect_err("the perturbed 2D path is not stationary");
        assert!(matches!(
            refusal,
            SiError::Gamma2(Gamma2Refusal::NonstationaryAction { .. })
        ));
    }

    #[test]
    fn stationary_two_dimensional_anharmonic_path_converges_with_its_bar() {
        let mut coeff = vec![0.0; 8];
        coeff[0] = 3.0;
        let masses = [1.0, 1.0];
        let seed = [0.0, 0.0];
        let system = Gamma2System {
            masses: &masses,
            reactant_seed: &seed,
        };
        let estimate = orbit_wick_mapped(
            &coeff,
            4,
            0.005,
            system,
            None,
            CoordinateSystem::Reduced,
            &mut StaticAnharmonic2d,
        )
        .expect("the two-dimensional diagnostic");
        let independent = -66.975_655_864_804_52_f64;
        assert!((estimate.value - independent).abs() <= estimate.refinement_step);
        assert!(estimate.refinement_step <= GAMMA2_LN_KAPPA_TARGET);
        assert!(matches!(
            orbit_wick_reduced_estimate(&coeff, 4, 0.005, system, &mut StaticAnharmonic2d),
            Err(SiError::Gamma2(Gamma2Refusal::AsymptoticRate {
                stage: std::borrow::Cow::Borrowed("bead_refinement"),
            }))
        ));
    }

    #[test]
    fn reactant_search_uses_its_arithmetic_resolution() {
        let mut coeff = vec![0.0; 33];
        coeff[0] = 3.0;
        let masses = [1.0];
        let seed = [0.3];
        let system = Gamma2System {
            masses: &masses,
            reactant_seed: &seed,
        };
        let estimate = orbit_wick_mapped(
            &coeff,
            33,
            0.005,
            system,
            None,
            CoordinateSystem::Reduced,
            &mut StaticAnharmonic,
        )
        .expect("the optimizer reaches the arithmetic force resolution");
        assert!(estimate.refinement_step <= GAMMA2_LN_KAPPA_TARGET);
        assert!(matches!(
            orbit_wick_reduced_estimate(&coeff, 33, 0.005, system, &mut StaticAnharmonic),
            Err(SiError::Gamma2(Gamma2Refusal::AsymptoticRate {
                stage: std::borrow::Cow::Borrowed("bead_refinement"),
            }))
        ));
    }

    #[test]
    fn missing_cubic_jet_is_a_typed_refusal() {
        let refusal = orbit_wick_reduced_estimate(
            &[0.0, 0.0],
            2,
            0.5,
            Gamma2System {
                masses: &[1.0],
                reactant_seed: &[0.0],
            },
            &mut MissingJets,
        )
        .expect_err("missing cubic derivatives must be refused");
        assert!(matches!(
            refusal,
            SiError::Gamma2(Gamma2Refusal::MissingDirectionalDerivatives { order: 3 })
        ));
    }

    #[test]
    fn stationary_reactant_maximum_is_a_typed_refusal() {
        let refusal = orbit_wick_reduced_estimate(
            &[0.0, 0.0],
            2,
            0.5,
            Gamma2System {
                masses: &[1.0],
                reactant_seed: &[0.0],
            },
            &mut InvertedHarmonic,
        )
        .expect_err("an indefinite vacuum must be refused");
        assert!(matches!(
            refusal,
            SiError::Gamma2(Gamma2Refusal::ReactantNotMinimum { .. })
        ));
    }

    #[test]
    fn an_exact_group_matches_the_rounded_witnesses() {
        let witnesses = [
            (
                f64::from_bits(0x3a02_b745_1772_19d3),
                f64::from_bits(0x43c5_6922_d5e3_4124),
                f64::from_bits(0x4215_1178_ae66_2675),
                0x43e6_10b9_4f06_8535,
                Some(0x3dee_442d_ba84_93f3),
            ),
            (
                f64::from_bits(0x7428_37ff_e561_219a),
                f64::from_bits(0x3739_4ee8_e1af_2730),
                f64::from_bits(0x3479_0886_28cf_bcc7),
                0x5757_b38d_fedf_0445,
                None,
            ),
            (
                f64::from_bits(0x7f89_3eb7_18c8_8c81),
                f64::from_bits(0x3ff9_c12e_9d50_60ad),
                f64::from_bits(0x3ffa_dc5c_0877_de21),
                0x7fbb_73df_75f5_e298,
                None,
            ),
            (
                f64::from_bits(0x5ccd_ddd3_572e_2b21),
                f64::from_bits(0x2dfd_8194_5385_94ab),
                f64::from_bits(0x4920_b44e_3efc_a43a),
                0x422a_82b4_226c_b731,
                None,
            ),
            (
                f64::from_bits(0x1bb9_f214_e580_56c1),
                f64::from_bits(0x62d9_4503_a323_3a20),
                f64::from_bits(0x418e_4459_a6d5_cc3e),
                0x633e_9b31_fd41_d6bf,
                None,
            ),
            (
                f64::from_bits(0x3ff4_30e1_c4ff_64de),
                f64::from_bits(0x5273_ba6e_623d_8eb7),
                f64::from_bits(0x35e6_cfcb_fd74_1069),
                0x5b05_e1fa_74b3_25ab,
                None,
            ),
            (
                f64::from_bits(0x7fef_ffff_ffff_ffff),
                f64::from_bits(0x0010_0000_0000_0000),
                f64::from_bits(0x3fc0_0000_0000_0000),
                0x0010_0000_0000_0000,
                Some(0x5fd9_21fb_5444_2d18),
            ),
            (
                1.0,
                2.0_f64.powi(-600),
                f64::from_bits(0x4aff_ffff_ffff_ffff),
                0x0010_0000_0000_0000,
                Some(0x5fd9_21fb_5444_2d18),
            ),
        ];
        for (mass, width, height, group_bits, penetration_bits) in witnesses {
            assert_rounded_group(mass, width, height, group_bits, penetration_bits);
            assert_rounded_group(mass, -width, height, group_bits, penetration_bits);
        }
        let floor = 0x0010_0000_0000_0000;
        let floor_penetration = 0x5fd9_21fb_5444_2d18;
        let floors = [
            (
                1.0,
                2.0_f64.powi(-800),
                f64::from_bits(0x63ff_ffff_ffff_ffff),
            ),
            (f64::MAX, 2.0_f64.powi(-600), 2.0_f64.powi(-847)),
            (1.0, 2.0_f64.powi(-512), 2.0 - 2.0_f64.powi(-52)),
        ];
        for (mass, width, height) in floors {
            assert_rounded_group(mass, width, height, floor, Some(floor_penetration));
        }
    }

    #[test]
    fn a_min_normal_tie_keeps_the_public_callers() {
        let gamma_bits = 0x2019_21fb_5444_2d18;
        let action_bits = 0xa009_21fb_5444_2d18;
        let ties = [
            (
                f64::from_bits(0x7fef_ffff_ffff_ffff),
                f64::from_bits(0x0010_0000_0000_0000),
                f64::from_bits(0x3fc0_0000_0000_0000),
                "the Eckart barrier transmission vanished",
            ),
            (
                1.0,
                2.0_f64.powi(-600),
                f64::from_bits(0x4aff_ffff_ffff_ffff),
                "the Eckart barrier is below the reflectionless point",
            ),
        ];
        for (mass, width, height, quadrature_refusal) in ties {
            let group = eckart_barrier_group(mass, width, height).expect("group");
            assert_eq!(group.to_bits(), f64::MIN_POSITIVE.to_bits());
            let (action, kinetic) = eckart_orbit(mass, width, height, 2.0).expect("orbit");
            assert_eq!(kinetic.to_bits(), gamma_bits);
            assert_eq!(action.to_bits(), action_bits);
            assert_eq!(kinetic.to_bits(), (PI * group.sqrt()).to_bits());
            assert_eq!(action.to_bits(), (-0.5 * kinetic).to_bits());
            let (neg_action, neg_kinetic) =
                eckart_orbit(mass, -width, height, 2.0).expect("negative width");
            assert_eq!(neg_action.to_bits(), action_bits);
            assert_eq!(neg_kinetic.to_bits(), gamma_bits);
            match eckart_quadrature_estimate_ln_kappa(1.0, mass, width, height, 1.0) {
                Err(SiError::Runtime(message)) => assert_eq!(message, quadrature_refusal),
                other => panic!("quadrature at beta 1: {other:?}"),
            }
        }
    }

    #[test]
    fn random_exponent_spread_groups_match_an_integer_oracle() {
        let mut state = 0xC8E7_EB95_D240_EA76_u64;
        let mut mismatches = 0u32;
        let mut checked = 0u32;
        let mut first = String::new();
        let mut note = |mass: f64, width: f64, height: f64| {
            checked += 1;
            if let Some(detail) = group_oracle_disagreement(mass, width, height) {
                mismatches += 1;
                if first.is_empty() {
                    first = detail;
                }
            }
        };
        for _ in 0..79_685 {
            let mass = spread_positive(&mut state);
            let mut width = spread_positive(&mut state);
            if spread_bits(&mut state) & 1 == 1 {
                width = -width;
            }
            let height = spread_positive(&mut state);
            note(mass, width, height);
        }
        for _ in 0..8_192 {
            note_near_min_normal(&mut state, &mut note);
        }
        for _ in 0..512 {
            note(
                f64::from_bits(spread_bits(&mut state)),
                f64::from_bits(spread_bits(&mut state)),
                f64::from_bits(spread_bits(&mut state)),
            );
        }
        assert_eq!(
            mismatches, 0,
            "{mismatches} mismatches in {checked} samples; first {first}"
        );
    }

    fn note_near_min_normal(state: &mut u64, note: &mut impl FnMut(f64, f64, f64)) {
        let mass = spread_positive(state);
        let mut width = spread_positive(state);
        if spread_bits(state) & 1 == 1 {
            width = -width;
        }
        let jitter = (spread_bits(state) % 21) as i32 - 10;
        let height_exp = -1023 - binade(mass) - 2 * binade(width.abs()) + jitter;
        let height = value_at_binade(spread_bits(state), height_exp);
        note(mass, width, height);
    }

    fn binade(value: f64) -> i32 {
        let raw = ((value.to_bits() >> 52) & 0x7ff) as i32;
        if raw == 0 {
            -1074
        } else {
            raw - 1023
        }
    }

    fn value_at_binade(bits: u64, exp: i32) -> f64 {
        let frac = bits & ((1u64 << 52) - 1);
        if exp > 1023 {
            return f64::from_bits((2046u64 << 52) | frac);
        }
        if exp < -1074 {
            return f64::from_bits(1 + (frac & 0x7));
        }
        if exp < -1022 {
            let shift = (exp + 1074) as u32;
            let mut sig = frac | (1u64 << 51);
            sig >>= 52u32.saturating_sub(shift);
            if sig == 0 {
                sig = 1;
            }
            return f64::from_bits(sig);
        }
        let biased = (exp + 1023) as u64;
        f64::from_bits((biased << 52) | frac)
    }

    fn assert_rounded_group(
        mass: f64,
        width: f64,
        height: f64,
        group_bits: u64,
        penetration_bits: Option<u64>,
    ) {
        let group = eckart_barrier_group(mass, width, height).expect("group");
        assert!(group.is_normal() && group > 0.0, "{group:e}");
        assert_eq!(group.to_bits(), group_bits);
        assert_eq!(
            integer_group(mass, width, height).expect("oracle"),
            group_bits
        );
        let b = 2.0_f64;
        let gamma = PI * group.sqrt();
        let correction = -0.5 * (b - 1.0).ln() + PI * PI / (4.0 * gamma);
        let penetration = eckart_penetration(mass, width, height, b).expect("penetration");
        assert_eq!(penetration.to_bits(), correction.to_bits());
        if let Some(bits) = penetration_bits {
            assert_eq!(penetration.to_bits(), bits);
        }
    }

    fn group_oracle_disagreement(mass: f64, width: f64, height: f64) -> Option<String> {
        match (
            eckart_barrier_group(mass, width, height),
            integer_group(mass, width, height),
        ) {
            (Ok(group), Ok(bits))
                if group.is_normal() && group > 0.0 && group.to_bits() == bits =>
            {
                None
            }
            (Err(SiError::Runtime(message)), Err(expected)) if message == expected => None,
            (got, expected) => Some(format!(
                "mass {:x} width {:x} height {:x}: {got:?} vs {expected:?}",
                mass.to_bits(),
                width.to_bits(),
                height.to_bits()
            )),
        }
    }

    fn spread_bits(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn spread_positive(state: &mut u64) -> f64 {
        let exp = (spread_bits(state) % 2401) as i32 - 1200;
        let frac = spread_bits(state) & ((1u64 << 52) - 1);
        if exp > 1023 {
            return f64::from_bits((2046u64 << 52) | frac);
        }
        if exp < -1074 {
            return f64::from_bits(1 + (frac & 0x7));
        }
        if exp < -1022 {
            let shift = (exp + 1074) as u32;
            let mut sig = frac | (1u64 << 51);
            sig >>= 52u32.saturating_sub(shift);
            if sig == 0 {
                sig = 1;
            }
            return f64::from_bits(sig);
        }
        let biased = (exp + 1023) as u64;
        f64::from_bits((biased << 52) | frac)
    }

    fn integer_group(mass: f64, width: f64, height: f64) -> Result<u64, &'static str> {
        if !(mass.is_finite() && width.is_finite() && height.is_finite()) {
            return Err("the Eckart parameter is not finite");
        }
        if !(mass > 0.0 && height > 0.0 && width != 0.0) {
            return Err("the Eckart parameter is not positive");
        }
        let mut magnitude = vec![1u64];
        let mut exp = 0i32;
        for value in [2.0, mass, width.abs(), width.abs(), height] {
            let (sig, power) = significand_power(value);
            integer_mul(&mut magnitude, sig);
            exp = exp.checked_add(power).expect("exponent");
        }
        integer_round(&magnitude, exp)
    }

    fn significand_power(value: f64) -> (u64, i32) {
        let bits = value.to_bits();
        let raw = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & 0x000f_ffff_ffff_ffff;
        if raw == 0 {
            (frac, -1074)
        } else {
            ((1u64 << 52) | frac, raw - 1023 - 52)
        }
    }

    fn integer_mul(magnitude: &mut Vec<u64>, factor: u64) {
        let mut carry = 0u128;
        for limb in magnitude.iter_mut() {
            let product = u128::from(*limb) * u128::from(factor) + carry;
            *limb = product as u64;
            carry = product >> 64;
        }
        if carry != 0 {
            magnitude.push(carry as u64);
        }
    }

    fn integer_top(magnitude: &[u64]) -> Option<i32> {
        for (index, limb) in magnitude.iter().enumerate().rev() {
            if *limb != 0 {
                return Some(index as i32 * 64 + 63 - limb.leading_zeros() as i32);
            }
        }
        None
    }

    fn integer_bit(magnitude: &[u64], index: i32) -> bool {
        if index < 0 {
            return false;
        }
        let place = (index / 64) as usize;
        if place >= magnitude.len() {
            return false;
        }
        ((magnitude[place] >> (index % 64)) & 1) == 1
    }

    fn integer_sticky(magnitude: &[u64], end: i32) -> bool {
        if end <= 0 {
            return false;
        }
        let full = (end / 64) as usize;
        if magnitude.iter().take(full).any(|limb| *limb != 0) {
            return true;
        }
        if full >= magnitude.len() {
            return false;
        }
        let rem = (end % 64) as u32;
        if rem == 0 {
            return false;
        }
        magnitude[full] & ((1u64 << rem) - 1) != 0
    }

    fn integer_at_least_min_normal(magnitude: &[u64], exp: i32) -> bool {
        let shift = exp + 1075;
        let Some(top) = integer_top(magnitude) else {
            return false;
        };
        if shift >= 0 {
            let placed = top + shift;
            if placed > 52 {
                return true;
            }
            if placed < 52 {
                return false;
            }
            (0..=52).all(|bit| integer_bit(magnitude, bit - shift))
        } else {
            let start = -shift;
            if top > start + 52 {
                return true;
            }
            if top < start + 52 {
                return false;
            }
            (0..=52).all(|bit| integer_bit(magnitude, start + bit))
        }
    }

    fn integer_rounds_to_zero(magnitude: &[u64], exp: i32) -> bool {
        let shift = exp + 1075;
        let Some(top) = integer_top(magnitude) else {
            return true;
        };
        if shift > 0 {
            return false;
        }
        if shift == 0 {
            return top == 0;
        }
        let limit = -shift;
        top < limit || (top == limit && !integer_sticky(magnitude, limit))
    }

    fn integer_round(magnitude: &[u64], exp: i32) -> Result<u64, &'static str> {
        let Some(top) = integer_top(magnitude) else {
            return Err("the Eckart parameter is not positive");
        };
        let mut sig = 0u64;
        for offset in 0..53 {
            if integer_bit(magnitude, top - 52 + offset) {
                sig |= 1u64 << offset;
            }
        }
        let round_bit = top >= 53 && integer_bit(magnitude, top - 53);
        let sticky = top >= 53 && integer_sticky(magnitude, top - 53);
        if round_bit && (sticky || sig & 1 == 1) {
            sig += 1;
        }
        let mut unbiased = exp + top;
        if sig == 1 << 53 {
            sig >>= 1;
            unbiased += 1;
        }
        if unbiased > 1023 {
            return Err("the Eckart parameter is not finite");
        }
        if unbiased >= -1022 {
            let frac = sig & ((1u64 << 52) - 1);
            let biased = (unbiased + 1023) as u64;
            return Ok((biased << 52) | frac);
        }
        if integer_at_least_min_normal(magnitude, exp) {
            Ok(f64::MIN_POSITIVE.to_bits())
        } else if integer_rounds_to_zero(magnitude, exp) {
            Err("the Eckart parameter is not positive")
        } else {
            Err("the Eckart parameter is not normal")
        }
    }
}
