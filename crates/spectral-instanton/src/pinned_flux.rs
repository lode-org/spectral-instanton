//! One-dimensional thermal correction from arXiv:2509.01454.
//!
//! The HTML tags of that e-print are the labels used in this module:
//!
//! - (11) is `Γ_1 = Γ_x + Γ_t − Γ_r`.
//! - (12) is `k_inst,1 = k_inst,0 [1 + ℏ Γ_1]`.
//! - (35a), (35b) and (35c) are the spatial diagrams on the unpinned
//!   coordinates. (35c) is the flux-prefactor term built from `Φ` and its
//!   first and second positional derivatives.
//! - (36a), (36b) and (36c) are the temporal diagrams.
//! - (37) is the Cauchy–Riemann relation `d/dt = −i d/dτ`. It converts the
//!   imaginary-time jets of `S` and `A` into the real-time derivatives those
//!   temporal diagrams require.
//! - Appendix C prints the symmetric-Eckart expansion as (80a–e). (80b) is
//!   the leading rate `k_0`. (80c), (80d) and (80e) are `Γ_A`, `Γ_B` and
//!   `Γ_C`. The paper states that those three coefficients need not equal
//!   `Γ_x` and `Γ_t` term by term; only the sum agrees as `N → ∞`.
//!
//! One-dimensional scattering has an exact leading reactant partition
//! function, so `Γ_r = 0`. The HVP tower refuses every other dimension.

use crate::error::{NextOrderRefusal, SiError};
use crate::gamma2::eckart_orbit;
use crate::hvp_jet::hvp_tower_from_force;
use crate::linalg;
use crate::next_order::{apply_first_order, eckart_force, sample_eckart, FirstOrderRate};
use crate::quantum_rate::{semiclassical_eckart_rate, Eckart};
use crate::spectral::{KB_DEFAULT, PI};

const JET: usize = 5;

/// `c[k]` is the coefficient of `ε^k`. The derivative of order `k` is `k! c[k]`.
#[derive(Clone, Copy)]
struct Jet {
    c: [f64; JET],
}

impl Jet {
    fn zero() -> Self {
        Self { c: [0.0; JET] }
    }

    fn real(value: f64) -> Self {
        let mut c = [0.0; JET];
        c[0] = value;
        Self { c }
    }

    fn derivative(self, order: usize) -> f64 {
        let mut factorial = 1.0;
        for k in 1..=order {
            factorial *= k as f64;
        }
        self.c[order] * factorial
    }

    fn exp(self) -> Result<Self, SiError> {
        let mut w = [0.0; JET];
        w[0] = rgsafemath_core::exp_certified(self.c[0]);
        if !w[0].is_finite() {
            return Err(SiError::runtime("the action jet exponential overflowed"));
        }
        for k in 1..JET {
            let mut sum = 0.0;
            for j in 1..=k {
                sum += (j as f64) * self.c[j] * w[k - j];
            }
            w[k] = sum / (k as f64);
        }
        finite(w)
    }

    fn cosh(self) -> Result<Self, SiError> {
        Ok((self.exp()? + (-self).exp()?) * Self::real(0.5))
    }

    fn sinh(self) -> Result<Self, SiError> {
        Ok((self.exp()? - (-self).exp()?) * Self::real(0.5))
    }

    fn ln_abs(self) -> Result<Self, SiError> {
        if self.c[0] == 0.0 || !self.c[0].is_finite() {
            return Err(SiError::runtime(
                "a logarithm in the prefactor jet vanished",
            ));
        }
        let mut deriv = [0.0; JET - 1];
        for m in 0..JET - 1 {
            deriv[m] = (m as f64 + 1.0) * self.c[m + 1];
        }
        let mut quotient = [0.0; JET - 1];
        quotient[0] = deriv[0] / self.c[0];
        for m in 1..JET - 1 {
            let mut sum = 0.0;
            for j in 0..m {
                sum += quotient[j] * self.c[m - j];
            }
            quotient[m] = (deriv[m] - sum) / self.c[0];
        }
        let mut c = [0.0; JET];
        c[0] = rgsafemath_core::ln_certified(self.c[0].abs());
        for k in 1..JET {
            c[k] = quotient[k - 1] / (k as f64);
        }
        finite(c)
    }
}

impl std::ops::Neg for Jet {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            c: self.c.map(|value| -value),
        }
    }
}

impl std::ops::Add for Jet {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        let mut c = [0.0; JET];
        for k in 0..JET {
            c[k] = self.c[k] + other.c[k];
        }
        Self { c }
    }
}

impl std::ops::Sub for Jet {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        self + (-other)
    }
}

impl std::ops::Mul for Jet {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        let mut c = [0.0; JET];
        for k in 0..JET {
            for j in 0..=k {
                c[k] += self.c[j] * other.c[k - j];
            }
        }
        Self { c }
    }
}

impl std::ops::Div for Jet {
    type Output = Result<Self, SiError>;
    fn div(self, other: Self) -> Result<Self, SiError> {
        if other.c[0] == 0.0 || !other.c[0].is_finite() {
            return Err(SiError::runtime("a jet division had a zero leading term"));
        }
        let mut c = [0.0; JET];
        c[0] = self.c[0] / other.c[0];
        for k in 1..JET {
            let mut sum = 0.0;
            for j in 0..k {
                sum += c[j] * other.c[k - j];
            }
            c[k] = (self.c[k] - sum) / other.c[0];
        }
        finite(c)
    }
}

fn finite(c: [f64; JET]) -> Result<Jet, SiError> {
    if c.iter().any(|value| !value.is_finite()) {
        return Err(SiError::runtime("an action jet was not finite"));
    }
    Ok(Jet { c })
}

fn eckart_potential(barrier: f64, width: f64, x: Jet) -> Result<(Jet, Jet, Jet), SiError> {
    let u = (x / Jet::real(width))?;
    let ch = u.cosh()?;
    let sh = u.sinh()?;
    let sech = (Jet::real(1.0) / ch)?;
    let sech2 = sech * sech;
    let tanh = (sh / ch)?;
    let value = sech2 * Jet::real(barrier);
    let slope = sech2 * tanh * Jet::real(-2.0 * barrier / width);
    let sech4 = sech2 * sech2;
    let curvature = (sech4 - Jet::real(2.0) * sech2 * tanh * tanh)
        * Jet::real(-2.0 * barrier / (width * width));
    Ok((value, slope, curvature))
}

/// Appendix C coefficients of the symmetric Eckart barrier.
///
/// `gamma_a`, `gamma_b` and `gamma_c` are (80c), (80d) and (80e). They come
/// from `W(E) = 2γ (1 − sqrt(E/V0))` at the stationary energy, and from
/// `Γ_C = π²/(4γ)`. (80b) is the leading rate `k_0`.
#[derive(Clone, Debug)]
pub struct EckartAppendix {
    pub gamma_a: f64,
    pub gamma_b: f64,
    pub gamma_c: f64,
    pub sum: f64,
    pub stationary_energy: f64,
}

pub fn eckart_appendix_c(
    barrier: f64,
    opacity: f64,
    reduced_beta: f64,
) -> Result<EckartAppendix, SiError> {
    if !(barrier > 0.0) || !(opacity > 0.0) || !(reduced_beta > 1.0) {
        return Err(SiError::value("Eckart appendix"));
    }
    let s = 1.0 / reduced_beta;
    let v0 = barrier;
    let gamma = opacity;
    let w2 = gamma / (2.0 * s.powi(3) * v0 * v0);
    let w3 = -3.0 * gamma / (4.0 * s.powi(5) * v0.powi(3));
    let w4 = 15.0 * gamma / (8.0 * s.powi(7) * v0.powi(4));
    let gamma_a = -w4 / (8.0 * w2 * w2);
    let gamma_b = 15.0 * w3 * w3 / (72.0 * w2 * w2 * w2);
    let gamma_c = PI * PI / (4.0 * gamma);
    let sum = gamma_a + gamma_b + gamma_c;
    if ![gamma_a, gamma_b, gamma_c, sum]
        .iter()
        .all(|value| value.is_finite())
    {
        return Err(SiError::runtime("the Eckart appendix was not finite"));
    }
    Ok(EckartAppendix {
        gamma_a,
        gamma_b,
        gamma_c,
        sum,
        stationary_energy: v0 / (reduced_beta * reduced_beta),
    })
}

/// HTML (11): `Γ_1 = Γ_x + Γ_t − Γ_r`.
pub fn assemble_gamma1(spatial: f64, temporal: f64, reactant: f64) -> Result<f64, SiError> {
    let gamma1 = spatial + temporal - reactant;
    if !gamma1.is_finite() {
        return Err(SiError::value(
            "the assembled first-order coefficient is not finite",
        ));
    }
    Ok(gamma1)
}

/// One-dimensional scattering has `Z_r,0 = Z_r`, so this correction is zero.
pub fn reactant_correction_1d_scattering() -> f64 {
    0.0
}

/// Pinned diagrams and the corrected logarithm on one grid.
#[derive(Clone, Debug)]
pub struct PinnedEckart {
    pub spatial_a: f64,
    pub spatial_b: f64,
    pub spatial_c: f64,
    pub temporal_a: f64,
    pub temporal_b: f64,
    pub temporal_c: f64,
    pub reactant: f64,
    pub gamma1: f64,
    pub hbar: f64,
    pub phi: f64,
    pub rate: FirstOrderRate,
    pub semiclassical_ln_kappa: f64,
    pub action: f64,
    pub action_reference: f64,
    pub nodes: usize,
    pub lowest_pinned: f64,
    pub unstable_count: usize,
    pub unstable_eigenvalue: f64,
    pub translational_eigenvalue: f64,
    pub gradient_norm: f64,
}

/// `Γ_1` from two pinned grids.
///
/// `gamma1` cancels an `O(1/N)` trapezoid piece. `gamma1_quadratic` cancels
/// an `O(1/N²)` piece. `step` is the absolute change of `Γ_1` between the grids.
#[derive(Clone, Debug)]
pub struct ExtrapolatedPinned {
    pub coarse: PinnedEckart,
    pub fine: PinnedEckart,
    pub gamma1: f64,
    pub gamma1_quadratic: f64,
    pub step: f64,
    pub rate: FirstOrderRate,
}

pub fn eckart_pinned_extrapolated(
    barrier: &Eckart,
    temperature: f64,
    hbar: f64,
    nodes: usize,
) -> Result<ExtrapolatedPinned, SiError> {
    let fine_nodes = nodes
        .checked_mul(2)
        .ok_or_else(|| SiError::runtime("Eckart node count overflowed"))?;
    let coarse = eckart_pinned_correction(barrier, temperature, hbar, nodes)?;
    let fine = eckart_pinned_correction(barrier, temperature, hbar, fine_nodes)?;
    let gamma1 = 2.0 * fine.gamma1 - coarse.gamma1;
    let gamma1_quadratic = (4.0 * fine.gamma1 - coarse.gamma1) / 3.0;
    let step = (fine.gamma1 - coarse.gamma1).abs();
    if !gamma1.is_finite() || !gamma1_quadratic.is_finite() {
        return Err(SiError::runtime(
            "the extrapolated Eckart correction was not finite",
        ));
    }
    let rate = apply_first_order(fine.semiclassical_ln_kappa, gamma1, hbar)?;
    Ok(ExtrapolatedPinned {
        coarse,
        fine,
        gamma1,
        gamma1_quadratic,
        step,
        rate,
    })
}

/// Pinned `Γ_1` of the symmetric Eckart instanton.
///
/// Two dividing-surface beads are held fixed, which removes the translational
/// mode and the negative mode from the fluctuation operator. The spatial
/// diagrams are (35a–c). The temporal diagrams are (36a–c), with real-time
/// derivatives from (37). `Γ_r` is the one-dimensional scattering value.
/// The assembled factor is HTML (12).
///
/// The imaginary-time period is `τ_tot = βℏ`, and the crossover uses
/// `β_c = γ/(V0 ℏ)`. The orbit, Hessian, diagrams and leading logarithm all
/// see that period. At `ℏ = 1` the leading logarithm is
/// `semiclassical_eckart_rate`.
pub fn eckart_pinned_correction(
    barrier: &Eckart,
    temperature: f64,
    hbar: f64,
    nodes: usize,
) -> Result<PinnedEckart, SiError> {
    if !(temperature > 0.0) || !(hbar > 0.0) {
        return Err(SiError::value("Eckart pinned correction"));
    }
    let quarters = 4usize;
    if nodes % quarters != 0 || nodes / quarters < 2 {
        return Err(SiError::value("Eckart pinned nodes"));
    }
    let beta = 1.0 / (KB_DEFAULT * temperature);
    let tau_tot = beta * hbar;
    let opacity = barrier.opacity();
    let reduced = tau_tot * barrier.barrier / opacity;
    if !reduced.is_finite() || !(reduced > 1.0) {
        return Err(SiError::value(
            "the Eckart pinned correction is below crossover",
        ));
    }
    let sampled = sample_eckart(barrier, reduced, nodes)?;
    let mut position = sampled.position;
    let mut pins = Vec::new();
    for (index, coordinate) in position.iter().enumerate() {
        if *coordinate == 0.0 {
            pins.push(index);
        }
    }
    if pins.len() != 2 {
        return Err(SiError::runtime(
            "the Eckart orbit did not place both pins on the dividing surface",
        ));
    }
    position.rotate_left(pins[0]);
    let mut velocity = sampled.velocity;
    let mut acceleration = sampled.acceleration;
    velocity.rotate_left(pins[0]);
    acceleration.rotate_left(pins[0]);
    if velocity
        .iter()
        .chain(acceleration.iter())
        .any(|value| !value.is_finite())
    {
        return Err(SiError::runtime("the Eckart orbit velocity was not finite"));
    }
    let na = nodes / 2;
    if position[0] != 0.0 || position[na] != 0.0 {
        return Err(SiError::runtime(
            "the two dividing-surface beads are not half a period apart",
        ));
    }
    let dt = tau_tot / nodes as f64;
    let gradient_norm = polish(barrier, &mut position, barrier.mass, dt, na)?;
    let (curvature, third, fourth) = hvp_derivatives(barrier, &position)?;
    let spatial = spatial_diagrams(&position, &curvature, &third, &fourth, barrier.mass, dt, na)?;
    let temporal = temporal_diagrams(barrier, &position, barrier.mass, tau_tot, na)?;
    let reactant = reactant_correction_1d_scattering();
    let gamma1 = assemble_gamma1(
        spatial.a + spatial.b + spatial.c,
        temporal.a + temporal.b + temporal.c,
        reactant,
    )?;
    let (action_reference, _) =
        eckart_orbit(barrier.mass, barrier.width, barrier.barrier, reduced)?;
    let semiclassical = if hbar == 1.0 {
        semiclassical_eckart_rate(barrier, temperature)?
    } else {
        leading_eckart_log_kappa(opacity, reduced)?
    };
    let rate = apply_first_order(semiclassical, gamma1, hbar)?;
    let spectrum = periodic_spectrum(barrier.mass, dt, &curvature)?;
    let velocity = discrete_velocity(&position, dt);
    let translational = max_overlap(&spectrum.1, nodes, &velocity)?;
    let (unstable_count, unstable_eigenvalue) = remaining_negatives(&spectrum.0, translational);
    Ok(PinnedEckart {
        spatial_a: spatial.a,
        spatial_b: spatial.b,
        spatial_c: spatial.c,
        temporal_a: temporal.a,
        temporal_b: temporal.b,
        temporal_c: temporal.c,
        reactant,
        gamma1,
        hbar,
        phi: spatial.phi,
        rate,
        semiclassical_ln_kappa: semiclassical,
        action: sampled.action,
        action_reference,
        nodes,
        lowest_pinned: spatial.lowest,
        unstable_count,
        unstable_eigenvalue,
        translational_eigenvalue: spectrum.0[translational],
        gradient_norm,
    })
}

struct Spatial {
    a: f64,
    b: f64,
    c: f64,
    phi: f64,
    lowest: f64,
}

struct Temporal {
    a: f64,
    b: f64,
    c: f64,
}

struct FluxParts {
    phi: f64,
    left: f64,
    right: f64,
}

fn hvp_derivatives(
    barrier: &Eckart,
    position: &[f64],
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), SiError> {
    let mut curvature = Vec::with_capacity(position.len());
    let mut third = Vec::with_capacity(position.len());
    let mut fourth = Vec::with_capacity(position.len());
    for coordinate in position {
        let tower =
            hvp_tower_from_force(&[*coordinate], &[1.0], |seed| eckart_force(barrier, seed))?;
        curvature.push(tower.hvp[0]);
        third.push(tower.cubic[0]);
        fourth.push(tower.quartic[0]);
    }
    Ok((curvature, third, fourth))
}

fn free_indices(nodes: usize, na: usize) -> Vec<usize> {
    (0..nodes)
        .filter(|index| *index != 0 && *index != na)
        .collect()
}

fn link_dt_value(start: usize, na: usize, dta: f64, dtb: f64) -> f64 {
    if start < na {
        dta
    } else {
        dtb
    }
}

fn reduced_hessian(
    curvature: &[f64],
    mass: f64,
    dta: f64,
    dtb: f64,
    na: usize,
    free: &[usize],
) -> Result<Vec<f64>, SiError> {
    let nodes = curvature.len();
    let n = free.len();
    if n < 2 || !(mass > 0.0) || !(dta > 0.0) || !(dtb > 0.0) {
        return Err(SiError::value("pinned Hessian"));
    }
    let mut rank = vec![None; nodes];
    for (index, &bead) in free.iter().enumerate() {
        rank[bead] = Some(index);
    }
    let mut hessian = vec![0.0; n * n];
    for (row, &bead) in free.iter().enumerate() {
        let left = (bead + nodes - 1) % nodes;
        let right = (bead + 1) % nodes;
        let dt_left = link_dt_value(left, na, dta, dtb);
        let dt_right = link_dt_value(bead, na, dta, dtb);
        let dt_pot = if bead < na { dta } else { dtb };
        hessian[row * n + row] = mass / dt_left + mass / dt_right + dt_pot * curvature[bead];
        if let Some(col) = rank[left] {
            hessian[row * n + col] -= mass / dt_left;
        }
        if let Some(col) = rank[right] {
            hessian[row * n + col] -= mass / dt_right;
        }
    }
    Ok(hessian)
}

fn nonpositive(evals: &[f64]) -> Result<(usize, f64), SiError> {
    let mut lowest = *evals
        .first()
        .ok_or_else(|| SiError::runtime("the pinned spectrum was empty"))?;
    let mut count = 0usize;
    for value in evals {
        if !value.is_finite() {
            return Err(SiError::runtime("a fluctuation eigenvalue was not finite"));
        }
        if *value < lowest {
            lowest = *value;
        }
        if !(*value > 0.0) {
            count += 1;
        }
    }
    Ok((count, lowest))
}

fn green_function(evals: &[f64], evecs: &[f64]) -> Vec<f64> {
    let n = evals.len();
    let mut green = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut sum = 0.0;
            for mode in 0..n {
                sum += evecs[i * n + mode] * evecs[j * n + mode] / evals[mode];
            }
            green[i * n + j] = sum;
        }
    }
    green
}

fn spatial_diagrams(
    position: &[f64],
    curvature: &[f64],
    third: &[f64],
    fourth: &[f64],
    mass: f64,
    dt: f64,
    na: usize,
) -> Result<Spatial, SiError> {
    let free = free_indices(position.len(), na);
    let hessian = reduced_hessian(curvature, mass, dt, dt, na, &free)?;
    let (evals, evecs) = linalg::eigh(&hessian, free.len())?;
    let (bad, lowest) = nonpositive(&evals)?;
    if bad > 0 {
        return Err(SiError::next_order(NextOrderRefusal::NegativeMode {
            count: bad,
            lowest,
        }));
    }
    let green = green_function(&evals, &evecs);
    let n = free.len();
    let mut quartic = 0.0;
    let mut shaped = vec![0.0; n];
    for (index, &bead) in free.iter().enumerate() {
        let diagonal = green[index * n + index];
        quartic += dt * fourth[bead] * diagonal * diagonal;
        shaped[index] = dt * third[bead] * diagonal;
    }
    let gamma_a = -quartic / 8.0;
    let mut tadpole = 0.0;
    let mut sunset = 0.0;
    for i in 0..n {
        let left = dt * third[free[i]];
        for j in 0..n {
            let coupling = green[i * n + j];
            tadpole += shaped[i] * coupling * shaped[j];
            sunset += left * dt * third[free[j]] * coupling * coupling * coupling;
        }
    }
    let gamma_b = tadpole / 8.0 + sunset / 12.0;
    let phi = flux(position, mass, dt, dt, na)?;
    let gamma_c = flux_diagram(&green, third, &free, mass, dt, dt, na, &phi)?;
    if ![gamma_a, gamma_b, gamma_c]
        .iter()
        .all(|value| value.is_finite())
    {
        return Err(SiError::runtime("a pinned diagram was not finite"));
    }
    Ok(Spatial {
        a: gamma_a,
        b: gamma_b,
        c: gamma_c,
        phi: phi.phi,
        lowest,
    })
}

fn flux(position: &[f64], mass: f64, dta: f64, dtb: f64, na: usize) -> Result<FluxParts, SiError> {
    let nodes = position.len();
    let p_ia = mass * (position[1] - position[0]) / dta;
    let p_fa = mass * (position[na] - position[na - 1]) / dta;
    let p_ib = mass * (position[na + 1] - position[na]) / dtb;
    let p_fb = mass * (position[0] - position[nodes - 1]) / dtb;
    let left = p_ia + p_fb;
    let right = p_fa + p_ib;
    let phi = left * right;
    if !phi.is_finite() || phi == 0.0 {
        return Err(SiError::runtime("the flux prefactor vanished"));
    }
    Ok(FluxParts { phi, left, right })
}

fn flux_diagram(
    green: &[f64],
    third: &[f64],
    free: &[usize],
    mass: f64,
    dta: f64,
    dtb: f64,
    na: usize,
    phi: &FluxParts,
) -> Result<f64, SiError> {
    let nodes = third.len();
    let n = free.len();
    let mut rank = vec![None; nodes];
    for (index, &bead) in free.iter().enumerate() {
        rank[bead] = Some(index);
    }
    let slot = |bead: usize| -> Result<usize, SiError> {
        rank[bead].ok_or_else(|| SiError::runtime("a flux bead was pinned"))
    };
    let after_a = slot(1)?;
    let before_b = slot(na - 1)?;
    let after_b = slot(na + 1)?;
    let before_a = slot(nodes - 1)?;
    let mut grad = vec![0.0; n];
    grad[after_a] += mass / dta * phi.right;
    grad[before_a] += -mass / dtb * phi.right;
    grad[before_b] += phi.left * (-mass / dta);
    grad[after_b] += phi.left * (mass / dtb);
    let mut projected = vec![0.0; n];
    for i in 0..n {
        let mut sum = 0.0;
        for j in 0..n {
            sum += green[i * n + j] * grad[j];
        }
        projected[i] = sum;
    }
    let mut cubic = 0.0;
    for (index, &bead) in free.iter().enumerate() {
        let step = if bead < na { dta } else { dtb };
        cubic += projected[index] * step * third[bead] * green[index * n + index];
    }
    let pair =
        |left: usize, right: usize, mixed: f64| -> f64 { 2.0 * green[left * n + right] * mixed };
    let hessian = pair(after_a, before_b, -(mass / dta) * (mass / dta))
        + pair(before_a, after_b, -(mass / dtb) * (mass / dtb))
        + pair(after_a, after_b, (mass / dta) * (mass / dtb))
        + pair(before_a, before_b, (mass / dtb) * (mass / dta));
    Ok(-cubic / (2.0 * phi.phi) + hessian / (2.0 * phi.phi))
}

fn periodic_spectrum(
    mass: f64,
    dt: f64,
    curvature: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    let nodes = curvature.len();
    let mut matrix = vec![0.0; nodes * nodes];
    let spring = mass / dt;
    for i in 0..nodes {
        matrix[i * nodes + i] = spring + spring + dt * curvature[i];
        let next = (i + 1) % nodes;
        let prev = (i + nodes - 1) % nodes;
        matrix[i * nodes + next] -= spring;
        matrix[i * nodes + prev] -= spring;
    }
    linalg::eigh(&matrix, nodes)
}

fn discrete_velocity(position: &[f64], dt: f64) -> Vec<f64> {
    let nodes = position.len();
    (0..nodes)
        .map(|index| {
            let next = position[(index + 1) % nodes];
            let prev = position[(index + nodes - 1) % nodes];
            (next - prev) / (dt + dt)
        })
        .collect()
}

fn max_overlap(evecs: &[f64], n: usize, vector: &[f64]) -> Result<usize, SiError> {
    let norm = vector.iter().map(|value| value * value).sum::<f64>().sqrt();
    if !(norm > 0.0) {
        return Err(SiError::runtime("the projected vector vanished"));
    }
    let mut best = -1.0_f64;
    let mut index = 0usize;
    for mode in 0..n {
        let mut dot = 0.0;
        for row in 0..n {
            dot += evecs[row * n + mode] * vector[row];
        }
        let overlap = dot.abs() / norm;
        if overlap > best {
            best = overlap;
            index = mode;
        }
    }
    Ok(index)
}

fn remaining_negatives(evals: &[f64], skip: usize) -> (usize, f64) {
    let mut count = 0usize;
    let mut lowest = 0.0;
    let mut seen = false;
    for (mode, value) in evals.iter().enumerate() {
        if mode == skip {
            continue;
        }
        if !seen || *value < lowest {
            lowest = *value;
            seen = true;
        }
        if *value < 0.0 {
            count += 1;
        }
    }
    (count, lowest)
}

fn polish(
    barrier: &Eckart,
    position: &mut [f64],
    mass: f64,
    dt: f64,
    na: usize,
) -> Result<f64, SiError> {
    let free = free_indices(position.len(), na);
    let mut norm = l2(&free_gradient(barrier, position, mass, dt, na, &free)?);
    loop {
        let gradient = free_gradient(barrier, position, mass, dt, na, &free)?;
        let (curvature, _, _) = hvp_derivatives(barrier, position)?;
        let hessian = reduced_hessian(&curvature, mass, dt, dt, na, &free)?;
        let rhs: Vec<f64> = gradient.iter().map(|value| -value).collect();
        let step = linalg::solve(&hessian, free.len(), &rhs)?;
        let mut trial = position.to_vec();
        for (index, &bead) in free.iter().enumerate() {
            trial[bead] += step[index];
        }
        if trial.iter().any(|value| !value.is_finite()) {
            return Err(SiError::runtime("the pinned Newton step was not finite"));
        }
        let next = l2(&free_gradient(barrier, &trial, mass, dt, na, &free)?);
        if !(next < norm) {
            return Ok(norm);
        }
        position.copy_from_slice(&trial);
        norm = next;
    }
}

fn l2(values: &[f64]) -> f64 {
    values.iter().map(|value| value * value).sum::<f64>().sqrt()
}

fn free_gradient(
    barrier: &Eckart,
    position: &[f64],
    mass: f64,
    dt: f64,
    na: usize,
    free: &[usize],
) -> Result<Vec<f64>, SiError> {
    let beads: Vec<Jet> = position.iter().copied().map(Jet::real).collect();
    let step = Jet::real(dt);
    let gradient = gradient_jets(&beads, barrier, mass, step, step, na)?;
    Ok(free.iter().map(|&bead| gradient[bead].c[0]).collect())
}

fn gradient_jets(
    beads: &[Jet],
    barrier: &Eckart,
    mass: f64,
    dta: Jet,
    dtb: Jet,
    na: usize,
) -> Result<Vec<Jet>, SiError> {
    let nodes = beads.len();
    let mut gradient = Vec::with_capacity(nodes);
    for index in 0..nodes {
        let left = (index + nodes - 1) % nodes;
        let right = (index + 1) % nodes;
        let dt_left = if left < na { dta } else { dtb };
        let dt_right = if index < na { dta } else { dtb };
        let kin_left = (beads[index] - beads[left]) * (Jet::real(mass) / dt_left)?;
        let kin_right = (beads[index] - beads[right]) * (Jet::real(mass) / dt_right)?;
        let (_, slope, _) = eckart_potential(barrier.barrier, barrier.width, beads[index])?;
        let dt_pot = if index < na { dta } else { dtb };
        gradient.push(kin_left + kin_right + dt_pot * slope);
    }
    Ok(gradient)
}

fn leading_eckart_log_kappa(opacity: f64, reduced: f64) -> Result<f64, SiError> {
    // Same product as `semiclassical_eckart_rate`: α (β − 1) ((β − 1) / β).
    let log_prefactor = rgsafemath_core::ln_certified(2.0_f64)
        + 0.5
            * (rgsafemath_core::ln_certified(std::f64::consts::PI)
                + rgsafemath_core::ln_certified(opacity)
                - rgsafemath_core::ln_certified(reduced));
    let gap = reduced - 1.0;
    let value = log_prefactor + opacity * (gap * (gap / reduced));
    if !value.is_finite() {
        return Err(SiError::runtime("the Eckart leading rate was not finite"));
    }
    Ok(value)
}

fn temporal_diagrams(
    barrier: &Eckart,
    position: &[f64],
    mass: f64,
    period: f64,
    na: usize,
) -> Result<Temporal, SiError> {
    let nodes = position.len();
    let free = free_indices(nodes, na);
    let mut beads: Vec<Jet> = position.iter().copied().map(Jet::real).collect();
    let tau = Jet {
        c: [0.5 * period, 1.0, 0.0, 0.0, 0.0],
    };
    let dta = (tau / Jet::real(na as f64))?;
    let dtb = ((Jet::real(period) - tau) / Jet::real(na as f64))?;
    let mut curvature = vec![0.0; nodes];
    for (index, bead) in beads.iter().enumerate() {
        let (_, _, second) = eckart_potential(barrier.barrier, barrier.width, *bead)?;
        curvature[index] = second.c[0];
    }
    let hessian = reduced_hessian(&curvature, mass, dta.c[0], dtb.c[0], na, &free)?;
    for order in 1..JET {
        for &bead in &free {
            beads[bead].c[order] = 0.0;
        }
        let gradient = gradient_jets(&beads, barrier, mass, dta, dtb, na)?;
        let residual: Vec<f64> = free.iter().map(|&bead| gradient[bead].c[order]).collect();
        let rhs: Vec<f64> = residual.iter().map(|value| -value).collect();
        let step = linalg::solve(&hessian, free.len(), &rhs)?;
        for (index, &bead) in free.iter().enumerate() {
            beads[bead].c[order] = step[index];
        }
    }
    let action = action_series(&beads, barrier, mass, dta, dtb, na)?;
    let logarithm = ln_prefactor_series(&beads, barrier, mass, dta, dtb, na, &free)?;
    real_time_diagrams(action, logarithm)
}

fn action_series(
    beads: &[Jet],
    barrier: &Eckart,
    mass: f64,
    dta: Jet,
    dtb: Jet,
    na: usize,
) -> Result<Jet, SiError> {
    let nodes = beads.len();
    let mut action = Jet::zero();
    for index in 0..nodes {
        let next = (index + 1) % nodes;
        let step = if index < na { dta } else { dtb };
        let difference = beads[next] - beads[index];
        let kinetic = difference * difference * (Jet::real(0.5 * mass) / step)?;
        let (here, _, _) = eckart_potential(barrier.barrier, barrier.width, beads[index])?;
        let (there, _, _) = eckart_potential(barrier.barrier, barrier.width, beads[next])?;
        let potential = (here + there) * step * Jet::real(0.5);
        action = action + kinetic + potential;
    }
    finite(action.c)
}

fn ln_prefactor_series(
    beads: &[Jet],
    barrier: &Eckart,
    mass: f64,
    dta: Jet,
    dtb: Jet,
    na: usize,
    free: &[usize],
) -> Result<Jet, SiError> {
    let nodes = beads.len();
    let n = free.len();
    let mut rank = vec![None; nodes];
    for (index, &bead) in free.iter().enumerate() {
        rank[bead] = Some(index);
    }
    let mut coefficients = [(); JET].map(|_| vec![0.0; n * n]);
    for (row, &bead) in free.iter().enumerate() {
        let left = (bead + nodes - 1) % nodes;
        let right = (bead + 1) % nodes;
        let dt_left = if left < na { dta } else { dtb };
        let dt_right = if bead < na { dta } else { dtb };
        let (_, _, curvature) = eckart_potential(barrier.barrier, barrier.width, beads[bead])?;
        let dt_pot = if bead < na { dta } else { dtb };
        let diagonal =
            (Jet::real(mass) / dt_left)? + (Jet::real(mass) / dt_right)? + dt_pot * curvature;
        for order in 0..JET {
            coefficients[order][row * n + row] = diagonal.c[order];
        }
        if let Some(col) = rank[left] {
            let off = -(Jet::real(mass) / dt_left)?;
            for order in 0..JET {
                coefficients[order][row * n + col] = off.c[order];
            }
        }
        if let Some(col) = rank[right] {
            let off = -(Jet::real(mass) / dt_right)?;
            for order in 0..JET {
                coefficients[order][row * n + col] = off.c[order];
            }
        }
    }
    let ln_det = ln_det_series(&coefficients, n)?;
    let phi = phi_series(beads, mass, dta, dtb, na)?;
    let half = Jet::real(-(na as f64) * 0.5);
    let logarithm =
        half * dta.ln_abs()? + half * dtb.ln_abs()? + Jet::real(-0.5) * ln_det + phi.ln_abs()?;
    finite(logarithm.c)
}

fn phi_series(beads: &[Jet], mass: f64, dta: Jet, dtb: Jet, na: usize) -> Result<Jet, SiError> {
    let nodes = beads.len();
    let p_ia = (beads[1] - beads[0]) * (Jet::real(mass) / dta)?;
    let p_fa = (beads[na] - beads[na - 1]) * (Jet::real(mass) / dta)?;
    let p_ib = (beads[na + 1] - beads[na]) * (Jet::real(mass) / dtb)?;
    let p_fb = (beads[0] - beads[nodes - 1]) * (Jet::real(mass) / dtb)?;
    finite(((p_ia + p_fb) * (p_fa + p_ib)).c)
}

fn ln_det_series(coefficients: &[Vec<f64>], n: usize) -> Result<Jet, SiError> {
    let (evals, evecs) = linalg::eigh(&coefficients[0], n)?;
    let (bad, lowest) = nonpositive(&evals)?;
    if bad > 0 {
        return Err(SiError::next_order(NextOrderRefusal::NegativeMode {
            count: bad,
            lowest,
        }));
    }
    let mut greens = vec![vec![0.0; n * n]; JET];
    greens[0] = green_function(&evals, &evecs);
    for order in 1..JET - 1 {
        let mut rhs = vec![0.0; n * n];
        for piece in 1..=order {
            let product = mat_mul(&coefficients[piece], &greens[order - piece], n);
            for (cell, value) in rhs.iter_mut().zip(&product) {
                *cell -= *value;
            }
        }
        for col in 0..n {
            let column: Vec<f64> = (0..n).map(|row| rhs[row * n + col]).collect();
            let solved = linalg::solve(&coefficients[0], n, &column)?;
            for row in 0..n {
                greens[order][row * n + col] = solved[row];
            }
        }
    }
    let mut c = [0.0; JET];
    c[0] = evals
        .iter()
        .map(|value| rgsafemath_core::ln_certified(*value))
        .sum();
    for order in 1..JET {
        let moment = order - 1;
        let mut derivative = 0.0;
        for piece in 0..=moment {
            let factor = (moment - piece + 1) as f64;
            let product = mat_mul(&greens[piece], &coefficients[moment - piece + 1], n);
            derivative += factor * trace(&product, n);
        }
        c[order] = derivative / (order as f64);
    }
    finite(c)
}

fn mat_mul(left: &[f64], right: &[f64], n: usize) -> Vec<f64> {
    let mut product = vec![0.0; n * n];
    for i in 0..n {
        for k in 0..n {
            let weight = left[i * n + k];
            for j in 0..n {
                product[i * n + j] += weight * right[k * n + j];
            }
        }
    }
    product
}

fn trace(matrix: &[f64], n: usize) -> f64 {
    (0..n).map(|index| matrix[index * n + index]).sum()
}

fn real_time_diagrams(action: Jet, logarithm: Jet) -> Result<Temporal, SiError> {
    let s_tt = -action.derivative(2);
    let s_tau3 = action.derivative(3);
    let s_tttt = action.derivative(4);
    let lambda1 = logarithm.derivative(1);
    let lambda2 = logarithm.derivative(2);
    if s_tt == 0.0 || !s_tt.is_finite() {
        return Err(SiError::runtime(
            "the temporal curvature of the action vanished",
        ));
    }
    let gamma_a = -3.0 * s_tttt / (24.0 * s_tt * s_tt);
    let cubed = -(s_tau3 * s_tau3);
    let gamma_b = 15.0 * cubed / (72.0 * s_tt * s_tt * s_tt);
    let first = -(lambda1 * s_tau3) / (2.0 * s_tt * s_tt);
    let second = (-lambda2 - lambda1 * lambda1) / (2.0 * s_tt);
    let gamma_c = first + second;
    if ![gamma_a, gamma_b, gamma_c]
        .iter()
        .all(|value| value.is_finite())
    {
        return Err(SiError::runtime("a temporal diagram was not finite"));
    }
    Ok(Temporal {
        a: gamma_a,
        b: gamma_b,
        c: gamma_c,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next_order::apply_first_order;
    use crate::quantum_rate::exact_eckart_rate;

    fn assert_mpmath_reference(got: f64, reference: f64) {
        let relative = (got - reference).abs() / reference.abs();
        assert!(
            relative <= 1.0e-12,
            "got {got} mpmath reference {reference} relative {relative}"
        );
    }

    fn leading_at(barrier: &Eckart, temperature: f64) -> f64 {
        let opacity = barrier.opacity();
        let reduced = (1.0 / (KB_DEFAULT * temperature)) * barrier.barrier / opacity;
        leading_eckart_log_kappa(opacity, reduced).expect("leading log-rate")
    }

    #[test]
    fn leading_eckart_log_kappa_matches_mpmath_just_above_crossover() {
        // mpmath reference values from scripts/eckart_log_rate_mpmath.py.
        // `eckart_pinned_correction` uses this for `hbar != 1`.
        let width = 1.0e16 / (PI * 2.0_f64.sqrt());
        let explicit = Eckart {
            barrier: 1.0,
            mass: 1.0,
            width,
        };
        assert_eq!(explicit.opacity(), 1.0e16);
        assert_mpmath_reference(
            leading_at(&explicit, 3.15775021646317361e-11),
            20.68619284028206930143571,
        );
        let built = Eckart::from_opacity(1.0e14, 300.0).expect("barrier");
        assert_mpmath_reference(
            leading_at(&built, 300.0 / (1.0 + 1.0e-8)),
            17.39360776833323774425045,
        );
        let cold = Eckart::from_opacity(10.0, 300.0).expect("barrier");
        let reduced = (1.0 / (KB_DEFAULT * 3.0e-198)) * cold.barrier / cold.opacity();
        assert!(!((reduced - 1.0) * (reduced - 1.0)).is_finite());
        assert_mpmath_reference(leading_at(&cold, 3.0e-198), 9.999999999999999774046485e200);
    }

    #[test]
    fn pinned_spatial_hessian_refuses_a_negative_mode() {
        let nodes = 4usize;
        let na = 2usize;
        let mass = 1.0;
        let dt = 1.0;
        let curvature_value = -1.0e5;
        let diagonal = mass / dt + mass / dt + dt * curvature_value;
        let position = [0.0, 1.0, 0.0, -1.0];
        let curvature = [0.0, curvature_value, 0.0, curvature_value];
        let third = [0.0; 4];
        let fourth = [0.0; 4];
        let err = match spatial_diagrams(&position, &curvature, &third, &fourth, mass, dt, na) {
            Err(err) => err,
            Ok(_) => panic!("expected a negative-mode refusal, got the spatial diagrams"),
        };
        match err {
            SiError::NextOrder(NextOrderRefusal::NegativeMode { count, lowest }) => {
                assert_eq!(count, free_indices(nodes, na).len());
                assert_eq!(lowest, diagonal);
            }
            other => panic!("expected a negative-mode refusal, got {other}"),
        }
    }

    #[test]
    fn pinned_determinant_series_refuses_a_negative_mode() {
        let n = 2usize;
        let mut coefficients = [(); JET].map(|_| vec![0.0; n * n]);
        let negative = -2.0;
        let positive = 3.0;
        coefficients[0][0] = negative;
        coefficients[0][n + 1] = positive;
        let planted = [negative, positive];
        let expected = planted.iter().filter(|value| !(**value > 0.0)).count();
        let err = match ln_det_series(&coefficients, n) {
            Err(err) => err,
            Ok(_) => panic!("expected a negative-mode refusal, got the determinant series"),
        };
        match err {
            SiError::NextOrder(NextOrderRefusal::NegativeMode { count, lowest }) => {
                assert_eq!(count, expected);
                assert_eq!(lowest, negative);
            }
            other => panic!("expected a negative-mode refusal, got {other}"),
        }
    }

    #[test]
    fn thermal_time_follows_hbar_at_fixed_period() {
        let barrier = Eckart::from_opacity(12.0, 200.0).expect("barrier");
        let hbar = 2.0;
        let temperature = 160.0;
        let nodes = 16usize;
        let physical =
            eckart_pinned_correction(&barrier, temperature, hbar, nodes).expect("physical");
        let rescaled =
            eckart_pinned_correction(&barrier, temperature / hbar, 1.0, nodes).expect("rescaled");
        let bare = eckart_pinned_correction(&barrier, temperature, 1.0, nodes).expect("bare");
        assert!((physical.action - bare.action).abs() > 1.0e-3);
        assert!((physical.temporal_a - bare.temporal_a).abs() > 1.0e-4);
        assert!((physical.semiclassical_ln_kappa - bare.semiclassical_ln_kappa).abs() > 1.0e-3);
        assert_eq!(physical.rate.hbar_gamma1, hbar * physical.gamma1);
        assert_eq!(physical.action, rescaled.action);
        assert_eq!(physical.action_reference, rescaled.action_reference);
        assert_eq!(physical.spatial_a, rescaled.spatial_a);
        assert_eq!(physical.spatial_b, rescaled.spatial_b);
        assert_eq!(physical.spatial_c, rescaled.spatial_c);
        assert_eq!(physical.temporal_a, rescaled.temporal_a);
        assert_eq!(physical.temporal_b, rescaled.temporal_b);
        assert_eq!(physical.temporal_c, rescaled.temporal_c);
        assert_eq!(physical.gamma1, rescaled.gamma1);
        assert_eq!(physical.phi, rescaled.phi);
        assert_eq!(physical.lowest_pinned, rescaled.lowest_pinned);
        assert_eq!(
            physical.semiclassical_ln_kappa,
            rescaled.semiclassical_ln_kappa
        );
        assert_eq!(physical.gradient_norm, rescaled.gradient_norm);
    }

    #[test]
    fn first_order_factor_keeps_hbar_and_subtracts_the_reactant() {
        let gamma1 = assemble_gamma1(0.5, 0.25, 0.25).expect("assemble");
        assert_eq!(gamma1, 0.5);
        let scattering =
            assemble_gamma1(0.5, 0.25, reactant_correction_1d_scattering()).expect("scattering");
        assert_eq!(scattering, 0.75);
        let rate = apply_first_order(1.0, gamma1, 0.5).expect("rate");
        assert_eq!(rate.hbar, 0.5);
        assert_eq!(rate.hbar_gamma1, 0.25);
        assert!((rate.linear_ln_kappa - (1.0 + rate.hbar_gamma1.ln_1p())).abs() < 1.0e-15);
        assert!((rate.cumulant_ln_kappa - (1.0 + rate.hbar_gamma1)).abs() < 1.0e-15);
    }

    #[test]
    fn logarithm_of_a_shifted_scalar_matches_its_derivatives() {
        let mut coefficients = [(); JET].map(|_| vec![0.0]);
        coefficients[0][0] = 4.0;
        coefficients[1][0] = 1.0;
        let series = ln_det_series(&coefficients, 1).expect("log");
        assert!((series.c[0] - libm::log(4.0)).abs() < 1.0e-15);
        assert!((series.c[1] - 0.25).abs() < 1.0e-15);
        assert!((series.c[2] - (-1.0 / 32.0)).abs() < 1.0e-15);
    }

    #[test]
    fn appendix_c_matches_each_closed_form() {
        let barrier = Eckart::from_opacity(12.0, 200.0).expect("barrier");
        let reduced = 2.5;
        let terms =
            eckart_appendix_c(barrier.barrier, barrier.opacity(), reduced).expect("appendix");
        let gamma = barrier.opacity();
        let closed_a = -15.0 * reduced / (16.0 * gamma);
        let closed_b = 15.0 * reduced / (16.0 * gamma);
        let closed_c = PI * PI / (4.0 * gamma);
        assert!((terms.gamma_a - closed_a).abs() < 1.0e-12);
        assert!((terms.gamma_b - closed_b).abs() < 1.0e-12);
        assert!((terms.gamma_c - closed_c).abs() < 1.0e-12);
        assert!((terms.gamma_a + terms.gamma_b).abs() < 1.0e-12);
        assert!((terms.sum - closed_c).abs() < 1.0e-12);
        let other = eckart_appendix_c(barrier.barrier, barrier.opacity(), 3.0).expect("other");
        assert!((other.gamma_a - (-15.0 * 3.0 / (16.0 * gamma))).abs() < 1.0e-12);
        assert!((other.gamma_b - (15.0 * 3.0 / (16.0 * gamma))).abs() < 1.0e-12);
        assert!((other.gamma_c - closed_c).abs() < 1.0e-12);
    }

    #[test]
    fn jet_curvature_matches_the_hvp_tower() {
        let barrier = Eckart::from_opacity(12.0, 200.0).expect("barrier");
        let coordinate = barrier.width * 0.4;
        let (_, _, second) =
            eckart_potential(barrier.barrier, barrier.width, Jet::real(coordinate)).expect("jet");
        let tower =
            hvp_tower_from_force(&[coordinate], &[1.0], |seed| eckart_force(&barrier, seed))
                .expect("tower");
        assert!((second.c[0] - tower.hvp[0]).abs() < 1.0e-10);
    }

    #[test]
    fn reduced_hessian_matches_one_gradient_column() {
        let barrier = Eckart::from_opacity(12.0, 200.0).expect("barrier");
        let beta = 1.0 / (KB_DEFAULT * (200.0 / 2.5));
        let reduced = beta * barrier.barrier / barrier.opacity();
        let nodes = 8usize;
        let sampled = sample_eckart(&barrier, reduced, nodes).expect("sample");
        let mut position = sampled.position;
        let pin = position
            .iter()
            .position(|value| *value == 0.0)
            .expect("pin");
        position.rotate_left(pin);
        let na = nodes / 2;
        let dt = beta / nodes as f64;
        let (curvature, _, _) = hvp_derivatives(&barrier, &position).expect("hvp");
        let free = free_indices(nodes, na);
        let hessian =
            reduced_hessian(&curvature, barrier.mass, dt, dt, na, &free).expect("hessian");
        let mut beads: Vec<Jet> = position.iter().copied().map(Jet::real).collect();
        beads[free[0]].c[1] = 1.0;
        let step = Jet::real(dt);
        let gradient =
            gradient_jets(&beads, &barrier, barrier.mass, step, step, na).expect("gradient");
        let n = free.len();
        let mut gap = 0.0;
        for (row, &bead) in free.iter().enumerate() {
            let difference = (gradient[bead].c[1] - hessian[row * n]).abs();
            if difference > gap {
                gap = difference;
            }
        }
        eprintln!("pinned hessian column gap {gap:.3e}");
        assert!(gap < 1.0e-8);
    }

    #[test]
    fn eckart_pinned_terms_match_appendix_c() {
        let barrier = Eckart::from_opacity(12.0, 200.0).expect("barrier");
        let hbar = 1.0;
        let gamma = barrier.opacity();
        let target = PI * PI / (4.0 * gamma);
        for &reduced in &[2.5_f64, 3.0] {
            let temperature = 200.0 / reduced;
            let correction =
                eckart_pinned_extrapolated(&barrier, temperature, hbar, 128).expect("correction");
            let gap = (correction.gamma1 - target).abs();
            let quadratic = (correction.gamma1_quadratic - target).abs();
            let action_gap = (correction.fine.action - correction.fine.action_reference).abs();
            let fine = &correction.fine;
            eprintln!(
                "eckart b {reduced} nodes {}/{} gamma1 {:.12} quadratic {:.12} target {:.12} gap {:.3e} qgap {:.3e} step {:.3e} action_gap {:.3e} xa {:.6e} xb {:.6e} xc {:.6e} ta {:.6e} tb {:.6e} tc {:.6e} reactant {:.6e} phi {:.6e} pinned {:.6e} unstable {} {:.6e} trans {:.6e} grad {:.3e}",
                correction.coarse.nodes,
                fine.nodes,
                correction.gamma1,
                correction.gamma1_quadratic,
                target,
                gap,
                quadratic,
                correction.step,
                action_gap,
                fine.spatial_a,
                fine.spatial_b,
                fine.spatial_c,
                fine.temporal_a,
                fine.temporal_b,
                fine.temporal_c,
                fine.reactant,
                fine.phi,
                fine.lowest_pinned,
                fine.unstable_count,
                fine.unstable_eigenvalue,
                fine.translational_eigenvalue,
                fine.gradient_norm
            );
            let parts = assemble_gamma1(
                fine.spatial_a + fine.spatial_b + fine.spatial_c,
                fine.temporal_a + fine.temporal_b + fine.temporal_c,
                fine.reactant,
            )
            .expect("parts");
            assert_eq!(parts, fine.gamma1);
            assert_eq!(fine.reactant, 0.0);
            assert!(fine.spatial_c != 0.0);
            assert!(fine.unstable_count == 1);
            assert!(fine.unstable_eigenvalue < 0.0);
            assert!(fine.lowest_pinned > 0.0);
            assert!(action_gap < 1.0e-6);
            assert!(gap <= correction.step);
            let exact = exact_eckart_rate(&barrier, temperature).expect("exact");
            let leading_error = fine.semiclassical_ln_kappa - exact.log_kappa;
            let linear_error = correction.rate.linear_ln_kappa - exact.log_kappa;
            let cumulant_error = correction.rate.cumulant_ln_kappa - exact.log_kappa;
            eprintln!(
                "eckart b {reduced} exact {:.12} leading_err {:.6e} linear_err {:.6e} cumulant_err {:.6e} exact_bar {:.3e}",
                exact.log_kappa, leading_error, linear_error, cumulant_error, exact.bar
            );
            assert!(leading_error.abs() > linear_error.abs());
            assert!(leading_error.abs() > cumulant_error.abs());
            assert!(linear_error.abs() < 0.05);
        }
        let near = eckart_pinned_extrapolated(&barrier, 200.0 / 1.2, hbar, 128).expect("near");
        let exact_near = exact_eckart_rate(&barrier, 200.0 / 1.2).expect("exact near");
        let leading_near = (near.fine.semiclassical_ln_kappa - exact_near.log_kappa).abs();
        let linear_near = (near.rate.linear_ln_kappa - exact_near.log_kappa).abs();
        eprintln!(
            "eckart b 1.2 gamma1 {:.12} quadratic {:.12} gap {:.3e} qgap {:.3e} step {:.3e} leading_abs {:.6e} linear_abs {:.6e} unstable {} reactant {:.6e}",
            near.gamma1,
            near.gamma1_quadratic,
            (near.gamma1 - target).abs(),
            (near.gamma1_quadratic - target).abs(),
            near.step,
            leading_near,
            linear_near,
            near.fine.unstable_count,
            near.fine.reactant
        );
        assert!(linear_near > leading_near);
    }
}
