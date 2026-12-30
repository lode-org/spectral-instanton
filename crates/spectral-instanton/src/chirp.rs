//! Arcsinh-chirped cosine basis on the half period.
//!
//! The orbit is `x(φ) = Σ_k c_k cos kφ` with `φ ∈ [0, π]` a monotone image of
//! `θ = 2πτ/β`. With `u = cos θ`,
//!
//! ```text
//! s = asinh((u − u*)/σ),   v = (2s − s₊ − s₋)/(s₊ − s₋),   φ = acos v,
//! ```
//!
//! where `s± = s(±1)`. Equal spacing in `φ` crowds the nodes into the band
//! `|u − u*| ≲ σ`, which is where the kink sits. `u ↦ φ` is analytic and odd
//! about both ends, so `x(φ)` is even about `τ = 0` and `τ = β/2` like the
//! cosine orbit, and `σ → ∞` is the identity map.
//!
//! Every map quantity is evaluated in half-angle form. `1 ∓ u` and `s± − s`
//! are carried as products, never as differences of numbers near `±1` or
//! `s±`, so the nodes next to the ends keep full relative precision and no
//! value has to be clamped back into the domain of `acos` or `sqrt`.

use crate::bound::ActionSum;
use crate::counter::CallCounter;
use crate::dct;
use crate::error::SiError;
use crate::harmonics::{self, half_turns};
use crate::linalg;
use crate::pes::{rows, Pes, PesDeriv};
use crate::spectral::PI;
use rgsafemath_core::{
    acos_certified, asinh_certified, atan2_certified, cos_certified, cospi_certified,
    exp_certified, hypot_certified, ln1p_certified, ln_certified, sin_certified, sincos_certified,
    sincospi_certified, sinh_certified,
};

/// Refusal of a path that does not move.
pub(crate) const PATH_AT_REST: &str = "the orbit has no kinetic density to place the chirp";

pub use gauss_jacobi_quad::MapPoint;

/// How an orbit-derived amplitude profile enters the cold basis.
///
/// The profile is `A(phi) = 1 + a cos(2 phi)` with `|a| <= 1/2`, the
/// amplitude-shaped construction in B. M. Goodson, D. Goswami, H. Rabitz,
/// and W. S. Warren, J. Chem. Phys. 112, 5081 (2000), and D. Goswami,
/// Phys. Rep. 374, 385 (2003).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AmplitudeMode {
    /// Ordinary cosine trial and test functions.
    #[default]
    None,
    /// `b_0 = 1` and `b_k = A(phi) cos(k phi)` for `k > 0`.
    Envelope,
    /// Ordinary cosines. `A^2` scales the coefficient Gram only.
    ///
    /// The certified fluctuation determinant samples that cosine orbit.
    /// The squared profile stays off the orbit and off the prefactor.
    WeightedGram,
}

/// `A(phi) = 1 + a cos(2 phi)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmplitudeProfile {
    mode: AmplitudeMode,
    coefficient: f64,
}

impl AmplitudeProfile {
    pub fn none() -> Self {
        Self {
            mode: AmplitudeMode::None,
            coefficient: 0.0,
        }
    }

    pub fn new(mode: AmplitudeMode, coefficient: f64) -> Result<Self, SiError> {
        if !coefficient.is_finite() || coefficient.abs() > 0.5 {
            return Err(SiError::value(
                "the amplitude coefficient is outside [-1/2, 1/2]",
            ));
        }
        if mode == AmplitudeMode::None {
            return Ok(Self::none());
        }
        Ok(Self { mode, coefficient })
    }

    pub fn mode(self) -> AmplitudeMode {
        self.mode
    }

    pub fn coefficient(self) -> f64 {
        self.coefficient
    }

    fn value(self, phi: f64) -> f64 {
        1.0 + self.coefficient * cospi_certified(2.0 * half_turns(phi))
    }

    fn measure(self, phi: f64) -> f64 {
        if self.mode == AmplitudeMode::WeightedGram {
            let value = self.value(phi);
            value * value
        } else {
            1.0
        }
    }

    /// `A` and its derivatives at `phi = pi x` where they multiply the cosines,
    /// and `None` where the basis is the ordinary cosine.
    fn modulation(self, x: f64) -> Option<Modulation> {
        if self.mode != AmplitudeMode::Envelope || self.coefficient == 0.0 {
            return None;
        }
        let (sine, cosine) = sincospi_certified(2.0 * x);
        Some(Modulation {
            value: 1.0 + self.coefficient * cosine,
            slope: -2.0 * self.coefficient * sine,
            curvature: -4.0 * self.coefficient * cosine,
        })
    }
}

/// `A(phi)` and its first two derivatives at one phase.
#[derive(Debug, Clone, Copy)]
struct Modulation {
    value: f64,
    slope: f64,
    curvature: f64,
}

/// Mode `k` of the basis or its `phi` derivative of `order`, from `sin(k phi)`
/// and `cos(k phi)`.
fn mode_sample(
    modulation: Option<Modulation>,
    k: usize,
    (sine, cosine): (f64, f64),
    order: u32,
) -> f64 {
    if k == 0 {
        return if order == 0 { 1.0 } else { 0.0 };
    }
    let wave = k as f64;
    match (modulation, order) {
        (None, 0) => cosine,
        (None, 1) => -wave * sine,
        (None, _) => -wave * wave * cosine,
        (Some(a), 0) => a.value * cosine,
        (Some(a), 1) => a.slope * cosine - a.value * wave * sine,
        (Some(a), _) => {
            a.curvature * cosine - 2.0 * a.slope * wave * sine - a.value * wave * wave * cosine
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum MapKind {
    Identity,
    Analytic(gauss_jacobi_quad::ChirpMap),
}

/// Physical-time identity or an analytic arcsinh chirp.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChirpMap {
    /// Kink centre in `(0, pi)`.
    pub theta_star: f64,
    /// Kink half-width in `u = cos theta`. An identity map stores `1`.
    pub sigma: f64,
    kind: MapKind,
    amplitude: AmplitudeProfile,
}

impl ChirpMap {
    /// Analytic map. A call with no amplitude argument stores [`AmplitudeMode::None`].
    pub fn new(theta_star: f64, sigma: f64) -> Result<Self, SiError> {
        Ok(Self {
            theta_star,
            sigma,
            kind: MapKind::Analytic(gauss_jacobi_quad::ChirpMap::new(theta_star, sigma)?),
            amplitude: AmplitudeProfile::none(),
        })
    }

    /// Identity in `phi = theta`. The stored centre is the kinetic centre, not a
    /// stand-in of `pi/2` after the orbit has moved.
    pub fn plain(theta_star: f64) -> Result<Self, SiError> {
        if !(theta_star > 0.0 && theta_star < PI && theta_star.is_finite()) {
            return Err(SiError::value("the plain chirp centre is outside (0, pi)"));
        }
        Ok(Self {
            theta_star,
            sigma: 1.0,
            kind: MapKind::Identity,
            amplitude: AmplitudeProfile::none(),
        })
    }

    pub fn from_parts(
        plain: bool,
        theta_star: f64,
        sigma: f64,
        mode: AmplitudeMode,
        coefficient: f64,
    ) -> Result<Self, SiError> {
        let map = if plain {
            Self::plain(theta_star)?
        } else {
            Self::new(theta_star, sigma)?
        };
        map.with_amplitude(mode, coefficient)
    }

    pub fn is_plain(self) -> bool {
        matches!(self.kind, MapKind::Identity)
    }

    pub fn amplitude_mode(self) -> AmplitudeMode {
        self.amplitude.mode()
    }

    pub fn amplitude_coefficient(self) -> f64 {
        self.amplitude.coefficient()
    }

    /// `A(phi)` in envelope mode, and `1` for every other mode.
    pub fn profile(self, phi: f64) -> f64 {
        if self.amplitude.mode() == AmplitudeMode::Envelope {
            self.amplitude.value(phi)
        } else {
            1.0
        }
    }

    /// Basis value or `phi` derivative shared by the action, the Gram, the
    /// Morse block, and the prefactor.
    ///
    /// Mode 0 is the constant 1. For `k > 0`, envelope mode uses the product
    /// rule on `A(phi) cos(k phi)`. Every other mode uses the ordinary cosine,
    /// so a zero amplitude matches the unmodulated basis.
    pub fn basis(self, k: usize, phi: f64, order: u32) -> f64 {
        let x = half_turns(phi);
        let modulation = self.amplitude.modulation(x);
        mode_sample(modulation, k, sincospi_certified(k as f64 * x), order)
    }

    /// Calls `visit(k, value)` with [`ChirpMap::basis`] of the modes `k` from 0
    /// to `modes - 1` at one phase.
    pub(crate) fn for_each_mode(
        self,
        modes: usize,
        phi: f64,
        order: u32,
        mut visit: impl FnMut(usize, f64),
    ) {
        let x = half_turns(phi);
        let modulation = self.amplitude.modulation(x);
        if modulation.is_none() && order == 0 {
            harmonics::for_each_cosine(x, modes, visit);
        } else {
            harmonics::for_each(x, modes, |k, sine, cosine| {
                visit(k, mode_sample(modulation, k, (sine, cosine), order));
            });
        }
    }

    /// [`ChirpMap::basis`] of the first `modes` modes at one phase.
    pub(crate) fn basis_row(self, modes: usize, phi: f64) -> Vec<f64> {
        let mut row = Vec::with_capacity(modes);
        self.for_each_mode(modes, phi, 0, |_, value| row.push(value));
        row
    }

    pub fn with_amplitude(
        mut self,
        mode: AmplitudeMode,
        coefficient: f64,
    ) -> Result<Self, SiError> {
        self.amplitude = AmplitudeProfile::new(mode, coefficient)?;
        Ok(self)
    }

    pub fn with_width(self, sigma: f64) -> Result<Self, SiError> {
        if self.is_plain() {
            return Ok(self);
        }
        let mut map = Self::new(self.theta_star, sigma)?;
        map.amplitude = self.amplitude;
        Ok(map)
    }

    pub fn with_centre(self, theta_star: f64) -> Result<Self, SiError> {
        let mut map = if self.is_plain() {
            Self::plain(theta_star)?
        } else {
            Self::new(theta_star, self.sigma)?
        };
        map.amplitude = self.amplitude;
        Ok(map)
    }

    pub fn span(self) -> f64 {
        match self.kind {
            MapKind::Identity => 0.0,
            MapKind::Analytic(map) => map.span(),
        }
    }

    pub fn inverse(&self, phi: f64) -> Result<MapPoint, SiError> {
        match self.kind {
            MapKind::Identity => {
                if !(phi.is_finite() && (0.0..=PI).contains(&phi)) {
                    return Err(SiError::value("the map coordinate is outside [0, pi]"));
                }
                Ok(MapPoint {
                    theta: phi,
                    g: 1.0,
                    g_phi: 0.0,
                })
            }
            MapKind::Analytic(map) => Ok(map.inverse(phi)?),
        }
    }

    pub fn forward(&self, theta: f64) -> Result<f64, SiError> {
        match self.kind {
            MapKind::Identity => {
                let endpoint_roundoff = 2.0 * f64::EPSILON * PI;
                let theta = if (-endpoint_roundoff..0.0).contains(&theta) {
                    0.0
                } else if (PI..=PI + endpoint_roundoff).contains(&theta) {
                    PI
                } else {
                    theta
                };
                if !(theta.is_finite() && (0.0..=PI).contains(&theta)) {
                    return Err(SiError::value("the map coordinate is outside [0, pi]"));
                }
                Ok(theta)
            }
            MapKind::Analytic(map) => Ok(map.forward(theta)?),
        }
    }
}

/// Uniform phase nodes with physical times and map rates.
#[derive(Debug, Clone)]
pub struct ChirpGrid {
    pub m: usize,
    pub beta: f64,
    pub map: ChirpMap,
    pub phi: Vec<f64>,
    pub tau: Vec<f64>,
    pub rate: Vec<f64>,
    pub weights: Vec<f64>,
}

impl ChirpGrid {
    pub fn new(map: ChirpMap, beta: f64, m: usize) -> Result<Self, SiError> {
        match map.kind {
            MapKind::Analytic(analytic) => {
                let grid = gauss_jacobi_quad::ChirpGrid::new(analytic, beta, m)?;
                Ok(Self {
                    m: grid.m,
                    beta: grid.beta,
                    map,
                    phi: grid.phi,
                    tau: grid.tau,
                    rate: grid.rate,
                    weights: grid.weights,
                })
            }
            MapKind::Identity => identity_grid(map, beta, m),
        }
    }

    /// Identity grid on `m` panels of period `beta`.
    pub fn identity(m: usize, beta: f64) -> Result<Self, SiError> {
        Self::new(ChirpMap::plain(0.5 * PI)?, beta, m)
    }

    pub fn nodes(&self) -> usize {
        self.m + 1
    }

    /// Whether every second node is one of `coarse` and has half of its weight.
    pub(crate) fn refines(&self, coarse: &Self) -> bool {
        let halves = coarse.weights.iter().map(|weight| 0.5 * weight);
        self.m == 2 * coarse.m
            && self.beta == coarse.beta
            && self.phi.iter().step_by(2).eq(&coarse.phi)
            && self.rate.iter().step_by(2).eq(&coarse.rate)
            && self.weights.iter().step_by(2).copied().eq(halves)
    }
}

fn identity_grid(map: ChirpMap, beta: f64, m: usize) -> Result<ChirpGrid, SiError> {
    if !(beta > 0.0 && beta.is_finite()) {
        return Err(SiError::value(
            "the chirp period must be positive and finite",
        ));
    }
    if m < 2 {
        return Err(SiError::value("the chirp grid needs two panels"));
    }
    // Indices above 2^53 collide in f64, so `phi = pi * t / m` repeats.
    // The analytic arm returns SizeOverflow before allocation. This arm matches.
    if m as u128 > (1_u128 << f64::MANTISSA_DIGITS) {
        return Err(gauss_jacobi_quad::SpectralError::SizeOverflow { name: "chirp grid" }.into());
    }
    let nodes = m
        .checked_add(1)
        .ok_or(gauss_jacobi_quad::SpectralError::SizeOverflow { name: "chirp grid" })?;
    let rate_value = 2.0 * PI / beta;
    let mut weights = reserve_grid(nodes)?;
    weights.resize(nodes, PI / m as f64);
    weights[0] *= 0.5;
    weights[m] *= 0.5;
    let mut phi = reserve_grid(nodes)?;
    let mut tau = reserve_grid(nodes)?;
    for t in 0..=m {
        let point = PI * t as f64 / m as f64;
        phi.push(point);
        tau.push(point / rate_value);
    }
    let mut rate = reserve_grid(nodes)?;
    rate.resize(nodes, rate_value);
    Ok(ChirpGrid {
        m,
        beta,
        map,
        phi,
        tau,
        rate,
        weights,
    })
}

/// Node buffer for [`identity_grid`].
///
/// `try_reserve_exact` returns [`gauss_jacobi_quad::SpectralError::Allocation`]
/// when the buffer exceeds the process, including `m = 1 << 40`.
fn reserve_grid(nodes: usize) -> Result<Vec<f64>, SiError> {
    let mut output = Vec::new();
    output.try_reserve_exact(nodes).map_err(|_| {
        SiError::from(gauss_jacobi_quad::SpectralError::Allocation {
            name: "chirp grid",
            size: nodes,
        })
    })?;
    Ok(output)
}

/// [`ChirpMap::basis`] of the map of `grid`.
#[cfg(test)]
fn basis_value(grid: &ChirpGrid, k: usize, phi: f64, order: u32) -> f64 {
    grid.map.basis(k, phi, order)
}

/// Node samples of [`ChirpMap::basis`]. A plain cosine mode keeps the DCT.
pub(crate) fn grid_series(
    coeff: &[f64],
    k_count: usize,
    d: usize,
    grid: &ChirpGrid,
    order: u32,
) -> Result<Vec<f64>, SiError> {
    on_grid(coeff, k_count, d, grid, order)
}

fn synthesize_direct(
    coeff: &[f64],
    k_count: usize,
    d: usize,
    grid: &ChirpGrid,
    order: u32,
) -> Result<Vec<f64>, SiError> {
    if d == 0 || coeff.len() != k_count.saturating_mul(d) {
        return Err(SiError::value(
            "amplitude coefficient count differs from the basis dimensions",
        ));
    }
    Ok(grid
        .phi
        .iter()
        .flat_map(|&phi| cosine_series(coeff, k_count, d, grid.map, phi, order))
        .collect())
}

/// Sum of `coeff_k` times [`ChirpMap::basis`] at `phi`. Orders above 1 read as 2.
pub(crate) fn cosine_series(
    coeff: &[f64],
    k_count: usize,
    d: usize,
    map: ChirpMap,
    phi: f64,
    order: u32,
) -> Vec<f64> {
    let mut sum = vec![0.0; d];
    map.for_each_mode(k_count, phi, order, |k, value| {
        linalg::add_scaled(&mut sum, value, harmonics::row(coeff, d, k));
    });
    sum
}

/// [`cosine_series`] of the orders 0, 1 and 2, from one evaluation of the
/// sines and cosines.
pub(crate) fn cosine_series_jet(
    coeff: &[f64],
    k_count: usize,
    d: usize,
    map: ChirpMap,
    phi: f64,
) -> [Vec<f64>; 3] {
    let x = half_turns(phi);
    let modulation = map.amplitude.modulation(x);
    let mut jet = [(); 3].map(|()| vec![0.0; d]);
    harmonics::for_each(x, k_count, |k, sine, cosine| {
        for (order, sum) in (0..).zip(&mut jet) {
            let value = mode_sample(modulation, k, (sine, cosine), order);
            linalg::add_scaled(sum, value, harmonics::row(coeff, d, k));
        }
    });
    jet
}

fn on_grid(
    coeff: &[f64],
    k_count: usize,
    d: usize,
    grid: &ChirpGrid,
    order: u32,
) -> Result<Vec<f64>, SiError> {
    if grid.map.amplitude.mode() != AmplitudeMode::Envelope {
        return match order {
            0 => dct::cc_synthesize(coeff, k_count, d, grid.m),
            1 => phi_derivative(coeff, k_count, d, grid.m),
            _ => {
                let mut curvature = vec![0.0; k_count * d];
                for k in 1..k_count {
                    for a in 0..d {
                        curvature[k * d + a] = -((k * k) as f64) * coeff[k * d + a];
                    }
                }
                dct::cc_synthesize(&curvature, k_count, d, grid.m)
            }
        };
    }
    synthesize_direct(coeff, k_count, d, grid, order)
}

/// `x_φ` at the nodes.
pub fn phi_derivative(
    coeff: &[f64],
    k_count: usize,
    d: usize,
    m: usize,
) -> Result<Vec<f64>, SiError> {
    let mut sine = vec![0.0; k_count * d];
    for k in 1..k_count {
        for a in 0..d {
            sine[k * d + a] = -(k as f64) * coeff[k * d + a];
        }
    }
    dct::dst_synthesize(&sine, k_count, d, m)
}

/// `∂S_kin/∂c` of `S_kin = 2 Σ_t w_t ½ m φ̇ x_φ²`. Linear in `coeff`.
pub fn kinetic_gradient(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
) -> Result<Vec<f64>, SiError> {
    let d = masses.len();
    let xphi = on_grid(coeff, k_count, d, grid, 1)?;
    if grid.map.amplitude.mode() == AmplitudeMode::Envelope {
        let mut out = vec![0.0; k_count * d];
        for t in 0..grid.nodes() {
            let weight = 2.0 * grid.weights[t] * grid.rate[t];
            grid.map
                .for_each_mode(k_count, grid.phi[t], 1, |k, derivative| {
                    for a in 0..d {
                        out[k * d + a] += weight * masses[a] * derivative * xphi[t * d + a];
                    }
                });
        }
        return Ok(out);
    }
    let mut samples = vec![0.0; grid.nodes() * d];
    for t in 0..grid.nodes() {
        for a in 0..d {
            samples[t * d + a] = masses[a] * grid.rate[t] * xphi[t * d + a];
        }
    }
    let mut out = dct::dst_project(&samples, grid.m, k_count, d, 2.0 * PI)?;
    for k in 0..k_count {
        for a in 0..d {
            out[k * d + a] *= -(k as f64);
        }
    }
    Ok(out)
}

/// `2 Σ_t w_t cos(kφ_t) f_t / φ̇_t`.
pub(crate) fn potential_projection(
    samples: &[f64],
    k_count: usize,
    d: usize,
    grid: &ChirpGrid,
) -> Result<Vec<f64>, SiError> {
    if grid.map.amplitude.mode() == AmplitudeMode::Envelope {
        let mut out = vec![0.0; k_count * d];
        for t in 0..grid.nodes() {
            let weight = 2.0 * grid.weights[t] / grid.rate[t];
            grid.map.for_each_mode(k_count, grid.phi[t], 0, |k, basis| {
                for a in 0..d {
                    out[k * d + a] += weight * basis * samples[t * d + a];
                }
            });
        }
        return Ok(out);
    }
    let mut scaled = samples.to_vec();
    for t in 0..grid.nodes() {
        for a in 0..d {
            scaled[t * d + a] /= grid.rate[t];
        }
    }
    dct::cc_project(&scaled, grid.m, k_count, d, 2.0 * PI)
}

/// The residual of a path on twice its cosines, from the `gradient` at the
/// nodes of `grid`. No call of the surface is needed.
pub(crate) fn residual_on_doubled_basis(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
    gradient: &[f64],
) -> Result<Vec<f64>, SiError> {
    let d = masses.len();
    let mut lifted = coeff.to_vec();
    lifted.resize(2 * k_count * d, 0.0);
    let mut residual = potential_projection(gradient, 2 * k_count, d, grid)?;
    let kinetic = kinetic_gradient(&lifted, 2 * k_count, masses, grid)?;
    for (slot, value) in residual.iter_mut().zip(kinetic) {
        *slot += value;
    }
    Ok(residual)
}

/// One evaluation of the chirped action and its gradient.
#[derive(Debug, Clone)]
pub struct ChirpEval {
    pub residual: Vec<f64>,
    /// `β ∂R/∂β` at fixed coefficients: the potential part minus the kinetic part.
    pub residual_log_beta: Vec<f64>,
    /// `∫₀^β ½ m ẋ² + (V − V‡) dτ`.
    pub action: f64,
    /// `∫₀^β m ẋ² dτ`.
    pub b_int: f64,
    pub path: Vec<f64>,
    /// `∇V` at every node of `path`, `nodes × d`.
    pub gradient: Vec<f64>,
    /// `V` at every node of `path`.
    pub energy: Vec<f64>,
    /// Absolute error of reporting `action`, from the one chirp boundary.
    pub action_width: f64,
}

/// `S = 2 Σ_t w_t [½ m φ̇ x_φ² + (V − V‡)/φ̇]` and `R = ∂S/∂c`.
///
/// The quadrature is the action, so `R` is its exact gradient and the
/// Jacobian of [`jacobian_matvec`] is symmetric.
pub fn evaluate<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
    e_ts: f64,
    pes: &mut P,
    counter: &mut CallCounter,
) -> Result<ChirpEval, SiError> {
    let nodes = grid.nodes();
    let path = on_grid(coeff, k_count, masses.len(), grid, 0)?;
    let got = pes.evaluate(&path, nodes, masses.len(), 1);
    counter.add(nodes, 1);
    evaluated(coeff, k_count, masses, grid, e_ts, path, got)
}

/// [`evaluate`] of a path whose evaluation on half as many panels is `coarse`.
///
/// The grid [refines](ChirpGrid::refines) the one of `coarse`, so the surface
/// is asked at the new nodes only, `grid.m / 2` of them. A trapezoidal sum on
/// the finer grid is half of the coarser one and the part of the new nodes.
pub(crate) fn evaluate_between<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
    e_ts: f64,
    coarse: &ChirpEval,
    pes: &mut P,
) -> Result<ChirpEval, SiError> {
    let d = masses.len();
    let mut path = on_grid(coeff, k_count, d, grid, 0)?;
    let slope = on_grid(coeff, k_count, d, grid, 1)?;
    let new_of = |rows: &[f64], width: usize| -> Vec<f64> {
        let new = rows.chunks_exact(width).skip(1).step_by(2);
        new.flatten().copied().collect()
    };
    let nodes = grid.m / 2;
    let got = pes.evaluate(&new_of(&path, d), nodes, d, 1);
    let (energy, between) = batch(got, nodes, d)?;
    let sum = ActionSum::new(
        masses,
        &new_of(&slope, d),
        &energy,
        e_ts,
        &new_of(&grid.weights, 1),
        &new_of(&grid.rate, 1),
    )
    .and(
        0.5 * coarse.action,
        0.5 * coarse.b_int,
        0.5 * coarse.action_width,
    );
    let mut energies = Vec::with_capacity(grid.nodes());
    let mut gradient = Vec::with_capacity(path.len());
    for (t, x) in path.chunks_exact_mut(d).enumerate() {
        let of_half = t / 2 * d..(t / 2 + 1) * d;
        if t % 2 == 0 {
            // The longer transform rounds this place in another way.
            x.copy_from_slice(&coarse.path[of_half.clone()]);
            energies.push(coarse.energy[t / 2]);
            gradient.extend_from_slice(&coarse.gradient[of_half]);
        } else {
            energies.push(energy[t / 2]);
            gradient.extend_from_slice(&between[of_half]);
        }
    }
    let at_nodes = (path, energies, gradient);
    assembled(coeff, k_count, masses, grid, sum, at_nodes)
}

/// The energies and the gradient of a batch of `nodes` geometries.
fn batch(got: PesDeriv, nodes: usize, d: usize) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    let gradient = got
        .gradient
        .ok_or_else(|| SiError::runtime("the surface returned no gradient"))?;
    if got.energy.len() != nodes || gradient.len() != nodes * d {
        return Err(SiError::value(
            "the surface batch does not match the chirp grid",
        ));
    }
    Ok((got.energy, gradient))
}

/// [`evaluate`] of a `path` for which the surface has answered `got`.
pub(crate) fn evaluated(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
    e_ts: f64,
    path: Vec<f64>,
    got: PesDeriv,
) -> Result<ChirpEval, SiError> {
    let d = masses.len();
    let (energy, gradient) = batch(got, grid.nodes(), d)?;
    let slope = on_grid(coeff, k_count, d, grid, 1)?;
    let sum = ActionSum::new(masses, &slope, &energy, e_ts, &grid.weights, &grid.rate);
    let at_nodes = (path, energy, gradient);
    assembled(coeff, k_count, masses, grid, sum, at_nodes)
}

/// The residuals of a path beside its action, from the geometries, the energies,
/// and the gradients at the nodes.
fn assembled(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
    sum: ActionSum,
    (path, energy, gradient): (Vec<f64>, Vec<f64>, Vec<f64>),
) -> Result<ChirpEval, SiError> {
    let pot = potential_projection(&gradient, k_count, masses.len(), grid)?;
    let kin = kinetic_gradient(coeff, k_count, masses, grid)?;
    if !sum.action.is_finite() || !sum.b_int.is_finite() {
        return Err(SiError::runtime("the chirped action is not finite"));
    }
    let action_width = sum.width()?;
    let mut residual = pot.clone();
    let mut residual_log_beta = pot;
    for i in 0..residual.len() {
        residual[i] += kin[i];
        residual_log_beta[i] -= kin[i];
    }
    Ok(ChirpEval {
        residual,
        residual_log_beta,
        action: sum.action,
        b_int: sum.b_int,
        path,
        gradient,
        energy,
        action_width,
    })
}

/// `J v`, one directional product per node; the Hessian is never formed.
pub fn jacobian_matvec<P: Pes>(
    path: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
    v: &[f64],
    pes: &mut P,
    counter: &mut CallCounter,
) -> Result<Vec<f64>, SiError> {
    let d = masses.len();
    let nodes = grid.nodes();
    let dx = on_grid(v, k_count, d, grid, 0)?;
    let mut hv = vec![0.0; nodes * d];
    pes.expect_products(&mut rows(path, &dx, d));
    for t in 0..nodes {
        let product = pes.product(&path[t * d..(t + 1) * d], &dx[t * d..(t + 1) * d])?;
        if product.len() != d {
            return Err(SiError::value("directional product length"));
        }
        hv[t * d..(t + 1) * d].copy_from_slice(&product);
    }
    counter.hessian += nodes as u64;
    let mut out = potential_projection(&hv, k_count, d, grid)?;
    let kin = kinetic_gradient(v, k_count, masses, grid)?;
    for i in 0..out.len() {
        out[i] += kin[i];
    }
    Ok(out)
}

/// `J v` with the nodal products `H(x_t) δx_t` supplied by `product(t, δx_t)`.
pub fn jacobian_matvec_nodal<F>(
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
    v: &[f64],
    mut product: F,
) -> Result<Vec<f64>, SiError>
where
    F: FnMut(usize, &[f64]) -> Result<Vec<f64>, SiError>,
{
    let d = masses.len();
    let nodes = grid.nodes();
    let dx = on_grid(v, k_count, d, grid, 0)?;
    let mut hv = vec![0.0; nodes * d];
    for t in 0..nodes {
        let image = product(t, &dx[t * d..(t + 1) * d])?;
        if image.len() != d {
            return Err(SiError::value("directional product length"));
        }
        hv[t * d..(t + 1) * d].copy_from_slice(&image);
    }
    let mut out = potential_projection(&hv, k_count, d, grid)?;
    let kin = kinetic_gradient(v, k_count, masses, grid)?;
    for i in 0..out.len() {
        out[i] += kin[i];
    }
    Ok(out)
}

/// Kinetic and potential Gram matrices of the basis, `K` by `K`, row-major.
///
/// The kinetic block sums the products of the slopes of [`ChirpMap::basis`], and
/// the potential block those of its values. WeightedGram multiplies the
/// integrand by `A^2`.
///
/// `K` tensor `I` plus `M` tensor `W` is the Jacobian for a constant
/// mass-weighted curvature `W`. The integrals cover the basis alone.
pub fn gram_matrices(k_count: usize, grid: &ChirpGrid) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    crate::bound::admit_basis(k_count)?;
    let n = k_count
        .checked_mul(k_count)
        .ok_or_else(|| SiError::value("the Gram dimension overflowed"))?;
    let mut kin = vec![0.0; n];
    let mut pot = vec![0.0; n];
    let amplitude = grid.map.amplitude;
    sum_gram_nodes(
        &mut kin,
        &mut pot,
        k_count,
        grid.nodes(),
        |t, slopes, values| {
            let phi = grid.phi[t];
            let x = half_turns(phi);
            let modulation = amplitude.modulation(x);
            harmonics::for_each(x, k_count, |k, sine, cosine| {
                slopes[k] = -mode_sample(modulation, k, (sine, cosine), 1);
                values[k] = mode_sample(modulation, k, (sine, cosine), 0);
            });
            let weight = 2.0 * grid.weights[t] * amplitude.measure(phi);
            Ok((weight, grid.rate[t]))
        },
    )?;
    Ok((kin, pot))
}

/// Nodes whose terms [`sum_gram_nodes`] adds to one row before the next row.
const GRAM_NODE_BLOCK: usize = 16;

/// Add the terms of `nodes` nodes to the `k_count` by `k_count` Gram matrices
/// `kin` and `pot`.
///
/// `node(t, slopes, values)` writes the slopes and the values of the basis at
/// node `t` and returns the weight and the phase rate there. It is called once
/// per node, because at several hundred functions the evaluations would
/// otherwise cost more than the rest of the orbit search. A row takes the
/// terms of [`GRAM_NODE_BLOCK`] nodes at a time, so the matrices, which are
/// larger than the cache at such a count, are read once per block and not once
/// per node. Every entry adds its terms in the order of the nodes.
pub(crate) fn sum_gram_nodes<F>(
    kin: &mut [f64],
    pot: &mut [f64],
    k_count: usize,
    nodes: usize,
    mut node: F,
) -> Result<(), SiError>
where
    F: FnMut(usize, &mut [f64], &mut [f64]) -> Result<(f64, f64), SiError>,
{
    if k_count == 0 {
        return Ok(());
    }
    let mut slopes = vec![0.0; GRAM_NODE_BLOCK * k_count];
    let mut values = vec![0.0; GRAM_NODE_BLOCK * k_count];
    let mut factors = Vec::with_capacity(GRAM_NODE_BLOCK);
    for start in (0..nodes).step_by(GRAM_NODE_BLOCK) {
        factors.clear();
        for ((t, slope), value) in (start..nodes)
            .zip(slopes.chunks_exact_mut(k_count))
            .zip(values.chunks_exact_mut(k_count))
        {
            factors.push(node(t, slope, value)?);
        }
        for (k, (kin_row, pot_row)) in kin
            .chunks_exact_mut(k_count)
            .zip(pot.chunks_exact_mut(k_count))
            .enumerate()
        {
            for (&(weight, rate), slope) in factors.iter().zip(slopes.chunks_exact(k_count)) {
                let left = weight * slope[k];
                for (entry, right) in kin_row.iter_mut().zip(slope) {
                    *entry += left * right * rate;
                }
            }
            for (&(weight, rate), value) in factors.iter().zip(values.chunks_exact(k_count)) {
                let left = weight * value[k];
                for (entry, right) in pot_row.iter_mut().zip(value) {
                    *entry += left * right / rate;
                }
            }
        }
    }
    Ok(())
}

/// `(∫ρ τ dτ / ∫ρ dτ, (∫ρ dτ)² / ∫ρ² dτ)` for the kinetic density
/// `ρ = Σ m ẋ²` on the half period: the kink centre and its participation
/// width.
pub fn kink_moments(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
) -> Result<(f64, f64), SiError> {
    let d = masses.len();
    let xphi = on_grid(coeff, k_count, d, grid, 1)?;
    let mut zeroth = 0.0;
    let mut first = 0.0;
    let mut second = 0.0;
    for t in 0..grid.nodes() {
        let mut density = 0.0;
        for a in 0..d {
            density += masses[a] * xphi[t * d + a] * xphi[t * d + a];
        }
        // ρ dτ = Σ m x_φ² φ̇² dτ = Σ m x_φ² φ̇ dφ.
        let rho = density * grid.rate[t] * grid.rate[t];
        let dtau = grid.weights[t] / grid.rate[t];
        zeroth += rho * dtau;
        first += rho * grid.tau[t] * dtau;
        second += rho * rho * dtau;
    }
    // A path that fell back to the saddle can leave a density whose square is
    // below the smallest number.
    let square = zeroth * zeroth;
    if !(square > 0.0 && second > 0.0) {
        return Err(SiError::runtime(PATH_AT_REST));
    }
    Ok((first / zeroth, square / second))
}

/// The map whose band `|u − u*| ≤ σ` is the kink of `coeff`:
/// `θ* = 2π τ*/β` and `σ = sin θ* sin(2π w/β)`, the half-width in `u` of
/// `θ* ± 2πw/β`.
pub fn fitted_map(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
) -> Result<ChirpMap, SiError> {
    let (centre, width) = kink_moments(coeff, k_count, masses, grid)?;
    let omega = 2.0 * PI / grid.beta;
    let theta_star = omega * centre;
    if grid.map.is_plain() {
        return grid.map.with_centre(theta_star);
    }
    let sigma = sin_certified(theta_star) * sin_certified(omega * width);
    let mut fitted = ChirpMap::new(theta_star, sigma)?;
    fitted.amplitude = grid.map.amplitude;
    Ok(fitted)
}

/// Refit the kink centre by its kinetic moments, then choose the width whose
/// re-expansion has the smallest mass-weighted cosine tail.
///
/// The candidate widths are fixed multiples of the moment width. This keeps
/// the existing analytic map and its endpoint parity; the objective only
/// selects one map and does not call the surface.
pub fn decay_fitted_map(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
) -> Result<ChirpMap, SiError> {
    let moment = fitted_map(coeff, k_count, masses, grid)?;
    if moment.is_plain() {
        return Ok(moment);
    }
    let moment_grid = ChirpGrid::new(moment, grid.beta, grid.m)?;
    let moment_coeff = reproject(coeff, k_count, masses.len(), &grid.map, &moment_grid)?;
    let mut best_score = cosine_tail_objective(&moment_coeff, k_count, masses)?;
    let mut best = moment;
    for factor in [0.5, 0.75, 1.5, 2.0] {
        let mut candidate = ChirpMap::new(moment.theta_star, factor * moment.sigma)?;
        candidate.amplitude = moment.amplitude;
        let candidate_grid = ChirpGrid::new(candidate, grid.beta, grid.m)?;
        let projected = reproject(coeff, k_count, masses.len(), &grid.map, &candidate_grid)?;
        let score = cosine_tail_objective(&projected, k_count, masses)?;
        if score < best_score {
            best = candidate;
            best_score = score;
        }
    }
    Ok(best)
}

/// Fraction of mass-weighted derivative energy in the last quarter of the
/// represented cosine modes.
pub fn cosine_tail_objective(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
) -> Result<f64, SiError> {
    let d = masses.len();
    if k_count < 2 || coeff.len() != k_count * d || d == 0 {
        return Err(SiError::value(
            "the cosine-tail objective has inconsistent dimensions",
        ));
    }
    let tail = 3 * k_count / 4;
    let mut total = 0.0;
    let mut high = 0.0;
    for k in 1..k_count {
        let wave = k as f64;
        for a in 0..d {
            let value = wave * coeff[k * d + a];
            let energy = masses[a] * value * value;
            total += energy;
            if k >= tail {
                high += energy;
            }
        }
    }
    if !(total > 0.0 && total.is_finite() && high.is_finite()) {
        return Err(SiError::runtime(
            "the cosine-tail map objective is not finite",
        ));
    }
    Ok(high / total)
}

/// The cosine coefficients of `coeff` (in `from`) re-expanded in `to`.
///
/// The old series is summed at `φ_old(θ(φ_new))` and projected on the new
/// nodes; nothing calls the surface.
pub fn reproject(
    coeff: &[f64],
    k_count: usize,
    d: usize,
    from: &ChirpMap,
    to: &ChirpGrid,
) -> Result<Vec<f64>, SiError> {
    let old_phi: Vec<f64> = (0..to.nodes())
        .map(|t| {
            let point = to.map.inverse(to.phi[t])?;
            from.forward(point.theta)
        })
        .collect::<Result<_, _>>()?;
    let samples = series_at(coeff, k_count, d, *from, &old_phi);
    coefficients_on_grid(&samples, k_count, d, to)
}

/// Pointwise values of [`ChirpMap::basis`] on `phi`.
fn series_at(coeff: &[f64], k_count: usize, d: usize, map: ChirpMap, phi: &[f64]) -> Vec<f64> {
    phi.iter()
        .flat_map(|&phi| cosine_series(coeff, k_count, d, map, phi, 0))
        .collect()
}

/// Coefficients of `samples` in the grid's basis.
///
/// Mode 0 is unmodulated. Envelope mode recovers that constant as the ratio
/// of the constant cosine coefficient of `samples / A(phi)` to the constant
/// cosine coefficient of `1 / A(phi)`. Higher modes are the cosine
/// coefficients of `(sample - constant) / A(phi)`. Every other mode keeps
/// the cosine coefficients.
pub(crate) fn coefficients_on_grid(
    samples: &[f64],
    k_count: usize,
    d: usize,
    grid: &ChirpGrid,
) -> Result<Vec<f64>, SiError> {
    if grid.map.amplitude_mode() != AmplitudeMode::Envelope {
        return cosine_coefficients(samples, k_count, d, grid.m);
    }
    let nodes = grid.nodes();
    if d == 0 || k_count == 0 || samples.len() != nodes.saturating_mul(d) {
        return Err(SiError::value(
            "the envelope projection length differs from the chirp grid",
        ));
    }
    let mut over = vec![0.0; samples.len()];
    let mut inverse = vec![0.0; samples.len()];
    for t in 0..nodes {
        let scale = grid.map.profile(grid.phi[t]);
        if !(scale.is_finite() && scale != 0.0) {
            return Err(SiError::value(
                "the envelope profile is zero or non-finite on the chirp grid",
            ));
        }
        let recip = scale.recip();
        for coordinate in 0..d {
            let index = t * d + coordinate;
            over[index] = samples[index] * recip;
            inverse[index] = recip;
        }
    }
    let over_coeff = cosine_coefficients(&over, 1, d, grid.m)?;
    let inverse_coeff = cosine_coefficients(&inverse, 1, d, grid.m)?;
    let mut constant = vec![0.0; d];
    for coordinate in 0..d {
        let denom = inverse_coeff[coordinate];
        if !(denom.is_finite() && denom != 0.0) {
            return Err(SiError::value(
                "the envelope profile has no finite constant cosine coefficient",
            ));
        }
        constant[coordinate] = over_coeff[coordinate] / denom;
    }
    let mut shifted = vec![0.0; samples.len()];
    for t in 0..nodes {
        let scale = grid.map.profile(grid.phi[t]);
        for (coordinate, centre) in constant.iter().enumerate() {
            let index = t * d + coordinate;
            shifted[index] = (samples[index] - centre) / scale;
        }
    }
    let mut coeff = cosine_coefficients(&shifted, k_count, d, grid.m)?;
    coeff[..d].copy_from_slice(&constant);
    Ok(coeff)
}

/// Cosine coefficients from node samples: `c_0 = (1/π)∫x dφ`,
/// `c_k = (2/π)∫x cos kφ dφ`.
pub fn cosine_coefficients(
    samples: &[f64],
    k_count: usize,
    d: usize,
    m: usize,
) -> Result<Vec<f64>, SiError> {
    let mut out = dct::cc_project(samples, m, k_count, d, 2.0 * PI)?;
    for value in out.iter_mut().take(d) {
        *value /= 2.0 * PI;
    }
    for value in out
        .iter_mut()
        .skip(d)
        .take(k_count.saturating_sub(1).saturating_mul(d))
    {
        *value /= PI;
    }
    Ok(out)
}

/// Absolute residual used to read an opt-in pole width or coefficient slope.
///
/// The caller passes the orbit allowance the corrector is already using
/// (`action_tolerance` on a strict solve, the production budget otherwise).
/// The fit does not keep a second tolerance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitAllowance {
    allowance: f64,
}

impl OrbitAllowance {
    /// `allowance` must be finite and strictly inside `(0, 1)`.
    pub fn new(allowance: f64) -> Result<Self, SiError> {
        if !(allowance > 0.0 && allowance < 1.0 && allowance.is_finite()) {
            return Err(SiError::value("the orbit allowance is not inside (0, 1)"));
        }
        Ok(Self { allowance })
    }

    fn get(self) -> f64 {
        self.allowance
    }
}

/// Logarithmic slope of the chirped cosine tail past its peak.
///
/// `tail_count` is the mode count at which a pure exponential of
/// [`Self::log_slope`] falls through the orbit allowance. The solver's
/// `native_cosines` turns that count into a rung. This function does not
/// keep a ladder of its own, and an unstable tail holds the current rung.
#[derive(Clone, Copy, Debug)]
pub struct ChirpedStrip {
    /// Smallest positive local log-slope on the significant tail.
    pub log_slope: f64,
    /// Mode count for a relative tail of the orbit allowance.
    pub tail_modes: f64,
    /// [`Self::tail_modes`] rounded up, for the solver ladder.
    pub tail_count: usize,
    /// The tail past the peak determined a positive finite slope.
    pub stable: bool,
}

/// Slope of `coeff` at `allowance`.
///
/// Every mode after the peak whose mass-weighted amplitude exceeds
/// `allowance * peak` is a slope sample. A non-finite coefficient is a
/// typed refusal. An unstable tail returns [`ChirpedStrip::stable`] false
/// and does not propose a count.
pub fn chirped_strip(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    allowance: OrbitAllowance,
) -> Result<ChirpedStrip, SiError> {
    let hold = ChirpedStrip {
        log_slope: 0.0,
        tail_modes: 0.0,
        tail_count: k_count,
        stable: false,
    };
    let d = masses.len();
    if k_count < 2 || d == 0 || coeff.len() != k_count.saturating_mul(d) {
        return Ok(hold);
    }
    let mut amplitude = vec![0.0; k_count];
    for k in 0..k_count {
        let mut energy = 0.0;
        for a in 0..d {
            let value = coeff[k * d + a];
            if !value.is_finite() || !masses[a].is_finite() {
                return Err(SiError::value("a cosine coefficient is not finite"));
            }
            energy += masses[a] * value * value;
        }
        let width = energy.sqrt();
        if !width.is_finite() {
            return Err(SiError::value("a cosine coefficient is not finite"));
        }
        amplitude[k] = width;
    }
    let mut peak_at = 1usize;
    let mut peak = 0.0_f64;
    for (k, width) in amplitude.iter().enumerate().skip(1) {
        if *width > peak {
            peak = *width;
            peak_at = k;
        }
    }
    if !(peak > 0.0 && peak.is_finite()) {
        return Ok(hold);
    }
    let bar = allowance.get() * peak;
    let mut index = Vec::new();
    for (k, width) in amplitude.iter().enumerate().skip(peak_at + 1) {
        if *width > bar {
            index.push(k);
        }
    }
    if index.len() < 2 {
        return Ok(hold);
    }
    let mut slope = f64::INFINITY;
    for pair in index.windows(2) {
        let left = amplitude[pair[0]];
        let right = amplitude[pair[1]];
        let local = -ln_certified(right / left) / (pair[1] - pair[0]) as f64;
        if !(local > 0.0 && local.is_finite()) {
            return Ok(hold);
        }
        slope = slope.min(local);
    }
    let tail_modes = (-ln_certified(allowance.get())) / slope;
    if !tail_modes.is_finite() || tail_modes < 1.0 || tail_modes > usize::MAX as f64 {
        return Ok(hold);
    }
    Ok(ChirpedStrip {
        log_slope: slope,
        tail_modes,
        tail_count: tail_modes.ceil() as usize,
        stable: true,
    })
}

/// Refinement-checked pole width of one orbit coordinate.
///
/// `support` is the AAA support that supplied `σ`. The kinetic width is
/// not a member of this value: a missing pole is [`SiError::value`].
#[derive(Clone, Copy, Debug)]
pub struct RefinedPoleWidth {
    /// Kinetic centre, and `σ` equal to the distance from `u*` to the pole.
    pub map: ChirpMap,
    /// AAA support count.
    pub support: usize,
    /// Largest miss of the fits, at their nodes and at twice as many.
    pub residual: f64,
}

/// Kinetic centre, and `σ` from the nearest pole `ChirpMap::new` accepts.
///
/// The sample starts at one Chebyshev node per retained cosine and doubles
/// until the barycentric residual on an independent refinement is at most
/// the orbit allowance. AAA is the only fit, on no more support points than
/// the sample determines. A residual that does not strictly fall, a
/// non-finite sample, or a pole the chirp map refuses is
/// [`SiError::value`]. The kinetic map is not returned in those cases.
pub fn pole_fitted_map(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
    allowance: OrbitAllowance,
) -> Result<ChirpMap, SiError> {
    let width = pole_width(coeff, k_count, masses, grid, allowance)?;
    if width.support == 0 || !width.residual.is_finite() {
        return Err(SiError::value(
            "the orbit coordinate has no refinement-checked pole width",
        ));
    }
    Ok(width.map)
}

/// [`pole_fitted_map`] plus the support and residual of the accepted fit.
pub fn pole_width(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
    allowance: OrbitAllowance,
) -> Result<RefinedPoleWidth, SiError> {
    if coeff.iter().any(|value| !value.is_finite()) || masses.iter().any(|mass| !mass.is_finite()) {
        return Err(SiError::value("the pole sample is not finite"));
    }
    let moment = fitted_map(coeff, k_count, masses, grid)?;
    let d = masses.len();
    let (nodes, samples, gap) = refined_samples(coeff, k_count, d, &grid.map, allowance)?;
    let u_star = cos_certified(moment.theta_star);
    if !u_star.is_finite() {
        return Err(SiError::value(
            "the orbit coordinate has no refinement-checked pole width",
        ));
    }
    let mut best: Option<RefinedPoleWidth> = None;
    for coordinate in 0..d {
        let values: Vec<f64> = (0..nodes.len())
            .map(|row| samples[row * d + coordinate])
            .collect();
        if values.iter().any(|value| !value.is_finite()) {
            return Err(SiError::value("the pole sample is not finite"));
        }
        if !coordinate_moves(&values) {
            continue;
        }
        let fit = rational_fit(&nodes, &values, allowance)
            .map_err(|_| SiError::value("the AAA fit of the orbit coordinate failed"))?;
        let node_fit = fit.max_residual();
        if !(node_fit.is_finite() && node_fit <= allowance.get()) {
            continue;
        }
        let poles = fit.poles_near_interval().map_err(|_| {
            SiError::value("the orbit coordinate has no refinement-checked pole width")
        })?;
        let trusted: Vec<TrustedPole> = poles
            .iter()
            .map(|pole| TrustedPole {
                re: pole.re,
                im: pole.im,
                doublet: pole.doublet,
            })
            .collect();
        let Some(sigma) = trusted_sigma(&trusted, u_star, moment.theta_star) else {
            continue;
        };
        if moment.is_plain() {
            return Err(SiError::value(
                "the orbit coordinate has no refinement-checked pole width",
            ));
        }
        let mut candidate = ChirpMap::new(moment.theta_star, sigma).map_err(|_| {
            SiError::value("the orbit coordinate has no refinement-checked pole width")
        })?;
        candidate.amplitude = moment.amplitude;
        let replace = best
            .as_ref()
            .is_none_or(|kept| candidate.sigma < kept.map.sigma);
        if replace {
            best = Some(RefinedPoleWidth {
                map: candidate,
                support: fit.len(),
                residual: gap,
            });
        }
    }
    best.ok_or_else(|| SiError::value("the orbit coordinate has no refinement-checked pole width"))
}

/// The AAA fit of one coordinate that its samples determine.
///
/// The weights of `m` support points span the null space of a Loewner matrix
/// with `n - m` rows, which has one direction only up to `m = (n + 1) / 2`.
/// With more support points the quotient reproduces every sample, and its
/// values between them and its poles are those of whichever null vector the
/// elimination returns.
fn rational_fit(
    nodes: &[f64],
    values: &[f64],
    allowance: OrbitAllowance,
) -> rgmin::Result<rgmin::Barycentric> {
    let support = nodes.len().div_ceil(2);
    rgmin::aaa(
        nodes,
        values,
        rgmin::AaaParams::new(allowance.get(), support),
    )
}

fn coordinate_moves(values: &[f64]) -> bool {
    values.iter().any(|value| *value != 0.0)
}

struct SampledSeries<'a> {
    coeff: &'a [f64],
    k_count: usize,
    d: usize,
    map: &'a ChirpMap,
    allowance: OrbitAllowance,
}

fn refined_samples(
    coeff: &[f64],
    k_count: usize,
    d: usize,
    map: &ChirpMap,
    allowance: OrbitAllowance,
) -> Result<(Vec<f64>, Vec<f64>, f64), SiError> {
    if k_count == 0 || d == 0 || coeff.len() != k_count.saturating_mul(d) {
        return Err(SiError::value(
            "the pole sample does not match the cosine series",
        ));
    }
    if coeff.iter().any(|value| !value.is_finite()) {
        return Err(SiError::value("the pole sample is not finite"));
    }
    let series = SampledSeries {
        coeff,
        k_count,
        d,
        map,
        allowance,
    };
    let mut n = k_count;
    let mut previous_gap = f64::INFINITY;
    loop {
        let fine_n = n
            .checked_mul(2)
            .ok_or_else(|| SiError::value("the pole sample missed its refined residual"))?;
        fine_n
            .checked_mul(d)
            .and_then(|count| count.checked_mul(std::mem::size_of::<f64>()))
            .ok_or_else(|| SiError::value("the pole sample missed its refined residual"))?;
        let (nodes, samples) = sample_on_chebyshev(n, &series)?;
        let (fine_nodes, fine_samples) = sample_on_chebyshev(fine_n, &series)?;
        let gap = refined_gap(&nodes, &samples, &fine_nodes, &fine_samples, &series);
        if gap <= allowance.get() {
            return Ok((nodes, samples, gap));
        }
        if gap >= previous_gap {
            return Err(SiError::value(
                "the pole sample missed its refined residual",
            ));
        }
        previous_gap = gap;
        n = fine_n;
    }
}

/// Evaluate the half-angle map for the rational fit. Its residual subtracts
/// nearly equal samples, so use the pinned inverse hyperbolic sine for both
/// endpoint parameters and interior gaps. The map uses the same rounded
/// endpoint parameters as the inverse grid, expressed here in sinh units.
///
/// Half-angle identity from gauss-jacobi-quad (see LICENSE-GaussJacobiQuad).
fn pole_phase(map: &ChirpMap) -> impl Fn(f64) -> Result<f64, SiError> {
    let (sine, cosine) = sincos_certified(0.5 * map.theta_star);
    let sigma = map.sigma;
    let endpoint = |x: f64| sinh_certified(asinh_certified(2.0 * x.powi(2) / sigma));
    let plus = endpoint(sine);
    let minus = endpoint(cosine);
    // log((p + hypot(1,p)) / (q + hypot(1,q))) without subtracting
    // nearly equal logarithms. The half angle supplies delta = p - q.
    let gap = |p: f64, q: f64, delta: f64| {
        let scale = (1.0 + p * p).sqrt() + (1.0 + q * q).sqrt();
        let displacement = delta * (1.0 + (p + q) / scale);
        ln1p_certified(displacement * exp_certified(-asinh_certified(q)))
    };
    move |u| {
        let (sine, cosine) = sincos_certified(0.5 * acos_certified(u));
        let from_plus = 2.0 * sine.powi(2) / sigma;
        let from_minus = 2.0 * cosine.powi(2) / sigma;
        let interior = plus - from_plus;
        let top = gap(plus, interior, from_plus);
        let bottom = gap(minus, -interior, from_minus);
        if !(top.is_finite() && bottom.is_finite() && top >= 0.0 && bottom >= 0.0)
            || top + bottom == 0.0
        {
            return Err(SiError::value("invalid pole sample in the chirp map"));
        }
        Ok(2.0 * atan2_certified(top.sqrt(), bottom.sqrt()))
    }
}

fn sample_on_chebyshev(
    n: usize,
    series: &SampledSeries<'_>,
) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    let mut nodes = Vec::with_capacity(n);
    let mut phase = Vec::with_capacity(n);
    let angle = pole_phase(series.map);
    for j in 0..n {
        let u = cospi_certified((j as f64 + 0.5) / n as f64);
        let phi = angle(u)?;
        nodes.push(u);
        phase.push(phi);
    }
    let samples = series_at(series.coeff, series.k_count, series.d, *series.map, &phase);
    Ok((nodes, samples))
}

fn refined_gap(
    nodes: &[f64],
    samples: &[f64],
    fine_nodes: &[f64],
    fine_samples: &[f64],
    series: &SampledSeries<'_>,
) -> f64 {
    let mut gap = 0.0_f64;
    let mut saw = false;
    for coordinate in 0..series.d {
        let values: Vec<f64> = (0..nodes.len())
            .map(|row| samples[row * series.d + coordinate])
            .collect();
        let fine_values: Vec<f64> = (0..fine_nodes.len())
            .map(|row| fine_samples[row * series.d + coordinate])
            .collect();
        if values
            .iter()
            .chain(&fine_values)
            .any(|value| !value.is_finite())
        {
            return f64::INFINITY;
        }
        if !coordinate_moves(&values) && !coordinate_moves(&fine_values) {
            continue;
        }
        let Ok(fit) = rational_fit(nodes, &values, series.allowance) else {
            return f64::INFINITY;
        };
        if !fit.max_residual().is_finite() {
            return f64::INFINITY;
        }
        saw = true;
        gap = gap.max(fit.max_residual());
        for (node, value) in fine_nodes.iter().zip(&fine_values) {
            let Some(predicted) = fit.eval(*node) else {
                return f64::INFINITY;
            };
            if !predicted.is_finite() {
                return f64::INFINITY;
            }
            gap = gap.max((predicted - value).abs());
        }
    }
    if saw {
        gap
    } else {
        0.0
    }
}

#[derive(Clone, Copy, Debug)]
struct TrustedPole {
    re: f64,
    im: f64,
    doublet: bool,
}

/// Distance from `u_star` to the nearest pole the chirp map accepts.
///
/// A doublet, a non-finite pole, and a pole on the closed sample segment
/// `[-1, 1]` are not widths. There is no separate window in the `u` plane:
/// [`ChirpMap::new`] is the acceptance test.
fn trusted_sigma(poles: &[TrustedPole], u_star: f64, theta_star: f64) -> Option<f64> {
    if !u_star.is_finite() {
        return None;
    }
    let mut best: Option<f64> = None;
    for pole in poles {
        if pole.doublet || !pole.re.is_finite() || !pole.im.is_finite() {
            continue;
        }
        if pole.im == 0.0 && pole.re.abs() <= 1.0 {
            continue;
        }
        let sigma = hypot_certified(pole.re - u_star, pole.im);
        if ChirpMap::new(theta_star, sigma).is_err() {
            continue;
        }
        best = Some(match best {
            Some(kept) => kept.min(sigma),
            None => sigma,
        });
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two finite kinetic nodes sum `b_int` past the overflow line while the
    /// action, half of each node, stays finite. The refusal is the b_int arm.
    #[test]
    fn a_non_finite_chirp_b_int_is_refused() {
        struct Flat;
        impl Pes for Flat {
            fn evaluate(
                &mut self,
                _xs: &[f64],
                n_geom: usize,
                n_dof: usize,
                _deriv: u8,
            ) -> crate::pes::PesDeriv {
                crate::pes::PesDeriv {
                    energy: vec![0.0; n_geom],
                    gradient: Some(vec![0.0; n_geom * n_dof]),
                    hessian: None,
                }
            }
        }
        let map = ChirpMap::new(0.5 * PI, 0.5).expect("analytic map");
        let mut grid = ChirpGrid::new(map, 1.0, 8).expect("grid");
        let coeff = [0.0, 1.0];
        let k_count = 2;
        let xphi = phi_derivative(&coeff, k_count, 1, grid.m).expect("slope");
        let piece = 1.1e308_f64;
        let mut used = 0;
        for (t, slope) in xphi.iter().enumerate().take(grid.nodes()) {
            let density = slope * slope;
            let rate = grid.rate[t];
            if used >= 2 || !(density > 0.0 && rate.is_finite() && rate > 0.0) {
                grid.weights[t] = 0.0;
                continue;
            }
            let weight = piece / (2.0 * density * rate);
            let b_node = 2.0 * weight * density * rate;
            let a_node = 0.5 * b_node;
            if weight.is_finite() && b_node.is_finite() && b_node > 0.9e308 && a_node.is_finite() {
                grid.weights[t] = weight;
                used += 1;
            } else {
                grid.weights[t] = 0.0;
            }
        }
        assert_eq!(used, 2, "two finite kinetic nodes");
        let mut summed_b = 0.0;
        let mut summed_action = 0.0;
        for (t, slope) in xphi.iter().enumerate().take(grid.nodes()) {
            let density = slope * slope;
            let w = 2.0 * grid.weights[t];
            let b_node = w * density * grid.rate[t];
            summed_b += b_node;
            summed_action += 0.5 * b_node;
        }
        assert!(!summed_b.is_finite(), "b_int {summed_b}");
        assert!(summed_action.is_finite(), "action {summed_action}");
        let mut counter = CallCounter::default();
        match evaluate(&coeff, k_count, &[1.0], &grid, 0.0, &mut Flat, &mut counter) {
            Err(SiError::Runtime(text)) if text == "the chirped action is not finite" => {}
            other => panic!("{other:?}"),
        }
    }

    /// Energies `2^45`, `-2^45`, and `0`, barrier `1e-4`, unit rates, and
    /// unit loop weights. The f64 action is `-1e-4`. The enclosure of each
    /// `energy - barrier` covers the two lost copies of the barrier.
    #[test]
    fn a_lost_barrier_subtraction_is_covered_by_the_action_width() {
        struct Steps;
        impl Pes for Steps {
            fn evaluate(
                &mut self,
                _xs: &[f64],
                n_geom: usize,
                n_dof: usize,
                _deriv: u8,
            ) -> crate::pes::PesDeriv {
                crate::pes::PesDeriv {
                    energy: vec![2f64.powi(45), -2f64.powi(45), 0.0],
                    gradient: Some(vec![0.0; n_geom * n_dof]),
                    hessian: None,
                }
            }
        }
        let mut grid = ChirpGrid::identity(2, 2.0 * PI).expect("identity grid");
        assert_eq!(grid.nodes(), 3);
        for rate in &mut grid.rate {
            *rate = 1.0;
        }
        for weight in &mut grid.weights {
            *weight = 0.5;
        }
        let unit = phi_derivative(&[0.0, 1.0], 2, 1, grid.m).expect("unit slope");
        assert_eq!(unit[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(unit[2].to_bits(), 0.0_f64.to_bits());
        assert!(unit[1].is_finite() && unit[1] != 0.0);
        let coeff = [0.0, 2f64.powi(-20) / unit[1]];
        let xphi = phi_derivative(&coeff, 2, 1, grid.m).expect("slope");
        assert_eq!(xphi[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(xphi[2].to_bits(), 0.0_f64.to_bits());
        assert_eq!(xphi[1].to_bits(), 2f64.powi(-20).to_bits());
        let mut counter = CallCounter::default();
        let got = evaluate(&coeff, 2, &[1.0], &grid, 1.0e-4, &mut Steps, &mut counter)
            .expect("enclosed action");
        assert_eq!(got.action.to_bits(), (-1.0e-4_f64).to_bits());
        let covered = 2.0e-4 - 2f64.powi(-41);
        assert!(
            got.action_width >= covered,
            "action_width {} bits {:x}",
            got.action_width,
            got.action_width.to_bits()
        );
    }

    #[test]
    fn amplitude_edges_match_the_plain_cosine_or_the_value_error() {
        let message = "the amplitude coefficient is outside [-1/2, 1/2]";
        for mode in [AmplitudeMode::Envelope, AmplitudeMode::WeightedGram] {
            for coefficient in [0.5_f64, -0.5] {
                let profile = AmplitudeProfile::new(mode, coefficient).expect("half amplitude");
                assert_eq!(profile.mode(), mode);
                assert_eq!(profile.coefficient().to_bits(), coefficient.to_bits());
            }
        }
        for coefficient in [
            0.5 + f64::EPSILON,
            -0.5 - f64::EPSILON,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            match AmplitudeProfile::new(AmplitudeMode::Envelope, coefficient) {
                Err(SiError::Value(text)) if text == message => {}
                other => panic!("amplitude {coefficient:?} returned {other:?}"),
            }
        }
        let dropped = AmplitudeProfile::new(AmplitudeMode::None, 0.25).expect("none");
        assert_eq!(dropped.mode(), AmplitudeMode::None);
        assert_eq!(dropped.coefficient().to_bits(), 0.0_f64.to_bits());

        let plain = ChirpMap::from_parts(
            false,
            0.5 * PI,
            (2.0 * PI / 3.0).sin(),
            AmplitudeMode::None,
            0.0,
        )
        .expect("plain");
        let zero = ChirpMap::from_parts(
            false,
            0.5 * PI,
            (2.0 * PI / 3.0).sin(),
            AmplitudeMode::Envelope,
            0.0,
        )
        .expect("zero envelope");
        for k in [0_usize, 1, 3] {
            for step in 0..8 {
                let phi = PI * step as f64 / 8.0;
                for order in 0..3 {
                    assert_eq!(
                        plain.basis(k, phi, order).to_bits(),
                        zero.basis(k, phi, order).to_bits(),
                        "k {k} phi {phi} order {order}"
                    );
                }
            }
        }
    }

    #[test]
    fn an_identity_grid_past_the_exact_index_is_size_overflow() {
        let panels = (1_usize << 53) + 1;
        match ChirpGrid::identity(panels, 1.0) {
            Err(SiError::Spectral(gauss_jacobi_quad::SpectralError::SizeOverflow {
                name: "chirp grid",
            })) => {}
            other => panic!("identity grid of {panels} panels returned {other:?}"),
        }
        let analytic = ChirpMap::new(0.5 * PI, 0.5).expect("analytic map");
        match ChirpGrid::new(analytic, 1.0, panels) {
            Err(SiError::Spectral(gauss_jacobi_quad::SpectralError::SizeOverflow {
                name: "chirp grid",
            })) => {}
            other => panic!("analytic grid of {panels} panels returned {other:?}"),
        }
    }

    #[test]
    fn an_identity_grid_at_two_to_the_forty_returns_allocation() {
        let panels = 1_usize << 40;
        match ChirpGrid::identity(panels, 1.0) {
            Err(SiError::Spectral(gauss_jacobi_quad::SpectralError::Allocation {
                name: "chirp grid",
                size,
            })) => {
                assert_eq!(size, panels + 1);
            }
            other => panic!("identity grid of {panels} panels returned {other:?}"),
        }
    }

    #[test]
    fn envelope_projection_keeps_the_unmodulated_constant() {
        let map = ChirpMap::plain(0.5 * PI)
            .expect("plain")
            .with_amplitude(AmplitudeMode::Envelope, 0.5)
            .expect("envelope");
        let grid = ChirpGrid::new(map, 2.0 * PI, 32).expect("grid");
        let cases = [
            vec![0.2, 1.0, 0.0, 0.0],
            vec![0.2, 0.0, 0.0, 0.0, 1.0],
            vec![1.0, 1.0],
            vec![0.2],
        ];
        for coeff in cases {
            let samples = series_at(&coeff, coeff.len(), 1, map, &grid.phi);
            let got = coefficients_on_grid(&samples, coeff.len(), 1, &grid).expect("project");
            for (got, want) in got.iter().zip(&coeff) {
                assert!(
                    (got - want).abs() <= 1.0e-12,
                    "projected {got} missed {want} in {coeff:?}"
                );
            }
        }
    }

    fn maps() -> Vec<ChirpMap> {
        vec![
            ChirpMap::new(0.5 * PI, 0.9).unwrap(),
            ChirpMap::new(0.7, 3.0e-2).unwrap(),
            ChirpMap::new(2.9, 1.0e-4).unwrap(),
        ]
    }

    #[test]
    fn rational_samples_agree_with_the_quadrature_map() {
        for map in maps() {
            let phase = pole_phase(&map);
            let mut last = -1.0;
            for j in 0..=1024 {
                let u = (PI * j as f64 / 1024.0).cos();
                let actual = phase(u).unwrap();
                let expected = map.forward(u.acos()).unwrap();
                // The derivative of asinh((u-u*)/sigma) is at most 1/sigma.
                let tol = 32.0 * f64::EPSILON * (1.0 + map.sigma.recip());
                assert!(actual > last && actual <= PI);
                assert!((actual - expected).abs() <= tol, "{map:?} u={u}");
                last = actual;
            }
            assert!(phase(f64::NAN).is_err());
            assert!(phase(1.0 + f64::EPSILON).is_err());
        }
    }

    #[test]
    fn forward_inverts_the_inverse_at_every_node() {
        for map in maps() {
            let n = 64usize;
            for t in 0..=n {
                let phi = PI * t as f64 / n as f64;
                let point = map.inverse(phi).unwrap();
                let back = map.forward(point.theta).unwrap();
                // The round trip inherits the rounding of θ, magnified by
                // dφ/dθ = 1/G, plus the rounding of φ itself. Each leg rounds
                // `s` eight times (sin², the gap, sinh or asinh, exp, log, sqrt,
                // atan2, the product), each of relative size `Δ ε`.
                let ops = 8.0;
                let tol = ops
                    * map.span()
                    * f64::EPSILON
                    * (phi.min(PI - phi) + point.theta.min(PI - point.theta) / point.g);
                assert!(
                    (back - phi).abs() <= tol,
                    "{map:?} φ {phi} back {back} gap {} tol {tol}",
                    (back - phi).abs()
                );
            }
            assert_eq!(map.inverse(0.0).unwrap().theta, 0.0);
            assert!((map.inverse(PI).unwrap().theta - PI).abs() <= 4.0 * f64::EPSILON);
        }
    }

    /// `V = ½ xᵀ A x` with a directional jet.
    struct Quadratic {
        a: Vec<f64>,
        d: usize,
    }

    impl Quadratic {
        fn apply(&self, x: &[f64]) -> Vec<f64> {
            (0..self.d)
                .map(|i| (0..self.d).map(|j| self.a[i * self.d + j] * x[j]).sum())
                .collect()
        }
    }

    impl Pes for Quadratic {
        fn evaluate(
            &mut self,
            xs: &[f64],
            n_geom: usize,
            n_dof: usize,
            _deriv: u8,
        ) -> crate::pes::PesDeriv {
            let mut energy = vec![0.0; n_geom];
            let mut gradient = vec![0.0; n_geom * n_dof];
            for g in 0..n_geom {
                let x = &xs[g * n_dof..(g + 1) * n_dof];
                let ax = self.apply(x);
                energy[g] = 0.5 * x.iter().zip(&ax).map(|(p, q)| p * q).sum::<f64>();
                gradient[g * n_dof..(g + 1) * n_dof].copy_from_slice(&ax);
            }
            crate::pes::PesDeriv {
                energy,
                gradient: Some(gradient),
                hessian: None,
            }
        }

        fn directional(
            &mut self,
            _x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            Ok(crate::pes::DirectionalProduct::quadratic(
                self.apply(v),
                (2 * self.d * self.d) as u64,
                1.0,
            ))
        }
    }

    #[test]
    fn a_known_part_of_an_action_brings_its_width() -> Result<(), SiError> {
        let sum = ActionSum::new(&[], &[], &[], 0.0, &[], &[]);
        let sum = sum.and(1.0, 2.0, 0.25).and(2.0, 1.0, 0.0);
        assert_eq!((sum.action, sum.b_int), (3.0, 3.0));
        let width = sum.width()?;
        assert!((0.25..0.25 + 1e-12).contains(&width), "{width}");
        Ok(())
    }

    /// A grid with twice the panels holds every node of the other. From the
    /// evaluation there and the nodes between them come the residuals and the
    /// action of all nodes.
    #[test]
    fn an_evaluation_between_known_nodes_is_one_of_all_nodes() -> Result<(), SiError> {
        struct Places(Quadratic, Vec<f64>);
        impl Pes for Places {
            fn evaluate(
                &mut self,
                xs: &[f64],
                n_geom: usize,
                n_dof: usize,
                deriv: u8,
            ) -> crate::pes::PesDeriv {
                self.1.extend_from_slice(xs);
                self.0.evaluate(xs, n_geom, n_dof, deriv)
            }
        }
        let masses = [3.0, 0.5];
        let (d, k_count, e_ts) = (2usize, 8usize, 0.1);
        let coeff: Vec<f64> = (0..k_count * d)
            .map(|i| ((i * 7 + 3) % 11) as f64 / 11.0 - 0.5)
            .collect();
        let mut lifted = coeff.clone();
        lifted.resize(2 * k_count * d, 0.0);
        let plain = ChirpMap::plain(0.5 * PI)?;
        let envelope = plain.with_amplitude(AmplitudeMode::Envelope, 0.5)?;
        for map in maps().into_iter().chain([plain, envelope]) {
            let half = ChirpGrid::new(map, 7.0, 2 * k_count)?;
            let grid = ChirpGrid::new(map, 7.0, 4 * k_count)?;
            assert!(grid.refines(&half), "{map:?}");
            assert!(!grid.refines(&grid) && !half.refines(&grid), "{map:?}");
            assert!(!grid.refines(&ChirpGrid::new(map, 7.5, 2 * k_count)?));

            let quadratic = Quadratic {
                a: vec![-0.4, 0.1, 0.1, 0.9],
                d,
            };
            let mut pes = Places(quadratic, Vec::new());
            let mut counter = CallCounter::default();
            let mut on = |coeff: &[f64], k_count: usize, grid: &ChirpGrid| {
                evaluate(coeff, k_count, &masses, grid, e_ts, &mut pes, &mut counter)
            };
            let coarse = on(&coeff, k_count, &half)?;
            let all = on(&lifted, 2 * k_count, &grid)?;
            pes.1.clear();
            let got = evaluate_between(
                &lifted,
                2 * k_count,
                &masses,
                &grid,
                e_ts,
                &coarse,
                &mut pes,
            )?;

            let rows = |path: &[f64], from: usize| -> Vec<f64> {
                let nodes = path.chunks_exact(d).skip(from).step_by(2);
                nodes.flatten().copied().collect()
            };
            assert_eq!(pes.1, rows(&all.path, 1), "{map:?}");
            assert_eq!(rows(&got.path, 1), pes.1, "{map:?}");
            assert_eq!(rows(&got.path, 0), coarse.path, "{map:?}");
            assert_eq!(rows(&got.gradient, 0), coarse.gradient, "{map:?}");
            let rounding = (grid.nodes() * 2 * k_count) as f64 * f64::EPSILON;
            for (got, all) in [
                (&got.residual[..], &all.residual[..]),
                (&got.residual_log_beta[..], &all.residual_log_beta[..]),
                (&[got.action, got.b_int][..], &[all.action, all.b_int][..]),
            ] {
                let size = all.iter().fold(0.0_f64, |size, x| size.max(x.abs()));
                for (got, all) in got.iter().zip(all) {
                    assert!((got - all).abs() <= rounding * size, "{map:?} {got} {all}");
                }
            }
            assert!(got.action_width <= rounding * got.b_int, "{map:?}");
        }
        Ok(())
    }

    #[test]
    fn gram_matrices_keep_every_bit_of_the_sum_over_entries() {
        let k_count = 24usize;
        for mode in [
            AmplitudeMode::None,
            AmplitudeMode::Envelope,
            AmplitudeMode::WeightedGram,
        ] {
            let map = ChirpMap::new(0.8, 5.0e-2)
                .unwrap()
                .with_amplitude(mode, 0.3)
                .unwrap();
            let grid = ChirpGrid::new(map, 7.0, 2 * k_count).unwrap();
            let entry = |k: usize, p: f64| {
                if mode == AmplitudeMode::None {
                    let (sine, cosine) = sincospi_certified(k as f64 * half_turns(p));
                    (k as f64 * sine, cosine)
                } else {
                    (-basis_value(&grid, k, p, 1), basis_value(&grid, k, p, 0))
                }
            };
            let (kin, pot) = gram_matrices(k_count, &grid).expect("gram");
            for k in 0..k_count {
                for l in 0..k_count {
                    let (mut kinetic, mut potential) = (0.0, 0.0);
                    for t in 0..grid.nodes() {
                        let p = grid.phi[t];
                        let mut w = 2.0 * grid.weights[t];
                        if mode != AmplitudeMode::None {
                            w *= grid.map.amplitude.measure(p);
                        }
                        let ((sk, ck), (sl, cl)) = (entry(k, p), entry(l, p));
                        kinetic += w * sk * sl * grid.rate[t];
                        potential += w * ck * cl / grid.rate[t];
                    }
                    let at = k * k_count + l;
                    assert_eq!(kin[at].to_bits(), f64::to_bits(kinetic), "{mode:?} {k} {l}");
                    assert_eq!(
                        pot[at].to_bits(),
                        f64::to_bits(potential),
                        "{mode:?} {k} {l}"
                    );
                }
            }
        }
        let grid = ChirpGrid::new(ChirpMap::new(0.8, 5.0e-2).unwrap(), 7.0, 4).unwrap();
        assert_eq!(gram_matrices(0, &grid).unwrap(), (Vec::new(), Vec::new()));
    }

    #[test]
    fn quadratic_surface_gives_the_gram_operator() {
        // On V = ½ xᵀAx every Galerkin quantity is the constant-curvature
        // operator L = K ⊗ m + M ⊗ A: R = L c, J v = L v, S = ½ cᵀ L c.
        let d = 2usize;
        let k_count = 12usize;
        let masses = vec![3.0, 0.5];
        let a = vec![-0.4, 0.1, 0.1, 0.9];
        let mut pes = Quadratic { a: a.clone(), d };
        let grid = ChirpGrid::new(ChirpMap::new(0.8, 5.0e-2).unwrap(), 7.0, 2 * k_count).unwrap();
        let coeff: Vec<f64> = (0..k_count * d)
            .map(|i| ((i * 7 + 3) % 11) as f64 / 11.0 - 0.5)
            .collect();
        let v: Vec<f64> = (0..k_count * d)
            .map(|i| ((i * 5 + 1) % 13) as f64 / 13.0 - 0.5)
            .collect();
        let (kin, pot) = gram_matrices(k_count, &grid).expect("gram");
        let apply_l = |c: &[f64]| {
            let mut out = vec![0.0; k_count * d];
            for k in 0..k_count {
                for l in 0..k_count {
                    for i in 0..d {
                        out[k * d + i] += kin[k * k_count + l] * masses[i] * c[l * d + i];
                        for j in 0..d {
                            out[k * d + i] += pot[k * k_count + l] * a[i * d + j] * c[l * d + j];
                        }
                    }
                }
            }
            out
        };
        let mut counter = CallCounter::default();
        let eval = evaluate(&coeff, k_count, &masses, &grid, 0.0, &mut pes, &mut counter).unwrap();
        let lc = apply_l(&coeff);
        let jv = jacobian_matvec(
            &eval.path,
            k_count,
            &masses,
            &grid,
            &v,
            &mut pes,
            &mut counter,
        )
        .unwrap();
        let lv = apply_l(&v);
        let scale = lc.iter().chain(&lv).fold(0.0_f64, |s, x| s.max(x.abs()));
        let bound = (grid.nodes() * k_count) as f64 * f64::EPSILON * scale;
        for i in 0..k_count * d {
            assert!(
                (eval.residual[i] - lc[i]).abs() <= bound,
                "R[{i}] {} vs {}",
                eval.residual[i],
                lc[i]
            );
            assert!(
                (jv[i] - lv[i]).abs() <= bound,
                "Jv[{i}] {} vs {}",
                jv[i],
                lv[i]
            );
        }
        let half: f64 = 0.5 * coeff.iter().zip(&lc).map(|(c, l)| c * l).sum::<f64>();
        assert!(
            (eval.action - half).abs() <= bound * coeff.len() as f64,
            "S {} vs {half}",
            eval.action
        );
        assert_eq!(counter.gradient, grid.nodes() as u64);
        assert_eq!(counter.hessian, grid.nodes() as u64);
    }

    /// Trapezoid sums on `[0, π]` of integrands even about both ends, doubled
    /// until two sums agree in `f64`; spectral for such integrands.
    fn even_integrals(f: impl Fn(f64) -> [f64; 3]) -> ([f64; 3], usize) {
        let sum = |n: usize| gauss_jacobi_quad::endpoint_trapezoid_array(0.0, PI, n, &f).unwrap();
        let mut n = 2usize;
        let mut last = sum(n);
        loop {
            n *= 2;
            let next = sum(n);
            let scale = next.iter().fold(PI, |a, v| a.max(v.abs()));
            let gap = (0..3).fold(0.0_f64, |a, i| a.max((next[i] - last[i]).abs()));
            if gap <= n as f64 * f64::EPSILON * scale {
                return (next, n);
            }
            last = next;
        }
    }

    #[test]
    fn rate_and_its_slope_satisfy_the_exact_integrals() {
        // ∫ dθ/dφ dφ = π, and ∫ G' sin φ dφ = −∫ G cos φ dφ by parts.
        for map in maps() {
            let (s, n) = even_integrals(|phi| {
                let p = map.inverse(phi).unwrap();
                [p.g, p.g_phi * phi.sin(), p.g * phi.cos()]
            });
            let bound = n as f64 * f64::EPSILON * s.iter().fold(PI, |a, v| a.max(v.abs()));
            assert!((s[0] - PI).abs() <= bound, "{map:?} ∫G = {} at {n}", s[0]);
            assert!(
                (s[1] + s[2]).abs() <= bound,
                "{map:?} by parts {} vs {}",
                s[1],
                -s[2]
            );
        }
    }

    #[test]
    fn decay_fit_does_not_increase_the_reexpanded_tail() -> Result<(), SiError> {
        let masses = [3.0, 0.5];
        let k_count = 12usize;
        let map = ChirpMap::new(0.9, 0.08)?;
        let grid = ChirpGrid::new(map, 7.0, 2 * k_count)?;
        let coeff: Vec<f64> = (0..k_count * masses.len())
            .map(|i| ((i * 7 + 3) % 17) as f64 / (i + 2) as f64)
            .collect();
        let moment = fitted_map(&coeff, k_count, &masses, &grid)?;
        let decay = decay_fitted_map(&coeff, k_count, &masses, &grid)?;
        let moment_grid = ChirpGrid::new(moment, grid.beta, grid.m)?;
        let decay_grid = ChirpGrid::new(decay, grid.beta, grid.m)?;
        let moment_coeff = reproject(&coeff, k_count, masses.len(), &map, &moment_grid)?;
        let decay_coeff = reproject(&coeff, k_count, masses.len(), &map, &decay_grid)?;
        let moment_score = cosine_tail_objective(&moment_coeff, k_count, &masses)?;
        let decay_score = cosine_tail_objective(&decay_coeff, k_count, &masses)?;
        assert!(decay_score <= moment_score);
        Ok(())
    }

    #[test]
    fn an_exact_zero_coordinate_is_absent_and_a_tiny_one_is_not() {
        assert!(!coordinate_moves(&[0.0, -0.0]));
        assert!(coordinate_moves(&[1.0e-18]));
        assert!(coordinate_moves(&[1.0e-12]));
    }

    #[test]
    fn a_pole_on_the_sample_segment_is_not_a_width() {
        let on_cut = TrustedPole {
            re: 0.25,
            im: 0.0,
            doublet: false,
        };
        assert!(trusted_sigma(&[on_cut], 0.0, 0.5 * PI).is_none());
        let doublet = TrustedPole {
            re: 0.0,
            im: 0.2,
            doublet: true,
        };
        assert!(trusted_sigma(&[doublet], 0.0, 0.5 * PI).is_none());
        let non_finite = TrustedPole {
            re: f64::NAN,
            im: 0.2,
            doublet: false,
        };
        assert!(trusted_sigma(&[non_finite], 0.0, 0.5 * PI).is_none());
    }

    #[test]
    fn trusted_sigma_returns_the_hypot_distance_to_the_chosen_pole() {
        let theta_star = 0.5 * PI;
        let u_star = theta_star.cos();
        let near = TrustedPole {
            re: 1.15,
            im: 0.25,
            doublet: false,
        };
        let far = TrustedPole {
            re: 1.9,
            im: 0.4,
            doublet: false,
        };
        let best = trusted_sigma(&[near, far], u_star, theta_star).expect("width");
        assert!((best - (1.15 - u_star).hypot(0.25)).abs() < 1.0e-12);
        let far_only = trusted_sigma(&[far], u_star, theta_star).expect("far");
        assert!(best < far_only);
    }

    #[test]
    fn refined_samples_double_the_mesh_until_the_gap_passes() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 10usize;
        let map = ChirpMap::new(0.5 * PI, 0.35).unwrap();
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        for k in 2..k_count {
            coeff[k] = coeff[k - 1] * 0.86;
        }
        let (nodes, _, _) = refined_samples(&coeff, k_count, 1, &map, allowance).expect("sample");
        assert!(nodes.len() >= k_count);
        let mut n = k_count;
        while n < nodes.len() {
            n *= 2;
        }
        assert_eq!(nodes.len(), n);
    }

    #[test]
    fn refined_gap_reports_a_finite_positive_gap_on_a_smooth_series() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 6usize;
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        for k in 2..k_count {
            coeff[k] = coeff[k - 1] * 0.88;
        }
        let series = SampledSeries {
            coeff: &coeff,
            k_count,
            d: 1,
            map: &map,
            allowance,
        };
        let (nodes, samples) = sample_on_chebyshev(k_count, &series).expect("coarse");
        let (fine_nodes, fine_samples) = sample_on_chebyshev(k_count * 2, &series).expect("fine");
        let gap = refined_gap(&nodes, &samples, &fine_nodes, &fine_samples, &series);
        assert!(gap.is_finite() && gap > 0.0);
    }

    #[test]
    fn an_off_axis_finite_pole_can_supply_sigma() {
        let theta_star = 0.5 * PI;
        let u_star = theta_star.cos();
        let pole = TrustedPole {
            re: 1.25,
            im: 0.35,
            doublet: false,
        };
        let sigma = trusted_sigma(&[pole], u_star, theta_star).expect("width");
        assert!(sigma.is_finite() && sigma > 0.0);
        assert!(ChirpMap::new(theta_star, sigma).is_ok());
        let farther = TrustedPole {
            re: 1.55,
            im: 0.55,
            doublet: false,
        };
        let nearer = trusted_sigma(&[pole, farther], u_star, theta_star).expect("nearest");
        let far_only = trusted_sigma(&[farther], u_star, theta_star).expect("far");
        assert!(nearer <= far_only);
    }

    #[test]
    fn refined_sample_refuses_a_mismatched_series_length() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let coeff = vec![0.0, 1.0, 0.0];
        let err = refined_samples(&coeff, 4, 1, &map, allowance).unwrap_err();
        assert!(matches!(err, SiError::Value(_)));
    }

    #[test]
    fn refined_gap_reports_infinity_for_a_non_finite_fine_sample() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 4usize;
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        let series = SampledSeries {
            coeff: &coeff,
            k_count,
            d: 1,
            map: &map,
            allowance,
        };
        let (nodes, samples) = sample_on_chebyshev(k_count, &series).expect("coarse");
        let (fine_nodes, mut fine_samples) =
            sample_on_chebyshev(k_count * 2, &series).expect("fine");
        fine_samples[2] = f64::NAN;
        let gap = refined_gap(&nodes, &samples, &fine_nodes, &fine_samples, &series);
        assert!(gap.is_infinite());
    }

    #[test]
    fn pole_sample_starts_at_the_cosine_count() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 8usize;
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        for k in 2..k_count {
            coeff[k] = coeff[k - 1] * 0.85;
        }
        let (nodes, _, _) = refined_samples(&coeff, k_count, 1, &map, allowance).expect("sample");
        assert!(nodes.len() >= k_count);
        let mut n = k_count;
        while n < nodes.len() {
            n *= 2;
        }
        assert_eq!(nodes.len(), n);
    }

    #[test]
    fn pole_request_refuses_a_non_finite_series() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let k_count = 4usize;
        let masses = [1.0];
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let grid = ChirpGrid::new(map, 4.0, 2 * k_count).unwrap();
        let mut coeff = vec![0.0; k_count];
        coeff[1] = f64::NAN;
        let error = pole_fitted_map(&coeff, k_count, &masses, &grid, allowance).unwrap_err();
        assert!(matches!(error, SiError::Value(_)));
    }

    #[test]
    fn slope_sees_the_shallow_pair_before_the_last_modes() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let k_count = 24usize;
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        for k in 2..13 {
            coeff[k] = coeff[k - 1] * 0.99;
        }
        for k in 13..k_count {
            coeff[k] = coeff[k - 1] * 0.1;
        }
        let strip = chirped_strip(&coeff, k_count, &[1.0], allowance).expect("slope");
        assert!(strip.stable);
        assert!(strip.tail_modes.is_finite() && strip.tail_modes >= strip.tail_count as f64 - 1.0);
        let steep = -(0.1_f64).ln();
        assert!(
            strip.log_slope < steep / 2.0,
            "the last modes hid the shallow slope {}",
            strip.log_slope
        );
        assert!(strip.tail_count > 8);
    }

    #[test]
    fn pole_width_records_the_fit_that_supplied_sigma() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 6usize;
        let masses = [1.0];
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let grid = ChirpGrid::new(map, 4.0, 2 * k_count).unwrap();
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        match pole_width(&coeff, k_count, &masses, &grid, allowance) {
            Ok(width) => {
                assert!(width.support >= 1);
                assert!(width.residual.is_finite());
                assert!(width.residual <= allowance.get());
                assert!(width.map.sigma.is_finite() && width.map.sigma > 0.0);
            }
            Err(SiError::Value(message)) => {
                assert!(
                    message.contains("no refinement-checked pole width")
                        || message.contains("missed its refined residual")
                        || message.contains("AAA fit")
                );
            }
            Err(other) => panic!("the pole request returned {other}"),
        }
    }

    #[test]
    fn chirped_strip_holds_on_underfilled_series() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let strip = chirped_strip(&[0.0, 1.0], 2, &[1.0], allowance).expect("strip");
        assert!(!strip.stable);
        assert_eq!(strip.tail_count, 2);
        let short = chirped_strip(&[1.0, 0.0, 0.0, 0.0], 4, &[1.0], allowance).expect("strip");
        assert!(!short.stable);
    }

    #[test]
    fn chebyshev_nodes_follow_the_half_offset_grid() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 6usize;
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        let series = SampledSeries {
            coeff: &coeff,
            k_count,
            d: 1,
            map: &map,
            allowance,
        };
        let n = k_count;
        let (nodes, _) = sample_on_chebyshev(n, &series).expect("nodes");
        for (j, u) in nodes.iter().enumerate() {
            let expected = ((j as f64 + 0.5) * PI / n as f64).cos();
            assert!(
                (u - expected).abs() <= 1.0e-14,
                "j={j} u={u} expected={expected}"
            );
        }
    }

    #[test]
    fn pole_width_rejects_a_non_finite_sample() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 4usize;
        let masses = [1.0];
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let grid = ChirpGrid::new(map, 4.0, 2 * k_count).unwrap();
        let mut coeff = vec![0.0; k_count];
        coeff[1] = f64::INFINITY;
        let err = pole_width(&coeff, k_count, &masses, &grid, allowance).unwrap_err();
        assert!(matches!(err, SiError::Value(_)));
    }

    #[test]
    fn refined_sample_rejects_zero_modes() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let err = refined_samples(&[1.0], 0, 1, &map, allowance).unwrap_err();
        assert!(matches!(err, SiError::Value(_)));
    }

    #[test]
    fn bimodal_strip_matches_its_documented_log_slope() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let k_count = 24usize;
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        for k in 2..13 {
            coeff[k] = coeff[k - 1] * 0.99;
        }
        for k in 13..k_count {
            coeff[k] = coeff[k - 1] * 0.1;
        }
        let strip = chirped_strip(&coeff, k_count, &[1.0], allowance).expect("strip");
        let shallow = -(0.99_f64).ln();
        assert!(strip.stable);
        assert_eq!(strip.tail_count, 917);
        assert!((strip.log_slope - shallow).abs() < 1.0e-10);
        assert!((strip.tail_modes - 916.4211531067768).abs() < 1e-6);
        assert!(strip.tail_modes > 1.0);
        assert!(strip.tail_modes < usize::MAX as f64);
    }

    #[test]
    fn pole_width_keeps_the_tighter_sigma_candidate() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 8usize;
        let masses = [1.0, 1.0];
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let grid = ChirpGrid::new(map, 4.0, 2 * k_count).unwrap();
        let mut coeff = vec![0.0; k_count * 2];
        coeff[1] = 1.0;
        coeff[k_count + 1] = 0.9;
        for k in 2..k_count {
            coeff[k] = coeff[k - 1] * 0.9;
            coeff[k_count + k] = coeff[k_count + k - 1] * 0.85;
        }
        let Ok(width) = pole_width(&coeff, k_count, &masses, &grid, allowance) else {
            return;
        };
        assert!(width.map.sigma.is_finite() && width.map.sigma > 0.0);
        assert!(width.residual <= allowance.get());
    }

    #[test]
    fn refined_sample_refuses_dimension_zero() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let err = refined_samples(&[1.0, 2.0], 2, 0, &map, allowance).unwrap_err();
        assert!(matches!(err, SiError::Value(_)));
    }

    #[test]
    fn orbit_allowance_rejects_out_of_band_values() {
        for bad in [0.0, 1.0, f64::NAN, f64::INFINITY, -0.1] {
            assert!(OrbitAllowance::new(bad).is_err());
        }
        let ok = OrbitAllowance::new(1.0e-3).expect("allowance");
        assert_eq!(ok.get(), 1.0e-3);
    }

    #[test]
    fn chirped_strip_holds_on_length_mismatch() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let strip = chirped_strip(&[1.0, 0.0, 0.0], 4, &[1.0], allowance).expect("strip");
        assert!(!strip.stable);
        assert_eq!(strip.tail_count, 4);
        assert_eq!(strip.log_slope, 0.0);
        assert_eq!(strip.tail_modes, 0.0);
    }

    #[test]
    fn chirped_strip_rejects_a_non_finite_coefficient() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let k_count = 8usize;
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        coeff[5] = f64::NAN;
        let err = chirped_strip(&coeff, k_count, &[1.0], allowance).unwrap_err();
        assert!(matches!(err, SiError::Value(_)));
    }

    #[test]
    fn geometric_tail_reads_the_post_peak_halving_rate() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let k_count = 16usize;
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        for k in 2..k_count {
            coeff[k] = coeff[k - 1] * 0.5;
        }
        let strip = chirped_strip(&coeff, k_count, &[1.0], allowance).expect("strip");
        assert!(strip.stable);
        let expected = -(0.5_f64).ln();
        assert!((strip.log_slope - expected).abs() < 1.0e-10);
        assert!(strip.tail_count > k_count / 2);
        assert!(strip.tail_modes > 1.0 && strip.tail_modes < usize::MAX as f64);
        let expected_modes = (-allowance.get().ln()) / expected;
        assert!((strip.tail_modes - expected_modes).abs() < 1.0e-8);
    }

    #[test]
    fn reproject_preserves_a_single_cosine_mode() -> Result<(), SiError> {
        let map = ChirpMap::new(0.85, 0.12)?;
        let k_count = 3usize;
        let grid_from = ChirpGrid::new(map, 6.0, 2 * k_count)?;
        let grid_to = ChirpGrid::new(map, 6.0, 4 * k_count)?;
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 0.42;
        let moved = reproject(&coeff, k_count, 1, &map, &grid_to)?;
        assert!((moved[1] - coeff[1]).abs() < 1.0e-11);
        assert!(moved[0].abs() < 1.0e-12);
        assert!(moved[2].abs() < 1.0e-12);
        let _ = grid_from;
        Ok(())
    }

    #[test]
    fn pole_fitted_map_matches_a_refinement_checked_pole_width() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 6usize;
        let masses = [1.0];
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let grid = ChirpGrid::new(map, 4.0, 2 * k_count).unwrap();
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        for k in 2..k_count {
            coeff[k] = coeff[k - 1] * 0.88;
        }
        let width = pole_width(&coeff, k_count, &masses, &grid, allowance);
        let map_result = pole_fitted_map(&coeff, k_count, &masses, &grid, allowance);
        match (width, map_result) {
            (Ok(width), Ok(map)) => {
                assert!(width.support >= 1);
                assert_eq!(map.sigma, width.map.sigma);
                assert_eq!(map.theta_star, width.map.theta_star);
            }
            (Err(_), Err(_)) => {}
            (Ok(w), Err(e)) => panic!("width ok but map err: {w:?} {e:?}"),
            (Err(e), Ok(m)) => panic!("map ok but width err: {m:?} {e:?}"),
        }
    }

    #[test]
    fn chirped_strip_holds_when_the_peak_is_not_positive() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let k_count = 6usize;
        let coeff = vec![0.0; k_count];
        let strip = chirped_strip(&coeff, k_count, &[1.0], allowance).expect("strip");
        assert!(!strip.stable);
    }

    #[test]
    fn chirped_strip_holds_with_only_one_tail_sample() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let k_count = 6usize;
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        coeff[3] = 1.0e-3;
        let strip = chirped_strip(&coeff, k_count, &[1.0], allowance).expect("strip");
        assert!(!strip.stable);
    }

    #[test]
    fn reproject_is_sensitive_to_harmonic_scaling() -> Result<(), SiError> {
        let map = ChirpMap::new(0.75, 0.18)?;
        let k_count = 4usize;
        let d = 1usize;
        let grid = ChirpGrid::new(map, 8.0, 3 * k_count)?;
        let mut coeff = vec![0.0; k_count];
        coeff[0] = 0.02;
        coeff[1] = 0.3;
        coeff[2] = 0.09;
        coeff[3] = 0.01;
        let moved = reproject(&coeff, k_count, d, &map, &grid)?;
        assert!((moved[0] - coeff[0]).abs() < 5.0e-11);
        assert!((moved[2] - coeff[2]).abs() < 5.0e-11);
        assert!((moved[1] - coeff[1]).abs() < 5.0e-11);
        assert!(moved[3].abs() < moved[2].abs());
        Ok(())
    }

    #[test]
    fn chirped_strip_rejects_a_non_finite_mass() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let err = chirped_strip(&[0.0, 1.0], 2, &[f64::NAN], allowance).unwrap_err();
        assert!(matches!(err, SiError::Value(_)));
    }

    #[test]
    fn chirped_strip_holds_without_coordinates() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let strip = chirped_strip(&[0.0, 1.0, 0.0, 0.0], 4, &[], allowance).expect("strip");
        assert!(!strip.stable);
    }

    #[test]
    fn cosine_coefficients_invert_the_cc_synthesis() -> Result<(), SiError> {
        let k_count = 4usize;
        let d = 1usize;
        let m = 32usize;
        let coeff = vec![0.05, 0.35, 0.12, 0.04];
        let samples = crate::dct::cc_synthesize(&coeff, k_count, d, m)?;
        let rebuilt = cosine_coefficients(&samples, k_count, d, m)?;
        for i in 0..k_count {
            assert!(
                (rebuilt[i] - coeff[i]).abs() < 1.0e-10,
                "mode {i}: rebuilt {} coeff {}",
                rebuilt[i],
                coeff[i]
            );
        }
        Ok(())
    }

    fn assert_hold(strip: &ChirpedStrip, k_count: usize) {
        assert!(!strip.stable);
        assert_eq!(strip.log_slope, 0.0);
        assert_eq!(strip.tail_modes, 0.0);
        assert_eq!(strip.tail_count, k_count);
    }

    #[test]
    fn a_one_mode_non_finite_series_holds() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let strip = chirped_strip(&[f64::NAN], 1, &[1.0], allowance).expect("hold");
        assert_hold(&strip, 1);
    }

    #[test]
    fn an_empty_coordinate_list_holds() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let strip = chirped_strip(&[], 4, &[], allowance).expect("hold");
        assert_hold(&strip, 4);
    }

    #[test]
    fn mass_weighted_amplitudes_use_each_coordinate_index() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let k_count = 6usize;
        let d = 2usize;
        let mut coeff = vec![0.0; k_count * d];
        let mut amplitude = 4.0_f64;
        for k in 1..k_count {
            coeff[k * d] = amplitude / 2.0;
            amplitude *= 0.5;
        }
        let strip = chirped_strip(&coeff, k_count, &[4.0, 1.0], allowance).expect("strip");
        let slope = -(0.5_f64).ln();
        let modes = (-1.0e-4_f64.ln()) / slope;
        assert!(strip.stable);
        assert_eq!(strip.log_slope, slope);
        assert_eq!(strip.tail_modes, modes);
        assert_eq!(strip.tail_count, modes.ceil() as usize);
    }

    #[test]
    fn the_tail_starts_after_the_peak_mode() {
        let allowance = OrbitAllowance::new(0.1).expect("allowance");
        let strip = chirped_strip(&[0.0, 1.0, 8.0, 4.0, 1.0], 5, &[1.0], allowance).expect("strip");
        let slope = -(1.0_f64 / 4.0).ln();
        let modes = (-0.1_f64.ln()) / slope;
        assert!(strip.stable);
        assert_eq!(strip.log_slope, slope);
        assert_eq!(strip.tail_modes, modes);
        assert_eq!(strip.tail_count, modes.ceil() as usize);
    }

    #[test]
    fn a_tied_peak_keeps_the_earlier_mode() {
        let allowance = OrbitAllowance::new(0.1).expect("allowance");
        let strip = chirped_strip(&[0.0, 5.0, 5.0, 4.0, 1.0], 5, &[1.0], allowance).expect("strip");
        let slope = -(4.0_f64 / 5.0).ln();
        assert!(strip.stable);
        assert_eq!(strip.log_slope, slope);
    }

    #[test]
    fn a_mode_sitting_on_the_bar_is_not_a_tail_sample() {
        let allowance = OrbitAllowance::new(0.25).expect("allowance");
        let strip = chirped_strip(&[0.0, 4.0, 2.0, 1.0], 4, &[1.0], allowance).expect("strip");
        assert_hold(&strip, 4);
    }

    #[test]
    fn the_bar_is_the_allowance_times_the_peak() {
        let allowance = OrbitAllowance::new(0.25).expect("allowance");
        let strip = chirped_strip(&[0.0, 8.0, 6.0, 2.5, 2.0], 5, &[1.0], allowance).expect("strip");
        assert!(strip.stable);
        assert_eq!(strip.log_slope, -(2.5_f64 / 6.0).ln());
    }

    #[test]
    fn a_barely_resolved_decay_counts_one_tail_mode() {
        let allowance = OrbitAllowance::new(1.0e-4).expect("allowance");
        let right = f64::from_bits(1.0e-4_f64.to_bits() + 1);
        let coeff = [0.0, 1.0, 1.0, right];
        let strip = chirped_strip(&coeff, 4, &[1.0], allowance).expect("strip");
        assert!(
            strip.stable,
            "slope {} tail {}",
            strip.log_slope, strip.tail_modes
        );
        assert_eq!(strip.tail_modes.to_bits(), 1.0_f64.to_bits());
        assert_eq!(strip.tail_count, 1);
    }

    #[test]
    fn a_tail_past_the_usize_bound_holds() {
        let allowance = OrbitAllowance::new(1.0e-300).expect("allowance");
        let k_count = 6usize;
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        coeff[2] = 1.0;
        coeff[5] = f64::from_bits(1.0_f64.to_bits() - 1);
        let strip = chirped_strip(&coeff, k_count, &[1.0], allowance).expect("hold");
        assert_hold(&strip, k_count);
    }

    #[test]
    fn trusted_sigma_is_the_distance_from_a_shifted_centre() {
        let theta = 1.0_f64;
        let centre = theta.cos();
        let real = TrustedPole {
            re: 1.5,
            im: 0.0,
            doublet: false,
        };
        assert_eq!(
            trusted_sigma(&[real], centre, theta).expect("real"),
            (1.5_f64 - centre).hypot(0.0)
        );
        let off = TrustedPole {
            re: 1.5,
            im: 0.2,
            doublet: false,
        };
        assert_eq!(
            trusted_sigma(&[off], centre, theta).expect("off axis"),
            (1.5_f64 - centre).hypot(0.2)
        );
        let doublet = TrustedPole {
            re: 1.5,
            im: 0.2,
            doublet: true,
        };
        assert!(trusted_sigma(&[doublet], centre, theta).is_none());
        let missing_imaginary = TrustedPole {
            re: 1.5,
            im: f64::NAN,
            doublet: false,
        };
        assert!(trusted_sigma(&[missing_imaginary], centre, theta).is_none());
        let on_cut = TrustedPole {
            re: 0.25,
            im: 0.0,
            doublet: false,
        };
        assert!(trusted_sigma(&[on_cut], centre, theta).is_none());
        assert!(trusted_sigma(&[real], f64::NAN, theta).is_none());
    }

    #[test]
    fn the_gap_reads_each_coordinate_at_its_own_index() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 6usize;
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let mut one = vec![0.0; k_count];
        one[1] = 1.0;
        for k in 2..k_count {
            one[k] = one[k - 1] * 0.88;
        }
        let series_one = SampledSeries {
            coeff: &one,
            k_count,
            d: 1,
            map: &map,
            allowance,
        };
        let (nodes, samples) = sample_on_chebyshev(k_count, &series_one).expect("coarse");
        let (fine_nodes, fine_samples) =
            sample_on_chebyshev(k_count * 2, &series_one).expect("fine");
        let gap = refined_gap(&nodes, &samples, &fine_nodes, &fine_samples, &series_one);
        // The fit stops at three of the six nodes: a fourth support point would
        // leave two samples for four weights. The value is
        // scripts/chirp_pole_mpmath.py in 60 digits, and the bound the
        // first-order effect of rounding: 2.1e3 times the largest error of a
        // sample (2.4e-13, a phase good to 200 roundings times the mode
        // number), 1.0e4 times that of a node (10 roundings) and 5.4e3 times
        // the relative backward error of the singular vector (180 roundings).
        let (exact, bound) = (8.988_863_738_883_213, 6.3e-10);
        assert!(
            (gap - exact).abs() <= bound,
            "gap {gap:e} against {exact:e}"
        );
        let mut two = vec![0.0; k_count * 2];
        for k in 0..k_count {
            two[k * 2] = one[k];
        }
        let series_two = SampledSeries {
            coeff: &two,
            k_count,
            d: 2,
            map: &map,
            allowance,
        };
        let (nodes, samples) = sample_on_chebyshev(k_count, &series_two).expect("coarse");
        let (fine_nodes, fine_samples) =
            sample_on_chebyshev(k_count * 2, &series_two).expect("fine");
        assert_eq!(
            refined_gap(&nodes, &samples, &fine_nodes, &fine_samples, &series_two),
            gap
        );
    }

    #[test]
    fn a_flat_series_adds_nothing_to_the_gap() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let coeff = [0.0; 4];
        let series = SampledSeries {
            coeff: &coeff,
            k_count: 4,
            d: 1,
            map: &map,
            allowance,
        };
        let (nodes, samples) = sample_on_chebyshev(4, &series).expect("coarse");
        let (fine_nodes, fine_samples) = sample_on_chebyshev(8, &series).expect("fine");
        assert_eq!(
            refined_gap(&nodes, &samples, &fine_nodes, &fine_samples, &series),
            0.0
        );
    }

    #[test]
    fn a_flat_coarse_sample_against_a_moving_refinement_has_a_positive_gap() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let coeff = [0.0];
        let series = SampledSeries {
            coeff: &coeff,
            k_count: 1,
            d: 1,
            map: &map,
            allowance,
        };
        let gap = refined_gap(
            &[-0.5, 0.0, 0.5],
            &[0.0, 0.0, 0.0],
            &[-0.8, -0.3, 0.2, 0.7],
            &[0.0, 1.0, 0.0, 1.0],
            &series,
        );
        assert!(gap > 0.0, "gap {gap}");
    }

    #[test]
    fn a_moving_coarse_sample_against_a_flat_refinement_has_a_positive_gap() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let coeff = [0.0];
        let series = SampledSeries {
            coeff: &coeff,
            k_count: 1,
            d: 1,
            map: &map,
            allowance,
        };
        let gap = refined_gap(
            &[-0.5, 0.0, 0.5],
            &[0.0, 1.0, 0.0],
            &[-0.8, -0.3, 0.2, 0.7],
            &[0.0; 4],
            &series,
        );
        assert!(gap > 0.0, "gap {gap}");
    }

    #[test]
    fn an_empty_mode_count_does_not_match_the_series() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let err = refined_samples(&[], 0, 1, &map, allowance).unwrap_err();
        match err {
            SiError::Value(message) => {
                assert_eq!(message, "the pole sample does not match the cosine series");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_zero_dimension_with_an_empty_series_does_not_match() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let err = refined_samples(&[], 3, 0, &map, allowance).unwrap_err();
        match err {
            SiError::Value(message) => {
                assert_eq!(message, "the pole sample does not match the cosine series");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_loose_allowance_keeps_the_cosine_mesh() {
        let allowance = OrbitAllowance::new(0.5).expect("allowance");
        let k_count = 6usize;
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        for k in 2..k_count {
            coeff[k] = coeff[k - 1] * 0.5;
        }
        let (nodes, _, _) = refined_samples(&coeff, k_count, 1, &map, allowance).expect("sample");
        assert_eq!(nodes.len(), k_count);
    }

    #[test]
    fn a_non_finite_mass_is_refused_before_the_pole_fit() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 4usize;
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let grid = ChirpGrid::new(map, 4.0, 2 * k_count).unwrap();
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        let err = pole_width(&coeff, k_count, &[f64::NAN], &grid, allowance).unwrap_err();
        match err {
            SiError::Value(message) => assert_eq!(message, "the pole sample is not finite"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn pole_width_returns_the_tighter_of_two_coordinates() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 8usize;
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let grid = ChirpGrid::new(map, 4.0, 2 * k_count).unwrap();
        let series = |ratio: f64| {
            let mut coeff = vec![0.0; k_count];
            coeff[1] = 1.0;
            for k in 2..k_count {
                coeff[k] = coeff[k - 1] * ratio;
            }
            coeff
        };
        let left = series(0.9);
        let right = series(0.7);
        let width_left = pole_width(&left, k_count, &[1.0], &grid, allowance).expect("left");
        let width_right = pole_width(&right, k_count, &[1.0], &grid, allowance).expect("right");
        let mut both = vec![0.0; k_count * 2];
        for k in 0..k_count {
            both[k * 2] = left[k];
            both[k * 2 + 1] = right[k];
        }
        let width = pole_width(&both, k_count, &[1.0, 1.0], &grid, allowance).expect("both");
        assert_ne!(
            width_left.map.sigma.to_bits(),
            width_right.map.sigma.to_bits()
        );
        assert_eq!(width.support, 8);
        assert!(width.residual <= allowance.get());
        // Values of scripts/chirp_pole_mpmath.py in 60 digits, each with the
        // first-order effect of rounding on it. The largest error of a sample
        // is 4.3e-13 (a phase good to 200 roundings times the mode number),
        // that of a node 10 roundings, and the relative backward error of the
        // singular vector 1280. The distance of the pole moves by 245, 3.3e3
        // and 1.8e3 times these: the fit has 8 support points of 16 nodes and
        // its singular values 2.9e-6 and 7.0e-2 are the closest. The residual is
        // the gap of the other coordinate and moves by 16, 510 and 87 times
        // these. The centre is a quotient of positive sums.
        for (name, got, exact, bound) in [
            ("sigma", width.map.sigma, 0.949_441_960_684_209_4, 3.2e-10),
            (
                "theta",
                width.map.theta_star,
                0.565_083_750_440_935_2,
                6.5e-14,
            ),
            ("residual", width.residual, 2.927_078_952_015_75e-4, 2e-11),
        ] {
            assert!(
                (got - exact).abs() <= bound,
                "{name} {got:e} against {exact:e}"
            );
        }
        let fitted = pole_fitted_map(&both, k_count, &[1.0, 1.0], &grid, allowance).expect("map");
        assert_eq!(fitted.sigma, width.map.sigma);
        assert_eq!(fitted.theta_star, width.map.theta_star);
    }

    #[test]
    fn pole_width_residual_covers_a_contributing_refinement_gap() {
        let allowance = OrbitAllowance::new(1.0e-2).expect("allowance");
        let k_count = 8usize;
        let map = ChirpMap::new(0.5 * PI, 0.4).unwrap();
        let grid = ChirpGrid::new(map, 4.0, 2 * k_count).unwrap();
        let geometric = |ratio: f64| {
            let mut coeff = vec![0.0; k_count];
            coeff[1] = 1.0;
            for k in 2..k_count {
                coeff[k] = coeff[k - 1] * ratio;
            }
            coeff
        };
        let left = geometric(0.9);
        let right = geometric(0.7);
        let mut both = vec![0.0; k_count * 2];
        for k in 0..k_count {
            both[k * 2] = left[k];
            both[k * 2 + 1] = right[k];
        }
        let width = pole_width(&both, k_count, &[1.0, 1.0], &grid, allowance).expect("width");
        let (nodes, samples, _) =
            refined_samples(&both, k_count, 2, &grid.map, allowance).expect("sample");
        let sampled = SampledSeries {
            coeff: &both,
            k_count,
            d: 2,
            map: &grid.map,
            allowance,
        };
        let (fine_nodes, fine_samples) =
            sample_on_chebyshev(nodes.len() * 2, &sampled).expect("fine");
        let gap = refined_gap(&nodes, &samples, &fine_nodes, &fine_samples, &sampled);
        assert!(gap > 0.0, "the refinement contributes");
        assert!(
            width.residual >= gap,
            "residual {} is below the refinement gap {gap}",
            width.residual
        );
    }
}
