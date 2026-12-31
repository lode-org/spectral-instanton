//! Kemble rate on the real energy line from an instanton family.
//!
//! The canonical rate is the Laplace transform of a microcanonical one,
//!
//! `κ = β e^{βV‡} ∫ e^{−βε} h(Φ(ε)) J(ε) dε`,  `h(Φ) = 1/(1 + e^Φ)`.
//!
//! `Φ(ε)` and `J(ε)` are rebuilt from a family of instantons at periods
//! `β' = β_c/u`. With the turning-point energy `E`, the action `S` measured
//! from `V‡`, and `ln κ(β') = ln β' − S + ½ ln(2π |dE/dβ'|) + ln F`,
//!
//! `ε = E − d ln F/dβ'`,  `Φ = β'(V‡ − ε) + S − ln F`,  `J = (dE/dε)^{1/2}`.
//!
//! With `dS/dβ' = E − V‡`, the expressions for `ε` and `Φ` give `−dΦ/dε = β'`.
//! `J` is fixed by asking that the integral
//! without the saturation `h` reproduce every member's `ln κ(β')` at Laplace
//! order, so the rate needs no external normalization. In one dimension
//! `ln F = 0`, `ε = E` and `J = 1`.
//!
//! # Picard–Lefschetz scope
//!
//! `ℓ(ε) = β(V‡ − ε) − ln(1 + e^Φ) + ln J` is real on the real line. If it has
//! exactly one critical point there, a maximum, and falls to both ends, the
//! real line is a curve of steepest descent of `Re ℓ` with `Im ℓ = 0`, and so
//! the Lefschetz thimble of that maximum. The rate does not prove those
//! conditions. It checks the sign of `dℓ/dε` at every quadrature energy, and
//! `E_u`, `ε_u` at every family node, and refuses when the sampled slope does
//! not rise and then fall or a sampled derivative is not positive. Between
//! samples nothing is enclosed, so what is established is sampled
//! unimodality, not a single thimble with intersection number one. Above the
//! crest the integrand is the mirror model of assumption 2, not a proved
//! continuation. The zeros of `1 + e^Φ`, at `Φ = iπ(2j + 1)`, are poles of
//! the integrand and not critical points of `ℓ`. They only limit the
//! ellipses used by the quadrature estimate.
//!
//! # Assumptions
//!
//! 1. Below the deepest node `dℓ/dε` stays at least its value there. The
//!    omitted tail then lies between zero and `e^ℓ/ℓ'`. Half is added, and
//!    the other half is the tail's half-width. A family that stops below the
//!    top, `u_max < 1`, bounds its upper tail the same way from `u_max`, and
//!    2 and 3 do not enter.
//! 2. Above the crest `ε_c`, `Φ(ε_c + x) = 2Φ_c + Φ''(ε_c) x² − Φ(ε_c − x)`,
//!    exact to third order in `x`, and `ln J` is its first-order mirror. The
//!    spread against dropping `Φ''` and against the even mirror of `ln J`
//!    is reported as `crest_model`. This is a mirror model, not a proved
//!    analytic continuation, and its spread is not a bound.
//! 3. Past the deepest mirror point the log-density keeps falling at least
//!    as fast as there, as in 1.
//! 4. Past the computed degree the family's Chebyshev coefficients keep
//!    decaying geometrically, at the rate their upper and lower halves show.
//!    The interpolation estimate extrapolates that decay and propagates it to
//!    first order in `ln I`. It is an estimate, not a bound.
//! 5. The quadrature term evaluates the Bernstein-ellipse bound with the
//!    integrand's maximum taken from equally spaced samples on the ellipse,
//!    and checks analyticity and pole exclusion at those samples only. A
//!    sampled maximum is not a supremum, so the term is an estimate, not a
//!    bound.
//!
//! # Error interval
//!
//! The tail half-widths, the quadrature estimate and the crest spread are
//! fractions of the integral `I`. Their sum `r` moves `ln I` by `−ln(1 − r)`
//! down and `ln(1 + r)` up, which is exact for a shift of `I` by `±rI`. The
//! interpolation estimate is already a shift of `ln I` and is added to both
//! sides. When the node count is even, the half-family gap
//! `|ln κ − ln κ_half|` is added to both sides as well. Under assumptions 1
//! and 3 the tail part alone encloses the omitted tails; the other terms are
//! estimates or a model spread, so the interval
//! `[ln κ − bar_below, ln κ + bar_above]` is an estimate of that truncation.
//! A rate is returned only when both bars are at most
//! [`crate::hill::LN_KAPPA_CERTIFICATION_BAR`]. A wider summed bar is
//! [`ThimbleRefusal::Uncertified`].

use std::cmp::Ordering::{Equal, Greater, Less};

use rustfft::num_complex::Complex64;

use crate::error::{SiError, ThimbleRefusal};
use crate::log_domain::softplus;
use crate::spectral::PI;
use gauss_jacobi_quad::{cc_project, clenshaw_curtis_panel};

const DEGREE: usize = 48;
const PANELS: usize = 16;
/// Candidate Bernstein ellipse parameters for the quadrature estimate.
const RHOS: [f64; 8] = [1.1, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0];
const ELLIPSE_POINTS: usize = 128;
const NEWTON_STEPS: usize = 60;
/// Offset, as a fraction of the starting bracket, at which the saddle must
/// show `dℓ/du > 0` below and `dℓ/du < 0` above.
const SADDLE_STEP: f64 = 1e-8;

fn refuse(refusal: ThimbleRefusal) -> SiError {
    SiError::thimble(refusal)
}

fn finite(value: f64, name: &'static str) -> Result<f64, SiError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(refuse(ThimbleRefusal::NonFinite { name }))
    }
}

/// Quadrature sample. NaN and infinity are [`ThimbleRefusal::NonFinite`].
fn integrand_sample(value: f64, error: f64) -> Result<(f64, f64), SiError> {
    if value.is_finite() && error.is_finite() {
        Ok((value, error))
    } else {
        Err(refuse(ThimbleRefusal::NonFinite {
            name: "thimble integrand",
        }))
    }
}

/// A positive finite integral. Zero and every other finite value that is not
/// strictly positive is [`ThimbleRefusal::NotPositive`]. NaN and infinity stay
/// [`ThimbleRefusal::NonFinite`].
fn positive_integral(integral: f64) -> Result<f64, SiError> {
    if !integral.is_finite() {
        return Err(refuse(ThimbleRefusal::NonFinite {
            name: "thimble integral",
        }));
    }
    if integral <= 0.0 {
        return Err(refuse(ThimbleRefusal::NotPositive {
            name: "thimble integral",
        }));
    }
    Ok(integral)
}

/// One instanton of the family.
#[derive(Clone, Copy, Debug)]
pub struct FamilyPoint {
    /// Period `β'` of the orbit.
    pub beta: f64,
    /// Potential energy at the turning point, on the same zero as the barrier.
    pub energy: f64,
    /// Euclidean action measured from the barrier.
    pub action: f64,
    /// Canonical `ln κ(β')` of the orbit. `None` in one dimension, where the
    /// transverse factor is one.
    pub log_kappa: Option<f64>,
}

impl FamilyPoint {
    pub fn one_dimensional(beta: f64, energy: f64, action: f64) -> Result<Self, SiError> {
        Self::checked(beta, energy, action, None)
    }

    pub fn with_log_kappa(
        beta: f64,
        energy: f64,
        action: f64,
        log_kappa: f64,
    ) -> Result<Self, SiError> {
        Self::checked(beta, energy, action, Some(log_kappa))
    }

    fn checked(
        beta: f64,
        energy: f64,
        action: f64,
        log_kappa: Option<f64>,
    ) -> Result<Self, SiError> {
        finite(beta, "family period")?;
        if beta <= 0.0 {
            return Err(refuse(ThimbleRefusal::NotPositive {
                name: "family period",
            }));
        }
        finite(energy, "family energy")?;
        finite(action, "family action")?;
        if let Some(value) = log_kappa {
            finite(value, "family ln kappa")?;
        }
        Ok(Self {
            beta,
            energy,
            action,
            log_kappa,
        })
    }
}

/// Lobatto nodes `u_j = u_min + (u_max − u_min)(1 + cos(πj/n))/2` in
/// `u = β_c/β'`, `j = 0..=n`.
///
/// With `u_max = 1` node `0` is the barrier top, known exactly, and the
/// family is the `n` orbits `j = 1..=n`; the rate then continues above the
/// crest by assumption 2. With `u_max < 1` all `n + 1` nodes are orbits and
/// the energies above `ε(u_max)` are a tail, as below `ε(u_min)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FamilyGrid {
    pub beta_c: f64,
    pub u_min: f64,
    pub u_max: f64,
    pub nodes: usize,
}

impl FamilyGrid {
    pub fn new(beta_c: f64, u_min: f64, u_max: f64, nodes: usize) -> Result<Self, SiError> {
        let positive = beta_c > 0.0 && beta_c.is_finite();
        let ordered = u_min > 0.0 && u_min < u_max && u_max <= 1.0;
        if !(positive && ordered && nodes >= 4) {
            return Err(refuse(ThimbleRefusal::Grid));
        }
        Ok(Self {
            beta_c,
            u_min,
            u_max,
            nodes,
        })
    }

    /// Whether node `0` is the exact barrier top.
    pub fn top(&self) -> bool {
        self.u_max == 1.0
    }

    fn u(&self, j: usize) -> f64 {
        self.u_min
            + (self.u_max - self.u_min)
                * 0.5
                * (1.0 + rgsafemath_core::cos_certified(PI * j as f64 / self.nodes as f64))
    }

    fn first_orbit(&self) -> usize {
        if self.top() {
            1
        } else {
            0
        }
    }

    /// Periods of the family's orbits, from the one nearest crossover.
    ///
    /// The fields are public, so the grid is checked again here.
    pub fn periods(&self) -> Result<Vec<f64>, SiError> {
        let grid = Self::new(self.beta_c, self.u_min, self.u_max, self.nodes)?;
        (grid.first_orbit()..=grid.nodes)
            .map(|j| finite(grid.beta_c / grid.u(j), "family period"))
            .collect()
    }

    /// Every other node, when `nodes` is even.
    fn half(&self) -> Option<Result<Self, SiError>> {
        if self.nodes % 2 == 0 {
            Some(Self::new(
                self.beta_c,
                self.u_min,
                self.u_max,
                self.nodes / 2,
            ))
        } else {
            None
        }
    }
}

/// The polynomial through `values` at `nodes`, evaluated at `u = 1`.
fn extrapolate_to_top(nodes: &[f64], values: &[f64]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (j, (xj, vj)) in nodes.iter().zip(values).enumerate() {
        let mut weight = 1.0 / (1.0 - xj);
        for (k, xk) in nodes.iter().enumerate() {
            if k != j {
                weight /= xj - xk;
            }
        }
        num += weight * vj;
        den += weight;
    }
    num / den
}

/// Multiple of `ε` times the largest orbit `|ln F|` allowed in `ln F(1)`.
const TRANSVERSE_TOP_ROUNDING: f64 = 1.0e3;

/// `ln F` of the orbits `1..` extrapolated to the top, which the family takes
/// as zero there, and its bar.
///
/// The bar is the gap to the extrapolation from the even orbits alone, the
/// half family's, plus `TRANSVERSE_TOP_ROUNDING ε max_j |ln F_j|`. It is an
/// estimate. A value beyond it contradicts `ln F(1) = 0` and is refused.
fn transverse_top(u: &[f64], transverse: &[f64]) -> Result<(f64, f64), SiError> {
    let value = finite(
        extrapolate_to_top(&u[1..], &transverse[1..]),
        "transverse top",
    )?;
    let even_u: Vec<f64> = u.iter().skip(2).step_by(2).copied().collect();
    let even: Vec<f64> = transverse.iter().skip(2).step_by(2).copied().collect();
    let half = finite(extrapolate_to_top(&even_u, &even), "transverse top")?;
    let mut size = 0.0;
    for orbit in &transverse[1..] {
        if orbit.abs() > size {
            size = orbit.abs();
        }
    }
    let bar = finite(
        (value - half).abs() + TRANSVERSE_TOP_ROUNDING * f64::EPSILON * size,
        "transverse top bar",
    )?;
    if !matches!(value.abs().partial_cmp(&bar), Some(Less | Equal)) {
        return Err(refuse(ThimbleRefusal::TransverseTop { value, bar }));
    }
    Ok((value, bar))
}

/// Barycentric weights and differentiation matrix on Chebyshev–Lobatto nodes.
struct Lobatto {
    w: Vec<f64>,
    d: Vec<f64>,
}

impl Lobatto {
    fn new(u: &[f64]) -> Self {
        let n = u.len();
        let mut w: Vec<f64> = (0..n)
            .map(|j| if j % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        w[0] *= 0.5;
        w[n - 1] *= 0.5;
        let mut d = vec![0.0; n * n];
        for i in 0..n {
            let mut diagonal = 0.0;
            for j in 0..n {
                if i != j {
                    let entry = (w[j] / w[i]) / (u[i] - u[j]);
                    d[i * n + j] = entry;
                    diagonal -= entry;
                }
            }
            d[i * n + i] = diagonal;
        }
        Self { w, d }
    }

    fn apply(&self, values: &[f64]) -> Vec<f64> {
        let n = values.len();
        (0..n)
            .map(|i| (0..n).map(|j| self.d[i * n + j] * values[j]).sum())
            .collect()
    }

    /// The node values and three `u`-derivatives of their interpolant.
    fn jet(&self, values: Vec<f64>) -> [Vec<f64>; 4] {
        let first = self.apply(&values);
        let second = self.apply(&first);
        let third = self.apply(&second);
        [values, first, second, third]
    }
}

/// Interpolation error of one node series, from its Chebyshev tail.
#[derive(Clone, Copy, Debug, Default)]
struct Tail {
    /// Estimate of `|f − p|`.
    value: f64,
    /// Estimate of `|f_u − p_u|`.
    slope: f64,
}

/// Interpolation error of the degree-`n` Chebyshev interpolant of `values`.
///
/// With `L` and `U` the coefficient masses `Σ |a_k|` over `0 < k ≤ n/2` and
/// `n/2 < k ≤ n`, coefficients that keep decaying geometrically past `n`
/// (assumption 4) at the rate the halves show, `U/L ≈ ρ^{−n/2}`, leave an
/// omitted tail `Σ_{k>n} |a_k| ≈ U²/L`. Aliasing folds that tail back once
/// more, so the value error is `2U²/L`. The last coefficient `|a_n|` is added
/// to carry noise in the node data, which sits at the top of the spectrum.
/// The slope error is the same with each `|a_k|` weighted by `k²` and scaled
/// by `2/(u_max − u_min)`. A series whose upper half is not below its lower
/// half is refused as unresolved.
fn chebyshev_tail(values: &[f64], series: &'static str, span: f64) -> Result<Tail, SiError> {
    let n = values.len() - 1;
    let mut a = cc_project(values, n, n + 1, 1, 2.0)?;
    a[0] *= 0.5;
    a[n] *= 0.5;
    let mut lower = 0.0;
    let mut upper = 0.0;
    let mut upper_slope = 0.0;
    for (k, coefficient) in a.iter().enumerate().skip(1) {
        let size = coefficient.abs();
        if 2 * k > n {
            upper += size;
            upper_slope += (k * k) as f64 * size;
        } else {
            lower += size;
        }
    }
    let total = lower + upper;
    if total == 0.0 {
        return Ok(Tail::default());
    }
    if upper.partial_cmp(&lower) != Some(Less) {
        return Err(refuse(ThimbleRefusal::Unresolved {
            series,
            ratio: upper / total,
        }));
    }
    let decay = upper / lower;
    let last = a[n].abs();
    Ok(Tail {
        value: finite(2.0 * upper * decay + last, "interpolation tail")?,
        slope: finite(
            2.0 * (2.0 * upper_slope * decay + (n * n) as f64 * last) / span,
            "interpolation tail slope",
        )?,
    })
}

/// Multiple of the interpolated slope error of `S` allowed in the
/// Hamilton–Jacobi residual.
const HAMILTON_JACOBI_TAILS: f64 = 2.0;
/// Multiple of `ε` times the magnitudes the residual is formed from.
const HAMILTON_JACOBI_ROUNDING: f64 = 1.0e3;

/// Largest Hamilton–Jacobi residual on the nodes as a fraction of its bar.
///
/// Every orbit of the family has `dS/dβ' = E − V‡`, so in `u` the residual
/// `r_j = S_u(u_j) − β'_u(u_j) (E_j − V‡)`, `β'_u = −β_c/u²`, of the
/// interpolant vanishes up to interpolation and rounding. Its bar is
/// `HAMILTON_JACOBI_TAILS` times the slope tail of `S` plus
/// `HAMILTON_JACOBI_ROUNDING ε` times `Σ_k |D_jk S_k| + |β'_u| (|E_j| + |V‡|)`.
/// A residual beyond it means the actions and energies are not one family,
/// and is refused.
fn hamilton_jacobi(
    lobatto: &Lobatto,
    u: &[f64],
    energy: &[f64],
    action: &[f64],
    barrier: f64,
    beta_c: f64,
    span: f64,
) -> Result<f64, SiError> {
    let n = u.len();
    let action_u = lobatto.apply(action);
    let tail = chebyshev_tail(action, "S", span)?;
    let mut worst = 0.0;
    for j in 0..n {
        let period_u = -beta_c / (u[j] * u[j]);
        let residual = finite(
            action_u[j] - period_u * (energy[j] - barrier),
            "Hamilton-Jacobi residual",
        )?;
        let mut size = period_u.abs() * (energy[j].abs() + barrier.abs());
        for (d, s) in lobatto.d[j * n..(j + 1) * n].iter().zip(action) {
            size += (d * s).abs();
        }
        let bar = finite(
            HAMILTON_JACOBI_TAILS * tail.slope + HAMILTON_JACOBI_ROUNDING * f64::EPSILON * size,
            "Hamilton-Jacobi bar",
        )?;
        if !matches!(residual.abs().partial_cmp(&bar), Some(Less | Equal)) {
            return Err(refuse(ThimbleRefusal::HamiltonJacobi {
                u: u[j],
                residual,
                bar,
            }));
        }
        if bar > 0.0 && residual.abs() / bar > worst {
            worst = residual.abs() / bar;
        }
    }
    Ok(worst)
}

/// `ε`, `Φ` and `E` with three `u`-derivatives at one `u`.
#[derive(Clone, Copy)]
struct Jet<T> {
    eps: [T; 4],
    phi: [T; 4],
    energy: [T; 4],
}

/// The family on its Lobatto grid in `u`.
struct Curve {
    u: Vec<f64>,
    w: Vec<f64>,
    eps: [Vec<f64>; 4],
    phi: [Vec<f64>; 4],
    energy: [Vec<f64>; 4],
    eps_tail: Tail,
    phi_tail: Tail,
    energy_tail: Tail,
    transverse_tail: Tail,
    transverse_top: Option<(f64, f64)>,
    hamilton_jacobi: f64,
    grid: FamilyGrid,
    barrier: f64,
}

impl Curve {
    fn new(barrier: f64, grid: &FamilyGrid, points: &[FamilyPoint]) -> Result<Self, SiError> {
        let nodes = grid.nodes;
        let first = grid.first_orbit();
        if points.len() != nodes + 1 - first {
            return Err(refuse(ThimbleRefusal::Grid));
        }
        let beta_c = grid.beta_c;
        let multi = points[0].log_kappa.is_some();
        let mut u = Vec::with_capacity(nodes + 1);
        let mut energy = Vec::with_capacity(nodes + 1);
        let mut action = Vec::with_capacity(nodes + 1);
        let mut log_kappa = Vec::with_capacity(nodes + 1);
        if grid.top() {
            u.push(1.0);
            energy.push(barrier);
            action.push(0.0);
            log_kappa.push(0.0);
        }
        for (offset, point) in points.iter().enumerate() {
            let j = first + offset;
            FamilyPoint::checked(point.beta, point.energy, point.action, point.log_kappa)?;
            let node = grid.u(j);
            let placed = beta_c / point.beta;
            let tolerance = 1.0e3 * f64::EPSILON * node;
            if !matches!(
                (placed - node).abs().partial_cmp(&tolerance),
                Some(Less | Equal)
            ) {
                return Err(refuse(ThimbleRefusal::OffNode { index: j }));
            }
            let value = match (multi, point.log_kappa) {
                (true, Some(value)) => value,
                (false, None) => 0.0,
                _ => return Err(refuse(ThimbleRefusal::MixedFamily)),
            };
            u.push(node);
            energy.push(point.energy);
            action.push(point.action);
            log_kappa.push(value);
        }
        let lobatto = Lobatto::new(&u);
        let energy_u = lobatto.apply(&energy);
        for (x, slope) in u.iter().zip(&energy_u) {
            if slope.partial_cmp(&0.0) != Some(Greater) {
                return Err(refuse(ThimbleRefusal::NotIncreasing { name: "E_u", u: *x }));
            }
        }
        let span = grid.u_max - grid.u_min;
        let hamilton_jacobi =
            hamilton_jacobi(&lobatto, &u, &energy, &action, barrier, beta_c, span)?;
        let mut transverse = vec![0.0; nodes + 1];
        if multi {
            for j in first..=nodes {
                let period = beta_c / u[j];
                let width = 0.5
                    * rgsafemath_core::ln_certified(2.0 * PI * energy_u[j] * u[j] * u[j] / beta_c);
                transverse[j] =
                    log_kappa[j] + action[j] - rgsafemath_core::ln_certified(period) - width;
            }
        }
        let transverse_top = if multi && grid.top() {
            Some(transverse_top(&u, &transverse)?)
        } else {
            None
        };
        let transverse_u = lobatto.apply(&transverse);
        let mut eps = energy.clone();
        let mut phi = vec![0.0; nodes + 1];
        for j in 0..=nodes {
            let period = beta_c / u[j];
            let per_period = transverse_u[j] * (-u[j] * u[j] / beta_c);
            eps[j] -= per_period;
            phi[j] = period * (barrier - eps[j]) + action[j] - transverse[j];
        }
        let transverse_tail = if multi {
            chebyshev_tail(&transverse, "ln F", span)?
        } else {
            Tail::default()
        };
        let curve = Self {
            eps_tail: chebyshev_tail(&eps, "epsilon", span)?,
            phi_tail: chebyshev_tail(&phi, "Phi", span)?,
            energy_tail: chebyshev_tail(&energy, "E", span)?,
            transverse_tail,
            eps: lobatto.jet(eps),
            phi: lobatto.jet(phi),
            energy: lobatto.jet(energy),
            w: lobatto.w,
            u,
            transverse_top,
            hamilton_jacobi,
            grid: *grid,
            barrier,
        };
        for (x, slope) in curve.u.iter().zip(&curve.eps[1]) {
            if slope.partial_cmp(&0.0) != Some(Greater) {
                return Err(refuse(ThimbleRefusal::NotIncreasing {
                    name: "epsilon_u",
                    u: *x,
                }));
            }
        }
        Ok(curve)
    }

    fn sample(&self, x: Complex64) -> Jet<Complex64> {
        let zero = Complex64::new(0.0, 0.0);
        let series = [
            &self.eps[0],
            &self.eps[1],
            &self.eps[2],
            &self.eps[3],
            &self.phi[0],
            &self.phi[1],
            &self.phi[2],
            &self.phi[3],
            &self.energy[0],
            &self.energy[1],
            &self.energy[2],
            &self.energy[3],
        ];
        let mut out = [zero; 12];
        let mut exact = None;
        let mut den = zero;
        for j in 0..self.u.len() {
            let gap = x - self.u[j];
            if gap.re == 0.0 && gap.im == 0.0 {
                exact = Some(j);
                break;
            }
            let t = self.w[j] / gap;
            den += t;
            for (slot, values) in out.iter_mut().zip(series) {
                *slot += t * values[j];
            }
        }
        match exact {
            Some(j) => {
                for (slot, values) in out.iter_mut().zip(series) {
                    *slot = Complex64::new(values[j], 0.0);
                }
            }
            None => {
                for slot in out.iter_mut() {
                    *slot /= den;
                }
            }
        }
        Jet {
            eps: [out[0], out[1], out[2], out[3]],
            phi: [out[4], out[5], out[6], out[7]],
            energy: [out[8], out[9], out[10], out[11]],
        }
    }

    fn real(&self, x: f64) -> Jet<f64> {
        let s = self.sample(Complex64::new(x, 0.0));
        Jet {
            eps: s.eps.map(|v| v.re),
            phi: s.phi.map(|v| v.re),
            energy: s.energy.map(|v| v.re),
        }
    }
}

fn logistic(x: f64) -> f64 {
    if x > 0.0 {
        1.0 / (1.0 + rgsafemath_core::exp_certified(-x))
    } else {
        let e = rgsafemath_core::exp_certified(x);
        e / (1.0 + e)
    }
}

/// `ln |1 + e^z|`.
fn log_abs_one_plus_exp(z: Complex64) -> f64 {
    if z.re > 0.0 {
        z.re + rgsafemath_core::ln_certified(
            (Complex64::new(1.0, 0.0) + rgsafemath_core::exp_certified(-z)).norm(),
        )
    } else {
        rgsafemath_core::ln_certified(
            (Complex64::new(1.0, 0.0) + rgsafemath_core::exp_certified(z)).norm(),
        )
    }
}

/// The upper end `u_max` of the family: the crest, and the mirror model above
/// it, when the grid has its top.
#[derive(Clone, Copy)]
struct Crest {
    eps: f64,
    phi: f64,
    /// `Φ''(ε_c)`.
    curvature: f64,
    log_jacobian: f64,
}

/// Which continuation above the crest.
#[derive(Clone, Copy, PartialEq)]
enum Mirror {
    /// Assumption 2.
    Model,
    /// `Φ''` dropped.
    Harmonic,
    /// `ln J` mirrored evenly.
    EvenJacobian,
}

/// Log-densities and their energy slopes at one `u`.
struct Density {
    /// `ln` of the integrand in `u` below the crest, `ℓ + ln ε_u`.
    log_below: f64,
    /// `dℓ/dε` below the crest.
    slope_below: f64,
    /// `ln` of the mirrored integrand in `u` above the crest.
    log_above: f64,
    /// `dℓ/dx` above the crest at `x = ε_c − ε(u)`.
    slope_above: f64,
    /// Absolute first-order change in `log_below` from the series tails.
    error_below: f64,
    /// Absolute first-order change in `log_above`, with the mirrored crest lift.
    error_above: f64,
    /// `|ℓ|`-sized terms for the roundoff of `exp`.
    scale_below: f64,
    scale_above: f64,
}

struct Problem<'a> {
    curve: &'a Curve,
    beta: f64,
    crest: Crest,
}

impl<'a> Problem<'a> {
    fn new(curve: &'a Curve, beta: f64) -> Self {
        let c = curve.real(curve.grid.u_max);
        let (e1, e2) = (c.eps[1], c.eps[2]);
        let curvature = (c.phi[2] * e1 - c.phi[1] * e2) / (e1 * e1 * e1);
        let crest = Crest {
            eps: c.eps[0],
            phi: c.phi[0],
            curvature,
            log_jacobian: 0.5
                * (rgsafemath_core::ln_certified(c.energy[1]) - rgsafemath_core::ln_certified(e1)),
        };
        Self { curve, beta, crest }
    }

    /// `dℓ/du` and `d²ℓ/du²` below the crest.
    fn derivatives(&self, u: f64) -> (f64, f64) {
        let s = self.curve.real(u);
        let [_, e1, e2, e3] = s.eps;
        let [p0, p1, p2, _] = s.phi;
        let [_, n1, n2, n3] = s.energy;
        let sig = logistic(p0);
        let first = -self.beta * e1 - sig * p1 + 0.5 * n2 / n1 - 0.5 * e2 / e1;
        let second = -self.beta * e2 - sig * (1.0 - sig) * p1 * p1 - sig * p2
            + 0.5 * (n3 / n1 - (n2 / n1) * (n2 / n1))
            - 0.5 * (e3 / e1 - (e2 / e1) * (e2 / e1));
        (first, second)
    }

    /// `ℓ = β(V‡ − ε) − ln(1 + e^Φ) + ln J` below the crest.
    fn log_density(&self, u: f64) -> f64 {
        let s = self.curve.real(u);
        self.beta * (self.curve.barrier - s.eps[0]) - softplus(s.phi[0])
            + 0.5
                * (rgsafemath_core::ln_certified(s.energy[1])
                    - rgsafemath_core::ln_certified(s.eps[1]))
    }

    fn density(&self, u: f64, mirror: Mirror) -> Density {
        let curve = self.curve;
        let s = curve.real(u);
        let [e0, e1, e2, _] = s.eps;
        let [p0, p1, _, _] = s.phi;
        let [_, n1, n2, _] = s.energy;
        let beta = self.beta;
        let barrier = curve.barrier;
        let crest = self.crest;
        let log_j = 0.5 * (rgsafemath_core::ln_certified(n1) - rgsafemath_core::ln_certified(e1));
        let log_j_u = 0.5 * (n2 / n1 - e2 / e1);
        let sig = logistic(p0);
        let lift = beta * (barrier - e0);
        let log_below = lift - softplus(p0) + log_j + rgsafemath_core::ln_certified(e1);
        let slope_below = (-beta * e1 - sig * p1 + log_j_u) / e1;

        let x = crest.eps - e0;
        let curvature = if mirror == Mirror::Harmonic {
            0.0
        } else {
            crest.curvature
        };
        let phi_above = 2.0 * crest.phi - p0 + curvature * x * x;
        let (log_j_above, log_j_above_x) = if mirror == Mirror::EvenJacobian {
            (log_j, -log_j_u / e1)
        } else {
            (2.0 * crest.log_jacobian - log_j, log_j_u / e1)
        };
        let sig_above = logistic(phi_above);
        let lift_above = beta * (barrier - crest.eps - x);
        let log_above =
            lift_above - softplus(phi_above) + log_j_above + rgsafemath_core::ln_certified(e1);
        let slope_above = -beta - sig_above * (p1 / e1 + 2.0 * curvature * x) + log_j_above_x;

        let t = &curve.transverse_tail;
        let period_u = u * u / curve.grid.beta_c;
        let transverse_eps = t.slope * period_u;
        let d_eps = curve.eps_tail.value + transverse_eps;
        let d_phi = curve.phi_tail.value + t.slope * u;
        let d_eps_u = curve.eps_tail.slope;
        let d_energy_u = curve.energy_tail.slope;
        let d_crest_eps = t.slope / curve.grid.beta_c;
        let d_crest_phi = t.slope;
        let error_below = beta * d_eps + sig * d_phi + 0.5 * d_energy_u / n1 + 0.5 * d_eps_u / e1;
        // ε_above = 2 ε_c − ε. The transverse slope is one signed bar, so the
        // lift takes β|2 de_c − de| rather than β(de + de_c). The ε-series
        // tail is independent and is added.
        let error_above = beta * curve.eps_tail.value
            + beta * (2.0 * d_crest_eps - transverse_eps).abs()
            + sig_above
                * (d_phi + 2.0 * d_crest_phi + 2.0 * curvature.abs() * x * (d_eps + d_crest_eps))
            + 0.5 * d_energy_u / n1
            + 1.5 * d_eps_u / e1
            + d_energy_u / curve.energy[1][0]
            + d_eps_u / curve.eps[1][0];
        Density {
            log_below,
            slope_below,
            log_above,
            slope_above,
            error_below,
            error_above,
            scale_below: lift.abs() + softplus(p0) + log_j.abs() + 1.0,
            scale_above: lift_above.abs() + softplus(phi_above) + log_j_above.abs() + 1.0,
        }
    }

    /// `ln |integrand|` and the saturation exponent at complex `u` on a panel
    /// ellipse, or `None` where `Re(E_u ε_u) ≤ 0` or, above the crest,
    /// `Re(E_u/ε_u) ≤ 0`, which could reach a branch point of `J`.
    fn log_modulus(&self, z: Complex64, above: bool, shift: f64) -> Option<(f64, Complex64)> {
        let s = self.curve.sample(z);
        let e0 = s.eps[0];
        let e1 = s.eps[1];
        let n1 = s.energy[1];
        let p0 = s.phi[0];
        let product = n1 * e1;
        if product.re.partial_cmp(&0.0) != Some(Greater) {
            return None;
        }
        let barrier = self.curve.barrier;
        if !above {
            let lift = (self.beta * (barrier - e0)).re;
            let value = lift - shift - log_abs_one_plus_exp(p0)
                + 0.5 * rgsafemath_core::ln_certified(product.norm());
            return Some((value, p0));
        }
        let ratio = n1 / e1;
        if ratio.re.partial_cmp(&0.0) != Some(Greater) {
            return None;
        }
        let crest = self.crest;
        let x = crest.eps - e0;
        let phi_above = 2.0 * crest.phi - p0 + crest.curvature * x * x;
        let lift = (self.beta * (barrier - crest.eps - x)).re;
        let value = lift - shift - log_abs_one_plus_exp(phi_above) + 2.0 * crest.log_jacobian
            - 0.5 * rgsafemath_core::ln_certified(ratio.norm())
            + rgsafemath_core::ln_certified(e1.norm());
        Some((value, phi_above))
    }

    /// Clenshaw–Curtis error on the panel.
    ///
    /// The bound is `(64/15) h exp(M) ρ^{1−n} / (ρ² − 1)`, where `h` is the
    /// panel half-width, `M` is the largest finite sample of the shifted
    /// log-modulus, and `n` is [`DEGREE`]. The minimum is taken over
    /// [`RHOS`]. The returned pair is that bound and the `ρ` that attains it.
    ///
    /// `1 + e^Φ` vanishes only where `Re Φ = 0` and `Im Φ = π (mod 2π)`. Both
    /// parts of `Φ` are harmonic, so if on the whole boundary `Re Φ` kept one
    /// sign or `|Im Φ| < π`, the ellipse would hold no pole. Those conditions,
    /// and the branch conditions on `J`, are tested at the samples only
    /// (assumption 5).
    fn ellipse_estimate(&self, lo: f64, hi: f64, above: bool, shift: f64) -> Option<(f64, f64)> {
        let mid = 0.5 * (lo + hi);
        let half = 0.5 * (hi - lo);
        let mut best: Option<(f64, f64)> = None;
        for rho in RHOS {
            let mut top = f64::NEG_INFINITY;
            let mut analytic = true;
            let mut positive = true;
            let mut negative = true;
            let mut strip = true;
            for k in 0..ELLIPSE_POINTS {
                let angle = 2.0 * PI * k as f64 / ELLIPSE_POINTS as f64;
                let unit = Complex64::new(
                    rgsafemath_core::cos_certified(angle),
                    rgsafemath_core::sin_certified(angle),
                );
                let z = mid + half * 0.5 * (unit * rho + unit.conj() / rho);
                match self.log_modulus(z, above, shift) {
                    Some((value, phi)) if value.is_finite() => {
                        if value > top {
                            top = value;
                        }
                        positive &= phi.re > 0.0;
                        negative &= phi.re < 0.0;
                        strip &= phi.im.abs() < PI;
                    }
                    _ => {
                        analytic = false;
                        break;
                    }
                }
            }
            if !(analytic && (positive || negative || strip)) {
                continue;
            }
            let log_bound = rgsafemath_core::ln_certified(half)
                + rgsafemath_core::ln_certified(64.0_f64 / 15.0)
                + top
                + (1.0 - DEGREE as f64) * rgsafemath_core::ln_certified(rho)
                - rgsafemath_core::ln_certified(rho * rho - 1.0);
            let better = match best {
                Some((current, _)) => log_bound < current,
                None => true,
            };
            if better {
                best = Some((log_bound, rho));
            }
        }
        best.map(|(log_bound, rho)| (rgsafemath_core::exp_certified(log_bound), rho))
    }
}

/// `(−ln(1 − r), ln(1 + r))` for the fraction `r` of the integral, refused
/// unless `0 ≤ r < 1`.
fn log_interval(fraction: f64) -> Result<(f64, f64), SiError> {
    let nonnegative = matches!(fraction.partial_cmp(&0.0), Some(Greater | Equal));
    if !(nonnegative && fraction.partial_cmp(&1.0) == Some(Less)) {
        return Err(refuse(ThimbleRefusal::WiderThanIntegral { fraction }));
    }
    Ok((
        -rgsafemath_core::ln1p_certified(-fraction),
        rgsafemath_core::ln1p_certified(fraction),
    ))
}

/// Whether `slope` is positive at `x − step` and negative at `x + step`, so
/// that a continuous `slope` has a zero within `step` of `x`. NaN is not.
fn sign_change(slope: impl Fn(f64) -> f64, x: f64, step: f64) -> bool {
    slope(x - step).partial_cmp(&0.0) == Some(Greater)
        && slope(x + step).partial_cmp(&0.0) == Some(Less)
}

/// Bracketed Newton on `dℓ/du = 0`, refused unless the sign of `dℓ/du`
/// changes within [`SADDLE_STEP`] of the bracket width around the result.
fn saddle(
    derivatives: impl Fn(f64) -> (f64, f64),
    mut lo: f64,
    mut hi: f64,
) -> Result<f64, SiError> {
    let step = SADDLE_STEP * (hi - lo);
    let mut x = 0.5 * (lo + hi);
    for _ in 0..NEWTON_STEPS {
        let (value, slope) = derivatives(x);
        if value == 0.0 {
            break;
        }
        if value > 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let newton = x - value / slope;
        let next = if newton > lo && newton < hi {
            newton
        } else {
            0.5 * (lo + hi)
        };
        let settled = (next - x).abs() <= 4.0 * f64::EPSILON * x;
        x = next;
        if settled || hi - lo <= 4.0 * f64::EPSILON {
            break;
        }
    }
    if !sign_change(|u| derivatives(u).0, x, step) {
        return Err(refuse(ThimbleRefusal::SaddleUnresolved { u: x }));
    }
    Ok(x)
}

/// Clenshaw–Curtis nodes of every uniform panel on `[lo, hi]`, ascending.
fn panel_nodes(lo: f64, hi: f64) -> Vec<f64> {
    let width = (hi - lo) / PANELS as f64;
    let mut out = Vec::with_capacity(PANELS * DEGREE + 1);
    for panel in 0..PANELS {
        let mid = lo + (panel as f64 + 0.5) * width;
        for i in (1..=DEGREE).rev() {
            out.push(
                mid + 0.5 * width * rgsafemath_core::cos_certified(PI * i as f64 / DEGREE as f64),
            );
        }
    }
    out.push(hi);
    out
}

struct Analysis {
    log_kappa: f64,
    log_kappa_laplace: f64,
    log_kappa_family: f64,
    log_kappa_truncated: f64,
    saddle_energy: f64,
    saddle_period: f64,
    saddle_width: f64,
    quadrature: f64,
    interpolation: f64,
    tail_below: f64,
    tail_above: f64,
    crest_model: f64,
    smallest_rho: f64,
    panels: usize,
    evaluations: u64,
}

fn analyse(curve: &Curve, beta: f64, log_kappa_rpi: f64) -> Result<Analysis, SiError> {
    let problem = Problem::new(curve, beta);
    let top = curve.grid.top();
    let (u_min, u_max) = (curve.grid.u_min, curve.grid.u_max);
    let grid = panel_nodes(u_min, u_max);

    let mut signs: Vec<f64> = grid
        .iter()
        .map(|&u| problem.density(u, Mirror::Model).slope_below)
        .collect();
    let below_count = signs.len();
    if top {
        signs.extend(
            grid.iter()
                .rev()
                .map(|&u| problem.density(u, Mirror::Model).slope_above),
        );
    }
    if signs.iter().any(|value| !value.is_finite()) {
        return Err(refuse(ThimbleRefusal::NonFinite {
            name: "log-density slope",
        }));
    }
    let mut changes = 0usize;
    let mut turn = None;
    for (i, pair) in signs.windows(2).enumerate() {
        if (pair[0] > 0.0) != (pair[1] > 0.0) {
            changes += 1;
            turn = Some(i);
        }
    }
    let turn = match turn {
        Some(i) if changes == 1 && signs[0] > 0.0 => i,
        _ => return Err(refuse(ThimbleRefusal::NotUnimodal { changes })),
    };
    if turn + 1 >= below_count {
        return Err(refuse(ThimbleRefusal::SaddleAboveCrest));
    }

    let u_star = saddle(|u| problem.derivatives(u), grid[turn], grid[turn + 1])?;
    let at = curve.real(u_star);
    let (_, second) = problem.derivatives(u_star);
    let curvature = second / (at.eps[1] * at.eps[1]);
    if curvature.partial_cmp(&0.0) != Some(Less) {
        return Err(refuse(ThimbleRefusal::NotConcave { curvature }));
    }
    let shift = finite(problem.log_density(u_star), "log-density maximum")?;
    let log_kappa_laplace = rgsafemath_core::ln_certified(beta)
        + shift
        + 0.5 * rgsafemath_core::ln_certified(2.0 * PI / -curvature);

    // Panels start uniform and are halved until every side has an analytic
    // ellipse; one that cannot be halved further is refused.
    let width = (u_max - u_min) / PANELS as f64;
    let mut pending: Vec<(f64, f64)> = (0..PANELS)
        .rev()
        .map(|panel| {
            let lo = u_min + panel as f64 * width;
            (lo, lo + width)
        })
        .collect();
    let sides: &[bool] = if top { &[false, true] } else { &[false] };
    let mut accepted: Vec<(f64, f64)> = Vec::new();
    let mut quadrature_estimate = 0.0;
    let mut smallest_rho = f64::INFINITY;
    while let Some((lo, hi)) = pending.pop() {
        let mut found = Vec::with_capacity(sides.len());
        let mut missing = None;
        for &above in sides {
            match problem.ellipse_estimate(lo, hi, above, shift) {
                Some(pair) => found.push(pair),
                None => {
                    missing = Some(above);
                    break;
                }
            }
        }
        match missing {
            None => {
                for (value, rho) in found {
                    quadrature_estimate += value;
                    if rho < smallest_rho {
                        smallest_rho = rho;
                    }
                }
                accepted.push((lo, hi));
            }
            Some(above) => {
                let mid = 0.5 * (lo + hi);
                if !(mid > lo && mid < hi && hi - lo > 1.0e3 * f64::EPSILON * hi) {
                    return Err(refuse(ThimbleRefusal::NoAnalyticEllipse {
                        panel: accepted.len(),
                        above,
                    }));
                }
                pending.push((mid, hi));
                pending.push((lo, mid));
            }
        }
    }

    let mut evaluations = 0u64;
    let mut below = 0.0;
    let mut above = [0.0; 3];
    let mut weighted_error = 0.0;
    let mut rounding = 0.0;
    for &(lo, hi) in &accepted {
        let result = clenshaw_curtis_panel(lo, hi, DEGREE, |u| {
            evaluations += 1;
            let d = problem.density(u, Mirror::Model);
            let value = rgsafemath_core::exp_certified(d.log_below - shift);
            integrand_sample(
                value,
                value * (d.scale_below + shift.abs()) * 4.0 * f64::EPSILON,
            )
        })?;
        below += result.value;
        rounding += result.rounding;
        let error = clenshaw_curtis_panel(lo, hi, DEGREE, |u| {
            let d = problem.density(u, Mirror::Model);
            let value = rgsafemath_core::exp_certified(d.log_below - shift) * d.error_below;
            integrand_sample(value, 0.0)
        })?;
        weighted_error += error.value;
        if !top {
            continue;
        }
        for (slot, mirror) in
            above
                .iter_mut()
                .zip([Mirror::Model, Mirror::Harmonic, Mirror::EvenJacobian])
        {
            let result = clenshaw_curtis_panel(lo, hi, DEGREE, |u| {
                evaluations += 1;
                let d = problem.density(u, mirror);
                let value = rgsafemath_core::exp_certified(d.log_above - shift);
                integrand_sample(
                    value,
                    value * (d.scale_above + shift.abs()) * 4.0 * f64::EPSILON,
                )
            })?;
            *slot += result.value;
            if mirror == Mirror::Model {
                rounding += result.rounding;
            }
        }
        let error = clenshaw_curtis_panel(lo, hi, DEGREE, |u| {
            let d = problem.density(u, Mirror::Model);
            let value = rgsafemath_core::exp_certified(d.log_above - shift) * d.error_above;
            integrand_sample(value, 0.0)
        })?;
        weighted_error += error.value;
    }

    let deepest = problem.density(u_min, Mirror::Model);
    if deepest.slope_below.partial_cmp(&0.0) != Some(Greater) {
        return Err(refuse(ThimbleRefusal::OpenTail { above: false }));
    }
    let deepest_eps_u = curve.real(u_min).eps[1];
    let tail_below = rgsafemath_core::exp_certified(
        deepest.log_below - rgsafemath_core::ln_certified(deepest_eps_u) - shift,
    ) / deepest.slope_below;
    let tail_above = if top {
        if deepest.slope_above.partial_cmp(&0.0) != Some(Less) {
            return Err(refuse(ThimbleRefusal::OpenTail { above: true }));
        }
        rgsafemath_core::exp_certified(
            deepest.log_above - rgsafemath_core::ln_certified(deepest_eps_u) - shift,
        ) / -deepest.slope_above
    } else {
        let upper = problem.density(u_max, Mirror::Model);
        if upper.slope_below.partial_cmp(&0.0) != Some(Less) {
            return Err(refuse(ThimbleRefusal::OpenTail { above: true }));
        }
        let upper_eps_u = curve.real(u_max).eps[1];
        rgsafemath_core::exp_certified(
            upper.log_below - rgsafemath_core::ln_certified(upper_eps_u) - shift,
        ) / -upper.slope_below
    };

    let core = below + above[0];
    let integral = positive_integral(core + 0.5 * (tail_below + tail_above))?;
    let log_kappa =
        rgsafemath_core::ln_certified(beta) + shift + rgsafemath_core::ln_certified(integral);

    let beta_c = curve.grid.beta_c;
    let u_beta = beta_c / beta;
    let b = curve.real(u_beta);
    let slope_beta = b.energy[1] * u_beta * u_beta / beta_c;
    let log_kappa_family = rgsafemath_core::ln_certified(beta) + beta * (curve.barrier - b.eps[0])
        - b.phi[0]
        + 0.5 * rgsafemath_core::ln_certified(2.0 * PI * slope_beta);
    let z = (curve.barrier - b.energy[0]) / slope_beta.sqrt();
    let log_kappa_truncated =
        log_kappa_rpi + rgsafemath_core::ln_certified(rgsafemath_core::normal_cdf_certified(z));

    Ok(Analysis {
        log_kappa,
        log_kappa_laplace,
        log_kappa_family,
        log_kappa_truncated,
        saddle_energy: at.eps[0],
        saddle_period: -at.phi[1] / at.eps[1],
        saddle_width: 1.0 / (-curvature).sqrt(),
        quadrature: (quadrature_estimate + rounding) / integral,
        interpolation: weighted_error / core,
        tail_below: 0.5 * tail_below / integral,
        tail_above: 0.5 * tail_above / integral,
        crest_model: ((above[1] - above[0]).abs() + (above[2] - above[0]).abs()) / integral,
        smallest_rho,
        panels: accepted.len(),
        evaluations,
    })
}

/// The same rate on every other node. Its gap to the full family is summed
/// into both bars. A refused half family, or half grid, refuses the rate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HalfFamily {
    /// `|log_kappa − log_kappa_half|`.
    Gap(f64),
    /// The node count is odd, so there is no half family.
    OddNodes,
}

#[derive(Clone, Debug)]
pub struct ThimbleRate {
    /// `ln(β ∫ e^ℓ dε)`: the real-line Kemble integral, on its own
    /// normalization.
    pub log_kappa: f64,
    /// Laplace value of the same integral at its own maximum, where
    /// `logistic(Φ) β' = β` up to the slope of `ln J`.
    pub log_kappa_laplace: f64,
    /// The canonical instanton at `β`, as passed in.
    pub log_kappa_rpi: f64,
    /// The interpolated family's own `ln κ(β)`. Its gap to `log_kappa_rpi`
    /// tests the family against the canonical solve.
    pub log_kappa_family: f64,
    /// McConnell–Kästner: the instanton times the Gaussian mass below the top.
    pub log_kappa_truncated: f64,
    /// Maximum `ε*` of the log-density, its period `−dΦ/dε` and Laplace width.
    pub saddle_energy: f64,
    pub saddle_period: f64,
    pub saddle_width: f64,
    /// The error interval `[log_kappa − bar_below, log_kappa + bar_above]`
    /// of the module documentation. Both sides hold the log image of the
    /// integral-relative terms plus the interpolation shift. An even node
    /// count also adds the half-family gap.
    pub bar_below: f64,
    pub bar_above: f64,
    /// Quadrature estimate as a fraction of the integral (assumption 5).
    pub quadrature: f64,
    /// Interpolation estimate as a shift of `ln κ` (assumption 4).
    pub interpolation: f64,
    /// Half-widths of the conditional tail intervals as fractions of the
    /// integral (assumptions 1 and 3).
    pub tail_below: f64,
    pub tail_above: f64,
    /// Spread of the crest models as a fraction of the integral
    /// (assumption 2); zero without the top.
    pub crest_model: f64,
    /// `|log_kappa − log_kappa_half|` on an even node count, already added
    /// to both bars. [`HalfFamily::OddNodes`] when the count is odd.
    pub half_family: HalfFamily,
    /// Smallest Bernstein `ρ` any panel needed, and the panel count after
    /// halving.
    pub smallest_rho: f64,
    pub panels: usize,
    /// `V‡ − ε_c`: the crest's shift by the transverse factor, when the grid
    /// has its top.
    pub adiabatic_shift: Option<f64>,
    /// `ln F` of the orbits alone, extrapolated to the top, where it is zero,
    /// and its bar; refused when beyond the bar. Only for a multidimensional
    /// family with its top.
    pub transverse_top: Option<f64>,
    pub transverse_top_bar: Option<f64>,
    /// Largest Hamilton–Jacobi residual on the nodes as a fraction of its
    /// bar; above one the family is refused.
    pub hamilton_jacobi: f64,
    pub integrand_evaluations: u64,
}

/// A bar equal to [`crate::hill::LN_KAPPA_CERTIFICATION_BAR`] is certified.
/// A wider bar is [`ThimbleRefusal::Uncertified`].
fn certify_summed_bars(below: f64, above: f64) -> Result<(), SiError> {
    let limit = crate::hill::LN_KAPPA_CERTIFICATION_BAR;
    if below > limit || above > limit {
        return Err(refuse(ThimbleRefusal::Uncertified {
            below,
            above,
            limit,
        }));
    }
    Ok(())
}

/// Thimble rate at `beta` from the orbits at [`FamilyGrid::periods`].
///
/// `log_kappa_rpi` is the canonical instanton at `beta`. It enters only the
/// truncated rate and is reported beside the thimble. Both bars include the
/// half-family gap on an even node count, and both have to be at most
/// [`crate::hill::LN_KAPPA_CERTIFICATION_BAR`]. A wider bar is
/// [`ThimbleRefusal::Uncertified`].
pub fn thimble_rate(
    barrier: f64,
    grid: &FamilyGrid,
    points: &[FamilyPoint],
    beta: f64,
    log_kappa_rpi: f64,
) -> Result<ThimbleRate, SiError> {
    finite(barrier, "barrier")?;
    finite(beta, "beta")?;
    finite(log_kappa_rpi, "canonical ln kappa")?;
    let grid = FamilyGrid::new(grid.beta_c, grid.u_min, grid.u_max, grid.nodes)?;
    let low = grid.beta_c / grid.u_max;
    let high = grid.beta_c / grid.u_min;
    if !(beta > low && beta < high) {
        return Err(refuse(ThimbleRefusal::OutsideFamily { beta, low, high }));
    }
    let curve = Curve::new(barrier, &grid, points)?;
    let main = analyse(&curve, beta, log_kappa_rpi)?;
    let half_points: Vec<FamilyPoint> = points
        .iter()
        .skip(grid.first_orbit())
        .step_by(2)
        .copied()
        .collect();
    let half_family = match grid.half() {
        Some(half) => {
            let curve = Curve::new(barrier, &half?, &half_points)?;
            let check = analyse(&curve, beta, log_kappa_rpi)?;
            HalfFamily::Gap((main.log_kappa - check.log_kappa).abs())
        }
        None => HalfFamily::OddNodes,
    };
    let half_gap = match half_family {
        HalfFamily::Gap(gap) => finite(gap, "half-family gap")?,
        HalfFamily::OddNodes => 0.0,
    };
    let (log_below, log_above) =
        log_interval(main.quadrature + main.tail_below + main.tail_above + main.crest_model)?;
    let adiabatic_shift = if grid.top() {
        Some(barrier - curve.eps[0][0])
    } else {
        None
    };
    let rate = ThimbleRate {
        log_kappa: main.log_kappa,
        log_kappa_laplace: main.log_kappa_laplace,
        log_kappa_rpi,
        log_kappa_family: main.log_kappa_family,
        log_kappa_truncated: main.log_kappa_truncated,
        saddle_energy: main.saddle_energy,
        saddle_period: main.saddle_period,
        saddle_width: main.saddle_width,
        bar_below: log_below + main.interpolation + half_gap,
        bar_above: log_above + main.interpolation + half_gap,
        quadrature: main.quadrature,
        interpolation: main.interpolation,
        tail_below: main.tail_below,
        tail_above: main.tail_above,
        crest_model: main.crest_model,
        half_family,
        smallest_rho: main.smallest_rho,
        panels: main.panels,
        adiabatic_shift,
        transverse_top: curve.transverse_top.map(|(value, _)| value),
        transverse_top_bar: curve.transverse_top.map(|(_, bar)| bar),
        hamilton_jacobi: curve.hamilton_jacobi,
        integrand_evaluations: main.evaluations,
    };
    for (name, value) in [
        ("thimble ln kappa", rate.log_kappa),
        ("Laplace ln kappa", rate.log_kappa_laplace),
        ("family ln kappa", rate.log_kappa_family),
        ("truncated ln kappa", rate.log_kappa_truncated),
        ("saddle energy", rate.saddle_energy),
        ("saddle period", rate.saddle_period),
        ("saddle width", rate.saddle_width),
        ("bar below", rate.bar_below),
        ("bar above", rate.bar_above),
        ("quadrature fraction", rate.quadrature),
        ("interpolation estimate", rate.interpolation),
        ("tail below", rate.tail_below),
        ("tail above", rate.tail_above),
        ("crest model", rate.crest_model),
        ("Hamilton-Jacobi fraction", rate.hamilton_jacobi),
        ("smallest rho", rate.smallest_rho),
    ] {
        finite(value, name)?;
    }
    if let Some(shift) = rate.adiabatic_shift {
        finite(shift, "adiabatic shift")?;
    }
    if let Some(value) = rate.transverse_top {
        finite(value, "transverse top")?;
    }
    if let Some(value) = rate.transverse_top_bar {
        finite(value, "transverse top bar")?;
    }
    certify_summed_bars(rate.bar_below, rate.bar_above)?;
    Ok(rate)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_summed_bar_equal_to_the_certification_limit_is_certified() {
        let limit = crate::hill::LN_KAPPA_CERTIFICATION_BAR;
        assert!(certify_summed_bars(limit, limit).is_ok());
        assert!(certify_summed_bars(limit, 0.0).is_ok());
        assert!(certify_summed_bars(0.0, limit).is_ok());
        let wider = f64::from_bits(limit.to_bits() + 1);
        let refusal = |below: f64, above: f64| match certify_summed_bars(below, above) {
            Err(SiError::Thimble(ThimbleRefusal::Uncertified {
                below,
                above,
                limit: got,
            })) => (below, above, got),
            other => panic!("{other:?}"),
        };
        assert_eq!(refusal(wider, limit), (wider, limit, limit));
        assert_eq!(refusal(limit, wider), (limit, wider, limit));
    }

    #[test]
    fn the_log_interval_is_the_exact_log_image() {
        assert_eq!(
            log_interval(0.25).ok(),
            Some((-(0.75_f64).ln(), 1.25_f64.ln()))
        );
        assert_eq!(log_interval(0.0).ok(), Some((0.0, 0.0)));
    }

    #[test]
    fn a_period_names_non_finite_or_not_positive() {
        let non_finite = ThimbleRefusal::NonFinite {
            name: "family period",
        };
        let not_positive = ThimbleRefusal::NotPositive {
            name: "family period",
        };
        let cases = [
            (f64::NAN, non_finite),
            (f64::INFINITY, non_finite),
            (f64::NEG_INFINITY, non_finite),
            (0.0, not_positive),
            (-1.0, not_positive),
        ];
        for (period, want) in cases {
            match FamilyPoint::one_dimensional(period, 0.0, 0.0) {
                Err(SiError::Thimble(got)) => assert_eq!(got, want, "{period}"),
                other => panic!("{period}: {other:?}"),
            }
        }
    }

    #[test]
    fn a_nan_integrand_is_thimble_non_finite() {
        let panel = clenshaw_curtis_panel(0.2, 0.4, 4, |_| integrand_sample(f64::NAN, 0.0));
        let error = match panel {
            Err(error) => SiError::from(error),
            Ok(_) => panic!("a NaN sample was integrated"),
        };
        assert!(matches!(
            error,
            SiError::Thimble(ThimbleRefusal::NonFinite {
                name: "thimble integrand"
            })
        ));
    }

    #[test]
    fn a_sign_change_needs_a_falling_root_within_the_step() {
        let slope = |u: f64| 0.3 - u;
        let step = 1e-6;
        let found = [
            sign_change(slope, 0.3, step),
            sign_change(slope, 0.3 + 2.0 * step, step),
            sign_change(slope, 0.3 - 2.0 * step, step),
            sign_change(|u: f64| u - 0.3, 0.3, step),
            sign_change(|_| f64::NAN, 0.3, step),
            sign_change(|u: f64| if u < 0.3 { f64::NAN } else { 0.3 - u }, 0.3, step),
            sign_change(|u: f64| if u > 0.3 { f64::NAN } else { 0.3 - u }, 0.3, step),
            sign_change(slope, f64::NAN, step),
        ];
        assert_eq!(
            found,
            [true, false, false, false, false, false, false, false]
        );
    }

    #[test]
    fn the_saddle_needs_a_root_in_its_bracket() {
        let root = |u: f64| (0.3 - u * u, -2.0 * u);
        let found = saddle(root, 0.1, 0.9).ok();
        assert_eq!(
            found.map(|u| (u - 0.3_f64.sqrt()).abs() < 1e-12),
            Some(true)
        );
        let unresolved = |result: Result<f64, SiError>| match result {
            Err(SiError::Thimble(ThimbleRefusal::SaddleUnresolved { u })) => u,
            other => panic!("{other:?}"),
        };
        assert_eq!(
            unresolved(saddle(|u: f64| (1.0 - u, -1.0), 0.1, 0.9)),
            0.8999999999999992
        );
        assert_eq!(unresolved(saddle(|u: f64| (u - 0.5, 1.0), 0.1, 0.9)), 0.5);
        assert_eq!(
            unresolved(saddle(|_| (f64::NAN, f64::NAN), 0.1, 0.9)),
            0.10000000000000037
        );
    }

    #[test]
    fn a_straight_transverse_factor_is_its_rounding_term() {
        let nodes = 16usize;
        let u_min = 0.25;
        let u: Vec<f64> = (0..=nodes)
            .map(|j| u_min + (1.0 - u_min) * 0.5 * (1.0 + (PI * j as f64 / nodes as f64).cos()))
            .collect();
        let transverse: Vec<f64> = u.iter().map(|node| 0.5 * (1.0 - node)).collect();
        let (value, bar) = transverse_top(&u, &transverse).expect("straight ln F");
        let rounding = TRANSVERSE_TOP_ROUNDING * f64::EPSILON * 0.375;
        assert!(value.abs() <= bar, "{value} {bar}");
        assert!(
            bar >= rounding && bar < rounding + 1e-14,
            "{bar} {rounding}"
        );
    }

    /// `Σ_k c_k T_k` on the Lobatto nodes `cos(πj/n)`, whose interpolant has
    /// the coefficients `c_k` exactly.
    fn chebyshev_series(c: &[f64]) -> Vec<f64> {
        let n = c.len() - 1;
        (0..=n)
            .map(|j| {
                let theta = PI * j as f64 / n as f64;
                (0..=n).map(|k| c[k] * (k as f64 * theta).cos()).sum()
            })
            .collect()
    }

    #[test]
    fn the_chebyshev_tail_is_its_documented_coefficient_sum() {
        let c = [0.3, 1.0, -0.5, 0.1, 0.02];
        let span = 0.5;
        let tail = chebyshev_tail(&chebyshev_series(&c), "test", span).expect("resolved");
        let lower = 1.0 + 0.5;
        let upper = 0.1 + 0.02;
        let upper_slope = 9.0 * 0.1 + 16.0 * 0.02;
        let decay = upper / lower;
        let value = 2.0 * upper * decay + 0.02;
        let slope = 2.0 * (2.0 * upper_slope * decay + 16.0 * 0.02) / span;
        assert!((tail.value - value).abs() < 1e-14, "{} {value}", tail.value);
        assert!((tail.slope - slope).abs() < 1e-13, "{} {slope}", tail.slope);

        let flat = chebyshev_tail(&[2.5; 5], "flat", span).expect("constant");
        assert_eq!((flat.value, flat.slope), (0.0, 0.0));

        let rising = [0.0, 0.1, 0.2, 1.0, 0.5];
        match chebyshev_tail(&chebyshev_series(&rising), "rising", span) {
            Err(SiError::Thimble(ThimbleRefusal::Unresolved { series, ratio })) => {
                assert_eq!(series, "rising");
                assert!((ratio - 1.5 / 1.8).abs() < 1e-14, "{ratio}");
            }
            other => panic!("unresolved series admitted: {other:?}"),
        }
    }

    #[test]
    fn the_hamilton_jacobi_bar_is_its_documented_tail_and_rounding() {
        // S = −3(1 − u)² and E = 1 − u²(1 − u)/2 satisfy S_u = −(β_c/u²)(E − 1)
        // at β_c = 12. S is a quadratic, so rounding dominates the bar.
        let (beta_c, barrier, span) = (12.0, 1.0, 0.5);
        let grid = FamilyGrid::new(beta_c, 0.5, 1.0, 8).expect("grid");
        let u: Vec<f64> = (0..=8).map(|j| grid.u(j)).collect();
        let lobatto = Lobatto::new(&u);
        let action: Vec<f64> = u.iter().map(|x| -3.0 * (1.0 - x) * (1.0 - x)).collect();
        let energy: Vec<f64> = u.iter().map(|x| 1.0 - 0.5 * x * x * (1.0 - x)).collect();
        let tail = chebyshev_tail(&action, "S", span).expect("resolved");
        let j = 4;
        let period_u = beta_c / (u[j] * u[j]);
        let mut size = period_u * (energy[j].abs() + barrier);
        for (d, s) in lobatto.d[j * u.len()..(j + 1) * u.len()]
            .iter()
            .zip(&action)
        {
            size += (d * s).abs();
        }
        let bar = 2.0 * tail.slope + 1e3 * f64::EPSILON * size;
        assert!(
            1e3 * f64::EPSILON * size > 1e3 * tail.slope,
            "{size} {tail:?}"
        );
        let check =
            |energy: &[f64]| hamilton_jacobi(&lobatto, &u, energy, &action, barrier, beta_c, span);
        let clean = check(&energy).expect("consistent");
        assert!((0.0..0.1).contains(&clean), "{clean}");
        for (multiple, refused) in [(0.5, false), (2.0, true)] {
            let mut shifted = energy.clone();
            shifted[j] += multiple * bar / period_u;
            match (check(&shifted), refused) {
                (Ok(worst), false) => assert!((worst - multiple).abs() < 0.1, "{worst}"),
                (
                    Err(SiError::Thimble(ThimbleRefusal::HamiltonJacobi {
                        u: at,
                        residual,
                        bar: stated,
                    })),
                    true,
                ) => {
                    assert_eq!(at, u[j]);
                    assert!((stated / bar - 1.0).abs() < 1e-12, "{stated} {bar}");
                    assert!((residual / bar - multiple).abs() < 0.1, "{residual} {bar}");
                }
                (other, _) => panic!("{multiple}: {other:?}"),
            }
        }
    }

    #[test]
    fn the_saturation_helpers_are_their_formulas_on_both_branches() {
        for x in [-30.0, -2.5, -0.1, 0.0, 0.1, 2.5, 30.0] {
            let direct = (1.0 + f64::exp(x)).ln();
            assert!(
                (softplus(x) - direct).abs() <= 1e-15 * (1.0 + direct),
                "{x}"
            );
            let direct = 1.0 / (1.0 + f64::exp(-x));
            assert!((logistic(x) - direct).abs() <= 1e-15, "{x}");
        }
        for (re, im) in [
            (-3.0, 0.7),
            (-0.2, 2.9),
            (0.4, -1.3),
            (3.0, 2.0),
            (25.0, 0.5),
        ] {
            let z = Complex64::new(re, im);
            let direct = (Complex64::new(1.0, 0.0) + z.exp()).norm().ln();
            let value = log_abs_one_plus_exp(z);
            assert!(
                (value - direct).abs() <= 1e-13 * (1.0 + direct.abs()),
                "{z} {value} {direct}"
            );
        }
    }

    /// The closed-form family `E = ε = u²`, `Φ = 24(1 − u)` at `β_c = 12`,
    /// whose interpolant is exact.
    fn closed_form_curve() -> Curve {
        let grid = FamilyGrid::new(12.0, 0.25, 1.0, 16).expect("grid");
        let points: Vec<FamilyPoint> = grid
            .periods()
            .expect("periods")
            .into_iter()
            .map(|beta| {
                let u = 12.0 / beta;
                let action = 24.0 * (1.0 - u) - beta * (1.0 - u * u);
                FamilyPoint::one_dimensional(beta, u * u, action).expect("point")
            })
            .collect();
        Curve::new(1.0, &grid, &points).expect("curve")
    }

    #[test]
    fn a_finite_integral_that_is_not_positive_is_not_non_finite() {
        let zero = positive_integral(0.0);
        assert!(matches!(
            zero,
            Err(SiError::Thimble(ThimbleRefusal::NotPositive {
                name: "thimble integral"
            }))
        ));
        assert_eq!(
            zero.unwrap_err().to_string(),
            "thimble_refusal:not_positive:thimble integral"
        );
        let negative = positive_integral(-1.0);
        assert!(matches!(
            negative,
            Err(SiError::Thimble(ThimbleRefusal::NotPositive {
                name: "thimble integral"
            }))
        ));
        let nan = positive_integral(f64::NAN);
        assert!(matches!(
            nan,
            Err(SiError::Thimble(ThimbleRefusal::NonFinite {
                name: "thimble integral"
            }))
        ));
        assert_eq!(
            nan.unwrap_err().to_string(),
            "thimble_refusal:non_finite:thimble integral"
        );
        let infinite = positive_integral(f64::INFINITY);
        assert!(matches!(
            infinite,
            Err(SiError::Thimble(ThimbleRefusal::NonFinite {
                name: "thimble integral"
            }))
        ));
        let negative_infinite = positive_integral(f64::NEG_INFINITY);
        assert!(matches!(
            negative_infinite,
            Err(SiError::Thimble(ThimbleRefusal::NonFinite {
                name: "thimble integral"
            }))
        ));
        assert_eq!(positive_integral(1.0).expect("positive"), 1.0);
    }

    #[test]
    fn the_above_crest_lift_charges_the_mirrored_crest_twice() {
        let mut curve = closed_form_curve();
        curve.eps_tail = Tail::default();
        curve.phi_tail = Tail::default();
        curve.energy_tail = Tail::default();
        curve.transverse_tail.slope = 1.0e-4;
        let beta = 14.4;
        let u = 0.25;
        let problem = Problem::new(&curve, beta);
        let density = problem.density(u, Mirror::Model);
        let beta_c = curve.grid.beta_c;
        let de = 1.0e-4 * u * u / beta_c;
        let de_c = 1.0e-4 / beta_c;
        let short = beta * (de + de_c);
        let full = beta * (2.0 * de_c - de);
        assert_eq!(short, 1.275e-4);
        assert_eq!(full, 2.325e-4);
        let sample = curve.real(u);
        let crest = problem.crest;
        let x = crest.eps - sample.eps[0];
        let phi_above = 2.0 * crest.phi - sample.phi[0] + crest.curvature * x * x;
        let mirror = logistic(phi_above)
            * (1.0e-4 * u + 2.0 * 1.0e-4 + 2.0 * crest.curvature.abs() * x * (de + de_c));
        assert_eq!(density.error_above, full + mirror);
    }

    #[test]
    fn a_negative_transverse_slope_keeps_the_absolute_lift() {
        let mut curve = closed_form_curve();
        curve.eps_tail = Tail::default();
        curve.phi_tail = Tail::default();
        curve.energy_tail = Tail::default();
        let slope = -1.0e-4;
        curve.transverse_tail.slope = slope;
        let beta = 14.4;
        let u = 0.25;
        let problem = Problem::new(&curve, beta);
        let density = problem.density(u, Mirror::Model);
        let beta_c = curve.grid.beta_c;
        let de = slope * u * u / beta_c;
        let de_c = slope / beta_c;
        let full = beta * (2.0 * de_c - de).abs();
        assert_eq!(full, 2.325e-4);
        let sample = curve.real(u);
        let crest = problem.crest;
        let x = crest.eps - sample.eps[0];
        let phi_above = 2.0 * crest.phi - sample.phi[0] + crest.curvature * x * x;
        let mirror = logistic(phi_above)
            * (slope * u + 2.0 * slope + 2.0 * crest.curvature.abs() * x * (de + de_c));
        assert_eq!(density.error_above, full + mirror);
    }

    #[test]
    fn the_log_modulus_is_the_integrand_below_and_above_the_crest() {
        let curve = closed_form_curve();
        let beta = 14.4;
        let problem = Problem::new(&curve, beta);
        // At u = 1: ε_c = 1, Φ_c = 0, Φ'' = (Φ_uu ε_u − Φ_u ε_uu)/ε_u³ = 6, J = 1.
        let crest = problem.crest;
        assert!((crest.eps - 1.0).abs() < 1e-12 && crest.phi.abs() < 1e-12);
        assert!((crest.curvature - 6.0).abs() < 1e-9 && crest.log_jacobian.abs() < 1e-12);
        let one = Complex64::new(1.0, 0.0);
        let shift = 0.3;
        for (re, im) in [(0.5, 0.1), (0.8, -0.2), (0.95, 0.05), (0.3, 0.15)] {
            let z = Complex64::new(re, im);
            let phi = 24.0 * (one - z);
            let below = (beta * (one - z * z)).re - shift - (one + phi.exp()).norm().ln()
                + 0.5 * (4.0 * z * z).norm().ln();
            let (value, at) = problem.log_modulus(z, false, shift).expect("analytic");
            assert!(
                (value - below).abs() < 1e-10 && (at - phi).norm() < 1e-10,
                "{z}"
            );
            let x = one - z * z;
            let mirrored = -phi + 6.0 * x * x;
            let above = (beta * (-x)).re - shift - (one + mirrored.exp()).norm().ln()
                + (2.0 * z).norm().ln();
            let (value, at) = problem.log_modulus(z, true, shift).expect("analytic");
            assert!(
                (value - above).abs() < 1e-9 && (at - mirrored).norm() < 1e-9,
                "{z}"
            );
        }
        for above in [false, true] {
            assert!(problem
                .log_modulus(Complex64::new(0.3, 0.4), above, shift)
                .is_none());
        }
    }

    #[test]
    fn the_log_modulus_carries_the_transverse_jacobian() {
        // ln F = c u²(1 − u) vanishes at the top; ε = E − F_u (−u²/β_c) then
        // differs from E, so ε_u ≠ E_u and the crest Jacobian is not one.
        let c = 0.5;
        let grid = FamilyGrid::new(12.0, 0.25, 1.0, 16).expect("grid");
        let points: Vec<FamilyPoint> = grid
            .periods()
            .expect("periods")
            .into_iter()
            .map(|beta| {
                let u = 12.0 / beta;
                let action = 24.0 * (1.0 - u) - beta * (1.0 - u * u);
                let transverse = c * u * u * (1.0 - u);
                let width = 0.5 * (2.0 * PI * 2.0 * u * u * u / 12.0).ln();
                let log_kappa = transverse - action + beta.ln() + width;
                FamilyPoint::with_log_kappa(beta, u * u, action, log_kappa).expect("point")
            })
            .collect();
        let curve = Curve::new(1.0, &grid, &points).expect("curve");
        let beta = 14.4;
        let problem = Problem::new(&curve, beta);
        let one = Complex64::new(1.0, 0.0);
        let eps = |z: Complex64| z * z + c * (2.0 * z - 3.0 * z * z) * z * z / 12.0;
        let eps_u = |z: Complex64| 2.0 * z + c * (0.5 * z * z - z * z * z);
        let phi = |z: Complex64| {
            (12.0 / z) * (one - eps(z)) + 24.0 * (one - z)
                - (12.0 / z) * (one - z * z)
                - c * z * z * (one - z)
        };
        let crest = problem.crest;
        let log_jacobian = 0.5 * (2.0_f64.ln() - (2.0 - 0.5 * c).ln());
        assert!((crest.eps - (1.0 - c / 12.0)).abs() < 1e-9, "{}", crest.eps);
        assert!((crest.phi - c).abs() < 1e-9, "{}", crest.phi);
        assert!((crest.log_jacobian - log_jacobian).abs() < 1e-9);
        let shift = 0.3;
        for (re, im) in [(0.5, 0.05), (0.8, -0.05), (0.95, 0.02)] {
            let z = Complex64::new(re, im);
            let (e0, e1, n1) = (eps(z), eps_u(z), 2.0 * z);
            let below = (beta * (one - e0)).re - shift - (one + phi(z).exp()).norm().ln()
                + 0.5 * (n1 * e1).norm().ln();
            let (value, _) = problem.log_modulus(z, false, shift).expect("analytic");
            assert!((value - below).abs() < 1e-6, "{z} {value} {below}");
            let x = crest.eps - e0;
            let mirrored = 2.0 * crest.phi - phi(z) + crest.curvature * x * x;
            let above =
                (beta * (1.0 - crest.eps - x)).re - shift - (one + mirrored.exp()).norm().ln()
                    + 2.0 * log_jacobian
                    - 0.5 * (n1 / e1).norm().ln()
                    + e1.norm().ln();
            let (value, at) = problem.log_modulus(z, true, shift).expect("analytic");
            assert!((value - above).abs() < 1e-6, "{z} {value} {above}");
            assert!((at - mirrored).norm() < 1e-6, "{z}");
        }
    }

    #[test]
    fn a_density_rising_through_the_crest_is_refused() {
        // Φ = 24(1 − u), so dℓ/du at the crest is 12 − 2β: rising for β < 6.
        // β = 5.998 puts the sign change between the first two mirrored
        // samples, just above the crest.
        let curve = closed_form_curve();
        for beta in [5.0, 5.998] {
            assert!(matches!(
                analyse(&curve, beta, 0.0),
                Err(SiError::Thimble(ThimbleRefusal::SaddleAboveCrest))
            ));
        }
        assert!(analyse(&curve, 14.4, 0.0).is_ok());
    }

    #[test]
    fn a_non_finite_modulus_is_not_an_analytic_sample() {
        let curve = closed_form_curve();
        let problem = Problem::new(&curve, f64::INFINITY);
        assert!(problem
            .log_modulus(Complex64::new(0.5, 0.01), false, 0.0)
            .is_some());
        for above in [false, true] {
            assert_eq!(problem.ellipse_estimate(0.5, 0.55, above, 0.0), None);
        }
    }

    #[test]
    fn the_ellipse_estimate_is_its_documented_bound() {
        let curve = closed_form_curve();
        let problem = Problem::new(&curve, 14.4);
        let shift = 0.3;
        let reference = |lo: f64, hi: f64, above: bool| -> Option<(f64, f64)> {
            let (mid, half) = (0.5 * (lo + hi), 0.5 * (hi - lo));
            let mut best: Option<(f64, f64)> = None;
            for rho in RHOS {
                let samples: Option<Vec<(f64, Complex64)>> = (0..ELLIPSE_POINTS)
                    .map(|k| {
                        let angle = 2.0 * PI * k as f64 / ELLIPSE_POINTS as f64;
                        let unit = Complex64::new(angle.cos(), angle.sin());
                        let z = mid + half * 0.5 * (unit * rho + unit.conj() / rho);
                        problem
                            .log_modulus(z, above, shift)
                            .filter(|(value, _)| value.is_finite())
                    })
                    .collect();
                let Some(samples) = samples else {
                    continue;
                };
                let pole_free = samples.iter().all(|(_, phi)| phi.re > 0.0)
                    || samples.iter().all(|(_, phi)| phi.re < 0.0)
                    || samples.iter().all(|(_, phi)| phi.im.abs() < PI);
                if !pole_free {
                    continue;
                }
                let mut top = f64::NEG_INFINITY;
                for (value, _) in &samples {
                    if *value > top {
                        top = *value;
                    }
                }
                let bound = 64.0 / 15.0 * half * top.exp() * rho.powi(1 - DEGREE as i32)
                    / (rho * rho - 1.0);
                if best.is_none_or(|(current, _)| bound < current) {
                    best = Some((bound, rho));
                }
            }
            best
        };
        for (lo, hi, above) in [
            (0.5, 0.55, false),
            (0.9, 0.95, true),
            (0.25, 0.3, false),
            (1.5, 1.6, false),
        ] {
            let got = problem.ellipse_estimate(lo, hi, above, shift);
            let want = reference(lo, hi, above);
            match (got, want) {
                (Some((value, rho)), Some((expected, rho_expected))) => {
                    assert_eq!(rho, rho_expected, "{lo} {hi} {above}");
                    assert!((value / expected - 1.0).abs() < 1e-12, "{value} {expected}");
                }
                other => panic!("{lo} {hi} {above}: {other:?}"),
            }
        }
    }

    #[test]
    fn the_saddle_converges_by_newton_and_checks_a_narrow_window() {
        // u(0.3 − u²) falls through zero at √0.3.
        let calls = std::cell::Cell::new(0);
        let cubic = |u: f64| {
            calls.set(calls.get() + 1);
            (u * (0.3 - u * u), 0.3 - 3.0 * u * u)
        };
        let root = saddle(cubic, 0.1, 0.9).expect("root");
        assert!(
            (root - 0.3_f64.sqrt()).abs() <= 2.0 * f64::EPSILON,
            "{root}"
        );
        assert!(calls.get() <= 16, "{} calls", calls.get());
        calls.set(0);
        let root = saddle(cubic, 0.2, 1.4).expect("root");
        assert!(
            (root - 0.3_f64.sqrt()).abs() <= 2.0 * f64::EPSILON,
            "{root}"
        );
        assert!(calls.get() <= 24, "{} calls", calls.get());
        // A narrow bracket must keep a narrow check window: this sign
        // change reverses again 1e-3 either side of the root.
        let narrow = |u: f64| {
            let d = u - 0.5;
            (-d * (1e-6 - d * d), 3.0 * d * d - 1e-6)
        };
        let root = saddle(narrow, 0.5 - 1e-6, 0.5 + 3e-6).expect("root");
        assert!((root - 0.5).abs() <= 1e-15, "{root}");
        // Newton settles one step before the bracket collapses here.
        let a = 0.096;
        calls.set(0);
        let sine = |u: f64| {
            calls.set(calls.get() + 1);
            let (sin, cos) = (a - u).sin_cos();
            (sin * (1.0 + u * u), 2.0 * u * sin - cos * (1.0 + u * u))
        };
        let root = saddle(sine, a - 0.3, a + 0.1).expect("root");
        assert!((root - a).abs() <= 2.0 * f64::EPSILON, "{root}");
        assert!(calls.get() <= 6, "{} calls", calls.get());
        // A bracket that straddles zero.
        let a = 0.0523;
        let sine = |u: f64| {
            let (sin, cos) = (a - u).sin_cos();
            (sin * (1.0 + u * u), 2.0 * u * sin - cos * (1.0 + u * u))
        };
        let root = saddle(sine, a - 0.7, a + 2.0).expect("root");
        assert!((root - a).abs() <= 2.0 * f64::EPSILON, "{root}");
    }

    #[test]
    fn the_panel_nodes_are_clenshaw_curtis_on_uniform_panels() {
        let (lo, hi) = (0.25, 0.9);
        let nodes = panel_nodes(lo, hi);
        assert_eq!(nodes.len(), PANELS * DEGREE + 1);
        assert_eq!(nodes[nodes.len() - 1], hi);
        let width = (hi - lo) / PANELS as f64;
        for panel in 0..PANELS {
            let start = lo + panel as f64 * width;
            for i in 0..DEGREE {
                let expected = start + 0.5 * width * (1.0 - (PI * i as f64 / DEGREE as f64).cos());
                let got = nodes[panel * DEGREE + i];
                assert!(
                    (got - expected).abs() < 1e-15,
                    "{panel} {i} {got} {expected}"
                );
            }
        }
        assert!(nodes.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn the_log_interval_refuses_a_fraction_outside_zero_to_one() {
        for fraction in [
            1.0,
            1.5,
            -1e-300,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let refused = match log_interval(fraction) {
                Err(SiError::Thimble(ThimbleRefusal::WiderThanIntegral { fraction })) => {
                    Some(fraction.to_bits())
                }
                _ => None,
            };
            assert_eq!(refused, Some(fraction.to_bits()));
        }
    }
}
