//! Dunham–Kemble uniform flux factor `G(β)` from a real periodic-orbit family.
//!
//! The thermal flux is `κ = β ∫ e^{-β(E-V‡)} N(E) dE` with the transmission
//! `N = 1 / (1 + exp[W0(E) + W2(E)])`. `W0` is the barrier action and
//! `W2 = (1/24) dH/dE`, `H(E) = ∮ V_ss dτ`, is the second quantum period of
//! exact WKB written on the real Euclidean orbit at energy `E`. Here `s` is
//! the mass-weighted arclength of the orbit, so in several dimensions `V(s)`
//! is the potential restricted to the orbit and only the longitudinal sector
//! enters. The factor is the ratio of that energy integral to its own
//! steepest-descent value, `G = I / I_SD`, so the transverse partition and
//! the instanton normalisation cancel and `ln κ_inst + ln G` is the
//! corrected rate. The derivation is in `docs/derivations/goswami-factor-9.md`.
//!
//! The family is one cold orbit per Chebyshev–Lobatto node in `ln β` on
//! `[ln β_c, ln β_max]`. The node at `β_c` is the collapsed orbit, where
//! `E = V‡`, `W0 = 0` and `H = β_c λ` with `λ` the unstable mass-weighted
//! curvature. `W0` is integrated from the energy family through
//! `dW0/dE = -β`, so the uniform and steepest-descent integrals read one
//! consistent action. Above the barrier `W0` is continued by its third-order
//! Taylor polynomial at the top and `W2` by its first-order one. Every bar here is
//! an estimate built from refinement changes, a convexity tail and the
//! change between first- and second-order continuations; none is an
//! enclosure, and none covers the truncation of the series in `ħ`.

use crate::cbe::saddle_modes;
use crate::chirp::ChirpMap;
use crate::cold::{cold_path, ColdSystem};
use crate::error::SiError;
use crate::golden::gauss_legendre;
use crate::log_domain::softplus;
use crate::pes::{CallTally, Pes};
use crate::spectral::PI;
use rgmin::laplace_quad::{integrate_laplace_1d, LaplaceQuadEstimate, LaplaceQuadOptions};
use rgsafemath_core::log_sum_exp_certified;

/// Zero-parameter conformal/drift Padé-[1/1] second quantum period
/// `W_2^dyn(E) = W_2(E) / [1 + max(0, W_{2,‡} - W_2(E))]`.
///
/// Exact through `O(ħ²)`, identical to `W_2` on parabolic (`W_2 ≡ 0`) and
/// Eckart (`W_2(E) ≡ W_{2,‡}`) barriers, and free of the deep-tunnelling
/// cumulant overshoot on rapidly decaying Gaussian barriers.
#[inline]
pub fn effective_w2_dynamic(w2: f64, w2_top: f64) -> f64 {
    let drift = (w2_top - w2).max(0.0);
    w2 / (1.0 + drift)
}

/// Gauss–Legendre points per panel of the energy integrals.
const PANEL_POINTS: usize = 12;
/// Panels of the energy integrals; the change against half as many is the
/// quadrature estimate.
const PANELS: usize = 64;

/// One orbit of the family.
#[derive(Debug, Clone)]
pub struct OrbitSample {
    /// Lobatto index; `0` is `β_max`.
    pub node: usize,
    /// Orbit period.
    pub beta: f64,
    /// `E - V‡`.
    pub energy: f64,
    /// `∮ M ẋ² dτ` reported by the cold solver.
    pub w0: f64,
    /// `∮ (dV/ds)² dτ`.
    pub f: f64,
    /// `∮ d²V/ds² dτ`.
    pub h: f64,
    /// `H` on half as many orbit quadrature nodes.
    pub h_coarse: f64,
    /// Largest deviation of `V - ½|q̇|²` from `E` on the quadrature nodes.
    pub energy_spread: f64,
}

/// The orbit family behind `G(β)`.
#[derive(Debug, Clone)]
pub struct DunhamFamily {
    pub e_ts: f64,
    /// Unstable mass-weighted curvature at the saddle.
    pub curvature: f64,
    pub beta_c: f64,
    pub beta_max: f64,
    /// The collapsed orbit at `β_c` first, then the solved nodes.
    pub samples: Vec<OrbitSample>,
    /// Periods of nodes next to `β_c` refused with an index error.
    pub skipped: Vec<f64>,
    /// A known lower bound on `E - V‡` (a reactant asymptote or well
    /// bottom); it bounds the width of the omitted low-energy range.
    pub energy_floor: Option<f64>,
    /// Gradient evaluations, those of the skipped orbits too.
    pub forces: u64,
    /// Hessian-vector products, those of the skipped orbits too.
    pub hvps: u64,
}

/// `G(β)` with its by-products.
#[derive(Debug, Clone)]
pub struct DunhamFactor {
    pub beta: f64,
    /// `ln(β I)`, the one-dimensional uniform flux in the `ln κ` convention.
    pub log_flux: f64,
    /// Dynamic zero-parameter Laplace / Split-Laplace / PSIS / Slice+Bridge
    /// uniform flux `ln(β I_dyn)` with conformal/drift Padé-[1/1] `W_2^dyn(E)`.
    pub log_flux_dynamic: f64,
    /// The same flux with `W2 = 0` (Kemble).
    pub log_kemble: f64,
    /// `ln(β I_SD)`; absent unless `β_c < β < β_max`.
    pub log_steepest: Option<f64>,
    /// `ln G = ln I - ln I_SD`.
    pub log_g: Option<f64>,
    /// `ln G_dyn = ln I_dyn - ln I_SD`.
    pub log_g_dynamic: Option<f64>,
    /// Full diagnostics from `rgmin::laplace_quad` (Split-Laplace / PSIS / Slice+Bridge).
    pub dynamic: LaplaceQuadEstimate,
    /// `W2` at the stationary orbit.
    pub w2_star: Option<f64>,
    /// First correction to the steepest-descent energy integral,
    /// `-W0''''/(8 W0''²) + 5 W0'''²/(24 W0''³)` at the stationary orbit.
    pub c1_saddle: Option<f64>,
    /// The first-order-in-`ħ` correction `Γ1 = -W2 + C1` of `ln I_SD`.
    pub gamma1: Option<f64>,
    /// `W2` at the barrier top.
    pub w2_top: f64,
    /// Estimate for `log_flux`.
    pub flux_bar: f64,
    /// Estimate for `log_g`.
    pub factor_bar: f64,
    /// Change of `ln I` when every other family node is dropped.
    pub family_change: f64,
    /// Change of `ln G` when every other family node is dropped.
    pub family_change_g: f64,
    /// Change of `ln I` with `H` from the coarse orbit quadrature.
    pub moment_change: f64,
    /// Change of `ln I` with half as many energy panels.
    pub quadrature_change: f64,
    /// Convexity tail below the deepest orbit, relative to `I`.
    pub tail: f64,
    /// Change of the above-barrier part between the third- and
    /// second-order continuations of `W0` (with `W2` linear and constant),
    /// relative to `I`.
    pub above_change: f64,
    /// Largest `|W0 - b_int|` over the family nodes.
    pub w0_consistency: f64,
}

pub(crate) struct Moments {
    f: f64,
    pub h: f64,
    spread: f64,
    /// Phase in the half period and `V_ss` there, in ascending order.
    along: Vec<(f64, f64)>,
}

/// Phases at which the end points of a higher path are looked for.
const RAISED_SCAN: usize = 256;

/// `∮ V_ss dτ` of the motion along the path of the orbit at an energy higher
/// by `rise`, from the `V_ss` that `moments` holds and without a call to the
/// surface. `None` where the path does not have one stretch above that energy.
pub(crate) fn raised_curvature(
    moments: &Moments,
    masses: &[f64],
    (coeff, k_count, map): (&[f64], usize, ChirpMap),
    beta: f64,
    rise: f64,
) -> Result<Option<f64>, SiError> {
    let d = masses.len();
    let omega = 2.0 * PI / beta;
    // `dφ/dτ` and the squared speed above that of the higher motion.
    let motion = |phi: f64| -> Result<(f64, f64), SiError> {
        let rate = omega / map.inverse(phi)?.g;
        let mut speed2 = 0.0;
        for (a, mass) in masses.iter().enumerate() {
            let slope: f64 = (1..k_count)
                .map(|k| {
                    k as f64 * coeff[k * d + a] * rgsafemath_core::sin_certified(k as f64 * phi)
                })
                .sum();
            speed2 += mass * (slope * rate).powi(2);
        }
        Ok((rate, speed2 - 2.0 * rise))
    };
    let mut ends = vec![];
    let step = PI / RAISED_SCAN as f64;
    let mut above = false;
    for i in 1..=RAISED_SCAN {
        let (mut low, mut high) = (step * (i - 1) as f64, step * i as f64);
        let now = i < RAISED_SCAN && motion(high)?.1 > 0.0;
        if now == above {
            continue;
        }
        for _ in 0..60 {
            let middle = 0.5 * (low + high);
            if (motion(middle)?.1 > 0.0) == above {
                low = middle;
            } else {
                high = middle;
            }
        }
        ends.push(if now { high } else { low });
        above = now;
    }
    let &[from, to] = ends.as_slice() else {
        return Ok(None);
    };
    let vss = |phi: f64| {
        let after = moments.along.partition_point(|(at, _)| *at < phi);
        let after = after.clamp(1, moments.along.len() - 1);
        let ((x0, y0), (x1, y1)) = (moments.along[after - 1], moments.along[after]);
        y0 + (y1 - y0) * (phi - x0) / (x1 - x0)
    };
    let quad = gauss_legendre(moments.along.len())?;
    let mut sum = 0.0;
    for (at, weight) in quad.phi.iter().zip(&quad.weight) {
        // The inverse square roots at both ends go into the sine.
        let angle = PI * (at - 0.5);
        let phi = 0.5 * (from + to) + 0.5 * (to - from) * rgsafemath_core::sin_certified(angle);
        let (rate, left) = motion(phi)?;
        if left > 0.0 {
            let slowed = ((left + 2.0 * rise) / left).sqrt();
            sum += weight * PI * rgsafemath_core::cos_certified(angle) * (to - from) / rate
                * vss(phi)
                * slowed;
        }
    }
    finite(sum, "the curvature moment of a higher path").map(Some)
}

fn finite(value: f64, what: &str) -> Result<f64, SiError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(SiError::runtime(format!("{what} is not finite")))
    }
}

/// `∮ V_s² dτ` and `∮ V_ss dτ` on Gauss–Legendre nodes in the chirp phase.
pub(crate) fn orbit_moments<P: Pes>(
    pes: &mut P,
    masses: &[f64],
    (coeff, k_count, map): (&[f64], usize, ChirpMap),
    beta: f64,
    e_ts: f64,
    nodes: usize,
    hvps: &mut u64,
) -> Result<Moments, SiError> {
    let d = masses.len();
    if d == 0 || k_count == 0 || coeff.len() != k_count * d {
        return Err(SiError::value(
            "cold orbit coefficients do not match the masses",
        ));
    }
    let quad = gauss_legendre(nodes)?;
    let omega = 2.0 * PI / beta;
    let root: Vec<f64> = masses.iter().map(|m| m.sqrt()).collect();
    let mut xs = vec![0.0; nodes * d];
    let mut qd = vec![0.0; nodes * d];
    let mut qdd = vec![0.0; nodes * d];
    let mut dtau = vec![0.0; nodes];
    for i in 0..nodes {
        let phi = PI * quad.phi[i];
        let at = map.inverse(phi)?;
        let r = omega / at.g;
        let r_tau = -omega * at.g_phi / (at.g * at.g) * r;
        dtau[i] = finite(2.0 * PI * quad.weight[i] / r, "an orbit time weight")?;
        for k in 0..k_count {
            let kf = k as f64;
            let (s, c) = rgsafemath_core::sincos_certified(kf * phi);
            for a in 0..d {
                let ck = coeff[k * d + a];
                xs[i * d + a] += ck * c;
                qd[i * d + a] -= kf * ck * s;
                qdd[i * d + a] -= kf * kf * ck * c;
            }
        }
        for a in 0..d {
            let xp = qd[i * d + a];
            let xpp = qdd[i * d + a];
            qd[i * d + a] = root[a] * xp * r;
            qdd[i * d + a] = root[a] * (xpp * r * r + xp * r_tau);
        }
    }
    let got = pes.evaluate(&xs, nodes, d, 1);
    let gradient = got
        .gradient
        .ok_or_else(|| SiError::runtime("the surface returned no gradient"))?;
    if got.energy.len() != nodes || gradient.len() != nodes * d {
        return Err(SiError::runtime(
            "the orbit batch does not match the quadrature",
        ));
    }
    let directional = pes.has_directional_second_derivative();
    let tangent = |i: usize, speed: f64| -> Vec<f64> {
        let v = &qd[i * d..(i + 1) * d];
        v.iter().map(|x| x / speed).collect()
    };
    let displacement = |t: &[f64]| -> Vec<f64> { (0..d).map(|a| t[a] / root[a]).collect() };
    let speed2 = |i: usize| -> f64 { qd[i * d..(i + 1) * d].iter().map(|x| x * x).sum() };
    if !directional {
        // A speed that is zero is refused below.
        pes.expect_products(&mut (0..nodes).map(|i| {
            let t = tangent(i, speed2(i).sqrt());
            (xs[i * d..(i + 1) * d].to_vec(), displacement(&t))
        }));
    }
    let mut f = 0.0;
    let mut h = 0.0;
    let mut energies = Vec::with_capacity(nodes);
    let mut along_path = Vec::with_capacity(nodes);
    for i in 0..nodes {
        let speed2 = speed2(i);
        if !(speed2 > 0.0 && speed2.is_finite()) {
            return Err(SiError::runtime(
                "the orbit speed vanishes inside the half period",
            ));
        }
        let speed = speed2.sqrt();
        let t = tangent(i, speed);
        let grad_q: Vec<f64> = (0..d).map(|a| gradient[i * d + a] / root[a]).collect();
        let vs: f64 = (0..d).map(|a| grad_q[a] * t[a]).sum();
        let direction = displacement(&t);
        let x = &xs[i * d..(i + 1) * d];
        let hv = if directional {
            pes.directional(x, &direction)?.value
        } else {
            pes.product(x, &direction)?
        };
        *hvps += 1;
        if hv.len() != d {
            return Err(SiError::runtime("the orbit directional product length"));
        }
        let tht: f64 = (0..d).map(|a| direction[a] * hv[a]).sum();
        let acc = &qdd[i * d..(i + 1) * d];
        let along: f64 = (0..d).map(|a| acc[a] * t[a]).sum();
        let bend: f64 = (0..d)
            .map(|a| grad_q[a] * (acc[a] - along * t[a]))
            .sum::<f64>()
            / speed2;
        let vss = tht + bend;
        f += dtau[i] * vs * vs;
        h += dtau[i] * vss;
        along_path.push((PI * quad.phi[i], vss));
        energies.push(got.energy[i] - e_ts - 0.5 * speed2);
    }
    let mean = energies.iter().sum::<f64>() / nodes as f64;
    let spread = energies
        .iter()
        .fold(0.0_f64, |acc, e| acc.max((e - mean).abs()));
    Ok(Moments {
        f: finite(f, "the orbit slope moment")?,
        h: finite(h, "the orbit curvature moment")?,
        spread,
        along: along_path,
    })
}

/// Build the orbit family on `intervals + 1` Lobatto nodes in `ln β`.
///
/// The second variation of an orbit just below `β_c` has the bifurcating
/// eigenvalue next to zero, and the cold solver can refuse those orbits with
/// an index error. Such refusals are skipped only in the contiguous run of
/// nodes adjacent to `β_c` and are listed in [`DunhamFamily::skipped`]; any
/// other refusal is returned.
pub fn dunham_family<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta_max: f64,
    intervals: usize,
) -> Result<DunhamFamily, SiError> {
    if intervals < 4 || intervals % 2 != 0 {
        return Err(SiError::value(
            "the family needs an even interval count of at least four",
        ));
    }
    let modes = saddle_modes(
        pes,
        system.x_ts,
        system.masses,
        crate::cold::system_motion(system)?,
    )?;
    let mut hvps = modes.products;
    let curvature = modes.values.iter().cloned().fold(f64::INFINITY, f64::min);
    if curvature.is_nan() || curvature >= 0.0 {
        return Err(SiError::runtime("the saddle has no unstable direction"));
    }
    let beta_c = 2.0 * PI / (-curvature).sqrt();
    if !(beta_max > beta_c && beta_max.is_finite()) {
        return Err(SiError::value(
            "the family needs β_max above the crossover β_c",
        ));
    }
    let lo = rgsafemath_core::ln_certified(beta_c);
    let hi = rgsafemath_core::ln_certified(beta_max);
    let mid = 0.5 * (hi + lo);
    let half = 0.5 * (hi - lo);
    let mut samples = vec![OrbitSample {
        node: intervals,
        beta: beta_c,
        energy: 0.0,
        w0: 0.0,
        f: 0.0,
        h: beta_c * curvature,
        h_coarse: beta_c * curvature,
        energy_spread: 0.0,
    }];
    let mut skipped = Vec::new();
    let mut window = true;
    let mut forces = 0u64;
    for j in (0..intervals).rev() {
        let lam = if j == 0 {
            hi
        } else {
            mid + half * rgsafemath_core::cos_certified(PI * j as f64 / intervals as f64)
        };
        let beta = rgsafemath_core::exp_certified(lam);
        let mut calls = CallTally::<dyn Pes>::new(pes);
        let rate = match cold_path(&mut calls, system, beta) {
            Ok(rate) => {
                window = false;
                rate
            }
            Err(SiError::Index { .. }) if window => {
                forces += calls.geometries;
                hvps += calls.products;
                skipped.push(beta);
                continue;
            }
            Err(error) => return Err(error),
        };
        forces += rate.forces;
        hvps += rate.hvps;
        let map = ChirpMap::new(rate.theta_star, rate.sigma)?;
        let nodes = 2 * rate.k_count + 16;
        let fine = orbit_moments(
            pes,
            system.masses,
            (&rate.coeff, rate.k_count, map),
            beta,
            system.e_ts,
            nodes,
            &mut hvps,
        )?;
        let coarse = orbit_moments(
            pes,
            system.masses,
            (&rate.coeff, rate.k_count, map),
            beta,
            system.e_ts,
            nodes / 2,
            &mut hvps,
        )?;
        forces += (nodes + nodes / 2) as u64;
        let energy = finite((rate.action - rate.b_int) / beta, "an orbit energy")?;
        if !(energy < 0.0 && rate.b_int > 0.0 && fine.f > 0.0) {
            return Err(SiError::runtime(format!(
                "the orbit at β = {beta:e} is not a tunnelling orbit below the barrier"
            )));
        }
        samples.push(OrbitSample {
            node: j,
            beta,
            energy,
            w0: rate.b_int,
            f: fine.f,
            h: fine.h,
            h_coarse: coarse.h,
            energy_spread: fine.spread,
        });
    }
    Ok(DunhamFamily {
        e_ts: system.e_ts,
        curvature,
        beta_c,
        beta_max,
        samples,
        skipped,
        energy_floor: None,
        forces,
        hvps,
    })
}

/// Chebyshev coefficients of the interpolant through `(x_j, v_j)`.
fn fit(xs: &[f64], values: &[f64]) -> Result<Vec<f64>, SiError> {
    let n = xs.len();
    let mut a = vec![0.0; n * n];
    for (j, &x) in xs.iter().enumerate() {
        let (mut t0, mut t1) = (1.0, x);
        for k in 0..n {
            a[j * n + k] = t0;
            let t2 = 2.0 * x * t1 - t0;
            t0 = t1;
            t1 = t2;
        }
    }
    crate::linalg::solve(&a, n, values)
}

fn clenshaw(c: &[f64], x: f64) -> f64 {
    let mut b1 = 0.0;
    let mut b2 = 0.0;
    for ck in c.iter().skip(1).rev() {
        let b0 = 2.0 * x * b1 - b2 + ck;
        b2 = b1;
        b1 = b0;
    }
    x * b1 - b2 + c[0]
}

fn derivative(c: &[f64]) -> Vec<f64> {
    let n = c.len() - 1;
    let mut d = vec![0.0; n + 1];
    for k in (1..=n).rev() {
        let next = if k < n { d[k + 1] } else { 0.0 };
        d[k - 1] = next + 2.0 * k as f64 * c[k];
    }
    d[0] *= 0.5;
    d
}

/// Antiderivative vanishing at `x = -1`.
fn antiderivative(c: &[f64]) -> Vec<f64> {
    let n = c.len() - 1;
    let at = |k: usize| if k <= n { c[k] } else { 0.0 };
    let mut a = vec![0.0; n + 2];
    for (k, ak) in a.iter_mut().enumerate().skip(1) {
        let left = if k == 1 { 2.0 * at(0) } else { at(k - 1) };
        *ak = (left - at(k + 1)) / (2.0 * k as f64);
    }
    let start = clenshaw(&a, -1.0);
    a[0] -= start;
    a
}

/// Composite Gauss–Legendre nodes and log weights on `[a, b]`.
fn panel_rule(a: f64, b: f64, panels: usize, rule: &crate::golden::Quad) -> Vec<(f64, f64)> {
    let width = (b - a) / panels as f64;
    let mut out = Vec::with_capacity(panels * rule.phi.len());
    for p in 0..panels {
        let left = a + p as f64 * width;
        for (s, w) in rule.phi.iter().zip(&rule.weight) {
            out.push((left + s * width, rgsafemath_core::ln_certified(w * width)));
        }
    }
    out
}

struct Integrals {
    log_i: f64,
    log_i_dynamic: f64,
    log_kemble: f64,
    log_sd: Option<f64>,
    w2_star: Option<f64>,
    c1_saddle: Option<f64>,
    w2_top: f64,
    quadrature_change: f64,
    tail: f64,
    above_change: f64,
    w0_consistency: f64,
    dynamic: Option<LaplaceQuadEstimate>,
}

struct Curves {
    ce: Vec<f64>,
    cex: Vec<f64>,
    cexx: Vec<f64>,
    cexxx: Vec<f64>,
    chx: Vec<f64>,
    chxx: Vec<f64>,
    cw0: Vec<f64>,
}

impl Curves {
    fn new(xs: &[f64], energy: &[f64], h: &[f64], mid: f64, half: f64) -> Result<Self, SiError> {
        let ce = fit(xs, energy)?;
        let cex = derivative(&ce);
        let cexx = derivative(&cex);
        let cexxx = derivative(&cexx);
        let chx = derivative(&fit(xs, h)?);
        let chxx = derivative(&chx);
        let g: Vec<f64> = xs
            .iter()
            .map(|&x| -rgsafemath_core::exp_certified(mid + half * x) * clenshaw(&cex, x))
            .collect();
        let cw0 = antiderivative(&fit(xs, &g)?);
        Ok(Curves {
            ce,
            cex,
            cexx,
            cexxx,
            chx,
            chxx,
            cw0,
        })
    }

    fn w2(&self, x: f64) -> f64 {
        clenshaw(&self.chx, x) / (24.0 * clenshaw(&self.cex, x))
    }

    /// `dW2/dE`.
    fn w2_energy(&self, x: f64) -> f64 {
        let ex = clenshaw(&self.cex, x);
        let w2x = (clenshaw(&self.chxx, x) * ex - clenshaw(&self.chx, x) * clenshaw(&self.cexx, x))
            / (24.0 * ex * ex);
        w2x / ex
    }

    /// Invert monotone decreasing `E(x)` for `x ∈ [-1, 1]` given `e ∈ [E(1), 0]`.
    fn invert_energy(&self, e: f64) -> f64 {
        let mut lo = -1.0_f64;
        let mut hi = 1.0_f64;
        let mut x = 0.0_f64;
        let max_iters =
            (-rgsafemath_core::ln_certified(f64::EPSILON) / std::f64::consts::LN_2).ceil() as usize;
        let f_tol = 64.0 * f64::EPSILON;
        let x_tol = rgsafemath_core::pow_certified(f64::EPSILON, 0.75);
        for _ in 0..max_iters {
            let fx = clenshaw(&self.ce, x) - e;
            if fx.abs() <= f_tol * (1.0 + e.abs()) {
                return x;
            }
            if fx > 0.0 {
                lo = x;
            } else {
                hi = x;
            }
            let dfx = clenshaw(&self.cex, x);
            let xn = if dfx < -f64::EPSILON {
                x - fx / dfx
            } else {
                0.5 * (lo + hi)
            };
            x = if xn > lo && xn < hi {
                xn
            } else {
                0.5 * (lo + hi)
            };
            if (hi - lo) <= x_tol {
                break;
            }
        }
        x
    }
}

fn integrate(
    family: &DunhamFamily,
    stride: usize,
    coarse_moments: bool,
    beta: f64,
    rule: &crate::golden::Quad,
) -> Result<Integrals, SiError> {
    let picked: Vec<&OrbitSample> = family
        .samples
        .iter()
        .filter(|s| s.node % stride == 0)
        .collect();
    let lo = rgsafemath_core::ln_certified(family.beta_c);
    let hi = rgsafemath_core::ln_certified(family.beta_max);
    let mid = 0.5 * (hi + lo);
    let half = 0.5 * (hi - lo);
    let last = family.samples[0].node;
    let xs: Vec<f64> = picked
        .iter()
        .map(|s| {
            if s.node == 0 {
                1.0
            } else if s.node == last {
                -1.0
            } else {
                (rgsafemath_core::ln_certified(s.beta) - mid) / half
            }
        })
        .collect();
    let energy: Vec<f64> = picked.iter().map(|s| s.energy).collect();
    let h: Vec<f64> = picked
        .iter()
        .map(|s| if coarse_moments { s.h_coarse } else { s.h })
        .collect();
    let curves = Curves::new(&xs, &energy, &h, mid, half)?;
    let mut w0_consistency = 0.0_f64;
    for (s, &x) in picked.iter().zip(&xs) {
        w0_consistency = w0_consistency.max((clenshaw(&curves.cw0, x) - s.w0).abs());
    }
    let below = |panels: usize, with_w2: bool| -> Result<f64, SiError> {
        let mut terms = Vec::with_capacity(panels * rule.phi.len());
        for (x, lw) in panel_rule(-1.0, 1.0, panels, rule) {
            let ex = clenshaw(&curves.cex, x);
            if ex.is_nan() || ex >= 0.0 {
                return Err(SiError::runtime(
                    "the orbit energy is not monotone in β across the family",
                ));
            }
            let w0 = clenshaw(&curves.cw0, x);
            let w = if with_w2 { w0 + curves.w2(x) } else { w0 };
            let de = clenshaw(&curves.ce, x);
            terms.push(lw - beta * de - softplus(w) + rgsafemath_core::ln_certified(-ex));
        }
        Ok(log_sum_exp_certified(&terms))
    };
    let w2_top = curves.w2(-1.0);
    let w2_slope = curves.w2_energy(-1.0);
    // Taylor coefficients of the period `b(E)` at the top: with `E_λ` and
    // `E_λλ` the `ln β` derivatives, `db/dE = b/E_λ` and
    // `d²b/dE² = b (E_λ - E_λλ) / E_λ³`.
    let e_l = clenshaw(&curves.cex, -1.0) / half;
    let e_ll = clenshaw(&curves.cexx, -1.0) / (half * half);
    let b1 = family.beta_c / e_l;
    let b2 = family.beta_c * (e_l - e_ll) / (e_l * e_l * e_l);
    if b1.is_nan() || b1 >= 0.0 {
        return Err(SiError::runtime(
            "the orbit period does not fall with energy at the top",
        ));
    }
    // The continuation stops where either period model has fallen to `β_c/2`;
    // above that point `N = 1`.
    let mut cap = family.beta_c / (2.0 * b1.abs());
    // Quadratic 0.5*b2*x^2 + b1*x + 0.5*beta_c = 0 solved via Kahan Citardauq
    // (eliminates -b1 + sqrt(disc) catastrophic cancellation in the harmonic limit b2 -> 0)
    let disc = b1.mul_add(b1, -b2 * family.beta_c);
    if b2 != 0.0 && disc >= 0.0 {
        let sd = disc.sqrt();
        let q = -(b1 + sd.copysign(b1));
        if q != 0.0 {
            for root in [q / b2, family.beta_c / q] {
                if root > 0.0 {
                    cap = cap.min(root);
                }
            }
        }
    }
    let above = |panels: usize, with_w2: bool, order: u8| -> f64 {
        let top = (beta * cap).min(-rgsafemath_core::ln_certified(f64::EPSILON) * 4.0);
        let mut terms = Vec::with_capacity(panels * rule.phi.len() + 1);
        for (u, lw) in panel_rule(0.0, top, panels, rule) {
            let de = u / beta;
            let mut w0 = -family.beta_c * de;
            let mut w2 = w2_top;
            if order >= 2 {
                w0 -= 0.5 * b1 * de * de;
            }
            if order >= 3 {
                w0 -= b2 * de * de * de / 6.0;
                w2 += w2_slope * de;
            }
            let w = if with_w2 { w0 + w2 } else { w0 };
            terms.push(lw - u - softplus(w) - rgsafemath_core::ln_certified(beta));
        }
        terms.push(-top - rgsafemath_core::ln_certified(beta));
        log_sum_exp_certified(&terms)
    };
    let log_i_of = |panels: usize, with_w2: bool| -> Result<f64, SiError> {
        Ok(log_sum_exp_certified(&[
            below(panels, with_w2)?,
            above(panels, with_w2, 3),
        ]))
    };
    let log_i = log_i_of(PANELS, true)?;
    let quadrature_change = (log_i - log_i_of(PANELS / 2, true)?).abs();
    let log_kemble = log_i_of(PANELS, false)?;
    let above_change = ((rgsafemath_core::exp_certified(above(PANELS, true, 3))
        - rgsafemath_core::exp_certified(above(PANELS, true, 2)))
    .abs())
        / rgsafemath_core::exp_certified(log_i);

    // Dynamic 3-tier Laplace -> Split-Laplace -> PSIS-Laplace -> Slice+Bridge estimate
    // using zero-parameter conformal/drift Padé-[1/1] W_2^dyn(E).
    let dynamic = if stride == 1 && !coarse_moments {
        let e_deep = clenshaw(&curves.ce, 1.0);
        let w0_deep = clenshaw(&curves.cw0, 1.0);
        let w2_deep_dyn = effective_w2_dynamic(curves.w2(1.0), w2_top);
        let e_min = match family.energy_floor {
            Some(fl) if fl < 0.0 => fl.max(e_deep),
            _ => e_deep,
        };
        let e_max = (-rgsafemath_core::ln_certified(f64::EPSILON) / beta).max(2.0 * cap);
        let e_seed = if beta > family.beta_c && beta < family.beta_max {
            let x_s = (rgsafemath_core::ln_certified(beta) - mid) / half;
            clenshaw(&curves.ce, x_s).clamp(e_min, 0.0)
        } else {
            0.5 / beta
        };
        let beta_c = family.beta_c;
        let beta_hi_loc = family.beta_max;
        let log_target = |e: f64| -> f64 {
            if e < e_min || e > e_max {
                return f64::NEG_INFINITY;
            }
            if e <= 0.0 {
                let (w0, w2_d) = if e >= e_deep {
                    let x = curves.invert_energy(e);
                    (
                        clenshaw(&curves.cw0, x),
                        effective_w2_dynamic(curves.w2(x), w2_top),
                    )
                } else {
                    (w0_deep + beta_hi_loc * (e_deep - e), w2_deep_dyn)
                };
                -beta * e - softplus(w0 + w2_d)
            } else if e <= cap {
                let w0 = -beta_c * e - 0.5 * b1 * e * e - b2 * e * e * e / 6.0;
                let w2_d = effective_w2_dynamic(w2_top + w2_slope * e, w2_top);
                -beta * e - softplus(w0 + w2_d)
            } else {
                -beta * e
            }
        };
        let seed = 0x51a7_2026_u64 ^ beta.to_bits().rotate_left(13);
        let opts = LaplaceQuadOptions::default()
            .with_breakpoints_1d(vec![0.0])
            .with_seed(seed);
        let est = integrate_laplace_1d(log_target, e_min, e_max, e_seed, &opts)
            .map_err(|err| SiError::runtime(format!("rgmin::laplace_quad: {err}")))?;
        Some(est)
    } else {
        None
    };
    let log_i_dynamic = dynamic.as_ref().map_or(log_i, |d| d.log_z_dynamic);
    let beta_hi = family.beta_max;
    let tail = if beta < beta_hi {
        let de = clenshaw(&curves.ce, 1.0);
        let w0 = clenshaw(&curves.cw0, 1.0);
        // Φ = βE + W0 is convex with Φ' = β - b, so below the deepest orbit
        // `e^{-Φ}` is at most its value there times `e^{-(b_hi-β)(E_hi-E)}`.
        let width = match family.energy_floor {
            Some(floor) if floor < de => (1.0 / (beta_hi - beta)).min(de - floor),
            _ => 1.0 / (beta_hi - beta),
        };
        rgsafemath_core::exp_certified(
            -beta * de - w0 - curves.w2(1.0) + rgsafemath_core::ln_certified(width) - log_i,
        )
    } else {
        f64::INFINITY
    };
    let lam_star = rgsafemath_core::ln_certified(beta);
    let (log_sd, w2_star, c1_saddle) = if lam_star > lo && lam_star < hi {
        let x = (lam_star - mid) / half;
        let ex = clenshaw(&curves.cex, x);
        let curvature = -beta * half / ex;
        if curvature.is_nan() || curvature <= 0.0 {
            return Err(SiError::runtime(
                "the energy integrand is not log-concave at the orbit",
            ));
        }
        let de = clenshaw(&curves.ce, x);
        let w0 = clenshaw(&curves.cw0, x);
        // W0^(n) = -d^(n-1)b/dE^(n-1) from the ln β derivatives of E.
        let e1 = ex / half;
        let e2 = clenshaw(&curves.cexx, x) / (half * half);
        let e3 = clenshaw(&curves.cexxx, x) / (half * half * half);
        let f2 = -beta / e1;
        let f3 = -beta * (e1 - e2) / (e1 * e1 * e1);
        let f4 = -beta * (e1 - e3 - 3.0 * (e1 - e2) * e2 / e1) / (e1 * e1 * e1 * e1);
        let c1 = -f4 / (8.0 * f2 * f2) + 5.0 * f3 * f3 / (24.0 * f2 * f2 * f2);
        (
            Some(0.5 * rgsafemath_core::ln_certified(2.0 * PI / curvature) - beta * de - w0),
            Some(curves.w2(x)),
            Some(finite(c1, "the first steepest-descent correction")?),
        )
    } else {
        (None, None, None)
    };
    Ok(Integrals {
        log_i: finite(log_i, "the uniform energy integral")?,
        log_i_dynamic: finite(
            log_i_dynamic,
            "the dynamic Laplace/PSIS/Bridge energy integral",
        )?,
        log_kemble: finite(log_kemble, "the Kemble energy integral")?,
        log_sd,
        w2_star,
        c1_saddle,
        w2_top,
        quadrature_change,
        tail,
        above_change,
        w0_consistency,
        dynamic,
    })
}

impl DunhamFamily {
    /// The same family with a lower bound on `E - V‡` for the tail estimate.
    pub fn with_energy_floor(mut self, floor: f64) -> Self {
        self.energy_floor = Some(floor);
        self
    }

    /// `G(β)` and the uniform and Kemble fluxes at `beta`.
    pub fn factor(&self, beta: f64) -> Result<DunhamFactor, SiError> {
        if !(beta > 0.0 && beta.is_finite()) {
            return Err(SiError::value("the factor needs a finite positive β"));
        }
        let rule = gauss_legendre(PANEL_POINTS)?;
        let full = integrate(self, 1, false, beta, &rule)?;
        let halved = integrate(self, 2, false, beta, &rule)?;
        let coarse = integrate(self, 1, true, beta, &rule)?;
        let lb = rgsafemath_core::ln_certified(beta);
        let log_flux = lb + full.log_i;
        let log_flux_dynamic = lb + full.log_i_dynamic;
        let log_g = full.log_sd.map(|sd| full.log_i - sd);
        let log_g_dynamic = full.log_sd.map(|sd| full.log_i_dynamic - sd);
        let dynamic = full
            .dynamic
            .ok_or_else(|| SiError::runtime("missing dynamic flux estimate"))?;
        let family_change = (full.log_i - halved.log_i).abs();
        let family_change_g = match (log_g, halved.log_sd) {
            (Some(g), Some(sd)) => (g - (halved.log_i - sd)).abs(),
            _ => family_change,
        };
        let moment_change = (full.log_i - coarse.log_i).abs();
        let common = moment_change + full.quadrature_change + full.tail + full.above_change;
        Ok(DunhamFactor {
            beta,
            log_flux,
            log_flux_dynamic,
            log_kemble: lb + full.log_kemble,
            log_steepest: full.log_sd.map(|sd| lb + sd),
            log_g,
            log_g_dynamic,
            dynamic,
            w2_star: full.w2_star,
            c1_saddle: full.c1_saddle,
            gamma1: match (full.w2_star, full.c1_saddle) {
                (Some(w2), Some(c1)) => Some(c1 - w2),
                _ => None,
            },
            w2_top: full.w2_top,
            flux_bar: family_change + common,
            factor_bar: family_change_g + common,
            family_change,
            family_change_g,
            moment_change,
            quadrature_change: full.quadrature_change,
            tail: full.tail,
            above_change: full.above_change,
            w0_consistency: full.w0_consistency,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantum_rate::{exact_eckart_rate, Eckart};
    use crate::spectral::KB_DEFAULT;

    #[test]
    fn chebyshev_helpers_reproduce_a_polynomial() {
        let xs = [1.0, 0.7, 0.2, -0.4, -0.9, -1.0];
        let values: Vec<f64> = xs.iter().map(|x| x * x * x - 2.0 * x).collect();
        let c = fit(&xs, &values).expect("fit");
        let x = 0.3_f64;
        assert!((clenshaw(&c, x) - (x * x * x - 2.0 * x)).abs() < 1e-14);
        assert!((clenshaw(&derivative(&c), x) - (3.0 * x * x - 2.0)).abs() < 1e-13);
        let a = antiderivative(&c);
        let exact = |x: f64| 0.25 * x.powi(4) - x * x;
        assert!((clenshaw(&a, x) - (exact(x) - exact(-1.0))).abs() < 1e-14);
    }

    /// `V = exp(-x²)` with unit mass.
    struct Gaussian;

    impl Pes for Gaussian {
        fn evaluate(
            &mut self,
            xs: &[f64],
            n_geom: usize,
            n_dof: usize,
            deriv: u8,
        ) -> crate::pes::PesDeriv {
            assert_eq!((xs.len(), n_dof), (n_geom, 1));
            crate::pes::PesDeriv {
                energy: xs.iter().map(|x| (-x * x).exp()).collect(),
                gradient: (deriv >= 1)
                    .then(|| xs.iter().map(|x| -2.0 * x * (-x * x).exp()).collect()),
                hessian: None,
            }
        }

        fn directional(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            let x = x[0];
            let e = (-x * x).exp();
            let x2 = x * x;
            Ok(crate::pes::DirectionalProduct {
                value: vec![(4.0 * x2 - 2.0) * e * v[0]],
                cubic: vec![(12.0 * x - 8.0 * x2 * x) * e * v[0] * v[0]],
                quartic: vec![(16.0 * x2 * x2 - 48.0 * x2 + 12.0) * e * v[0] * v[0] * v[0]],
                ops: 16,
                scale: 12.0,
            })
        }
    }

    #[test]
    fn gaussian_top_period_is_the_upadhyayula_pollak_shift() {
        // At the top, W2 = 2π E0/ω with E0 = -(ω²/64) V4/V2² for V3 = 0.
        // For exp(-x²), V2 = -2 and V4 = 12, so W2 = -3πω/32 with ω = √2.
        let x_ts = [0.0];
        let masses = [1.0];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: 1.0,
            molecule: false,
            periodic: false,
        };
        let omega = 2.0_f64.sqrt();
        let beta_c = 2.0 * PI / omega;
        let family = dunham_family(&mut Gaussian, &system, 3.0 * beta_c, 12).expect("family");
        let factor = family.factor(1.5 * beta_c).expect("factor");
        assert!(
            (factor.w2_top + 3.0 * PI * omega / 32.0).abs() < 1e-4,
            "{factor:?}"
        );
        assert!(factor.log_g.is_some());
    }

    /// A Gaussian barrier along `x` with a mode across it that is unstable
    /// at the saddle and stable on the wider orbits.
    struct Pinched;

    /// One of the orbits below `β_c` is still unstable across.
    const PINCH: f64 = 3e-3;

    impl Pes for Pinched {
        fn evaluate(
            &mut self,
            xs: &[f64],
            n_geom: usize,
            n_dof: usize,
            deriv: u8,
        ) -> crate::pes::PesDeriv {
            assert_eq!((xs.len(), n_dof), (2 * n_geom, 2));
            let at = |r: &[f64]| (r[0], r[1], (-r[0] * r[0]).exp());
            crate::pes::PesDeriv {
                energy: xs
                    .chunks_exact(2)
                    .map(at)
                    .map(|(x, y, e)| e + 0.5 * y * y * (x * x - PINCH))
                    .collect(),
                gradient: (deriv >= 1).then(|| {
                    xs.chunks_exact(2)
                        .map(at)
                        .flat_map(|(x, y, e)| [x * y * y - 2.0 * x * e, y * (x * x - PINCH)])
                        .collect()
                }),
                hessian: None,
            }
        }

        fn directional(
            &mut self,
            r: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            let (x, y) = (r[0], r[1]);
            let e = (-x * x).exp();
            let xx = (4.0 * x * x - 2.0) * e + y * y;
            let xy = 2.0 * x * y;
            let yy = x * x - PINCH;
            Ok(crate::pes::DirectionalProduct {
                value: vec![xx * v[0] + xy * v[1], xy * v[0] + yy * v[1]],
                cubic: vec![
                    (12.0 * x - 8.0 * x * x * x) * e * v[0] * v[0]
                        + 4.0 * y * v[0] * v[1]
                        + 2.0 * x * v[1] * v[1],
                    2.0 * y * v[0] * v[0] + 4.0 * x * v[0] * v[1],
                ],
                quartic: vec![
                    (16.0 * x * x * x * x - 48.0 * x * x + 12.0) * e * v[0] * v[0] * v[0]
                        + 6.0 * v[0] * v[1] * v[1],
                    6.0 * v[0] * v[0] * v[1],
                ],
                ops: 40,
                scale: 12.0,
            })
        }
    }

    fn family_counts_every_call(
        mut surface: impl Pes,
        system: &ColdSystem<'_>,
        beta_max: f64,
        intervals: usize,
        skipped: usize,
    ) {
        let beta_c = 2.0 * PI / 2.0_f64.sqrt();
        let mut calls = CallTally::new(&mut surface);
        let family =
            dunham_family(&mut calls, system, beta_max * beta_c, intervals).expect("family");
        assert_eq!(family.skipped.len(), skipped);
        assert_eq!(family.forces, calls.geometries);
        assert_eq!(family.hvps, calls.products);
    }

    #[test]
    fn the_family_counts_every_call_with_and_without_skipped_orbits() {
        let system = ColdSystem {
            masses: &[1.0],
            x_ts: &[0.0],
            e_ts: 1.0,
            molecule: false,
            periodic: false,
        };
        let two = ColdSystem {
            masses: &[1.0, 1.0],
            x_ts: &[0.0, 0.0],
            ..system
        };
        family_counts_every_call(Gaussian, &system, 3.0, 12, 0);
        family_counts_every_call(Gaussian, &system, 1.2, 24, 0);
        family_counts_every_call(Pinched, &two, 1.2, 24, 1);
    }

    #[test]
    fn eckart_second_period_is_constant_and_the_flux_beats_kemble() {
        let opacity = 12.0;
        let tc = 300.0;
        let barrier = Eckart::from_opacity(opacity, tc).expect("barrier");
        let x_ts = [0.0];
        let masses = [barrier.mass];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: barrier.barrier,
            molecule: false,
            periodic: false,
        };
        let beta_c = 1.0 / (KB_DEFAULT * tc);
        let mut pes = barrier.clone();
        let family = dunham_family(&mut pes, &system, 4.0 * beta_c, 12).expect("family");
        let w2 = -PI * PI / (4.0 * opacity);
        let factor = family.factor(1.5 * beta_c).expect("factor");
        assert!((factor.w2_star.unwrap() - w2).abs() < 1e-4, "{factor:?}");
        assert!((factor.w2_top - w2).abs() < 1e-4, "{factor:?}");
        // W0 = c (√V0 - √E) makes the steepest-descent correction vanish.
        assert!(factor.c1_saddle.unwrap().abs() < 1e-4, "{factor:?}");
        let exact = exact_eckart_rate(&barrier, tc / 1.5)
            .expect("exact")
            .log_kappa;
        assert!((factor.log_flux - exact).abs() < (factor.log_kemble - exact).abs());
    }
}
