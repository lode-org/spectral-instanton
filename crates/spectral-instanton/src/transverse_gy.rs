//! Non-perturbative transverse Gel'fand-Yaglom / monodromy determinant.
//!
//! Along a periodic instanton `x_E(τ)` of period `β(E)`, the orbit is even
//! about the turning points `τ = 0` and `τ = β/2` (`ẋ(0) = ẋ(β/2) = 0`).
//! The autonomous longitudinal symplectic pair `φ₁ = (0, q̈(0))` and
//! `φ₂ = (∂_E q(0), 0)` spans an invariant 2D symplectic subspace `L`, so its
//! symplectic orthogonal complement `T` of dimension `2(d − 1)` is invariant
//! under the full-period monodromy `M`.
//!
//! Restricting to `S₀ = {(y, p) : u₀ᵀ y = 0, u₀ᵀ p = 0}` where
//! `u₀ = q̈(0)/‖q̈(0)‖` and `S₁ = {(y, p) : u₁ᵀ y = 0, u₁ᵀ p = 0}` where
//! `u₁ = q̈(β/2)/‖q̈(β/2)‖` defines a symplectomorphism onto `T` without
//! requiring `∂_E q(0)`. The reduced half-period transfer `T̂_⊥` splits into
//! Dirichlet (`B̂_⊥ = E₁ᵀ Y_D(β/2) E₀`) and Neumann (`Ĉ_⊥ = E₁ᵀ Y_N'(β/2) E₀`)
//! transverse blocks, giving the exact identity
//!
//! ```text
//! |det(M_⊥ − I)| = 4^{d−1} |det B̂_⊥| |det Ĉ_⊥|.
//! ```
//!
//! Both sectors are propagated by a `TwoFloat` Störmer frame in this module,
//! matched via their Wronskian `Ω = Y_fᵀ P_b − P_fᵀ Y_b`, and extrapolated in
//! `h²` by Neville's scheme. For `d − 1 > 1`, individual transverse stability
//! exponents `{u_j}` are extracted without overflow by periodic orthogonal
//! iteration on short fourth-order Yoshida blocks. Curvature is read only
//! through directional Hessian-vector products, and each product's roundoff
//! bar is added into the summed estimate.

use crate::error::SiError;
use crate::linalg;
use crate::pes::{DirectionalProduct, Pes, Phase};
use std::f64::consts::PI;
use twofloat::TwoFloat;

/// Problem specification for the transverse monodromy determinant.
pub struct TransverseProblem<'a, X> {
    pub beta: f64,
    pub masses: &'a [f64],
    /// Turning point `x(0)` where `ẋ(0) = 0`.
    pub x_zero: &'a [f64],
    /// Turning point `x(β/2)` where `ẋ(β/2) = 0`.
    pub x_half: &'a [f64],
    /// Orbit evaluator `x(τ)`.
    pub orbit_at: X,
    /// Interior matching time `τ* ∈ (0, β/2)`, near the kink centre.
    pub tau_star: f64,
    /// Upper bound on the mass-weighted frequency along the orbit (`ω_max h ≤ 1`).
    pub omega_max: f64,
}

/// Solver options for [`transverse_monodromy_log_det_with_options`].
#[derive(Debug, Clone, Copy)]
pub struct TransverseOptions {
    /// Target successive-extrapolant agreement for Neville `h²` extrapolation and
    /// Yoshida step convergence in periodic QR.
    pub tol: f64,
    /// Maximum Periodic Orthogonal Iteration sweeps per Yoshida step level.
    /// Exhaustion returns a typed refusal (`Err`), never `Ok`.
    pub max_qr_sweeps: usize,
}

impl TransverseOptions {
    /// Construct options for system dimension `dim` with derived sweep limit
    /// `f64::MANTISSA_DIGITS * (2 * dim)^2` (one binary64 mantissa bit per sweep per entry).
    pub fn with_tol(tol: f64, dim: usize) -> Result<Self, SiError> {
        if !tol.is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("transverse tolerance"),
            });
        }
        if tol <= 0.0 {
            return Err(SiError::value("transverse tolerance must be positive"));
        }
        if dim < 2 {
            return Err(SiError::value(
                "transverse monodromy requires at least two coordinates",
            ));
        }
        let n2 = 2 * dim;
        let sweeps = (f64::MANTISSA_DIGITS as usize)
            .checked_mul(n2)
            .and_then(|v| v.checked_mul(n2))
            .ok_or_else(|| SiError::runtime("periodic QR sweep limit overflowed"))?;
        Ok(Self {
            tol,
            max_qr_sweeps: sweeps,
        })
    }
}

/// Stability classification of the transverse monodromy `M_⊥`.
///
/// Any sector with negative transverse modes fails closed with
/// `Err(SiError::index(1, found))`, so an `Ok` result always has `Hyperbolic` modes.
#[derive(Debug, Clone, PartialEq)]
pub enum TransverseStability {
    /// All `d - 1` transverse modes are hyperbolic with stability exponents
    /// `u_j = omega_j * beta > 0` (`|det(M_⊥ - I)|^{1/2} = prod_j 2 sinh(u_j / 2)`).
    Hyperbolic {
        exponents: Vec<f64>,
        effective_omegas: Vec<f64>,
        /// Bar on each individual `u_j`. One transverse mode stores
        /// `2 tanh(u/2) * estimate`. More than one mode stores that mode's
        /// periodic-QR step bar.
        exponent_estimates: Vec<f64>,
    },
}

/// Non-perturbative transverse fluctuation determinant and stability data.
#[derive(Debug, Clone)]
pub struct TransverseDet {
    /// `−½ ln|det(M_⊥ − I)|`. For constant frequencies `{ω_j}`, equals `−Σ ln(2 sinh(βω_j/2))`.
    pub log_det_perp: f64,
    /// `ln|det B̂_⊥|`.
    pub log_dirichlet: f64,
    /// `ln|det Ĉ_⊥|`.
    pub log_neumann: f64,
    /// Sign of `det(B̂_⊥) det(Ĉ_⊥)` (`+1` for accepted hyperbolic sectors; non-positive signs are refused).
    pub sector_sign: i8,
    /// Number of negative periodic transverse Hill eigenvalues counted via
    /// half-period Sturm crossings + Steklov-Poincaré Schur inertia (`0` for index-1 instanton).
    pub transverse_negative_modes: usize,
    /// Summed bar on `log_det_perp`: half the last Neville gap, the summed
    /// directional-product roundoff propagated through the Wronskian condition,
    /// and the periodic-QR residual. It is not a proved enclosure. A transverse
    /// log-determinant is certified only when this bar is at most `1e-4`.
    pub estimate: f64,
    /// Stability exponents and effective transverse frequencies.
    pub stability: TransverseStability,
    pub products: u64,
    pub levels: usize,
    pub coarse_steps: usize,
}

impl TransverseDet {
    pub fn effective_omegas(&self) -> Option<&[f64]> {
        match &self.stability {
            TransverseStability::Hyperbolic {
                effective_omegas, ..
            } => Some(effective_omegas),
        }
    }

    pub fn stability_exponents(&self) -> Option<&[f64]> {
        match &self.stability {
            TransverseStability::Hyperbolic { exponents, .. } => Some(exponents),
        }
    }

    pub fn exponent_estimates(&self) -> Option<&[f64]> {
        match &self.stability {
            TransverseStability::Hyperbolic {
                exponent_estimates, ..
            } => Some(exponent_estimates),
        }
    }

    pub fn single_effective_omega(&self) -> Option<f64> {
        match &self.stability {
            TransverseStability::Hyperbolic {
                effective_omegas, ..
            } if effective_omegas.len() == 1 => Some(effective_omegas[0]),
            _ => None,
        }
    }

    pub fn single_stability_angle(&self) -> Option<f64> {
        match &self.stability {
            TransverseStability::Hyperbolic { exponents, .. } if exponents.len() == 1 => {
                Some(exponents[0])
            }
            _ => None,
        }
    }
}

fn finite_positive(value: f64, quantity: &'static str) -> Result<(), SiError> {
    if !value.is_finite() {
        return Err(SiError::NonFinite {
            quantity: quantity.into(),
        });
    }
    if value <= 0.0 {
        return Err(SiError::value(format!("{quantity} must be positive")));
    }
    Ok(())
}

fn finite_out(value: f64, quantity: &'static str) -> Result<(), SiError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(SiError::NonFinite {
            quantity: quantity.into(),
        })
    }
}

fn screen_inputs<X>(
    problem: &TransverseProblem<'_, X>,
    options: TransverseOptions,
) -> Result<(), SiError> {
    let d = problem.masses.len();
    if d < 2 || problem.x_zero.len() != d || problem.x_half.len() != d {
        return Err(SiError::value(
            "transverse monodromy requires at least two matching coordinates",
        ));
    }
    finite_positive(problem.beta, "beta")?;
    finite_positive(problem.omega_max, "omega_max")?;
    finite_positive(options.tol, "transverse tolerance")?;
    if options.max_qr_sweeps == 0 {
        return Err(SiError::value("periodic QR needs at least one sweep"));
    }
    if !problem.tau_star.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("tau_star"),
        });
    }
    let half = 0.5 * problem.beta;
    if !(problem.tau_star > 0.0 && problem.tau_star < half) {
        return Err(SiError::value(
            "tau_star must lie strictly inside the half period",
        ));
    }
    for &x in problem.x_zero.iter().chain(problem.x_half) {
        if !x.is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("turning point"),
            });
        }
    }
    for &m in problem.masses {
        finite_positive(m, "mass")?;
    }
    Ok(())
}

fn record_hvp_bar(rho: &mut f64, jet: &DirectionalProduct) -> Result<(), SiError> {
    if jet.value.iter().any(|v| !v.is_finite()) {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("directional product"),
        });
    }
    if !jet.scale.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("directional product scale"),
        });
    }
    if jet.scale < 0.0 {
        return Err(SiError::value(
            "directional product scale must be non-negative",
        ));
    }
    let bar = jet.roundoff();
    if !bar.is_finite() || bar < 0.0 {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("directional product roundoff"),
        });
    }
    let next = *rho + bar;
    if !next.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("summed hvp roundoff"),
        });
    }
    *rho = next;
    Ok(())
}

fn orbit_point<X>(orbit_at: &X, tau: f64, dim: usize) -> Result<Vec<f64>, SiError>
where
    X: Fn(f64) -> Vec<f64>,
{
    if !tau.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("orbit time"),
        });
    }
    let x = orbit_at(tau);
    if x.len() != dim {
        return Err(SiError::value("orbit sample length"));
    }
    if x.iter().any(|c| !c.is_finite()) {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("orbit sample"),
        });
    }
    Ok(x)
}

fn precise(value: TwoFloat) -> f64 {
    value.hi() + value.lo()
}

fn orthonormalise_precise(
    top: &mut [Vec<TwoFloat>],
    bottom: &mut [Vec<TwoFloat>],
) -> Result<TwoFloat, SiError> {
    let n = top.len();
    let mut log_det = TwoFloat::from(0.0);
    for j in 0..n {
        for _pass in 0..2 {
            for i in 0..j {
                let mut dot = TwoFloat::from(0.0);
                for a in 0..top[j].len() {
                    dot = dot + top[i][a] * top[j][a] + bottom[i][a] * bottom[j][a];
                }
                for a in 0..top[j].len() {
                    let (ti, bi) = (top[i][a], bottom[i][a]);
                    top[j][a] = top[j][a] - dot * ti;
                    bottom[j][a] = bottom[j][a] - dot * bi;
                }
            }
        }
        let mut norm2 = TwoFloat::from(0.0);
        for a in 0..top[j].len() {
            norm2 = norm2 + top[j][a] * top[j][a] + bottom[j][a] * bottom[j][a];
        }
        let norm = norm2.sqrt();
        let norm_f64 = precise(norm);
        if !(norm_f64 > 0.0) || !norm_f64.is_finite() {
            return Err(SiError::runtime(
                "a propagated fluctuation column collapsed",
            ));
        }
        let ln_norm = rgsafemath_core::ln_certified(norm);
        if !precise(ln_norm).is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("frame log determinant"),
            });
        }
        log_det = log_det + ln_norm;
        for a in 0..top[j].len() {
            top[j][a] = top[j][a] / norm;
            bottom[j][a] = bottom[j][a] / norm;
        }
    }
    if !precise(log_det).is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("frame log determinant"),
        });
    }
    Ok(log_det)
}

struct PreciseBlock {
    prev: Vec<Vec<TwoFloat>>,
    cur: Vec<Vec<TwoFloat>>,
}

type PreciseFrame = (Vec<Vec<TwoFloat>>, Vec<Vec<TwoFloat>>, TwoFloat, usize);

struct FrameLeg {
    start: f64,
    h: f64,
    steps: usize,
    dirichlet: bool,
    precise_every_dim: bool,
    track_sturm: bool,
}

struct FramePropagator<'p, 'a, X, P> {
    masses: &'a [f64],
    dim: usize,
    orbit_at: &'p X,
    pes: &'p mut P,
    products: u64,
    /// Sum of directional-product roundoff bars on this propagator.
    rho: f64,
}

impl<'p, 'a, X, P> FramePropagator<'p, 'a, X, P>
where
    X: Fn(f64) -> Vec<f64>,
    P: Pes,
{
    fn call_curvature(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let jet = self.pes.directional(x, v)?;
        if jet.value.len() != self.masses.len() {
            return Err(SiError::value("directional product length"));
        }
        record_hvp_bar(&mut self.rho, &jet)?;
        Ok(jet.value)
    }

    /// Mass-weighted curvature `M^{-1/2} H(x) M^{-1/2} y` for every column.
    fn curvature(&mut self, x: &[f64], ys: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, SiError> {
        let d = self.masses.len();
        let dim = self.dim;
        if dim != d {
            return Err(SiError::value("transverse frame dimension"));
        }
        let mut out = Vec::with_capacity(ys.len());
        for y in ys {
            if y.len() != dim {
                return Err(SiError::value("fluctuation column length"));
            }
            let mut v = vec![0.0; d];
            for ((dst, &yi), &m) in v.iter_mut().zip(y).zip(self.masses) {
                *dst = yi / m.sqrt();
            }
            let hv = self.call_curvature(x, &v)?;
            self.products = self
                .products
                .checked_add(1)
                .ok_or_else(|| SiError::runtime("HVP product count wrapped"))?;
            let mut w = vec![0.0; dim];
            for ((dst, &ha), &m) in w.iter_mut().zip(&hv).zip(self.masses) {
                *dst = ha / m.sqrt();
            }
            out.push(w);
        }
        Ok(out)
    }

    fn curvature_precise(
        &mut self,
        x: &[f64],
        ys: &[Vec<TwoFloat>],
    ) -> Result<Vec<Vec<TwoFloat>>, SiError> {
        let d = self.masses.len();
        let dim = self.dim;
        if dim != d {
            return Err(SiError::value("transverse frame dimension"));
        }
        let mut out = Vec::with_capacity(ys.len());
        for y in ys {
            if y.len() != dim {
                return Err(SiError::value("fluctuation column length"));
            }
            let mut high = vec![0.0; d];
            let mut low = vec![0.0; d];
            for a in 0..d {
                let projected = y[a] / TwoFloat::from(self.masses[a].sqrt());
                high[a] = precise(projected);
                low[a] = precise(projected - TwoFloat::from(high[a]));
            }
            let hv_high = self.call_curvature(x, &high)?;
            let hv_low = self.call_curvature(x, &low)?;
            self.products = self
                .products
                .checked_add(2)
                .ok_or_else(|| SiError::runtime("HVP product count wrapped"))?;
            let mut w = vec![TwoFloat::from(0.0); dim];
            for ((dst, (&hh, &hl)), &m) in w
                .iter_mut()
                .zip(hv_high.iter().zip(&hv_low))
                .zip(self.masses)
            {
                *dst = (TwoFloat::from(hh) + TwoFloat::from(hl)) / TwoFloat::from(m.sqrt());
            }
            out.push(w);
        }
        Ok(out)
    }

    fn run(
        &mut self,
        leg: FrameLeg,
        y0: Vec<Vec<TwoFloat>>,
        p0: Vec<Vec<TwoFloat>>,
    ) -> Result<PreciseFrame, SiError> {
        let FrameLeg {
            start,
            h,
            steps,
            dirichlet,
            precise_every_dim,
            track_sturm,
        } = leg;
        if steps == 0 {
            return Err(SiError::value("a sector leg needs at least one step"));
        }
        let dim = self.dim;
        let cols = y0.len();
        let f0 = if dirichlet {
            vec![vec![TwoFloat::from(0.0); dim]; cols]
        } else {
            let x = orbit_point(self.orbit_at, start, self.masses.len())?;
            if precise_every_dim {
                self.curvature_precise(&x, &y0)?
            } else {
                let y0_f64: Vec<Vec<f64>> = y0
                    .iter()
                    .map(|col| col.iter().copied().map(precise).collect())
                    .collect();
                self.curvature(&x, &y0_f64)?
                    .into_iter()
                    .map(|col| col.into_iter().map(TwoFloat::from).collect())
                    .collect()
            }
        };
        let mut block = PreciseBlock {
            prev: y0.clone(),
            cur: y0,
        };
        let hq = TwoFloat::from(h);
        let half_h2 = TwoFloat::from(0.5) * hq * hq;
        let h2 = hq * hq;
        for ((cur_col, p0_col), f0_col) in block.cur.iter_mut().zip(&p0).zip(&f0) {
            for ((cy, &pi), &fi) in cur_col.iter_mut().zip(p0_col).zip(f0_col) {
                if precise_every_dim {
                    *cy = *cy + hq * pi + half_h2 * fi;
                } else {
                    *cy = *cy + hq * pi + TwoFloat::from(0.5 * h * h * precise(fi));
                }
            }
        }
        let mut log_det = orthonormalise_precise(&mut block.prev, &mut block.cur)?;
        let mut sturm_crossings = 0usize;
        if track_sturm && !dirichlet {
            sturm_crossings += count_frame_crossings(&block.prev, &block.cur, cols)?;
        }
        let mut next = Vec::new();
        for n in 1..=steps {
            let x = orbit_point(self.orbit_at, start + h * n as f64, self.masses.len())?;
            let f = if precise_every_dim || dim == 1 {
                self.curvature_precise(&x, &block.cur)?
            } else {
                let current: Vec<Vec<f64>> = block
                    .cur
                    .iter()
                    .map(|column| column.iter().copied().map(precise).collect())
                    .collect();
                self.curvature(&x, &current)?
                    .into_iter()
                    .map(|column| column.into_iter().map(TwoFloat::from).collect())
                    .collect()
            };
            next = f
                .iter()
                .zip(block.cur.iter().zip(&block.prev))
                .map(|(f_col, (cur_col, prev_col))| {
                    f_col
                        .iter()
                        .zip(cur_col.iter().zip(prev_col))
                        .map(|(&fi, (&ci, &pi))| {
                            if precise_every_dim {
                                TwoFloat::from(2.0) * ci - pi + h2 * fi
                            } else {
                                TwoFloat::from(2.0) * ci - pi + TwoFloat::from(h * h) * fi
                            }
                        })
                        .collect()
                })
                .collect();
            if track_sturm && n < steps && (!dirichlet || n > 1) {
                sturm_crossings += count_frame_crossings(&block.cur, &next, cols)?;
            }
            if n < steps {
                block.prev = std::mem::take(&mut block.cur);
                block.cur = std::mem::take(&mut next);
                log_det = log_det + orthonormalise_precise(&mut block.prev, &mut block.cur)?;
            }
        }
        let mut y = block.cur;
        let two_h = if precise_every_dim {
            TwoFloat::from(2.0) * hq
        } else {
            TwoFloat::from(2.0 * h)
        };
        let mut p: Vec<Vec<TwoFloat>> = next
            .iter()
            .zip(&block.prev)
            .map(|(next_col, prev_col)| {
                next_col
                    .iter()
                    .zip(prev_col)
                    .map(|(&ni, &pi)| (ni - pi) / two_h)
                    .collect()
            })
            .collect();
        log_det = log_det + orthonormalise_precise(&mut y, &mut p)?;
        Ok((y, p, log_det, sturm_crossings))
    }
}

fn count_frame_crossings(
    prev: &[Vec<TwoFloat>],
    cur: &[Vec<TwoFloat>],
    cols: usize,
) -> Result<usize, SiError> {
    if cols == 0 {
        return Ok(0);
    }
    let dim = prev[0].len();
    let frob_norm = |cols_slice: &[Vec<TwoFloat>]| -> f64 {
        cols_slice
            .iter()
            .flat_map(|col| col.iter())
            .map(|&v| {
                let x = precise(v);
                x * x
            })
            .sum::<f64>()
            .sqrt()
    };
    let norm_prev = frob_norm(prev);
    let norm_cur = frob_norm(cur);
    let entry_round = ((dim + 2) as f64) * f64::EPSILON * norm_prev * norm_cur;
    if !entry_round.is_finite() || !norm_prev.is_finite() || !norm_cur.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("sturm rounding"),
        });
    }
    if cols == 1 {
        let dot_f = prev[0]
            .iter()
            .zip(&cur[0])
            .map(|(&a, &b)| precise(a) * precise(b))
            .sum::<f64>();
        if !dot_f.is_finite() || dot_f.abs() <= entry_round {
            return Err(SiError::runtime(format!(
                "Sturm frame dot product {dot_f:.3e} lies inside rounding enclosure ±{entry_round:.3e}"
            )));
        }
        return Ok(usize::from(dot_f < -entry_round));
    }
    let mut gram = vec![0.0; cols * cols];
    for i in 0..cols {
        for j in i..cols {
            let sij: f64 = prev[i]
                .iter()
                .zip(&cur[j])
                .map(|(&a, &b)| precise(a) * precise(b))
                .sum();
            let sji: f64 = prev[j]
                .iter()
                .zip(&cur[i])
                .map(|(&a, &b)| precise(a) * precise(b))
                .sum();
            let mean = 0.5 * (sij + sji);
            gram[i * cols + j] = mean;
            gram[j * cols + i] = mean;
        }
    }
    // Weyl eigenvalue perturbation bound: ||Delta G||_F <= cols * entry_round.
    let margin = (cols as f64) * entry_round;
    if !margin.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("sturm rounding"),
        });
    }
    let evals = linalg::eigvalsh_values(&gram, cols)?;
    let mut neg = 0usize;
    for v in evals {
        if !v.is_finite() || v.abs() <= margin {
            return Err(SiError::runtime(format!(
                "Sturm crossing Gram eigenvalue {v:.3e} lies inside rounding enclosure ±{margin:.3e}"
            )));
        }
        if v < -margin {
            neg += 1;
        }
    }
    Ok(neg)
}

fn neville_step(
    table: &mut Vec<TwoFloat>,
    h2: &[TwoFloat],
    value: TwoFloat,
) -> Result<Option<TwoFloat>, SiError> {
    if !precise(value).is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("neville sample"),
        });
    }
    let previous = table.first().copied();
    table.push(value);
    let top = table.len() - 1;
    for i in (0..top).rev() {
        let denom = h2[i] - h2[top];
        let denom_f = precise(denom);
        if denom_f == 0.0 || !denom_f.is_finite() {
            return Err(SiError::runtime("neville nodes are not separated"));
        }
        table[i] = table[i + 1] + (table[i + 1] - table[i]) * h2[top] / denom;
        if !precise(table[i]).is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("neville extrapolant"),
            });
        }
    }
    Ok(previous)
}

fn complement_precise(q: &[Vec<TwoFloat>], dim: usize) -> Result<Vec<TwoFloat>, SiError> {
    let kept = dim
        .checked_sub(q.len())
        .ok_or_else(|| SiError::value("more zero modes than propagated directions"))?;
    let mut basis = q.to_vec();
    let mut columns = Vec::with_capacity(kept);
    while columns.len() < kept {
        let mut best: Option<(f64, TwoFloat, Vec<TwoFloat>)> = None;
        for axis in 0..dim {
            let mut candidate = vec![TwoFloat::from(0.0); dim];
            candidate[axis] = TwoFloat::from(1.0);
            for _pass in 0..2 {
                for vector in &basis {
                    let projection = vector
                        .iter()
                        .zip(&candidate)
                        .fold(TwoFloat::from(0.0), |sum, (a, b)| sum + *a * *b);
                    for i in 0..dim {
                        candidate[i] = candidate[i] - projection * vector[i];
                    }
                }
            }
            let norm2 = candidate
                .iter()
                .fold(TwoFloat::from(0.0), |sum, value| sum + *value * *value);
            let norm2_f64 = precise(norm2);
            let improves = match &best {
                Some((old, _, _)) => norm2_f64 > *old,
                None => true,
            };
            if improves {
                best = Some((norm2_f64, norm2, candidate));
            }
        }
        let (norm2_f64, norm2, mut column) =
            best.ok_or_else(|| SiError::runtime("the complement has no coordinate candidate"))?;
        if !(norm2_f64 > 0.0) || !norm2_f64.is_finite() {
            return Err(SiError::runtime(
                "the complement lost its independent direction",
            ));
        }
        let norm = norm2.sqrt();
        for value in &mut column {
            *value = *value / norm;
        }
        basis.push(column.clone());
        columns.push(column);
    }
    let mut out = vec![TwoFloat::from(0.0); dim * kept];
    for (j, column) in columns.iter().enumerate() {
        for i in 0..dim {
            out[i * kept + j] = column[i];
        }
    }
    Ok(out)
}

fn tf(x: f64) -> TwoFloat {
    TwoFloat::from(x)
}

/// `asinh(exp(ln_x))` split at `ln_x = 0` (`x = 1`).
/// A large positive `ln_x` stays finite, and a negative `ln_x` does not subtract
/// close quantities.
fn log_domain_asinh_exp(ln_x: f64) -> f64 {
    if ln_x >= 0.0 {
        let e_neg2 = rgsafemath_core::exp_certified(-2.0 * ln_x);
        let root_m1 = e_neg2 / ((1.0 + e_neg2).sqrt() + 1.0);
        ln_x + std::f64::consts::LN_2 + rgsafemath_core::ln1p_certified(0.5 * root_m1)
    } else {
        let e_pos = rgsafemath_core::exp_certified(ln_x);
        let e_pos2 = e_pos * e_pos;
        rgsafemath_core::ln1p_certified(e_pos + e_pos2 / ((1.0 + e_pos2).sqrt() + 1.0))
    }
}

fn unit_acceleration<P: Pes>(
    pes: &mut P,
    x: &[f64],
    masses: &[f64],
) -> Result<(Vec<TwoFloat>, f64), SiError> {
    let d = masses.len();
    let eval = pes.evaluate(x, 1, d, 1);
    let grad = eval
        .gradient
        .ok_or_else(|| SiError::runtime("turning-point gradient missing"))?;
    if grad.len() != d {
        return Err(SiError::value("turning-point gradient length mismatch"));
    }
    let mut a = Vec::with_capacity(d);
    let mut norm2 = tf(0.0);
    let mut max_mw = 0.0_f64;
    for i in 0..d {
        if !grad[i].is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("turning-point gradient"),
            });
        }
        let val = tf(grad[i]) / tf(masses[i].sqrt());
        let mag = precise(val.abs());
        if !mag.is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("turning-point acceleration"),
            });
        }
        if mag > max_mw {
            max_mw = mag;
        }
        norm2 += val * val;
        a.push(val);
    }
    let norm = norm2.sqrt();
    let norm_f = precise(norm);
    // Forward-error floor: each squared term in ||a||^2 incurs <= 2 * eps * max_mw^2;
    // reject if norm falls within roundoff of the component scale.
    let forward_floor = ((d as f64) * f64::EPSILON).sqrt() * max_mw;
    if norm_f <= 0.0 || !norm_f.is_finite() || norm_f <= forward_floor {
        return Err(SiError::runtime(
            "turning-point acceleration vanished within forward roundoff",
        ));
    }
    for val in &mut a {
        *val /= norm;
    }
    Ok((a, norm_f))
}

/// Signed `(ln|det A|, sign(det A), cond(A))` in `TwoFloat` via partial-pivoted elimination.
fn lu_logabs_signed_precise(a: &[TwoFloat], n: usize) -> Result<(TwoFloat, i8, f64), SiError> {
    if n == 0 {
        return Ok((tf(0.0), 1, 1.0));
    }
    if n == 1 {
        let mag = a[0].abs();
        let mag_f = precise(mag);
        if mag_f <= 0.0 || !mag_f.is_finite() {
            return Err(SiError::runtime(
                "the transverse Wronskian vanished (conjugate/bifurcation point)",
            ));
        }
        let sgn = if precise(a[0]) >= 0.0 { 1 } else { -1 };
        return Ok((rgsafemath_core::ln_certified(mag), sgn, 1.0));
    }
    let mut m = a.to_vec();
    let mut sgn: i8 = 1;
    let mut logabs = tf(0.0);
    for col in 0..n {
        let mut piv = col;
        let mut best = precise(m[col * n + col].abs());
        for row in (col + 1)..n {
            let v = precise(m[row * n + col].abs());
            if v > best {
                best = v;
                piv = row;
            }
        }
        if best <= 0.0 || !best.is_finite() {
            return Err(SiError::runtime(
                "the transverse Wronskian is singular (bifurcation point)",
            ));
        }
        if piv != col {
            for c in 0..n {
                m.swap(col * n + c, piv * n + c);
            }
            sgn = -sgn;
        }
        let diag = m[col * n + col];
        if precise(diag) < 0.0 {
            sgn = -sgn;
        }
        logabs += rgsafemath_core::ln_certified(diag.abs());
        for row in (col + 1)..n {
            let factor = m[row * n + col] / diag;
            for c in col..n {
                let v = m[col * n + c];
                m[row * n + c] -= factor * v;
            }
        }
    }
    let a_f64: Vec<f64> = a.iter().copied().map(precise).collect();
    let (_, sv) = linalg::svd_thin(&a_f64, n, n)?;
    if sv.len() != n {
        return Err(SiError::runtime(
            "wronskian singular values were incomplete",
        ));
    }
    let s_max = sv[0];
    let s_min = sv[n - 1];
    if s_min <= 0.0 || !s_min.is_finite() || !s_max.is_finite() {
        return Err(SiError::runtime(
            "the transverse Wronskian smallest singular value vanished",
        ));
    }
    let cond = s_max / s_min;
    if !cond.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("wronskian condition"),
        });
    }
    Ok((logabs, sgn, cond))
}

fn basis_columns(basis: &[TwoFloat], d: usize, cols: usize, sign: f64) -> Vec<Vec<TwoFloat>> {
    let s = tf(sign);
    (0..cols)
        .map(|j| (0..d).map(|i| s * basis[i * cols + j]).collect())
        .collect()
}

fn unit_velocity_at<X>(
    orbit_at: &X,
    masses: &[f64],
    tau: f64,
    delta: f64,
) -> Result<Vec<TwoFloat>, SiError>
where
    X: Fn(f64) -> Vec<f64>,
{
    if !delta.is_finite() || delta == 0.0 {
        return Err(SiError::value("orbit velocity probe is degenerate"));
    }
    let d = masses.len();
    let xp = orbit_point(orbit_at, tau + delta, d)?;
    let xm = orbit_point(orbit_at, tau - delta, d)?;
    let mut v = Vec::with_capacity(d);
    let mut n2 = tf(0.0);
    let mut max_c = 0.0_f64;
    for ((&p, &m_val), &mass) in xp.iter().zip(&xm).zip(masses) {
        let val = (tf(p) - tf(m_val)) * tf(mass.sqrt());
        let mag = precise(val.abs());
        if !mag.is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("orbit velocity"),
            });
        }
        if mag > max_c {
            max_c = mag;
        }
        n2 += val * val;
        v.push(val);
    }
    let norm = n2.sqrt();
    let norm_f = precise(norm);
    let round = ((d as f64) * f64::EPSILON).sqrt() * max_c;
    if !norm_f.is_finite() || !round.is_finite() || norm_f <= round || norm_f <= 0.0 {
        return Err(SiError::runtime(
            "degenerate orbit velocity at the matching slice",
        ));
    }
    for c in &mut v {
        *c /= norm;
    }
    Ok(v)
}

/// Count negative eigenvalues of the symmetric Steklov-Poincaré Schur complement
/// `S = sym(B_f A_f^{-1} - B_b A_b^{-1})` at the matching slice `tau*`.
fn schur_interface_negative_modes(
    e_star: &[TwoFloat],
    d: usize,
    cols: usize,
    yf: &[Vec<TwoFloat>],
    pf: &[Vec<TwoFloat>],
    yb: &[Vec<TwoFloat>],
    pb: &[Vec<TwoFloat>],
) -> Result<usize, SiError> {
    let project_block = |src: &[Vec<TwoFloat>]| -> Vec<f64> {
        let mut mat = vec![0.0; cols * cols];
        for r in 0..cols {
            for c in 0..cols {
                let mut sum = tf(0.0);
                for a in 0..d {
                    sum += e_star[a * cols + r] * src[c][a];
                }
                mat[r * cols + c] = precise(sum);
            }
        }
        mat
    };
    let af = project_block(yf);
    let bf = project_block(pf);
    let ab = project_block(yb);
    let bb = project_block(pb);

    // Solve A_f^T M_f^T = B_f^T and A_b^T M_b^T = B_b^T via linalg::solve column by column.
    let transpose_sq = |m: &[f64]| -> Vec<f64> {
        let mut t = vec![0.0; cols * cols];
        for i in 0..cols {
            for j in 0..cols {
                t[i * cols + j] = m[j * cols + i];
            }
        }
        t
    };
    let af_t = transpose_sq(&af);
    let ab_t = transpose_sq(&ab);
    let mut mf_t = vec![0.0; cols * cols];
    let mut mb_t = vec![0.0; cols * cols];
    for i in 0..cols {
        let rf: Vec<f64> = (0..cols).map(|j| bf[i * cols + j]).collect();
        let rb: Vec<f64> = (0..cols).map(|j| bb[i * cols + j]).collect();
        let sf = linalg::solve(&af_t, cols, &rf).map_err(|_| {
            SiError::runtime("Dirichlet/Neumann frame became singular at the matching slice")
        })?;
        let sb = linalg::solve(&ab_t, cols, &rb).map_err(|_| {
            SiError::runtime("Dirichlet/Neumann frame became singular at the matching slice")
        })?;
        for j in 0..cols {
            mf_t[i * cols + j] = sf[j];
            mb_t[i * cols + j] = sb[j];
        }
    }
    // S_ij = 0.5 * (mf_t[j,i] + mf_t[i,j] - mb_t[j,i] - mb_t[i,j])
    // Estimate linear-solve forward error via one residual correction step:
    // A^T z = b - A^T m_hat, and combine with symmetric dsyevd/matrix rounding
    // under Weyl's theorem.
    let frob = |m: &[f64]| -> f64 { m.iter().map(|&v| v * v).sum::<f64>().sqrt() };
    let residual_corr = |a_t: &[f64], b: &[f64], m_t: &[f64]| -> Result<f64, SiError> {
        let mut corr2 = 0.0_f64;
        for i in 0..cols {
            let mut res = vec![0.0; cols];
            for r in 0..cols {
                let mut ax = 0.0;
                for c in 0..cols {
                    ax += a_t[r * cols + c] * m_t[i * cols + c];
                }
                res[r] = b[i * cols + r] - ax;
            }
            let z = linalg::solve(a_t, cols, &res).map_err(|_| {
                SiError::runtime("Dirichlet/Neumann frame became singular at the matching slice")
            })?;
            corr2 += z.iter().map(|&v| v * v).sum::<f64>();
        }
        Ok(corr2.sqrt())
    };
    let zf_norm = residual_corr(&af_t, &bf, &mf_t)?;
    let zb_norm = residual_corr(&ab_t, &bb, &mb_t)?;

    let mut s_mat = vec![0.0; cols * cols];
    for i in 0..cols {
        for j in i..cols {
            let val = 0.5
                * ((mf_t[j * cols + i] + mf_t[i * cols + j])
                    - (mb_t[j * cols + i] + mb_t[i * cols + j]));
            s_mat[i * cols + j] = val;
            s_mat[j * cols + i] = val;
        }
    }
    let s_scale = frob(&s_mat) + frob(&mf_t) + frob(&mb_t);
    let margin = zf_norm + zb_norm + ((4 * cols + 4) as f64) * f64::EPSILON * s_scale;
    if !margin.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("schur margin"),
        });
    }
    if cols == 1 {
        let v = s_mat[0];
        if !v.is_finite() || v.abs() <= margin {
            return Err(SiError::runtime(format!(
                "Steklov-Poincare Schur scalar {v:.3e} lies inside error enclosure ±{margin:.3e}"
            )));
        }
        return Ok(usize::from(v < -margin));
    }
    let evals = linalg::eigvalsh_values(&s_mat, cols)?;
    let mut neg = 0usize;
    for v in evals {
        if !v.is_finite() || v.abs() <= margin {
            return Err(SiError::runtime(format!(
                "Steklov-Poincare Schur eigenvalue {v:.3e} lies inside error enclosure ±{margin:.3e}"
            )));
        }
        if v < -margin {
            neg += 1;
        }
    }
    Ok(neg)
}

fn sector_transverse_once<X, P>(
    prop: &mut FramePropagator<'_, '_, X, P>,
    beta: f64,
    e0: &[TwoFloat],
    e1: &[TwoFloat],
    n_steps: usize,
    n_star: usize,
    dirichlet: bool,
) -> Result<(TwoFloat, i8, f64, usize), SiError>
where
    X: Fn(f64) -> Vec<f64>,
    P: Pes,
{
    let d = prop.masses.len();
    let cols = d - 1;
    let half = 0.5 * beta;
    let h = half / n_steps as f64;
    let tau_star = h * n_star as f64;
    let zero = vec![vec![tf(0.0); d]; cols];
    let (y0, p0, yb0, pb0) = if dirichlet {
        (
            zero.clone(),
            basis_columns(e0, d, cols, 1.0),
            zero,
            basis_columns(e1, d, cols, -1.0),
        )
    } else {
        (
            basis_columns(e0, d, cols, 1.0),
            zero.clone(),
            basis_columns(e1, d, cols, 1.0),
            zero,
        )
    };
    let (yf, pf, ln_f, sturm_f) = prop.run(
        FrameLeg {
            start: 0.0,
            h,
            steps: n_star,
            dirichlet,
            precise_every_dim: true,
            track_sturm: true,
        },
        y0,
        p0,
    )?;
    let (yb, pb, ln_b, sturm_b) = prop.run(
        FrameLeg {
            start: half,
            h: -h,
            steps: n_steps - n_star,
            dirichlet,
            precise_every_dim: true,
            track_sturm: true,
        },
        yb0,
        pb0,
    )?;
    let mut omega = vec![tf(0.0); cols * cols];
    for i in 0..cols {
        for j in 0..cols {
            let mut s = tf(0.0);
            for a in 0..d {
                s += yf[i][a] * pb[j][a] - pf[i][a] * yb[j][a];
            }
            omega[i * cols + j] = s;
        }
    }
    let (ln_omega, sgn, cond) = lu_logabs_signed_precise(&omega, cols)?;
    let t_star = unit_velocity_at(prop.orbit_at, prop.masses, tau_star, 0.25 * h)?;
    let e_star = complement_precise(&[t_star], d)?;
    let iface_neg = schur_interface_negative_modes(&e_star, d, cols, &yf, &pf, &yb, &pb)?;
    Ok((
        ln_f + ln_b + ln_omega,
        sgn,
        cond,
        sturm_f + sturm_b + iface_neg,
    ))
}

struct SymplecticOrbit<'a, X, P> {
    orbit_at: &'a X,
    pes: &'a mut P,
    masses: &'a [f64],
    products: u64,
    /// Sum of `jet.roundoff()` over the directional products in these blocks.
    rho: f64,
}

/// 4th-order Yoshida symplectic step for `y'' = W_hat(x(tau)) y` over `[t, t + dt]`.
fn yoshida_segment<X, P>(
    ctx: &mut SymplecticOrbit<'_, X, P>,
    t_start: f64,
    dt: f64,
    substeps: usize,
) -> Result<Vec<f64>, SiError>
where
    X: Fn(f64) -> Vec<f64>,
    P: Pes,
{
    let d = ctx.masses.len();
    let n2 = 2 * d;
    let sqrt_m: Vec<f64> = ctx.masses.iter().map(|m| m.sqrt()).collect();
    let mut y = vec![vec![0.0; d]; n2];
    let mut p = vec![vec![0.0; d]; n2];
    for col in 0..d {
        y[col][col] = 1.0;
        p[d + col][col] = 1.0;
    }
    let cbrt2 = rgsafemath_core::cbrt_certified(2.0_f64);
    let w1 = 1.0 / (2.0 - cbrt2);
    let w0 = -cbrt2 / (2.0 - cbrt2);
    let stage_weights = [w1, w0, w1];
    let h = dt / substeps as f64;
    let mut t = t_start;
    for _ in 0..substeps {
        for &w in &stage_weights {
            let delta = w * h;
            let half_delta = 0.5 * delta;
            for col in 0..n2 {
                for (yc, pc) in y[col].iter_mut().zip(&p[col]) {
                    *yc += half_delta * pc;
                }
            }
            let x_mid = orbit_point(ctx.orbit_at, t + half_delta, d)?;
            for col in 0..n2 {
                if y[col].iter().any(|yi| !yi.is_finite())
                    || p[col].iter().any(|pi| !pi.is_finite())
                {
                    return Err(SiError::NonFinite {
                        quantity: std::borrow::Cow::Borrowed("yoshida column"),
                    });
                }
                let y_norm = y[col].iter().map(|&yi| yi * yi).sum::<f64>().sqrt();
                if !y_norm.is_finite() {
                    return Err(SiError::NonFinite {
                        quantity: std::borrow::Cow::Borrowed("yoshida column"),
                    });
                }
                if y_norm == 0.0 {
                    return Err(SiError::runtime("yoshida position column vanished"));
                }
                let v: Vec<f64> = (0..d).map(|i| (y[col][i] / y_norm) / sqrt_m[i]).collect();
                let jet = ctx.pes.directional(&x_mid, &v)?;
                if jet.value.len() != d {
                    return Err(SiError::value("directional product length"));
                }
                ctx.products = ctx
                    .products
                    .checked_add(1)
                    .ok_or_else(|| SiError::runtime("HVP product count wrapped"))?;
                record_hvp_bar(&mut ctx.rho, &jet)?;
                for ((pc, &jv), &sm) in p[col].iter_mut().zip(&jet.value).zip(&sqrt_m) {
                    *pc += delta * ((jv * y_norm) / sm);
                }
            }
            for col in 0..n2 {
                for (yc, pc) in y[col].iter_mut().zip(&p[col]) {
                    *yc += half_delta * pc;
                }
            }
            t += delta;
        }
    }
    let mut mat = vec![0.0; n2 * n2];
    for col in 0..n2 {
        for i in 0..d {
            mat[i * n2 + col] = y[col][i];
            mat[(d + i) * n2 + col] = p[col][i];
        }
    }
    if mat.iter().any(|v| !v.is_finite()) {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("yoshida monodromy block"),
        });
    }
    Ok(mat)
}

/// Householder QR of an `n × n` row-major matrix `A = Q * R`.
fn householder_qr(a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    if n == 0 || a.len() != n * n {
        return Err(SiError::value("householder matrix has the wrong shape"));
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("householder matrix"),
        });
    }
    let mut r = a.to_vec();
    let mut q = vec![0.0; n * n];
    for i in 0..n {
        q[i * n + i] = 1.0;
    }
    for k in 0..n {
        let mut norm2 = 0.0;
        for i in k..n {
            norm2 += r[i * n + k] * r[i * n + k];
        }
        let norm = norm2.sqrt();
        if norm == 0.0 {
            continue;
        }
        let alpha = if r[k * n + k] >= 0.0 { -norm } else { norm };
        let mut v = vec![0.0; n - k];
        v[0] = r[k * n + k] - alpha;
        for i in 1..(n - k) {
            v[i] = r[(k + i) * n + k];
        }
        let v_norm2: f64 = v.iter().map(|x| x * x).sum();
        if v_norm2 == 0.0 {
            continue;
        }
        let beta = 2.0 / v_norm2;
        for j in k..n {
            let mut dot = 0.0;
            for i in 0..(n - k) {
                dot += v[i] * r[(k + i) * n + j];
            }
            for i in 0..(n - k) {
                r[(k + i) * n + j] -= beta * dot * v[i];
            }
        }
        for i in 0..n {
            let mut dot = 0.0;
            for j in 0..(n - k) {
                dot += q[i * n + (k + j)] * v[j];
            }
            for j in 0..(n - k) {
                q[i * n + (k + j)] -= beta * dot * v[j];
            }
        }
    }
    // Enforce non-negative diagonal on R so Q_end never acquires arbitrary column sign flips.
    for k in 0..n {
        if r[k * n + k] < 0.0 {
            for j in k..n {
                r[k * n + j] = -r[k * n + j];
            }
            for i in 0..n {
                q[i * n + k] = -q[i * n + k];
            }
        }
    }
    if q.iter().chain(&r).any(|v| !v.is_finite()) {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("householder factor"),
        });
    }
    Ok((q, r))
}

fn matmul_sq(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for k in 0..n {
            let aik = a[i * n + k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..n {
                out[i * n + j] += aik * b[k * n + j];
            }
        }
    }
    out
}

fn mat_t_mul_sq(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for k in 0..n {
            let aki = a[k * n + i];
            for j in 0..n {
                out[i * n + j] += aki * b[k * n + j];
            }
        }
    }
    out
}

struct QrSpectrum {
    modes: Vec<(f64, bool, bool)>,
}

/// Return the spectrum only when orthogonal iteration has separated
/// directions whose growth factors cannot safely share a dense product.
fn extract_periodic_qr_spectrum(
    q_cur: &[f64],
    q_end: &[f64],
    r_list: &[Vec<f64>],
    n2: usize,
) -> Result<Option<QrSpectrum>, SiError> {
    let q_overlap = mat_t_mul_sq(q_cur, q_end, n2);
    let mut diag_sums = vec![0.0; n2];
    for r_k in r_list {
        for i in 0..n2 {
            let v = r_k[i * n2 + i].abs();
            if v <= 0.0 || !v.is_finite() {
                return Err(SiError::runtime(
                    "periodic QR encountered a singular monodromy factor",
                ));
            }
            diag_sums[i] += rgsafemath_core::ln_certified(v);
        }
    }

    // A common rescaling prevents overflow but cannot preserve a contracting
    // multiplier mixed with an expanding one. Reserve half the significand
    // for the dense eigensolve. Only the overlap determines subspace cuts.
    let decouple_tol = n2 as f64 * f64::EPSILON.sqrt();
    let safe_span = -0.5 * rgsafemath_core::ln_certified(f64::EPSILON);
    let mut cuts = vec![0usize];
    let mut cluster_start = 0usize;
    for cut in 1..n2 {
        let mut off_max = 0.0_f64;
        for i in cluster_start..cut {
            for j in cut..n2 {
                for entry in [q_overlap[i * n2 + j], q_overlap[j * n2 + i]] {
                    if !entry.is_finite() {
                        return Err(SiError::NonFinite {
                            quantity: std::borrow::Cow::Borrowed("periodic overlap"),
                        });
                    }
                    let mag = entry.abs();
                    if mag > off_max {
                        off_max = mag;
                    }
                }
            }
        }
        if off_max <= decouple_tol {
            cuts.push(cut);
            cluster_start = cut;
        }
    }
    cuts.push(n2);

    for win in cuts.windows(2) {
        let cluster = &diag_sums[win[0]..win[1]];
        let hi = cluster.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lo = cluster.iter().copied().fold(f64::INFINITY, f64::min);
        if hi - lo >= safe_span {
            return Ok(None);
        }
    }

    let k_total = r_list.len();
    let mut eigs_out = Vec::with_capacity(n2);
    for win in cuts.windows(2) {
        let a = win[0];
        let b = win[1];
        let r = b - a;
        if r == 1 {
            eigs_out.push((diag_sums[a], false, false));
        } else {
            let s_avg = diag_sums[a..b].iter().sum::<f64>() / r as f64;
            let scale_k = rgsafemath_core::exp_certified(-s_avg / k_total as f64);
            let mut prod = vec![0.0; r * r];
            for i in 0..r {
                for j in 0..r {
                    prod[i * r + j] = q_overlap[(a + i) * n2 + (a + j)];
                }
            }
            for r_k in r_list.iter().rev() {
                let mut sub = vec![0.0; r * r];
                for i in 0..r {
                    for j in 0..r {
                        sub[i * r + j] = r_k[(a + i) * n2 + (a + j)] * scale_k;
                    }
                }
                prod = matmul_sq(&prod, &sub, r);
            }
            let (wr, wi) = linalg::eigvals(&prod, r)?;
            for (re, im) in wr.into_iter().zip(wi) {
                let mag = rgsafemath_core::hypot_certified(re, im);
                if mag <= 0.0 || !mag.is_finite() {
                    return Err(SiError::runtime("periodic QR cluster eigenvalue vanished"));
                }
                let is_complex = im.abs() > (r as f64) * f64::EPSILON * mag;
                eigs_out.push((
                    rgsafemath_core::ln_certified(mag) + s_avg,
                    is_complex && re > 0.0,
                    is_complex && re <= 0.0,
                ));
            }
        }
    }
    Ok(Some(QrSpectrum { modes: eigs_out }))
}

/// Run Periodic Orthogonal Iteration at fixed `substeps` until the decoupled
/// cluster spectrum settles within `conv_tol`.
fn periodic_qr_at_substeps<X, P>(
    problem: &TransverseProblem<'_, X>,
    pes: &mut P,
    panels: usize,
    substeps: usize,
    conv_tol: f64,
    max_sweeps: usize,
    products: &mut u64,
    rho: &mut f64,
) -> Result<(Vec<f64>, f64, f64), SiError>
where
    X: Fn(f64) -> Vec<f64>,
    P: Pes,
{
    let d = problem.masses.len();
    let d_perp = d - 1;
    let n2 = 2 * d;
    let half = 0.5 * problem.beta;
    let k_half = panels;
    panel_storage(k_half, d)?;
    let full = k_half
        .checked_mul(2)
        .ok_or_else(|| SiError::runtime("transverse panel storage overflowed"))?;
    // panels = ceil(omega_max * half), so each segment has omega_max * dt <= 1.
    let dt = half / k_half as f64;

    let mut ctx = SymplecticOrbit {
        orbit_at: &problem.orbit_at,
        pes,
        masses: problem.masses,
        products: *products,
        rho: *rho,
    };
    let mut half_blocks = Vec::with_capacity(k_half);
    for k in 0..k_half {
        half_blocks.push(yoshida_segment(&mut ctx, dt * k as f64, dt, substeps)?);
    }
    *products = ctx.products;
    *rho = ctx.rho;

    // Full period [0, beta] via time reversal x(beta - tau) = x(tau):
    // M_{rev} = R M^{-1} R = [[D^T, B^T], [C^T, A^T]] for symplectic M = [[A, B], [C, D]].
    let mut blocks = Vec::with_capacity(full);
    blocks.extend(half_blocks.iter().cloned());
    for m in half_blocks.iter().rev() {
        let mut rev = vec![0.0; n2 * n2];
        for i in 0..d {
            for j in 0..d {
                rev[i * n2 + j] = m[(d + j) * n2 + (d + i)];
                rev[i * n2 + (d + j)] = m[j * n2 + (d + i)];
                rev[(d + i) * n2 + j] = m[(d + j) * n2 + i];
                rev[(d + i) * n2 + (d + j)] = m[j * n2 + i];
            }
        }
        blocks.push(rev);
    }

    // Seed Q_0 with deterministic orthonormal DCT-II matrix.
    let mut q_cur = vec![0.0; n2 * n2];
    for j in 0..n2 {
        let scale = if j == 0 {
            (1.0 / n2 as f64).sqrt()
        } else {
            (2.0 / n2 as f64).sqrt()
        };
        for i in 0..n2 {
            q_cur[i * n2 + j] = scale
                * rgsafemath_core::cos_certified(PI * (j as f64) * (i as f64 + 0.5) / n2 as f64);
        }
    }

    let mut prev_sorted: Option<Vec<f64>> = None;
    for _ in 0..max_sweeps {
        let mut q = q_cur.clone();
        let mut r_list = Vec::with_capacity(blocks.len());
        for blk in &blocks {
            let z = matmul_sq(blk, &q, n2);
            if z.iter().any(|v| !v.is_finite()) {
                return Err(SiError::NonFinite {
                    quantity: std::borrow::Cow::Borrowed("periodic block product"),
                });
            }
            let (q_next, r_k) = householder_qr(&z, n2)?;
            q = q_next;
            r_list.push(r_k);
        }
        let q_end = q;
        let spec = extract_periodic_qr_spectrum(&q_cur, &q_end, &r_list, n2)?;
        q_cur = q_end;

        // Sort eigenvalues descending in ln|mu|; extract candidate hyperbolic exponents.
        let Some(spec) = spec else {
            // The orthogonal basis advances even when the spectrum is unresolved.
            // Compare only consecutive, resolved sweeps.
            prev_sorted = None;
            continue;
        };
        let mut sorted = spec.modes;
        sorted.sort_by(|a, b| b.0.total_cmp(&a.0));
        let vals: Vec<f64> = sorted.iter().map(|x| x.0).collect();

        // Any complex pair may appear ONLY in the central 2 longitudinal Jordan slots
        // (indices d_perp and d_perp + 1 in the symmetric spectrum).
        // Any complex pair or Jordan-rotated longitudinal block may appear ONLY
        // in the central 2 longitudinal slots (indices d_perp and d_perp + 1).
        let outer_complex = sorted[..d_perp]
            .iter()
            .chain(&sorted[(d_perp + 2)..])
            .any(|x| x.1 || x.2);

        if let Some(prev) = &prev_sorted {
            let mut shift = 0.0_f64;
            for (a, b) in vals.iter().zip(prev) {
                let diff = (a - b).abs();
                if !diff.is_finite() {
                    return Err(SiError::NonFinite {
                        quantity: std::borrow::Cow::Borrowed("periodic exponent shift"),
                    });
                }
                if diff > shift {
                    shift = diff;
                }
            }
            if shift <= conv_tol {
                if outer_complex {
                    return Err(SiError::runtime(format!(
                            "multi-dimensional transverse monodromy has a complex transverse pair: sorted={sorted:?}"
                        )));
                }
                let mut exps: Vec<f64> = vals[..d_perp].to_vec();
                // Sort ascending to match ascending saddle_modes order.
                exps.sort_by(|a, b| a.total_cmp(b));
                for &u in &exps {
                    if u <= 0.0 || !u.is_finite() {
                        return Err(SiError::runtime(format!(
                            "non-positive transverse stability exponent {u:.3e} in d >= 3"
                        )));
                    }
                }
                return Ok((exps, dt / substeps as f64, shift));
            }
        }
        prev_sorted = Some(vals);
    }
    Err(SiError::runtime(format!(
        "periodic QR did not decouple/converge within max_sweeps={max_sweeps}"
    )))
}

struct PeriodicQrModes {
    exponents: Vec<f64>,
    effective_omegas: Vec<f64>,
    step_estimates: Vec<f64>,
    det_residual: f64,
}

struct PeriodicQrConfig {
    log_det_perp: f64,
    gy_est: f64,
    min_mass: f64,
    panels: usize,
    options: TransverseOptions,
}

/// Extract all `d - 1` individual transverse stability exponents `u_j` for `d >= 3`
/// by adaptively doubling Yoshida substeps until both exponent step changes and
/// the `log_det_perp` consistency match `tol`.
fn periodic_qr_stability_exponents<X, P>(
    problem: &TransverseProblem<'_, X>,
    pes: &mut P,
    cfg: PeriodicQrConfig,
    products: &mut u64,
    rho: &mut f64,
) -> Result<PeriodicQrModes, SiError>
where
    X: Fn(f64) -> Vec<f64>,
    P: Pes,
{
    let PeriodicQrConfig {
        log_det_perp,
        gy_est,
        min_mass,
        panels,
        options,
    } = cfg;
    let tol = options.tol;
    // Budget allocation: the d_perp = d - 1 < d transverse modes enter
    // ln det_perp = -sum_{j=1}^{d_perp} ln(2 sinh(u_j / 2)) additively, so
    // allocating `inner_tol = tol / d` per mode ensures that satisfying
    // `max_diff <= inner_tol` keeps summed exponent drift `<= d_perp * inner_tol < tol`.
    let inner_tol = tol / (problem.masses.len() as f64);
    let half = 0.5 * problem.beta;
    let mut substeps = 1usize;
    let (mut prev_exps, _, _) = periodic_qr_at_substeps(
        problem,
        pes,
        panels,
        substeps,
        inner_tol,
        options.max_qr_sweeps,
        products,
        rho,
    )?;

    loop {
        substeps = substeps
            .checked_mul(2)
            .ok_or_else(|| SiError::runtime("periodic QR substep count overflowed"))?;
        let (exps, h_sub, sweep_shift) = periodic_qr_at_substeps(
            problem,
            pes,
            panels,
            substeps,
            inner_tol,
            options.max_qr_sweeps,
            products,
            rho,
        )?;
        let step_diffs: Vec<f64> = exps
            .iter()
            .zip(&prev_exps)
            .map(|(a, b)| (a - b).abs())
            .collect();
        let max_diff = step_diffs.iter().copied().fold(0.0_f64, f64::max);

        let mut sum_log = 0.0;
        let mut sum_log_sens = 0.0;
        for (&u, &du) in exps.iter().zip(&step_diffs) {
            let half_u = 0.5 * u;
            let e2 = rgsafemath_core::exp_certified(-u);
            let one_minus_e2 = -(rgsafemath_core::expm1_certified(-u));
            let ln_2sinh = half_u + rgsafemath_core::ln_certified(one_minus_e2);
            let coth = (1.0 + e2) / one_minus_e2;
            sum_log -= ln_2sinh;
            sum_log_sens += 0.5 * coth * du;
        }
        if !sum_log.is_finite() || !sum_log_sens.is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("transverse sinh sum"),
            });
        }
        let det_diff = (sum_log - log_det_perp).abs();
        if !det_diff.is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("transverse determinant residual"),
            });
        }
        if max_diff <= inner_tol && det_diff <= gy_est + sum_log_sens + tol {
            let effective_omegas = exps.iter().map(|&u| u / problem.beta).collect();
            let rho_mw = (problem.masses.len() as f64).sqrt() * *rho / min_mass;
            let n2 = (2 * problem.masses.len()) as f64;
            let step_estimates: Vec<f64> = exps
                .iter()
                .zip(&step_diffs)
                .map(|(&u, &du)| {
                    // Propagate step-halving diff, Periodic QR sweep truncation,
                    // HVP roundoff sensitivity (du_j / dW = beta^2 / (2 u_j)),
                    // and QR accumulation roundoff.
                    let hvp_sens = 0.5 * problem.beta * problem.beta / u * rho_mw;
                    let qr_round = n2 * (substeps as f64) * f64::EPSILON * (1.0 + u);
                    du + sweep_shift + hvp_sens + qr_round
                })
                .collect();
            return Ok(PeriodicQrModes {
                exponents: exps,
                effective_omegas,
                step_estimates,
                det_residual: det_diff,
            });
        }
        prev_exps = exps;
        if h_sub <= f64::EPSILON * half {
            return Err(SiError::runtime(format!(
                "periodic QR reached floating-point time resolution at {substeps} substeps (det_diff={det_diff:.3e}, max_diff={max_diff:.3e})"
            )));
        }
    }
}

/// Half-period panel count `ceil(omega_max * beta / 2)`.
///
/// The coarse grid and the Yoshida panel list both use this count. The list
/// stores each block and its time-reversed copy, and each block holds
/// `(2d)^2` floats. The count is refused when that storage does not fit.
fn half_period_panels(beta: f64, omega_max: f64, dim: usize) -> Result<usize, SiError> {
    let span = omega_max * (0.5 * beta);
    if !span.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("omega_max * beta / 2"),
        });
    }
    let panels_f = span.ceil();
    if panels_f < 2.0 {
        let shown = if panels_f >= 0.0 && panels_f < (u32::MAX as f64) {
            panels_f as usize
        } else {
            0
        };
        return Err(SiError::value(format!(
            "the transverse coarse grid {shown} needs at least 2 half-period panels for an interior match"
        )));
    }
    if panels_f >= (usize::MAX as f64) {
        return Err(SiError::runtime("transverse panel storage overflowed"));
    }
    let panels = panels_f as usize;
    if (panels as f64) != panels_f {
        return Err(SiError::runtime("transverse panel storage overflowed"));
    }
    panel_storage(panels, dim)?;
    Ok(panels)
}

fn panel_storage(panels: usize, dim: usize) -> Result<(), SiError> {
    let n2 = dim
        .checked_mul(2)
        .ok_or_else(|| SiError::runtime("transverse block dimension overflowed"))?;
    let entries = n2
        .checked_mul(n2)
        .ok_or_else(|| SiError::runtime("transverse block dimension overflowed"))?;
    let block_bytes = entries
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or_else(|| SiError::runtime("transverse panel storage overflowed"))?;
    let copies = panels
        .checked_mul(2)
        .ok_or_else(|| SiError::runtime("transverse panel storage overflowed"))?;
    let payload = copies
        .checked_mul(block_bytes)
        .ok_or_else(|| SiError::runtime("transverse panel storage overflowed"))?;
    let headers = copies
        .checked_mul(std::mem::size_of::<Vec<f64>>())
        .ok_or_else(|| SiError::runtime("transverse panel storage overflowed"))?;
    let bytes = payload
        .checked_add(headers)
        .ok_or_else(|| SiError::runtime("transverse panel storage overflowed"))?;
    if bytes > isize::MAX as usize {
        return Err(SiError::runtime("transverse panel storage overflowed"));
    }
    Ok(())
}

/// Non-perturbative transverse fluctuation determinant along the periodic orbit,
/// converged via `h²` Neville extrapolation until successive extrapolants agree
/// within `tol`.
pub fn transverse_monodromy_log_det<X, P>(
    problem: &TransverseProblem<'_, X>,
    pes: &mut P,
    tol: f64,
) -> Result<TransverseDet, SiError>
where
    X: Fn(f64) -> Vec<f64>,
    P: Pes,
{
    let options = TransverseOptions::with_tol(tol, problem.masses.len())?;
    transverse_monodromy_log_det_with_options(problem, pes, options)
}

/// Non-perturbative transverse fluctuation determinant with explicit [`TransverseOptions`].
pub fn transverse_monodromy_log_det_with_options<X, P>(
    problem: &TransverseProblem<'_, X>,
    pes: &mut P,
    options: TransverseOptions,
) -> Result<TransverseDet, SiError>
where
    X: Fn(f64) -> Vec<f64>,
    P: Pes,
{
    screen_inputs(problem, options)?;
    let coarse = half_period_panels(problem.beta, problem.omega_max, problem.masses.len())?;
    let tol = options.tol;
    let d = problem.masses.len();
    let mut min_mass = f64::INFINITY;
    for &m in problem.masses {
        finite_positive(m, "mass")?;
        min_mass = min_mass.min(m);
    }
    pes.set_phase(Phase::Orbit);
    let (u0, _) = unit_acceleration(pes, problem.x_zero, problem.masses)?;
    let (u1, _) = unit_acceleration(pes, problem.x_half, problem.masses)?;
    let e0 = complement_precise(&[u0], d)?;
    let e1 = complement_precise(&[u1], d)?;
    pes.set_phase(Phase::Hill);

    let half = 0.5 * problem.beta;
    let n_star = (problem.tau_star / half * coarse as f64).round() as usize;
    if n_star == 0 || n_star >= coarse {
        return Err(SiError::value(format!(
            "the kink time {:.6e} does not fall inside the {coarse}-panel half period",
            problem.tau_star
        )));
    }
    let mut prop = FramePropagator {
        masses: problem.masses,
        dim: d,
        orbit_at: &problem.orbit_at,
        pes,
        products: 0,
        rho: 0.0,
    };

    let mut h2: Vec<TwoFloat> = Vec::new();
    let mut table_d: Vec<TwoFloat> = Vec::new();
    let mut table_n: Vec<TwoFloat> = Vec::new();
    let mut last_gap = f64::INFINITY;
    let mut level = 0usize;
    loop {
        level += 1;
        let n_steps = coarse
            .checked_mul(level)
            .ok_or_else(|| SiError::runtime("transverse step count overflowed"))?;
        let star = n_star
            .checked_mul(level)
            .ok_or_else(|| SiError::runtime("transverse matching step overflowed"))?;
        let (ln_d, sgn_d, cond_d, neg_d) =
            sector_transverse_once(&mut prop, problem.beta, &e0, &e1, n_steps, star, true)?;
        let (ln_n, sgn_n, cond_n, neg_n) =
            sector_transverse_once(&mut prop, problem.beta, &e0, &e1, n_steps, star, false)?;
        let sum = ln_d + ln_n;
        if !precise(sum).is_finite() {
            return Err(SiError::runtime(
                "transverse monodromy determinant was not finite",
            ));
        }
        let step = half / n_steps as f64;
        h2.push(tf(step) * tf(step));
        let prev_d = neville_step(&mut table_d, &h2, ln_d)?;
        let prev_n = neville_step(&mut table_n, &h2, ln_n)?;
        if let (Some(pd), Some(pn)) = (prev_d, prev_n) {
            let prev = pd + pn;
            let cur_total = table_d[0] + table_n[0];
            let gap = precise((cur_total - prev).abs());
            if level >= 3 && gap <= tol {
                // level >= 3 ensures both cur_total (2nd diagonal, O(h^4) eliminated)
                // and prev (1st diagonal, O(h^2) eliminated) are genuine extrapolated
                // estimates rather than raw un-extrapolated Störmer values (HNW II.9).
                let d_perp = d - 1;
                let log_dirichlet = precise(table_d[0]);
                let log_neumann = precise(table_n[0]);
                let log_det_perp = -0.5
                    * ((d_perp as f64) * rgsafemath_core::ln_certified(4.0_f64)
                        + log_dirichlet
                        + log_neumann);
                let sector_sign = sgn_d * sgn_n;
                let transverse_negative_modes = neg_d + neg_n;
                if transverse_negative_modes > 0 {
                    return Err(SiError::index(1, 1 + transverse_negative_modes));
                }
                if sector_sign <= 0 {
                    return Err(SiError::runtime(format!(
                        "transverse sector sign {sector_sign} is non-positive with zero counted negative modes (dirichlet={neg_d}, neumann={neg_n})"
                    )));
                }
                let mut total_products = prop.products;
                let mut max_rho = prop.rho;
                // Because `log_det_perp = -0.5 * (d_perp * ln 4 + log_dirichlet + log_neumann)`,
                // the Dirichlet and Neumann sector Wronskian condition numbers each enter
                // with weight 1/2 by triangle inequality.
                let wronskian_cond = 0.5 * (cond_d + cond_n);
                let gy_disc_est = 0.5 * gap;

                let (mut stability, qr_res) = if d_perp == 1 {
                    let ln_x = 0.5 * (log_dirichlet + log_neumann);
                    let half_u = log_domain_asinh_exp(ln_x);
                    let u = 2.0 * half_u;
                    (
                        TransverseStability::Hyperbolic {
                            exponents: vec![u],
                            effective_omegas: vec![u / problem.beta],
                            exponent_estimates: vec![0.0],
                        },
                        0.0,
                    )
                } else {
                    let gy_sens_pre = (d_perp as f64) * 0.25 * problem.beta * problem.beta;
                    let gy_est = gy_disc_est
                        + ((d as f64).sqrt() * max_rho / min_mass) * gy_sens_pre * wronskian_cond;
                    if !gy_est.is_finite() {
                        return Err(SiError::NonFinite {
                            quantity: std::borrow::Cow::Borrowed("transverse determinant estimate"),
                        });
                    }
                    let qr = periodic_qr_stability_exponents(
                        problem,
                        prop.pes,
                        PeriodicQrConfig {
                            log_det_perp,
                            gy_est,
                            min_mass,
                            panels: coarse,
                            options,
                        },
                        &mut total_products,
                        &mut max_rho,
                    )?;
                    (
                        TransverseStability::Hyperbolic {
                            exponents: qr.exponents,
                            effective_omegas: qr.effective_omegas,
                            exponent_estimates: qr.step_estimates,
                        },
                        qr.det_residual,
                    )
                };

                let rho_mw = (d as f64).sqrt() * max_rho / min_mass;
                let TransverseStability::Hyperbolic {
                    effective_omegas, ..
                } = &stability;
                let mut sensitivity = 0.0;
                for &w in effective_omegas {
                    let a = 0.5 * problem.beta * w;
                    let e2 = rgsafemath_core::exp_certified(-2.0 * a);
                    let coth = (1.0 + e2) / (-(rgsafemath_core::expm1_certified(-2.0 * a)));
                    sensitivity += problem.beta * coth / (4.0 * w);
                }
                let estimate = gy_disc_est + rho_mw * sensitivity * wronskian_cond + qr_res;
                // Propagate the determinant uncertainty `|dL| <= estimate` to the single
                // transverse stability exponent `u`:
                // Hyperbolic: L = -ln(2 sinh(u/2)) => |du| = 2 tanh(u/2) |dL|.
                if d_perp == 1 {
                    let TransverseStability::Hyperbolic {
                        exponents,
                        exponent_estimates,
                        ..
                    } = &mut stability;
                    let u = exponents[0];
                    let e = rgsafemath_core::exp_certified(-u);
                    let tanh_half = (-(rgsafemath_core::expm1_certified(-u))) / (1.0 + e);
                    exponent_estimates[0] = 2.0 * tanh_half * estimate;
                }
                finite_out(log_det_perp, "log_det_perp")?;
                finite_out(log_dirichlet, "log_dirichlet")?;
                finite_out(log_neumann, "log_neumann")?;
                finite_out(estimate, "transverse determinant estimate")?;
                let TransverseStability::Hyperbolic {
                    exponents,
                    effective_omegas,
                    exponent_estimates,
                } = &stability;
                for &u in exponents {
                    finite_out(u, "stability exponent")?;
                }
                for &w in effective_omegas {
                    finite_out(w, "effective omega")?;
                }
                for &e in exponent_estimates {
                    finite_out(e, "exponent estimate")?;
                }
                return Ok(TransverseDet {
                    log_det_perp,
                    log_dirichlet,
                    log_neumann,
                    sector_sign,
                    transverse_negative_modes,
                    estimate,
                    stability,
                    products: total_products,
                    levels: level,
                    coarse_steps: coarse,
                });
            }
            if level >= 3 && gap >= last_gap || !gap.is_finite() {
                return Err(SiError::runtime(format!(
                    "transverse extrapolation stopped converging at level {level}: gap {gap:.3e} after {last_gap:.3e}"
                )));
            }
            last_gap = gap;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pes::PesDeriv;
    use crate::spectral::log_two_sinh;
    use std::f64::consts::PI;

    /// Transverse Hessian with a constant `y z` mix, sampled on a longitudinal orbit.
    struct NearDegenerateCoupled3D {
        k_x: f64,
        k_y: f64,
        k_z: f64,
        eps_mix: f64,
    }

    impl Pes for NearDegenerateCoupled3D {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let mut energy = Vec::with_capacity(n_geom);
            let mut gradient = Vec::with_capacity(n_geom * n_dof);
            for g in 0..n_geom {
                let x = xs[g * 3];
                let y = xs[g * 3 + 1];
                let z = xs[g * 3 + 2];
                let c = (1.0 + x * x).recip();
                let dc = -2.0 * x * c * c;
                energy.push(
                    0.5 * (self.k_x * x * x + self.k_y * y * y + self.k_z * z * z)
                        + self.eps_mix * y * z * c,
                );
                if deriv >= 1 {
                    gradient.push(self.k_x * x + self.eps_mix * y * z * dc);
                    gradient.push(self.k_y * y + self.eps_mix * z * c);
                    gradient.push(self.k_z * z + self.eps_mix * y * c);
                }
            }
            PesDeriv {
                energy,
                gradient: if deriv >= 1 { Some(gradient) } else { None },
                hessian: None,
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let x0 = x[0];
            let y0 = x[1];
            let z0 = x[2];
            let c = (1.0 + x0 * x0).recip();
            let dc = -2.0 * x0 * c * c;
            let d2c = (6.0 * x0 * x0 - 2.0) * c * c * c;
            let hxx = self.k_x + self.eps_mix * y0 * z0 * d2c;
            let hxy = self.eps_mix * z0 * dc;
            let hxz = self.eps_mix * y0 * dc;
            let hyz = self.eps_mix * c;
            let val = [
                hxx * v[0] + hxy * v[1] + hxz * v[2],
                hxy * v[0] + self.k_y * v[1] + hyz * v[2],
                hxz * v[0] + hyz * v[1] + self.k_z * v[2],
            ];
            let mut scale = 0.0_f64;
            for entry in [hxx, self.k_y, self.k_z, hyz] {
                if !entry.is_finite() {
                    return Err(SiError::NonFinite {
                        quantity: std::borrow::Cow::Borrowed("directional product scale"),
                    });
                }
                let mag = entry.abs();
                if mag > scale {
                    scale = mag;
                }
            }
            Ok(DirectionalProduct::quadratic(val.to_vec(), 24, scale))
        }
    }

    #[test]
    fn periodic_qr_separates_resolved_directions_before_multiplying() {
        let identity = [1.0, 0.0, 0.0, 1.0];
        let mixed = [0.8, -0.6, 0.6, 0.8];
        let factors = vec![vec![5.0_f64.exp(), 0.0, 0.0, (-5.0_f64).exp()]; 10];
        let first = super::extract_periodic_qr_spectrum(&identity, &mixed, &factors, 2)
            .expect("nonsingular QR factors");
        assert!(
            first.is_none(),
            "strongly mixed expanding and contracting modes"
        );
        let separated = super::extract_periodic_qr_spectrum(&identity, &identity, &factors, 2)
            .expect("separate subspaces")
            .expect("resolved spectrum");
        assert_eq!(separated.modes.len(), 2);
        for (mode, expected) in separated.modes.iter().zip([50.0, -50.0]) {
            assert!((mode.0 - expected).abs() <= 100.0 * f64::EPSILON);
        }
    }

    #[test]
    fn near_degenerate_modes_stay_split_inside_the_summed_bar() {
        let beta = 1000.0;
        let masses = [1.0, 1.0, 1.0];
        let model = NearDegenerateCoupled3D {
            k_x: -(2.0 * PI / beta).powi(2),
            k_y: 0.0500_f64.powi(2),
            k_z: 0.0501_f64.powi(2),
            eps_mix: 2.0e-5,
        };
        let curvature = model.k_x.abs() + model.k_y + model.k_z + 2.0 * model.eps_mix;
        let omega_max = curvature.sqrt();
        let mut pes = model;
        let x0 = [0.4, 0.0, 0.0];
        let x1 = [-0.4, 0.0, 0.0];
        let problem = TransverseProblem {
            beta,
            masses: &masses,
            x_zero: &x0,
            x_half: &x1,
            orbit_at: |tau: f64| vec![0.4 * (2.0 * PI * tau / beta).cos(), 0.0, 0.0],
            tau_star: 0.25 * beta,
            omega_max,
        };
        let got = transverse_monodromy_log_det(&problem, &mut pes, 1e-8)
            .expect("near-degenerate transverse monodromy");
        let exps = got.stability_exponents().expect("two exponents");
        assert_eq!(exps.len(), 2);
        assert_eq!(got.sector_sign, 1);
        assert_eq!(got.transverse_negative_modes, 0);
        // Regression pin: the uncoupled spacing is beta * (0.0501 - 0.0500) = 0.1.
        // The 2e-5 mix must leave at least half of that gap.
        const UNCOUPLED_SPACING: f64 = 0.1;
        assert!(exps[1] - exps[0] > 0.5 * UNCOUPLED_SPACING);
        let sum_from_exps: f64 = exps
            .iter()
            .map(|&u| -log_two_sinh(0.5 * u).expect("sinh"))
            .sum();
        assert!((sum_from_exps - got.log_det_perp).abs() <= got.estimate);
    }

    #[test]
    fn negative_hyperbolic_mathieu_monodromy_and_exponent_uncertainty() {
        // Separable 2D potential: V(x, y) = -0.5 * x^2 + 0.5 * (-0.25 + 0.25 * x) * y^2
        // along orbit x(tau) = (cos(tau), 0), period beta = 2*pi.
        // Transverse Mathieu equation y'' = (-0.25 + 0.25*cos(tau)) y lies in the
        // first parametric tongue with Tr(M_perp) = -2*cosh(u) < -2 (negative hyperbolic).
        struct MathieuPes;
        impl Pes for MathieuPes {
            fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
                assert_eq!(d, 2);
                let mut energy = Vec::with_capacity(n);
                let mut gradient = if deriv >= 1 {
                    Some(Vec::with_capacity(n * 2))
                } else {
                    None
                };
                let mut hessian = if deriv >= 2 {
                    Some(Vec::with_capacity(n * 4))
                } else {
                    None
                };
                for i in 0..n {
                    let x = xs[2 * i];
                    let y = xs[2 * i + 1];
                    let k = -0.25 + 0.25 * x;
                    energy.push(-0.5 * x * x + 0.5 * k * y * y);
                    if let Some(g) = &mut gradient {
                        g.push(-x + 0.125 * y * y);
                        g.push(k * y);
                    }
                    if let Some(h) = &mut hessian {
                        h.push(-1.0);
                        h.push(0.25 * y);
                        h.push(0.25 * y);
                        h.push(k);
                    }
                }
                PesDeriv {
                    energy,
                    gradient,
                    hessian,
                }
            }

            fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
                let d = self.evaluate(x, 1, 2, 2);
                let h = d.hessian.unwrap();
                let hv = vec![h[0] * v[0] + h[1] * v[1], h[2] * v[0] + h[3] * v[1]];
                let mut scale = 0.0_f64;
                for &entry in h.iter().chain(&hv) {
                    let mag = entry.abs();
                    if mag > scale {
                        scale = mag;
                    }
                }
                Ok(DirectionalProduct::quadratic(hv, 4, scale))
            }
        }

        let mut pes = MathieuPes;
        let beta = 2.0 * PI;
        let masses = [1.0, 1.0];
        let x_zero = [1.0, 0.0];
        let x_half = [-1.0, 0.0];
        let mathieu_omega_max = (1.0_f64 / masses[0] + (0.25 + 0.25) / masses[1]).sqrt();
        let problem = TransverseProblem {
            beta,
            masses: &masses,
            x_zero: &x_zero,
            x_half: &x_half,
            orbit_at: |tau: f64| vec![tau.cos(), 0.0],
            tau_star: 0.25 * beta,
            omega_max: mathieu_omega_max,
        };
        // Index-1 instanton gate must refuse NegativeHyperbolic (index 2 total) with
        // typed SiError::Index { expected: 1, found: 2 }.
        assert!(
            matches!(
                transverse_monodromy_log_det(&problem, &mut pes, 1e-10),
                Err(SiError::Index {
                    expected: 1,
                    found: 2,
                    ..
                })
            ),
            "expected SiError::Index {{ expected: 1, found: 2 }}"
        );
    }

    #[test]
    fn mathieu_even_index_2_and_double_index_4_positive_trace_are_refused() {
        // V(x, y) = -0.5 * x^2 + 0.5 * (k0 + k1 * x) * y^2 along x(tau) = cos(tau).
        // k0 = -1, k1 = 1 keeps a positive sector sign and two negative transverse eigenvalues.
        struct Mathieu2Pes {
            k0: f64,
            k1: f64,
        }
        impl Pes for Mathieu2Pes {
            fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
                assert_eq!(d, 2);
                let mut energy = Vec::with_capacity(n);
                let mut gradient = if deriv >= 1 {
                    Some(Vec::with_capacity(n * 2))
                } else {
                    None
                };
                for i in 0..n {
                    let x = xs[2 * i];
                    let y = xs[2 * i + 1];
                    let k = self.k0 + self.k1 * x;
                    energy.push(-0.5 * x * x + 0.5 * k * y * y);
                    if let Some(g) = &mut gradient {
                        g.push(-x + 0.5 * self.k1 * y * y);
                        g.push(k * y);
                    }
                }
                PesDeriv {
                    energy,
                    gradient,
                    hessian: None,
                }
            }

            fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
                let k = self.k0 + self.k1 * x[0];
                let frob = (1.0_f64 + 2.0 * (self.k1 * x[1]).powi(2) + k * k).sqrt();
                Ok(DirectionalProduct::quadratic(
                    vec![
                        -v[0] + self.k1 * x[1] * v[1],
                        self.k1 * x[1] * v[0] + k * v[1],
                    ],
                    4,
                    frob,
                ))
            }
        }

        let beta = 2.0 * PI;
        let masses = [1.0, 1.0];
        let x_zero = [1.0, 0.0];
        let x_half = [-1.0, 0.0];
        let mut pes = Mathieu2Pes { k0: -1.0, k1: 1.0 };
        let omega_max_2 = (1.0_f64 / masses[0] + (pes.k0.abs() + pes.k1.abs()) / masses[1]).sqrt();
        let problem = TransverseProblem {
            beta,
            masses: &masses,
            x_zero: &x_zero,
            x_half: &x_half,
            orbit_at: |tau: f64| vec![tau.cos(), 0.0],
            tau_star: 0.25 * beta,
            omega_max: omega_max_2,
        };
        assert!(
            matches!(
                transverse_monodromy_log_det(&problem, &mut pes, 1e-10),
                Err(SiError::Index {
                    expected: 1,
                    found: 3,
                    ..
                })
            ),
            "expected SiError::Index {{ expected: 1, found: 3 }}"
        );

        // d = 3 (d_perp = 2) with two identical k0=-1, k1=1 Mathieu modes:
        // sector_sign = +1, yet transverse_negative_modes = 4 -> must be refused.
        struct Mathieu3dPes;
        impl Pes for Mathieu3dPes {
            fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
                assert_eq!(d, 3);
                let mut energy = Vec::with_capacity(n);
                let mut gradient = if deriv >= 1 {
                    Some(Vec::with_capacity(n * 3))
                } else {
                    None
                };
                for i in 0..n {
                    let x = xs[3 * i];
                    let y = xs[3 * i + 1];
                    let z = xs[3 * i + 2];
                    let k = -1.0 + x;
                    energy.push(-0.5 * x * x + 0.5 * k * (y * y + z * z));
                    if let Some(g) = &mut gradient {
                        g.push(-x + 0.5 * (y * y + z * z));
                        g.push(k * y);
                        g.push(k * z);
                    }
                }
                PesDeriv {
                    energy,
                    gradient,
                    hessian: None,
                }
            }
            fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
                let k = -1.0 + x[0];
                let frob = (1.0_f64 + 2.0 * (x[1] * x[1] + x[2] * x[2]) + 2.0 * k * k).sqrt();
                Ok(DirectionalProduct::quadratic(
                    vec![
                        -v[0] + x[1] * v[1] + x[2] * v[2],
                        x[1] * v[0] + k * v[1],
                        x[2] * v[0] + k * v[2],
                    ],
                    6,
                    frob,
                ))
            }
        }
        let mut pes3 = Mathieu3dPes;
        let masses3 = [1.0, 1.0, 1.0];
        let x0_3 = [1.0, 0.0, 0.0];
        let xh_3 = [-1.0, 0.0, 0.0];
        let omega_max_3 = (1.0_f64 / masses3[0] + 2.0 / masses3[1] + 2.0 / masses3[2]).sqrt();
        let prob3 = TransverseProblem {
            beta,
            masses: &masses3,
            x_zero: &x0_3,
            x_half: &xh_3,
            orbit_at: |tau: f64| vec![tau.cos(), 0.0, 0.0],
            tau_star: 0.25 * beta,
            omega_max: omega_max_3,
        };
        assert!(
            matches!(
                transverse_monodromy_log_det(&prob3, &mut pes3, 1e-8),
                Err(SiError::Index {
                    expected: 1,
                    found: 5,
                    ..
                })
            ),
            "expected SiError::Index {{ expected: 1, found: 5 }}"
        );

        // Exact-count regression for review-transverse-gy-9 F-1 cases where the old
        // `n == steps` Sturm step double-counted a zero near tau* (true index = 2 total).
        for (k0, k1) in [(-0.72, 0.6), (-0.1, 1.0), (1.14, 2.6)] {
            let mut mpes = Mathieu2Pes { k0, k1 };
            let mprob = TransverseProblem {
                beta,
                masses: &masses,
                x_zero: &x_zero,
                x_half: &x_half,
                orbit_at: |tau: f64| vec![tau.cos(), 0.0],
                tau_star: 0.25 * beta,
                omega_max: (1.0_f64 / masses[0] + (k0.abs() + k1.abs()) / masses[1]).sqrt(),
            };
            assert!(
                matches!(
                    transverse_monodromy_log_det(&mprob, &mut mpes, 1e-9),
                    Err(SiError::Index {
                        expected: 1,
                        found: 2,
                        ..
                    })
                ),
                "({k0}, {k1}) expected SiError::Index {{ expected: 1, found: 2 }}"
            );
        }

        // A held orbit has zero velocity at the match. The frame must refuse
        // rather than reuse the turning-point complement.
        let mut const_pes = Mathieu2Pes { k0: 1.0, k1: 0.0 };
        let held = [1.0_f64, 0.0];
        let const_prob = TransverseProblem {
            beta,
            masses: &masses,
            x_zero: &held,
            x_half: &held,
            orbit_at: |_tau: f64| vec![1.0, 0.0],
            tau_star: 0.25 * beta,
            omega_max: (1.0_f64 / masses[0] + 1.0_f64 / masses[1]).sqrt(),
        };
        assert!(matches!(
            transverse_monodromy_log_det(&const_prob, &mut const_pes, 1e-8),
            Err(SiError::Runtime(message))
                if message == "degenerate orbit velocity at the matching slice"
        ));
    }

    #[test]
    fn component_drop_mutation_violates_determinant_estimate() {
        // Mutation test for the error decomposition
        // `estimate = gy_disc_est + rho_mw * sensitivity * wronskian_cond + qr_res`:
        // injecting a controlled HVP perturbation bounded by `jet.roundoff()` makes
        // `|got - exact| <= got.estimate` hold, while dropping the `rho` term
        // (`gy_disc_est` alone) violates the error bar.
        struct PerturbedHarmonicPes {
            w0: f64,
            w1: f64,
            delta_w1: f64,
            reported_scale: f64,
            reported_ops: u64,
        }
        impl Pes for PerturbedHarmonicPes {
            fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
                assert_eq!(d, 2);
                let mut energy = Vec::with_capacity(n);
                let mut gradient = if deriv >= 1 {
                    Some(Vec::with_capacity(n * 2))
                } else {
                    None
                };
                for i in 0..n {
                    let x = xs[2 * i];
                    let y = xs[2 * i + 1];
                    energy.push(0.5 * (self.w0 * x * x + self.w1 * y * y));
                    if let Some(g) = &mut gradient {
                        g.push(self.w0 * x);
                        g.push(self.w1 * y);
                    }
                }
                PesDeriv {
                    energy,
                    gradient,
                    hessian: None,
                }
            }

            fn directional(
                &mut self,
                _x: &[f64],
                v: &[f64],
            ) -> Result<DirectionalProduct, SiError> {
                Ok(DirectionalProduct::quadratic(
                    vec![self.w0 * v[0], (self.w1 + self.delta_w1) * v[1]],
                    self.reported_ops,
                    self.reported_scale,
                ))
            }
        }

        let beta = 8.0_f64;
        let masses = [1.0_f64, 1.0_f64];
        let omega_t = 0.65_f64;
        let w0 = -0.25_f64;
        let w1 = omega_t * omega_t;
        let delta_w1 = 1.0e-8_f64;
        let ops = 100_000_000u64;
        let reported_scale = delta_w1 / ((ops as f64) * f64::EPSILON);
        let mut pes = PerturbedHarmonicPes {
            w0,
            w1,
            delta_w1,
            reported_scale,
            reported_ops: ops,
        };
        let prob = TransverseProblem {
            beta,
            masses: &masses,
            x_zero: &[0.6, 0.0],
            x_half: &[-0.6, 0.0],
            orbit_at: |tau: f64| vec![0.6 * (2.0 * PI * tau / beta).cos(), 0.0],
            tau_star: 0.25 * beta,
            omega_max: omega_t,
        };
        let tol = 1.0e-12_f64;
        let got = transverse_monodromy_log_det(&prob, &mut pes, tol).unwrap();
        let exact = -log_two_sinh(0.5 * beta * omega_t).unwrap();
        let err = (got.log_det_perp - exact).abs();
        assert!(
            err <= got.estimate,
            "full estimate {err:.3e} > {:.3e}",
            got.estimate
        );
        // Dropping the `rho` term leaves at most `tol` (since `gy_disc_est = 0.5 * gap <= 0.5 * tol`),
        // which must fail to bound the injected `delta_w1` shift (~ 1.5e-8 > 1e-12).
        assert!(
            err > tol,
            "mutation check failed: HVP perturbation {err:.3e} did not exceed tol={tol:.3e}"
        );
    }
}
