//! Four-panel Gauss--Lobatto spectral-element generalized nonadiabatic instanton
//! rate theory spanning the golden-rule (GR), intermediate, and Born--Oppenheimer
//! (BO) regimes via the generalized dividing-surface formulation of
//! Zarotiadis, Lawrence, and Richardson (*J. Chem. Phys.* **163**, 044114, 2025).
//!
//! # Unified Spectral-Element / Ring-Polymer Representation
//!
//! Each of the four imaginary-time panels between the two flux operators
//! (`v_0, v_2`) and the reactant/product Heaviside projections (`v_1, v_3`) is
//! partitioned into `elems_per_panel >= 1` equal Gauss--Lobatto--Legendre
//! elements of polynomial degree `degree >= 1`:
//!
//! - `degree >= 2` (e.g. `elems_per_panel = 2, degree = 5`, 40 nodes per ring):
//!   high-order spectral elements with element-mean bubble regularization
//!   on every interior bubble block, eliminating the finite-`p` UV determinant
//!   defect while reducing Hessian evaluations relative to primitive ring
//!   polymers.
//! - `degree = 1, elems_per_panel = N / 4`: exact primitive ring-polymer
//!   instanton (RPI) with `N` uniform beads, half-bead endpoint splittings
//!   `M^{1/2}` around every projector, and exact `Lambda^{-N}` path measure.
//!
//! Also provides the exact two-channel 1D quantum scattering oracle
//! (Manolopoulos log-derivative propagator with Redheffer star-product
//! composition) and the limiting Marcus, Eyring TST, golden-rule instanton,
//! and Born--Oppenheimer instanton rates for the symmetric double-harmonic
//! benchmark.

mod bo_instanton;
#[cfg(test)]
mod boundary;
#[cfg(test)]
mod branch;
mod branch_rate;
mod branches;
#[cfg(test)]
mod closed_ring;
mod dense;
mod element;
#[cfg(test)]
mod exponential;
#[cfg(test)]
mod half_ring;
mod limits;
mod mat2;
mod matrix_exponential;
mod minimize;
mod model;
#[cfg(test)]
mod nested;
#[cfg(test)]
mod prefactor;
#[cfg(test)]
mod propagator;
mod reference_element;
#[cfg(test)]
mod refusal;
mod ring;
mod scattering;
#[cfg(test)]
mod stationary;
#[cfg(test)]
mod tests;

pub use bo_instanton::{bo_instanton_1d, bo_instanton_1d_rate_zr};
pub use limits::{eyring_tst_rate_zr, golden_rule_analytic_rate_zr, marcus_rate_zr};
pub use model::{GeneralizedNaModel, ZarotiadisDoubleHarmonic};
pub use scattering::{
    exact_two_channel_scattering_rate, two_channel_cumulative_reaction_prob, ExactScatteringOptions,
};

use branch_rate::eval_branch_rate;
use branches::{build_branches, BranchKind, BranchSpec};
use element::{build_gll_element, GllElement};
#[cfg(test)]
use refusal::Refusal;
use ring::EvalCounts;

use crate::error::SiError;
use crate::quad::gauss_legendre_rule;

const PI: f64 = std::f64::consts::PI;

/// Options for [`lobatto_generalized_na_rate`].
#[derive(Debug, Clone)]
pub struct GeneralizedLobattoOptions {
    /// Spectral elements per panel (`>= 1`). Total elements on the 4-panel ring is `4 * elems_per_panel`.
    pub elems_per_panel: usize,
    /// Gauss--Lobatto polynomial degree per element (`>= 1`; `degree == 1` gives exact RPI).
    pub degree: usize,
    /// Coarse grid of dividing-surface positions `x_alpha >= 0` scanned before golden-section refinement.
    pub xa_grid: Vec<f64>,
    /// Whether to refine `x_alpha*` by golden-section search around the best coarse grid point.
    pub refine_xa: bool,
    /// Use exact reflection symmetry when `model.is_symmetric()` is true.
    pub use_symmetry: bool,
    /// Maximum Newton iterations per `(branch, tau)` optimization.
    pub max_newton_iters: usize,
    /// Infinity-norm projected-gradient convergence tolerance.
    pub grad_tol: f64,
}

impl Default for GeneralizedLobattoOptions {
    fn default() -> Self {
        Self {
            elems_per_panel: 2,
            degree: 5,
            xa_grid: vec![
                0.0, 0.02, 0.05, 0.10, 0.16, 0.22, 0.30, 0.38, 0.48, 0.58, 0.68, 0.80, 0.95, 1.15,
            ],
            refine_xa: true,
            use_symmetry: true,
            max_newton_iters: 50,
            grad_tol: 1e-10,
        }
    }
}

/// Output of [`lobatto_generalized_na_rate`] and [`rpi_generalized_na_rate`].
#[derive(Debug, Clone)]
pub struct GeneralizedNaRate {
    pub rate_zr: f64,
    pub c0_total: f64,
    pub x_alpha_star: f64,
    pub rate_nn: f64,
    pub rate_ne_en: f64,
    pub rate_ee: f64,
    pub frac_nn: f64,
    pub frac_ne_en: f64,
    pub frac_ee: f64,
    pub pot_evals: usize,
    pub hess_evals: usize,
    pub quad_nodes_per_instanton: usize,
}
#[derive(Clone, Copy)]
struct XaEval {
    xa: f64,
    c_tot: f64,
    k_tot: f64,
    k_nn: f64,
    k_ne_en: f64,
    k_ee: f64,
}

fn eval_total_at_xa(
    model: &dyn GeneralizedNaModel,
    beta_hbar: f64,
    delta: f64,
    xa: f64,
    elems: usize,
    gll: &GllElement,
    gl24: &crate::quad::QuadratureRule,
    branches: &[BranchSpec],
    opts: &GeneralizedLobattoOptions,
    counts: &mut EvalCounts,
) -> XaEval {
    let (mut c_tot, mut k_nn, mut k_ne, mut k_ee) = (0.0, 0.0, 0.0, 0.0);
    for &br in branches {
        let (k, c) = eval_branch_rate(
            model, beta_hbar, delta, xa, elems, gll, gl24, br, opts, counts,
        );
        c_tot += br.mult * c;
        match br.kind {
            BranchKind::Nn => k_nn += br.mult * k,
            BranchKind::Ne | BranchKind::En => k_ne += br.mult * k,
            BranchKind::Ee => k_ee += br.mult * k,
        }
    }
    XaEval {
        xa,
        c_tot,
        k_tot: k_nn + k_ne + k_ee,
        k_nn,
        k_ne_en: k_ne,
        k_ee,
    }
}

/// Evaluate the four-panel Gauss--Lobatto spectral-element generalized nonadiabatic
/// instanton rate `k_NA Z_R`, variationally optimizing the dividing-surface parameter
/// `x_alpha >= 0` to minimize `c(0; x_alpha)` (Zarotiadis et al. 2025, Sec. VI).
pub fn lobatto_generalized_na_rate(
    model: &dyn GeneralizedNaModel,
    beta: f64,
    delta: f64,
    opts: &GeneralizedLobattoOptions,
) -> Result<GeneralizedNaRate, SiError> {
    if !(beta > 0.0) || !(delta > 0.0) {
        return Err(SiError::runtime("beta and delta must be positive"));
    }
    if opts.elems_per_panel == 0 || opts.degree == 0 {
        return Err(SiError::runtime("elems_per_panel and degree must be >= 1"));
    }
    let gll = build_gll_element(opts.degree)?;
    let gl24 = gauss_legendre_rule(24)?;
    let beta_hbar = beta * model.hbar();
    let branches = build_branches(opts.use_symmetry && model.is_symmetric());
    let mut counts = EvalCounts {
        pot_evals: 0,
        hess_evals: 0,
    };

    let grid = if opts.xa_grid.is_empty() {
        vec![0.0]
    } else {
        opts.xa_grid.clone()
    };

    let mut best_idx = 0usize;
    let mut grid_evals: Vec<XaEval> = Vec::with_capacity(grid.len());
    for (idx, &xa) in grid.iter().enumerate() {
        let ev = eval_total_at_xa(
            model,
            beta_hbar,
            delta,
            xa,
            opts.elems_per_panel,
            &gll,
            &gl24,
            &branches,
            opts,
            &mut counts,
        );
        if ev.c_tot > 0.0
            && ev.c_tot.is_finite()
            && (grid_evals.is_empty()
                || !(grid_evals[best_idx].c_tot > 0.0)
                || ev.c_tot < grid_evals[best_idx].c_tot)
        {
            best_idx = idx;
        }
        grid_evals.push(ev);
    }

    let mut best = grid_evals[best_idx];

    let c_score = |r: &XaEval| -> f64 {
        if r.c_tot > 0.0 && r.c_tot.is_finite() {
            r.c_tot
        } else {
            f64::INFINITY
        }
    };

    if opts.refine_xa && grid.len() >= 2 {
        let lo_bound = if best_idx == 0 {
            0.0
        } else {
            grid[best_idx - 1]
        };
        let hi_bound = if best_idx + 1 < grid.len() {
            grid[best_idx + 1]
        } else {
            grid[best_idx] + 0.25
        };
        // Only refine if best is not already strictly at 0 with monotone increase right away.
        let skip_refine = best_idx == 0
            && grid.len() >= 2
            && grid_evals[0].c_tot > 0.0
            && grid_evals[1].c_tot > 1.005 * grid_evals[0].c_tot;
        if !skip_refine && hi_bound > lo_bound + 1e-4 {
            let mut a = lo_bound;
            let mut b = hi_bound;
            let gr = 0.5 * (5.0_f64.sqrt() - 1.0);
            let mut x1 = b - gr * (b - a);
            let mut x2 = a + gr * (b - a);
            let mut r1 = eval_total_at_xa(
                model,
                beta_hbar,
                delta,
                x1,
                opts.elems_per_panel,
                &gll,
                &gl24,
                &branches,
                opts,
                &mut counts,
            );
            let mut r2 = eval_total_at_xa(
                model,
                beta_hbar,
                delta,
                x2,
                opts.elems_per_panel,
                &gll,
                &gl24,
                &branches,
                opts,
                &mut counts,
            );
            for _ in 0..10 {
                if c_score(&r1) < c_score(&r2) {
                    b = x2;
                    x2 = x1;
                    r2 = r1;
                    x1 = b - gr * (b - a);
                    r1 = eval_total_at_xa(
                        model,
                        beta_hbar,
                        delta,
                        x1,
                        opts.elems_per_panel,
                        &gll,
                        &gl24,
                        &branches,
                        opts,
                        &mut counts,
                    );
                } else {
                    a = x1;
                    x1 = x2;
                    r1 = r2;
                    x2 = a + gr * (b - a);
                    r2 = eval_total_at_xa(
                        model,
                        beta_hbar,
                        delta,
                        x2,
                        opts.elems_per_panel,
                        &gll,
                        &gl24,
                        &branches,
                        opts,
                        &mut counts,
                    );
                }
                if b - a < 5e-3 {
                    break;
                }
            }
            for cand in [r1, r2] {
                if cand.c_tot > 0.0
                    && cand.c_tot.is_finite()
                    && (!(best.c_tot > 0.0) || cand.c_tot < best.c_tot)
                {
                    best = cand;
                }
            }
        }
    }

    let denom = best.k_tot.max(1e-300);
    Ok(GeneralizedNaRate {
        rate_zr: best.k_tot,
        c0_total: best.c_tot,
        x_alpha_star: best.xa,
        rate_nn: best.k_nn,
        rate_ne_en: best.k_ne_en,
        rate_ee: best.k_ee,
        frac_nn: best.k_nn / denom,
        frac_ne_en: best.k_ne_en / denom,
        frac_ee: best.k_ee / denom,
        pot_evals: counts.pot_evals,
        hess_evals: counts.hess_evals,
        quad_nodes_per_instanton: 4 * opts.elems_per_panel * opts.degree,
    })
}

/// Evaluate the primitive `n_beads`-bead generalized nonadiabatic ring-polymer instanton
/// rate (`degree = 1, elems_per_panel = n_beads / 4`) at a given or variationally optimized
/// `x_alpha`.
pub fn rpi_generalized_na_rate(
    model: &dyn GeneralizedNaModel,
    beta: f64,
    delta: f64,
    n_beads: usize,
    xa_fixed: Option<f64>,
) -> Result<GeneralizedNaRate, SiError> {
    if n_beads < 8 || n_beads % 4 != 0 {
        return Err(SiError::runtime("n_beads must be a multiple of 4 and >= 8"));
    }
    let opts = match xa_fixed {
        Some(xa) => GeneralizedLobattoOptions {
            elems_per_panel: n_beads / 4,
            degree: 1,
            xa_grid: vec![xa],
            refine_xa: false,
            use_symmetry: true,
            max_newton_iters: 40,
            grad_tol: 1e-9,
        },
        None => GeneralizedLobattoOptions {
            elems_per_panel: n_beads / 4,
            degree: 1,
            xa_grid: vec![0.0, 0.03, 0.15, 0.30, 0.55, 0.80],
            refine_xa: false,
            use_symmetry: true,
            max_newton_iters: 40,
            grad_tol: 1e-9,
        },
    };
    lobatto_generalized_na_rate(model, beta, delta, &opts)
}

/// `exp(ln_value)`, or an error with the logarithm when it is no normal number.
fn normal(what: &str, ln_value: f64) -> Result<f64, SiError> {
    let value = ln_value.exp();
    if value.is_normal() {
        Ok(value)
    } else {
        Err(SiError::value(format!(
            "{what} is exp({ln_value:.6}), outside the range of f64"
        )))
    }
}
