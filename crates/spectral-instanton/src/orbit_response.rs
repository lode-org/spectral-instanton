//! First-order response of a rate to the remaining error of its orbit.
//!
//! An orbit solve stops at a residual `R`. The action is stationary there and
//! answers `R` at second order. The fluctuation determinant, the phase and the
//! rotational factor are read on the same orbit and answer at first order.
//! With the Jacobian `J` of the orbit equation the solution lies at the
//! distance `dq = -J^-1 R` ([`crate::Instanton::correction`]), and the
//! solve that counts the index has factored `J`. Along `dq`
//!
//! ```text
//! d ln kappa = -(1/2) < tr(g dW) > + (1/2) dB / B + (1/2) d ln det I
//!
//! dW(tau) = m^(-1/2) [V'''(x(tau)) dq(tau)] m^(-1/2)
//! g(tau)  = sum_jl phi_j(tau) (A^-1)_jl phi_l(tau)
//! ```
//!
//! with the mean `< >` over the period, the phase weight `B`, the mean inertia
//! tensor `I`, the fluctuation operator `A` without its kernel and the
//! functions `phi` of the Hill core (`1, sqrt(2) cos, sqrt(2) sin`). The first
//! term is the trace of `A^-1 dA`, taken in time. The kernel vectors move with
//! the orbit, but `A` maps them to something of order `R`, so their motion
//! enters at second order.
//!
//! The residual weighted by the adjoint solution of an output is the error of
//! that output (Becker and Rannacher; Pierce and Giles). A rate is one output
//! of one residual, so the product is formed from the other side: the factor of
//! `J` is at hand and only the derivative of the Hessian along `dq` is needed,
//! which is a difference of Hessians.
//!
//! One term of second order is not small. A pair of kinks far apart has an
//! eigenvalue `l` that falls exponentially with their distance, and `dW` moves
//! it by an amount that does not. `l` is linear along `dq`, so `x = -2 r` for
//! the relative change of `l` behind the first-order term `r`, and the
//! determinant answers with `-(1/2) ln(1 - 2 r)`. From `r = 1/2` on the
//! residual leaves the sign of `l` open, and with it the index. The other
//! terms of second order are smaller than `r` by the change of the Hessian
//! over the softest curvature.
//!
//! The cosines an orbit leaves out are an error of the same kind, but the
//! orbit solve bounds their part of the residual on its own. Their Jacobian is
//! the kinetic term, and `tr(g V''')` is smooth in time, so a high cosine moves
//! the determinant by less than its amplitude suggests.
//!
//! # References
//!
//! - R. Becker and R. Rannacher, Acta Numerica 10, 1 (2001),
//!   doi:10.1017/S0962492901000010: the error of an output is the residual
//!   weighted by the solution of the adjoint problem.
//! - N. A. Pierce and M. B. Giles, SIAM Rev. 42, 247 (2000),
//!   doi:10.1137/S0036144598349423: the same term as a correction, whose
//!   remainder is of second order.
//! - L. N. Trefethen and J. A. C. Weideman, SIAM Rev. 56, 385 (2014),
//!   doi:10.1137/130932132: the error of a mean over a uniform grid is the sum
//!   of the coefficients that the grid aliases.

use std::f64::consts::PI;

use crate::error::SiError;
use crate::hill::{
    analytic_kernel_vectors, fft_axis0, hill_border_motion, exterior_green_sum, HillOrbit,
};
use crate::hill_band::{HillCore, HillCoreInverse};
use crate::linalg;
use crate::pes::Pes;
use crate::spectral::{self, ExternalMotion};

/// Square of the highest frequency of the Green's function over the largest
/// curvature. The modes above take the curvature at their own time and no
/// coupling, which is off by the inverse of this number.
const STIFFNESS: f64 = 40.0;

/// Relative error of the first-order term that the approximate modes above
/// the core may cause. It is 5e-5 for the coupled proton well at 300 K.
const APPROXIMATE: f64 = 1e-3;

/// Displacement of the Hessian difference over the extent of the orbit. A
/// difference to one side is off by up to twice this share of the product of
/// norms that bounds the response, one over both sides by its square.
const STEP: f64 = 1e-4;

/// Share of the rest of the bar below which the norms of the response are
/// charged and nothing is measured.
const NEGLIGIBLE: f64 = 1e-2;

/// Estimated error of the time average that is accepted, over the bar or the
/// change of the rate, whichever is larger, and error of a difference to one
/// side that is accepted, over the bar.
const RESOLVED: f64 = 0.1;

/// The first grid of the time average has this many times fewer nodes than
/// the grid of the determinant.
const COARSENING: usize = 8;

/// The refusal of an orbit whose residual may hide a sign change.
pub(crate) const SIGN_OPEN: &str =
    "the residual of the orbit leaves the sign of a fluctuation eigenvalue open";

/// Change of `ln kappa` when its orbit takes the first-order step to the
/// solution of the orbit equation.
///
/// The change is charged to the bar and not added to the rate.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct OrbitResponse {
    /// Change of the fluctuation determinant, `-(1/2) ln|det|`. Zero when the
    /// derivative was not formed: `margin` then limits it.
    pub determinant: f64,
    /// Change of the phase `(1/2) ln(2 pi B)`.
    pub phase: f64,
    /// Change of the rotational factor. Zero without free rotations.
    pub rotation: f64,
    /// What the determinant term may be off by. On the norm-product path this
    /// is that product, a bound when the slope is the measured difference
    /// quotient of a Hessian that is linear in the step, and an estimate when
    /// the Hessian bends. On the averaged path it is twice the largest cosine
    /// coefficient in the upper half of the spectrum that the accepted grid
    /// resolves, an estimate of the coefficients above it, and zero on the
    /// grid of the determinant.
    pub margin: f64,
    /// Surface products spent on the derivative of the Hessian.
    pub products: u64,
}

impl OrbitResponse {
    /// Part of the bar that covers the remaining error of the orbit.
    pub fn charge(&self) -> f64 {
        (self.determinant + self.phase + self.rotation).abs() + self.margin
    }
}

/// The Hessians a Hill determinant was read from.
pub(crate) struct HillSamples<'a> {
    /// Mass-weighted, at `nq` uniform times of an orbit that is even in time.
    pub w: &'a [f64],
    pub nq: usize,
    /// Highest mode of the determinant's core.
    pub modes: usize,
}

/// The fluctuations' Green's function `g` at equal times, on the grid of a determinant.
struct EqualTimeGreen<'a> {
    inverse: HillCoreInverse,
    /// Mass-weighted Hessians at the nodes of the grid.
    w: &'a [f64],
    /// Their mean over the period.
    mean: Vec<f64>,
    nq: usize,
    d: usize,
    beta: f64,
    highest: usize,
}

impl<'a> EqualTimeGreen<'a> {
    fn new(orbit: &HillOrbit<'_>, w: &'a [f64], nq: usize, modes: usize) -> Result<Self, SiError> {
        let (d, beta) = (orbit.masses.len(), orbit.beta);
        let highest = highest_mode(w, nq, d, beta)?.clamp(2, modes.max(2));
        let (kernel, rank) = analytic_kernel_vectors(
            orbit.coeff,
            orbit.k_count,
            orbit.masses,
            beta,
            highest,
            orbit.n_remove,
            None,
        )?;
        let hat = fft_axis0(w, nq, d)?;
        let inverse = HillCoreInverse::new(&HillCore {
            hat: &hat,
            d,
            beta,
            modes: highest,
            kernel: &kernel,
            rank,
        })?;
        Ok(Self {
            inverse,
            w,
            mean: hat[..d * d].iter().map(|entry| entry.re).collect(),
            nq,
            d,
            beta,
            highest,
        })
    }

    /// `g` at the node `t`.
    fn at(&self, t: usize) -> Result<Vec<f64>, SiError> {
        let d = self.d;
        let mut g = self.inverse.at(t as f64 * self.beta / self.nq as f64)?;
        let (curvatures, axes) = linalg::eigh(&self.w[t * d * d..][..d * d], d)?;
        for (axis, curvature) in curvatures.iter().enumerate() {
            // A negative curvature keeps its tail. A pole is a refusal.
            let above = exterior_green_sum(*curvature, self.beta, self.highest)?;
            for (row, line) in g.chunks_exact_mut(d).enumerate() {
                for (column, value) in line.iter_mut().enumerate() {
                    *value += above * axes[row * d + axis] * axes[column * d + axis];
                }
            }
        }
        Ok(g)
    }
}

/// Highest mode in which the Green's function couples different times.
fn highest_mode(w: &[f64], nq: usize, d: usize, beta: f64) -> Result<usize, SiError> {
    let mut stiffest = 0.0_f64;
    for hessian in w.chunks_exact(d * d).take(nq / 2 + 1) {
        let curvatures = linalg::eigvalsh(hessian, d)?;
        stiffest = curvatures.iter().fold(stiffest, |m, c| m.max(c.abs()));
    }
    Ok(((STIFFNESS * stiffest).sqrt() * beta / (2.0 * PI)).ceil() as usize)
}

/// Nodes a uniform grid needs before [`curvature_weights`] can be formed on it. The mode
/// `k` couples to itself through the harmonic `2k`, which `4k` nodes resolve.
#[cfg(any(test, feature = "gpridge"))]
pub(crate) fn nodes_for_weights(
    w: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
) -> Result<usize, SiError> {
    Ok(4 * highest_mode(w, nq, d, beta)?.max(2))
}

/// What a Cartesian Hessian of the orbit weighs in the determinant: a change `dH(t)`
/// moves `-(1/2) ln|det|` by `-< tr(A(t) dH(t)) >`, the mean over the period, to first
/// order. One matrix `A = (1/2) m^(-1/2) g m^(-1/2)` for each node of the first half of
/// the grid, turning points included. `w` holds the mass-weighted Hessians at all `nq` nodes.
#[cfg(any(test, feature = "gpridge"))]
pub(crate) fn curvature_weights(
    orbit: &HillOrbit<'_>,
    w: &[f64],
    nq: usize,
) -> Result<Vec<Vec<f64>>, SiError> {
    let d = orbit.masses.len();
    if d == 0 || nq < 8 || nq % 2 == 1 || w.len() != nq * d * d {
        return Err(SiError::value("orbit weight dimensions"));
    }
    let fluctuations = EqualTimeGreen::new(orbit, w, nq, nq / 4)?;
    (0..=nq / 2)
        .map(|t| {
            let mut weight = fluctuations.at(t)?;
            for (cell, value) in weight.iter_mut().enumerate() {
                *value *= 0.5 / (orbit.masses[cell / d] * orbit.masses[cell % d]).sqrt();
            }
            Ok(weight)
        })
        .collect()
}

/// Response of the rate on `orbit` to `correction`, the first-order distance
/// to the solution. `rest` is the bar without this term and decides how much
/// work the term is worth.
///
/// The surface is asked at geometries next to the orbit. A caller that still
/// needs values on the orbit itself from a surface that learns asks for them
/// first.
pub(crate) fn orbit_response<P: Pes>(
    orbit: &HillOrbit<'_>,
    correction: &[f64],
    hill: &HillSamples<'_>,
    rest: f64,
    pes: &mut P,
) -> Result<OrbitResponse, SiError> {
    let HillOrbit {
        coeff,
        k_count,
        masses,
        beta,
        n_remove,
    } = *orbit;
    let HillSamples { w, nq, modes } = *hill;
    let d = masses.len();
    let cells = d * d;
    if d == 0
        || coeff.len() != k_count * d
        || correction.len() != coeff.len()
        || nq < 4
        || nq % 2 == 1
        || w.len() != nq * cells
    {
        return Err(SiError::value("orbit response dimensions"));
    }
    let motion = hill_border_motion(d, n_remove)?;
    let grid: Vec<f64> = (0..nq).map(|t| t as f64 * beta / nq as f64).collect();
    let path = spectral::cosine_path(coeff, k_count, d, beta, &grid);
    let step = spectral::cosine_path(correction, k_count, d, beta, &grid);
    let extent = path
        .iter()
        .zip(path[..d].iter().cycle())
        .fold(0.0_f64, |m, (x, start)| m.max((x - start).abs()));
    let reach = step.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    // A step below one ulp of the extent is still charged, at that size.
    // The phase uses a finite probe in the same direction whenever the step
    // is not identically zero.
    let floor = f64::EPSILON * extent;
    if reach == 0.0 && floor == 0.0 {
        return Ok(OrbitResponse::default());
    }
    let scale = if reach > 0.0 {
        (STEP * extent / reach).max(1.0)
    } else {
        1.0
    };
    let displaced = |sign: f64| -> Vec<f64> {
        coeff
            .iter()
            .zip(correction)
            .map(|(c, s)| c + sign * scale * s)
            .collect()
    };
    let (ahead, behind) = (displaced(1.0), displaced(-1.0));
    // B is quadratic in the coefficients, so the central difference is exact.
    let weight = |c: &[f64]| spectral::kinetic_integrals(c, k_count, d, beta, masses).1;
    let phase = (weight(&ahead) - weight(&behind)) / (4.0 * scale * weight(coeff));
    let rotation = if let ExternalMotion::Molecule { linear } = motion {
        let inertia = |c: &[f64]| {
            let path = spectral::cosine_path(c, k_count, d, beta, &grid);
            spectral::log_mean_inertia(&path, nq, masses, linear)
        };
        (inertia(&ahead)? - inertia(&behind)?) / (4.0 * scale)
    } else {
        0.0
    };
    if !(phase.is_finite() && rotation.is_finite()) {
        return Err(SiError::runtime("the response of the phase is not finite"));
    }
    let mut response = OrbitResponse {
        phase,
        rotation,
        ..OrbitResponse::default()
    };

    let hessian = |t: usize| &w[t * cells..][..cells];
    let fluctuations = EqualTimeGreen::new(orbit, w, nq, modes)?;
    let green = |t: usize| fluctuations.at(t);

    let mut nodes = coarsest_grid(nq);
    let mut at: Vec<usize> = (0..=nodes / 2).map(|j| j * (nq / nodes)).collect();
    let mut greens = at
        .iter()
        .map(|&t| green(t))
        .collect::<Result<Vec<_>, _>>()?;

    // |tr(g dW)| is at most the nuclear norm of g times the norm of dW, and
    // dW is about the steepest change of W per length on the orbit times the
    // length of the step.
    let length = |x: &mut dyn Iterator<Item = f64>| -> f64 {
        x.zip(masses).map(|(x, m)| m * x * x).sum::<f64>().sqrt()
    };
    let mut steepest = steepest_change(w, &path, nq, d, &length);
    let mass_span = masses.iter().sum::<f64>().sqrt();
    let charged_length = |t: usize| {
        let moved = length(&mut step[t * d..][..d].iter().copied());
        if reach > floor {
            moved
        } else if reach > 0.0 {
            moved * (floor / reach)
        } else {
            floor * mass_span
        }
    };
    let norm_sizes = |steepest: f64, greens: &[Vec<f64>]| -> Result<Vec<f64>, SiError> {
        at.iter()
            .zip(greens)
            .map(|(&t, g)| {
                let nuclear: f64 = linalg::eigvalsh(g, d)?.iter().map(|v| v.abs()).sum();
                Ok(0.5 * nuclear * steepest * charged_length(t))
            })
            .collect()
    };
    let mut sizes = norm_sizes(steepest, &greens)?;
    let mut size = period_mean(&sizes);
    if size <= NEGLIGIBLE * rest {
        // The along-orbit slope can miss a direction the orbit never travels.
        // One difference along the correction is the change of this step.
        if let Some(slope) = slope_along_correction(
            &ahead, k_count, beta, d, nq, masses, w, scale, &step, &length, pes,
        )? {
            response.products += d as u64;
            if slope > steepest {
                steepest = slope;
                sizes = norm_sizes(steepest, &greens)?;
                size = period_mean(&sizes);
            }
        }
        if size <= NEGLIGIBLE * rest {
            response.margin = size;
            return Ok(response);
        }
    }
    // The Hessian bends along the step. The bend is even in the step and
    // leaves a difference over both sides of the orbit.
    let share = scale * reach / extent;
    let mut uneven = 2.0 * share * size;
    let both = uneven > RESOLVED * rest;
    if both {
        uneven *= share;
    }

    // -(1/2) tr(g dW) at the listed nodes of the determinant's grid.
    let mut change_at = |at: &[usize], greens: &[Vec<f64>]| -> Result<Vec<f64>, SiError> {
        let mut displaced = |coeff: &[f64]| -> Result<Vec<f64>, SiError> {
            response.products += (at.len() * d) as u64;
            let mut moved = spectral::hessians_at_nodes(coeff, k_count, beta, d, pes, nq, at)?;
            for (k, entry) in moved.iter_mut().enumerate() {
                *entry /= (masses[k / d % d] * masses[k % d]).sqrt();
            }
            Ok(moved)
        };
        let front = displaced(&ahead)?;
        let (back, distance) = if both {
            (displaced(&behind)?, 2.0 * scale)
        } else {
            let on_orbit = at.iter().flat_map(|&t| hessian(t)).copied().collect();
            (on_orbit, scale)
        };
        Ok(greens
            .iter()
            .zip(front.chunks_exact(cells).zip(back.chunks_exact(cells)))
            .map(|(g, (front, back))| {
                let trace: f64 = g
                    .iter()
                    .zip(front.iter().zip(back))
                    .map(|(g, (front, back))| g * (front - back))
                    .sum();
                -0.5 * trace / distance
            })
            .collect())
    };
    let mut values = change_at(&at, &greens)?;
    let (determinant, margin) = loop {
        let mean = period_mean(&values);
        if nodes == nq {
            // The mean over this grid is the derivative of the determinant
            // that was computed.
            break (mean, 0.0);
        }
        let tail = highest_cosines(&values);
        // The determinant and the phase of a step nearly cancel, so the sum is
        // the measure and not the determinant alone.
        let changed = (mean + phase + rotation).abs();
        if tail <= RESOLVED * rest.max(changed) {
            break (mean, tail);
        }
        let stride = nq / nodes;
        at = (0..nodes / 2).map(|j| j * stride + stride / 2).collect();
        greens = at
            .iter()
            .map(|&t| green(t))
            .collect::<Result<Vec<_>, _>>()?;
        let between = change_at(&at, &greens)?;
        let last = values[values.len() - 1];
        values = values
            .iter()
            .zip(&between)
            .flat_map(|(node, next)| [*node, *next])
            .chain([last])
            .collect();
        nodes *= 2;
    };
    if !(determinant.is_finite() && margin.is_finite()) {
        return Err(SiError::runtime(
            "the response of the determinant is not finite",
        ));
    }
    // Rigid motions have no curvature of their own.
    let mean: Vec<f64> = fluctuations.mean.clone();
    let mut curvatures = linalg::eigvalsh(&mean, d)?;
    curvatures.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
    let softest = curvatures[(n_remove - 1).min(d - 1)].abs();
    let longest = step
        .chunks_exact(d)
        .map(|moved| length(&mut moved.iter().copied()))
        .fold(0.0, f64::max);
    let bent = (steepest * longest / softest).min(1.0);
    let doubt = margin + uneven + (APPROXIMATE + bent) * determinant.abs();
    let Some(margin) = beyond_first_order(determinant, doubt) else {
        return Err(SiError::runtime(SIGN_OPEN));
    };
    response.determinant = determinant;
    response.margin = margin;
    Ok(response)
}

/// What the change of `-(1/2) ln|det|` may have beyond its first-order term
/// `first`, which is off by up to `doubt`, when one eigenvalue carries it and
/// moves in proportion to the step. `None` when that eigenvalue may reach
/// zero on the way.
fn beyond_first_order(first: f64, doubt: f64) -> Option<f64> {
    let most = first.abs() + doubt;
    (most < 0.5).then(|| (-0.5 * (-2.0 * most).ln_1p() - first.abs()).max(doubt))
}

/// Nodes of the first time average: `nq` halved while the grid and its half
/// both keep the two turning points and eight nodes remain.
fn coarsest_grid(nq: usize) -> usize {
    let mut nodes = nq;
    while nodes > nq / COARSENING && nodes >= 16 && nodes % 8 == 0 {
        nodes /= 2;
    }
    nodes
}

/// Mean over the period of an even function from its values on the first half
/// of a uniform grid, turning points included.
pub(crate) fn period_mean(values: &[f64]) -> f64 {
    cosine_mean(values, |_| 1.0)
}

/// Mean over the period of an even function times `cosine`, which takes the
/// number of a node.
fn cosine_mean(values: &[f64], cosine: impl Fn(usize) -> f64) -> f64 {
    let half = values.len() - 1;
    let sum: f64 = values
        .iter()
        .enumerate()
        .map(|(j, value)| {
            let copies = if j == 0 || j == half { 1.0 } else { 2.0 };
            copies * cosine(j) * value
        })
        .sum();
    sum / (2 * half) as f64
}

/// Twice the largest cosine coefficient in the upper half of the spectrum
/// that the grid of `values` resolves, for an even function given as in
/// [`period_mean`].
///
/// A mean over `N` uniform nodes is off by twice the sum of the coefficients
/// at the multiples of `N` (Trefethen and Weideman). They lie above the
/// resolved ones, and the envelope of the highest resolved ones estimates
/// them. One coefficient alone, which is what the change from `N / 2` to `N`
/// nodes measures, can be small by chance: a step has a part in every cosine
/// of its orbit, and these parts do not fall off in order.
fn highest_cosines(values: &[f64]) -> f64 {
    let half = values.len() - 1;
    let nodes = 2 * half;
    let turn: Vec<f64> = (0..nodes)
        .map(|j| (2.0 * PI * j as f64 / nodes as f64).cos())
        .collect();
    (half / 2 + 1..=half)
        .map(|mode| 2.0 * cosine_mean(values, |j| turn[mode * j % nodes]).abs())
        .fold(0.0, f64::max)
}

/// Difference quotient of the Hessian along `ahead`, which is `scale` times
/// the correction. The value is `||ΔW|| / length` at the node where the
/// correction is longest. It equals the slope when the Hessian is linear in
/// the step. When the Hessian bends, it is an estimate of that slope. A gap
/// inside the rounding of the mass weighting is not a slope, and the function
/// returns `None`.
fn slope_along_correction<P: Pes>(
    ahead: &[f64],
    k_count: usize,
    beta: f64,
    d: usize,
    nq: usize,
    masses: &[f64],
    w: &[f64],
    scale: f64,
    step: &[f64],
    length: impl Fn(&mut dyn Iterator<Item = f64>) -> f64,
    pes: &mut P,
) -> Result<Option<f64>, SiError> {
    let (t_star, longest) = step
        .chunks_exact(d)
        .enumerate()
        .take(nq)
        .map(|(t, chunk)| (t, length(&mut chunk.iter().copied())))
        .fold(
            (0usize, 0.0_f64),
            |best, next| {
                if next.1 > best.1 {
                    next
                } else {
                    best
                }
            },
        );
    if !(longest > 0.0 && scale.is_finite() && scale > 0.0) {
        return Ok(None);
    }
    let moved = spectral::hessians_at_nodes(ahead, k_count, beta, d, pes, nq, &[t_star])?;
    let cells = d * d;
    let orbit = &w[t_star * cells..][..cells];
    let mut diff = 0.0;
    let mut stored = 0.0;
    for k in 0..cells {
        // Product, square root and division. Higham's Theorem 3.1 bounds
        // their relative error by gamma_3, so a gap inside that is the
        // rounding of the mass weighting and not a slope.
        let weighted = moved[k] / (masses[k / d] * masses[k % d]).sqrt();
        let gap = weighted - orbit[k];
        diff += gap * gap;
        stored += orbit[k] * orbit[k];
    }
    let gap = diff.sqrt();
    let unit = 0.5 * f64::EPSILON;
    let gamma = 3.0 * unit / (1.0 - 3.0 * unit);
    if !(gap > gamma * stored.sqrt()) {
        return Ok(None);
    }
    let slope = gap / (scale * longest);
    Ok(slope.is_finite().then_some(slope))
}

/// Largest change of the Hessian per length between neighbours of the grid.
/// Steps far below the longest one, where the orbit rests, are left out: they
/// measure rounding.
fn steepest_change(
    w: &[f64],
    path: &[f64],
    nq: usize,
    d: usize,
    length: impl Fn(&mut dyn Iterator<Item = f64>) -> f64,
) -> f64 {
    let between = |from: &[f64], t: usize, tail: usize, k: usize| {
        from[t * tail + k] - from[(t - 1) * tail + k]
    };
    let steps: Vec<(f64, f64)> = (1..=nq / 2)
        .map(|t| {
            let moved = length(&mut (0..d).map(|a| between(path, t, d, a)));
            let turned: f64 = (0..d * d).map(|k| between(w, t, d * d, k).powi(2)).sum();
            (moved, turned.sqrt())
        })
        .collect();
    let longest = steps.iter().fold(0.0_f64, |m, (moved, _)| m.max(*moved));
    steps
        .iter()
        .filter(|(moved, _)| *moved > STEP * longest)
        .map(|(moved, turned)| turned / moved)
        .fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::counter::CallCounter;
    use crate::doublewell::{coupled_masses, CoupledWell};
    use crate::hill::{action_tolerance, hill_log_ratio_bordered, HillRatio};
    use crate::orbit::{solve_orbit, OrbitFrame, OrbitSeed};
    use crate::pes::PesDeriv;

    /// The coupled proton well with its orbit at one temperature.
    struct Proton {
        well: CoupledWell,
        masses: Vec<f64>,
        beta: f64,
        coeff: Vec<f64>,
        k_count: usize,
        nq: usize,
    }

    impl Proton {
        fn at(temperature: f64) -> Self {
            let mut well = CoupledWell::new(1.0);
            let masses = coupled_masses();
            let beta = 1.0 / (spectral::KB_DEFAULT * temperature);
            let tol = action_tolerance();
            let orbit = solve_orbit(
                &OrbitSeed::Saddle {
                    x_ts: &[0.0, 0.0],
                    rayleigh: -0.16,
                    mode: &[1.0, 0.0],
                },
                &OrbitFrame {
                    masses: &masses,
                    motion: ExternalMotion::None,
                },
                1.0,
                beta,
                &mut well,
                &mut CallCounter::default(),
                tol,
            )
            .expect("orbit");
            let (coeff, k_count) = (orbit.coeff, orbit.k_count);
            let nq = crate::cbe::hill_grid(&coeff, k_count, 2, &masses, beta, tol).expect("grid");
            let mut proton = Self {
                well,
                masses,
                beta,
                coeff,
                k_count,
                nq,
            };
            let coarse =
                |ratio: Result<HillRatio, SiError>| matches!(ratio, Err(SiError::Coarse(_)));
            while coarse(proton.try_ratio(&proton.coeff, None)) {
                proton.nq *= 2;
            }
            proton
        }

        fn samples(&self, coeff: &[f64]) -> Vec<f64> {
            let nodes: Vec<usize> = (0..=self.nq / 2).collect();
            let hessians = spectral::hessians_at_nodes(
                coeff,
                self.k_count,
                self.beta,
                2,
                &mut self.well.clone(),
                self.nq,
                &nodes,
            )
            .expect("Hessians");
            spectral::mass_weighted_full(&hessians, self.nq, &self.masses)
        }

        fn try_ratio(&self, coeff: &[f64], modes: Option<usize>) -> Result<HillRatio, SiError> {
            hill_log_ratio_bordered(
                &self.samples(coeff),
                self.nq,
                2,
                self.beta,
                coeff,
                self.k_count,
                &self.masses,
                1,
                modes,
                true,
            )
        }

        fn ratio(&self, coeff: &[f64], modes: Option<usize>) -> HillRatio {
            self.try_ratio(coeff, modes).expect("Hill determinant")
        }

        fn try_response(&self, step: &[f64], rest: f64) -> Result<OrbitResponse, SiError> {
            orbit_response(
                &HillOrbit {
                    coeff: &self.coeff,
                    k_count: self.k_count,
                    masses: &self.masses,
                    beta: self.beta,
                    n_remove: 1,
                },
                step,
                &HillSamples {
                    w: &self.samples(&self.coeff),
                    nq: self.nq,
                    modes: self.ratio(&self.coeff, None).modes,
                },
                rest,
                &mut self.well.clone(),
            )
        }

        fn response(&self, step: &[f64], rest: f64) -> OrbitResponse {
            self.try_response(step, rest).expect("response")
        }

        fn moved(&self, step: &[f64], share: f64) -> Vec<f64> {
            self.coeff
                .iter()
                .zip(step)
                .map(|(c, s)| c + share * s)
                .collect()
        }

        /// An even step with a part in every cosine of both coordinates.
        fn step(&self, size: f64) -> Vec<f64> {
            (0..self.coeff.len())
                .map(|i| size * (0.7 * i as f64).cos() / (1.0 + i as f64))
                .collect()
        }
    }

    #[test]
    fn the_response_is_the_slope_of_the_rate_along_the_step() {
        let proton = Proton::at(300.0);
        let step = proton.step(1e-4);
        let modes = proton.ratio(&proton.coeff, None).modes;
        let along = |sign: f64| {
            let coeff = proton.moved(&step, sign);
            let (_, weight) =
                spectral::kinetic_integrals(&coeff, proton.k_count, 2, proton.beta, &proton.masses);
            let phase = spectral::thermal_phase(weight).expect("phase");
            (proton.ratio(&coeff, Some(modes)).raw, phase)
        };
        let (up, down) = (along(1.0), along(-1.0));
        let (determinant, phase) = (0.5 * (up.0 - down.0), 0.5 * (up.1 - down.1));
        let got = proton.response(&step, 0.0);
        // The modes above the core of the Green's function cost 5e-5.
        assert!(
            (got.determinant - determinant).abs() <= 2e-4 * determinant.abs(),
            "{got:?} against {determinant:e}"
        );
        assert!(
            (got.phase - phase).abs() <= 1e-6 * phase.abs(),
            "{} against {phase}",
            got.phase
        );
        assert_eq!(got.rotation, 0.0);
        assert!(got.margin <= 1e-2 * got.determinant.abs());
        // Two coordinates at half the nodes, on both sides of the orbit.
        assert!(got.products > 0 && got.products <= 2 * (proton.nq + 2) as u64);
    }

    #[test]
    fn the_weights_give_the_slope_of_the_determinant_with_the_curvatures() {
        let proton = Proton::at(300.0);
        let w = proton.samples(&proton.coeff);
        let (nq, cells) = (proton.nq, 4);
        let modes = proton.ratio(&proton.coeff, None).modes;
        let orbit = HillOrbit {
            coeff: &proton.coeff,
            k_count: proton.k_count,
            masses: &proton.masses,
            beta: proton.beta,
            n_remove: 1,
        };
        let weights = curvature_weights(&orbit, &w, nq).expect("weights");
        assert_eq!(weights.len(), nq / 2 + 1);
        assert!(nodes_for_weights(&w, nq, 2, proton.beta).expect("nodes") <= nq);
        let mut moved_by = 0;
        // Mass-weighted changes along the path, across it and between the two, each at
        // the ends, at the middle and evenly over the period.
        for change in [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0, 0.0],
        ] {
            for harmonic in [0.0, 1.0, 2.0] {
                let size = |t: usize| 1e-9 * (2.0 * PI * harmonic * t as f64 / nq as f64).cos();
                let raw = |sign: f64| {
                    let moved: Vec<f64> = (0..nq * cells)
                        .map(|i| w[i] + sign * size(i / cells) * change[i % cells])
                        .collect();
                    hill_log_ratio_bordered(
                        &moved,
                        nq,
                        2,
                        proton.beta,
                        &proton.coeff,
                        proton.k_count,
                        &proton.masses,
                        1,
                        Some(modes),
                        true,
                    )
                    .expect("Hill determinant")
                    .raw
                };
                let slope = 0.5 * (raw(1.0) - raw(-1.0));
                let traces: Vec<f64> = weights
                    .iter()
                    .enumerate()
                    .map(|(t, weight)| {
                        let trace: f64 = (0..cells)
                            .map(|cell| {
                                let mass = proton.masses[cell / 2] * proton.masses[cell % 2];
                                weight[cell] * mass.sqrt() * change[cell]
                            })
                            .sum();
                        size(t) * trace
                    })
                    .collect();
                let got = -period_mean(&traces);
                assert!(
                    (got - slope).abs() <= 1e-3 * slope.abs() + 1e-15,
                    "{change:?} {harmonic}: {got:e} against {slope:e}"
                );
                moved_by += usize::from(slope.abs() > 1e-7);
            }
        }
        // The symmetry of the orbit in time takes the other four away.
        assert_eq!(moved_by, 5);
    }

    #[test]
    fn a_difference_to_one_side_is_off_by_less_than_its_margin() {
        let proton = Proton::at(300.0);
        let step = proton.step(1e-4);
        let both = proton.response(&step, 1e-7);
        let one = proton.response(&step, 1e-5);
        assert_eq!(both.products, 2 * one.products);
        let gap = (one.determinant - both.determinant).abs();
        assert!(gap > 0.0 && gap <= one.margin, "{gap:e}");
    }

    #[test]
    fn one_small_eigenvalue_is_followed_until_its_sign_is_open() {
        for x in [1e-9_f64, 1e-3, 0.2, 0.499] {
            for first in [x, -x] {
                let change = -0.5 * (1.0 - 2.0 * first).ln();
                let margin = beyond_first_order(first, 0.0).expect("same sign");
                assert!((change - first).abs() <= margin * (1.0 + 1e-6) + 1e-16);
                let doubt = 1e-3 * first.abs();
                let wider = beyond_first_order(first, doubt).expect("same sign");
                assert!(wider >= margin + 0.999 * doubt);
            }
        }
        assert_eq!(beyond_first_order(0.5, 0.0), None);
        assert_eq!(beyond_first_order(-0.45, 0.1), None);

        // At 100 K the eigenvalue of the kink separation is 1e-4 of the
        // others and the determinant follows it alone.
        let proton = Proton::at(100.0);
        let small = proton.response(&proton.step(1e-6), 0.0);
        let modes = proton.ratio(&proton.coeff, None).modes;
        let raw = |coeff: &[f64]| proton.ratio(coeff, Some(modes)).raw;
        for reach in [-0.4, -0.1, 0.1, 0.4] {
            let step = proton.step(1e-6 * reach / small.determinant);
            let got = proton.response(&step, 0.0);
            assert!((got.determinant / reach - 1.0).abs() < 1e-3, "{got:?}");
            let change = raw(&proton.moved(&step, 1.0)) - raw(&proton.coeff);
            assert!((change - got.determinant).abs() <= got.margin, "{got:?}");
        }
        let far = proton.step(1e-6 * 0.6 / small.determinant.abs());
        let refused = proton.try_response(&far, 0.0);
        assert!(matches!(refused, Err(SiError::Runtime(_))), "{refused:?}");
    }

    #[test]
    fn a_negligible_step_is_charged_by_its_norms() {
        let proton = Proton::at(300.0);
        let step = proton.step(1e-9);
        let measured = proton.response(&step, 0.0);
        let estimated = proton.response(&step, 1.0);
        // One node of the correction is measured before the norm product is accepted.
        assert_eq!(estimated.products, 2);
        assert_eq!(estimated.determinant, 0.0);
        assert_eq!(estimated.phase, measured.phase);
        assert!(estimated.margin >= measured.determinant.abs() + measured.margin);
        assert!(estimated.margin <= NEGLIGIBLE);
        // A step below one ulp of the extent still moves a soft eigenvalue.
        // The charge is the norm product at that ulp, so the margin is not zero.
        let none = proton.response(&proton.step(1e-17), 1.0);
        assert!(
            none.margin > 0.0,
            "a sub-resolution step was dropped: {none:?}"
        );
    }

    /// A Hessian that is constant on the orbit and changes across it.
    ///
    /// `V = -x^2/2 + w y^2/2 + g y^3/6` with `w = 0.04` and `g = 2`. The
    /// orbit stays at `y = 0`, so the along-orbit slope of the Hessian is
    /// zero. A step in `y` still moves `H_yy` by `g`.
    struct AcrossOrbit {
        w: f64,
        g: f64,
    }

    impl Pes for AcrossOrbit {
        fn evaluate(&mut self, _: &[f64], n_geom: usize, _: usize, _: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let hyy = self.w + self.g * x[1];
            Ok(vec![-v[0], hyy * v[1]])
        }
    }

    #[test]
    fn a_step_across_the_orbit_is_not_charged_as_zero() {
        let (w_curv, g) = (0.04, 2.0);
        let masses = [1.0, 1.0];
        // Just above the crossover of the x curvature, so the barrier is not a pole.
        let beta = 1.01 * 2.0 * PI;
        let k_count = 2usize;
        let d = 2usize;
        let nq = 32usize;
        // A short swing in x. y stays zero, so H is constant along the path.
        let coeff = [0.0, 0.0, 0.2, 0.0];
        let mut samples = vec![0.0; nq * d * d];
        for hessian in samples.chunks_exact_mut(d * d) {
            hessian[0] = -1.0;
            hessian[3] = w_curv;
        }
        let step = [0.0, 1.0e-4, 0.0, 0.0];
        let mut surface = AcrossOrbit { w: w_curv, g };
        let got = orbit_response(
            &HillOrbit {
                coeff: &coeff,
                k_count,
                masses: &masses,
                beta,
                n_remove: 1,
            },
            &step,
            &HillSamples {
                w: &samples,
                nq,
                modes: 4,
            },
            1.0,
            &mut surface,
        )
        .expect("response");
        // The orbit never travels in y, so the along-orbit slope is zero and
        // says nothing about this step.
        assert!(
            got.products >= d as u64,
            "the correction was not measured: {got:?}"
        );
        assert!(
            got.charge() > 0.0,
            "a cross-orbit step was charged as zero: {got:?}"
        );
    }

    /// Refuses every request.
    struct Closed;

    impl Pes for Closed {
        fn evaluate(&mut self, _: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            panic!("the surface was asked");
        }
    }

    /// Cartesian Hessian whose mass-weighted form is `0.7` on the diagonal.
    struct ConstantHessian {
        masses: Vec<f64>,
    }

    impl Pes for ConstantHessian {
        fn evaluate(&mut self, _: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            panic!("the surface was asked for a value");
        }

        fn product(&mut self, _: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let d = self.masses.len();
            let mut image = vec![0.0; d];
            for row in 0..d {
                for column in 0..d {
                    if row == column {
                        let scale = (self.masses[row] * self.masses[column]).sqrt();
                        image[row] += 0.7 * scale * v[column];
                    }
                }
            }
            Ok(image)
        }
    }

    #[test]
    fn a_stretched_molecule_turns_and_moves_by_the_power_laws() {
        // B and every moment of inertia are quadratic in the lengths.
        let masses = [12.0, 12.0, 12.0, 1.0, 1.0, 1.0, 16.0, 16.0, 16.0];
        let coeff = [
            0.0, 0.0, 0.0, 1.1, 0.8, 0.0, -1.2, 0.3, 0.5, // mean geometry
            0.01, -0.005, 0.0, -0.12, 0.06, 0.0, 0.0, 0.0, 0.0, // first cosine
        ];
        let (nq, d) = (32, masses.len());
        let mut w = vec![0.0; nq * d * d];
        for hessian in w.chunks_exact_mut(d * d) {
            for axis in 0..d {
                hessian[axis * d + axis] = 0.7;
            }
        }
        let stretch = 1e-7;
        let step: Vec<f64> = coeff.iter().map(|c| stretch * c).collect();
        let got = orbit_response(
            &HillOrbit {
                coeff: &coeff,
                k_count: 2,
                masses: &masses,
                beta: 6.0,
                n_remove: 7,
            },
            &step,
            &HillSamples {
                w: &w,
                nq,
                modes: 7,
            },
            1.0,
            &mut ConstantHessian {
                masses: masses.to_vec(),
            },
        )
        .expect("response");
        assert!((got.phase / stretch - 1.0).abs() < 1e-6, "{got:?}");
        assert!((got.rotation / stretch - 3.0).abs() < 1e-6, "{got:?}");
        // The Hessian is the same everywhere. Rebuilding it along the step
        // stays inside the rounding of the mass weighting, so nothing is charged.
        assert_eq!((got.determinant, got.margin, got.products), (0.0, 0.0, 0));
        assert!((got.charge() / stretch - 4.0).abs() < 1e-6);
    }

    #[test]
    fn the_margin_reads_the_upper_half_of_the_resolved_spectrum() {
        let grid = |nodes: usize, function: &dyn Fn(f64) -> f64| -> Vec<f64> {
            (0..=nodes / 2)
                .map(|j| function(2.0 * PI * j as f64 / nodes as f64))
                .collect()
        };
        // Sixteen nodes resolve the cosines up to 8. The sixth and the seventh
        // lie in the upper half, the third does not.
        let smooth = |x: f64| 1.0 + 0.5 * (3.0 * x).cos();
        let rough = |x: f64| smooth(x) + 2e-3 * (6.0 * x).cos() - 3e-3 * (7.0 * x).cos();
        assert!(highest_cosines(&grid(16, &smooth)) < 1e-15);
        assert!((highest_cosines(&grid(16, &rough)) - 3e-3).abs() < 1e-15);
        assert!((period_mean(&grid(16, &rough)) - 1.0).abs() < 1e-15);
        // Eight nodes fold the seventh cosine onto the first and the sixth
        // onto the second. The third is then in the upper half.
        assert!((highest_cosines(&grid(8, &rough)) - 0.5).abs() < 1e-15);
    }

    #[test]
    fn the_time_average_margin_covers_one_more_grid() {
        let mut proton = Proton::at(450.0);
        let step = proton.step(1.0e-5);
        proton.nq = 128;
        let coarse = proton.response(&step, 0.0);
        proton.nq = 512;
        let fine = proton.response(&step, 0.0);
        let gap = (coarse.determinant - fine.determinant).abs();
        assert!(
            coarse.margin >= gap,
            "margin {:e} under the grid gap {:e}: coarse {coarse:?} fine {fine:?}",
            coarse.margin,
            gap
        );
    }

    #[test]
    fn mismatched_dimensions_are_refused() {
        let orbit = HillOrbit {
            coeff: &[0.0, 1.0],
            k_count: 2,
            masses: &[1.0],
            beta: 6.0,
            n_remove: 1,
        };
        let w = [1.0; 8];
        for (step, nq) in [(&[0.0][..], 8), (&[0.0, 1.0], 6), (&[0.0, 1.0], 7)] {
            let samples = HillSamples {
                w: &w,
                nq,
                modes: 1,
            };
            let refused = orbit_response(&orbit, step, &samples, 1.0, &mut Closed);
            assert!(matches!(refused, Err(SiError::Value(_))), "{refused:?}");
        }
    }
}
