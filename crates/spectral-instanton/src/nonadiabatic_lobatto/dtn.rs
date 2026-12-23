//! Fluctuation determinant from Dirichlet--to--Neumann sweeps of both panels.
//!
//! Each panel is swept from its turning point to the hop. With the turning
//! point held (`Lambda_D`) or free (`Lambda_N`) the sweep eliminates one element
//! after the other, and `ln|det(-Delta)|` with `Delta = Lambda_N - Lambda_D` is a
//! sum of logarithms of well-conditioned element pivots. Nothing is multiplied
//! up to `exp(-omega T)`, so a stiff mode neither underflows nor hides a soft
//! one.
//!
//! The pivots also count the unstable fluctuations of the path. The free sweep
//! together with `S_+ = Lambda_N0 + Lambda_N1` counts the fluctuations that are
//! even about the turning points, and the held sweep with
//! `S_- = Lambda_D0 + Lambda_D1` counts the odd ones.

use ndarray::{s, Array2};
use rgsafemath_core::{exact_sum_f64, log_sinh_positive, ndarray_ext::gemm_dot2_nd};

use super::dense::{log_abs_inertia, mass_weighted, row_major, solve_mat, symmetrize};
use super::mesh::{OrbitSamples, PanelMesh, ReferenceElement, SurfaceCalls};
use super::partition::RigidSplit;
use super::path_curvature::{nodal_hessians, Curvature};
use super::LobattoGoldenOptions;
use crate::error::{GoldenRefusal, SiError};
use crate::golden::DiabaticPair;
use crate::linalg;
use crate::pes::Pes;

const LN_2: f64 = std::f64::consts::LN_2;

/// Fluctuation determinant of a two-panel path and the numbers behind it.
#[derive(Debug, Clone)]
pub struct DtnTwoPanelResult {
    /// Logarithm of the fluctuation factor of the rate,
    /// `1/2 ln(2^(r - 2d) det(-Delta_0) det(-Delta_1) det G / (det' S_+ det S_-))`.
    pub log_prefactor_ratio: f64,
    /// `ln|det(-Delta)|` of the reactant and the product panel.
    pub log_det_neg_delta: [f64; 2],
    /// `ln det' S_+` without the rigid motions.
    pub log_det_s_plus: f64,
    /// `ln|det S_-|`.
    pub log_det_s_minus: f64,
    /// `ln det G`, the Gram determinant of the rigid motions at the hop.
    pub log_det_g_rigid_hop: f64,
    /// Number `r` of rigid motions.
    pub rigid_modes: usize,
    /// Elements of each panel after the split for the stiffest mode.
    pub elements: [usize; 2],
    /// Degree of these elements.
    pub degree: usize,
}

/// One row of [`dtn_scaling_stability_probe`].
#[derive(Debug, Clone)]
pub struct DtnStabilityRow {
    pub beta_omega: f64,
    pub exact_log_prefactor: f64,
    pub scaled_log_prefactor: f64,
    pub scaled_rel_err: f64,
    /// `None` when the product of the element factors is not a positive number.
    pub raw_log_prefactor: Option<f64>,
    pub raw_rel_err: Option<f64>,
    /// `ln(-Delta)` of one panel.
    pub delta_log_scale: f64,
}

/// Vertex block of a mass-weighted element with its bubbles eliminated. The
/// outer vertex is on the side of the turning point.
#[derive(Clone)]
struct CondensedElement {
    outer: Array2<f64>,
    coupling: Array2<f64>,
    inner: Array2<f64>,
    /// Bubble directions whose curvature has the wrong sign for the element.
    unstable: usize,
}

/// Condense `A_ij = (2/h) int phi_i' phi_j' + (h/2) int phi_i phi_j W` over one
/// element of signed length `h`. `curvatures` holds `W` at the quadrature nodes.
fn condense_element(
    element: &ReferenceElement,
    h: f64,
    curvatures: &[Array2<f64>],
) -> Result<CondensedElement, SiError> {
    let d = curvatures[0].nrows();
    let shapes = element.degree + 1;
    let mut a = Array2::<f64>::zeros((shapes * d, shapes * d));
    for ((shape, w), curvature) in element.shapes.iter().zip(&element.weights).zip(curvatures) {
        for i in 0..shapes {
            for j in 0..shapes {
                let mut block = a.slice_mut(s![i * d..(i + 1) * d, j * d..(j + 1) * d]);
                block.scaled_add(0.5 * h * w * shape.values[i] * shape.values[j], curvature);
                block.diag_mut().map_inplace(|v| {
                    *v += 2.0 / h * w * shape.derivatives[i] * shape.derivatives[j]
                });
            }
        }
    }
    let a = symmetrize(&a);
    let hats = 2 * d;
    let bubbles = a.slice(s![hats.., hats..]).to_owned();
    let border = a.slice(s![hats.., ..hats]).to_owned();
    let (_, negative) = log_abs_inertia(&bubbles)?;
    let response = solve_mat(&bubbles, &border)?;
    let vertices =
        symmetrize(&(&a.slice(s![..hats, ..hats]) - &gemm_dot2_nd(border.t(), response.view())));
    Ok(CondensedElement {
        outer: vertices.slice(s![d.., d..]).to_owned(),
        coupling: vertices.slice(s![d.., ..d]).to_owned(),
        inner: vertices.slice(s![..d, ..d]).to_owned(),
        unstable: unstable(h, negative, bubbles.nrows()),
    })
}

/// Directions with the wrong sign of curvature. A panel of negative duration
/// has a negative definite kinetic term, so its stable sign is the negative one.
fn unstable(duration: f64, negative: usize, size: usize) -> usize {
    if duration > 0.0 {
        negative
    } else {
        size - negative
    }
}

/// Boundary operators of one panel at the hop.
struct PanelSweep {
    dirichlet: Array2<f64>,
    neumann: Array2<f64>,
    log_det_neg_delta: f64,
    /// Unstable directions with the turning point free and held.
    even: usize,
    odd: usize,
}

/// `K_ii - K_oi^T pivot^-1 K_oi`, the operator at the inner vertex.
fn eliminate(element: &CondensedElement, pivot: &Array2<f64>) -> Result<Array2<f64>, SiError> {
    let transfer = solve_mat(pivot, &element.coupling)?;
    Ok(symmetrize(
        &(&element.inner - &gemm_dot2_nd(element.coupling.t(), transfer.view())),
    ))
}

/// Sweep the elements of one panel, given from the turning point to the hop.
fn sweep_panel(elements: &[CondensedElement], duration: f64) -> Result<PanelSweep, SiError> {
    let Some((first, rest)) = elements.split_first() else {
        return Err(SiError::value("a panel sweep needs at least one element"));
    };
    let d = first.outer.nrows();
    let bubbles: usize = elements.iter().map(|element| element.unstable).sum();
    let (log_outer, negative) = log_abs_inertia(&first.outer)?;
    let log_coupling = |element: &CondensedElement| {
        linalg::log_abs_det_qr(&row_major(&element.coupling), d).map(|value| 2.0 * value)
    };
    let mut terms = vec![log_coupling(first)?, -log_outer];
    let mut even = bubbles + unstable(duration, negative, d);
    let mut odd = bubbles;
    let mut dirichlet = first.inner.clone();
    let mut neumann = eliminate(first, &first.outer)?;
    for element in rest {
        let held = symmetrize(&(&dirichlet + &element.outer));
        let free = symmetrize(&(&neumann + &element.outer));
        let (log_held, negative_held) = log_abs_inertia(&held)?;
        let (log_free, negative_free) = log_abs_inertia(&free)?;
        terms.extend([log_coupling(element)?, -log_held, -log_free]);
        odd += unstable(duration, negative_held, d);
        even += unstable(duration, negative_free, d);
        dirichlet = eliminate(element, &held)?;
        neumann = eliminate(element, &free)?;
    }
    Ok(PanelSweep {
        dirichlet,
        neumann,
        log_det_neg_delta: exact_sum_f64(&terms),
        even,
        odd,
    })
}

/// Largest local frequency at the sampled points of one panel.
fn stiffest_frequency(hessians: &[Vec<f64>], masses: &[f64]) -> Result<f64, SiError> {
    let mut largest = 0.0_f64;
    for hessian in hessians {
        let weighted = row_major(&mass_weighted(hessian, masses)?);
        for value in linalg::eigvalsh_values(&weighted, masses.len())? {
            largest = largest.max(value.abs());
        }
    }
    Ok(largest.sqrt())
}

/// Largest phase `phi = omega |h|` that an element of `degree` resolves.
///
/// A mode decays by `exp(-phi)` over an element, and by `exp(-phi_d)` in a chain
/// of polynomial elements. For degree `p` and a small phase the relative error of
/// `phi_d` is `(p! / (2p)!)^2 phi^(2p) / (4p + 2)`, Ainsworth, SIAM J. Numer. Anal.
/// 42, 553 (2004), doi:10.1137/S0036142903423460. At `phi = p - 1` it is 7.3e-4
/// for degree 2 and falls by more than one half with every further degree. From
/// about `phi = 2 p` on, `phi_d` no longer grows with the phase.
fn resolved_phase(degree: usize) -> f64 {
    degree as f64 - 1.0
}

/// Quadrature nodes of a panel whose elements are split into equal parts, as
/// `(element, xi)` of the unsplit elements.
fn split_nodes(elements: usize, split: usize, nodes: &[f64]) -> Vec<(usize, f64)> {
    let mut refined = Vec::with_capacity(elements * split * nodes.len());
    for element in 0..elements {
        for part in 0..split {
            refined.extend(nodes.iter().map(|&xi| {
                let position = (2 * part + 1) as f64 + xi;
                (
                    element,
                    if split == 1 {
                        xi
                    } else {
                        position / split as f64 - 1.0
                    },
                )
            }));
        }
    }
    refined
}

/// Elements of the determinant, each element of the path in equal parts.
///
/// The path is continuous in the panel time, so the determinant has its own mesh.
#[derive(Debug, Clone, Copy)]
pub(super) struct SweepMesh {
    /// Elements of the path on each panel.
    pub elements: [usize; 2],
    /// Equal parts of each of them.
    pub parts: [usize; 2],
    pub degree: usize,
    /// Quadrature nodes of an element beyond `degree + 1`.
    pub extra_nodes: usize,
}

impl SweepMesh {
    /// Parts whose length times the stiffest frequency is below `dtn_max_phase` and
    /// below [`resolved_phase`], because a polynomial cannot represent a transfer
    /// `omega / sinh(omega h)` that is far below one. `hessians` are those at the
    /// quadrature nodes of a path of the signed half `durations`.
    pub fn new(
        elements: [usize; 2],
        durations: [f64; 2],
        masses: &[f64],
        hessians: &[Vec<Vec<f64>>; 2],
        path_degree: usize,
        options: &LobattoGoldenOptions,
    ) -> Result<Self, SiError> {
        let degree = options.dtn_degree.unwrap_or(path_degree.max(8));
        let largest_phase = options.dtn_max_phase.min(resolved_phase(degree));
        let mut parts = [1; 2];
        for alpha in 0..2 {
            let length = durations[alpha].abs() / elements[alpha] as f64;
            let phase = length * stiffest_frequency(&hessians[alpha], masses)?;
            parts[alpha] = (phase / largest_phase).ceil().max(1.0) as usize;
        }
        Ok(Self {
            elements,
            parts,
            degree,
            extra_nodes: options.extra_quad_nodes.max(3),
        })
    }
}

/// Determinant of the fluctuations about a path at fixed `tau`.
///
/// The path is given by its `hop`, the signed half `durations` and the Cartesian
/// Hessians along it. `hessians(alpha, nodes)` are those of one panel at points
/// `(element, xi)` of the elements of the path.
///
/// Refused with [`GoldenRefusal::OrbitIndex`] unless every fluctuation is
/// stable. Together with a maximum of the action in `tau` this is sufficient for
/// the leading golden-rule instanton, but not necessary.
pub(super) fn sweep_path(
    mesh: &SweepMesh,
    hop: &[f64],
    durations: [f64; 2],
    masses: &[f64],
    free: bool,
    hessians: &mut dyn FnMut(usize, &[(usize, f64)]) -> Result<Vec<Vec<f64>>, SiError>,
) -> Result<DtnTwoPanelResult, SiError> {
    let d = masses.len();
    let element = ReferenceElement::new(
        mesh.degree,
        mesh.degree.saturating_add(1 + mesh.extra_nodes),
    )?;
    let mut elements = [0; 2];
    let mut sweeps = Vec::with_capacity(2);
    for alpha in 0..2 {
        let (count, split) = (mesh.elements[alpha], mesh.parts[alpha]);
        elements[alpha] = count * split;
        let length = durations[alpha] / count as f64;
        let mut chain = hessians(alpha, &split_nodes(count, split, &element.nodes))?
            .chunks_exact(element.nodes.len())
            .map(|block| {
                let weighted = block
                    .iter()
                    .map(|hessian| mass_weighted(hessian, masses))
                    .collect::<Result<Vec<_>, _>>()?;
                condense_element(&element, length / split as f64, &weighted)
            })
            .collect::<Result<Vec<_>, SiError>>()?;
        chain.reverse();
        sweeps.push(sweep_panel(&chain, durations[alpha])?);
    }

    let hop = RigidSplit::new(hop, masses, free)?;
    let s_plus = &sweeps[0].neumann + &sweeps[1].neumann;
    let s_minus = &sweeps[0].dirichlet + &sweeps[1].dirichlet;
    let (log_det_s_plus, negative_plus) = log_abs_inertia(&hop.reduce(&s_plus))?;
    let (log_det_s_minus, negative_minus) = log_abs_inertia(&s_minus)?;
    let even = sweeps[0].even + sweeps[1].even + negative_plus;
    let odd =
        sweeps[0].odd + sweeps[1].odd + unstable(durations[0] * durations[1], negative_minus, d);
    if even + odd > 0 {
        return Err(SiError::golden(GoldenRefusal::OrbitIndex { even, odd }));
    }
    let log_det_neg_delta = [sweeps[0].log_det_neg_delta, sweeps[1].log_det_neg_delta];
    let log_prefactor_ratio = 0.5
        * exact_sum_f64(&[
            (hop.modes as f64 - 2.0 * d as f64) * LN_2,
            log_det_neg_delta[0],
            log_det_neg_delta[1],
            hop.log_det,
            -log_det_s_plus,
            -log_det_s_minus,
        ]);
    if !log_prefactor_ratio.is_finite() {
        return Err(SiError::runtime(
            "the fluctuation determinant is not finite",
        ));
    }
    Ok(DtnTwoPanelResult {
        log_prefactor_ratio,
        log_det_neg_delta,
        log_det_s_plus,
        log_det_s_minus,
        log_det_g_rigid_hop: hop.log_det,
        rigid_modes: hop.modes,
        elements,
        degree: mesh.degree,
    })
}

/// [`sweep_path`] for the path `z` of `mesh`, with the surface Hessians that
/// `curvature` stands for. `orbit_hessians` are those at the quadrature nodes of the
/// path itself.
#[allow(clippy::too_many_arguments)]
pub(super) fn two_panel_determinant<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    mesh: &PanelMesh,
    z: &[f64],
    samples: &OrbitSamples,
    sweep: &SweepMesh,
    free: bool,
    curvature: Curvature<'_>,
    orbit_hessians: &[Vec<Vec<f64>>; 2],
    calls: &mut SurfaceCalls,
) -> Result<DtnTwoPanelResult, SiError> {
    let masses = pair.masses.clone();
    let durations = mesh.half_durations(z, pair.period);
    let hop = &z[..mesh.layout.dim];
    sweep_path(sweep, hop, durations, &masses, free, &mut |alpha, nodes| {
        if nodes == mesh.nodes(alpha) {
            return Ok(orbit_hessians[alpha].clone());
        }
        nodal_hessians(pair, mesh, z, samples, alpha, nodes, curvature, free, calls)
    })
}

/// Compare the sum of logarithms with the plain binary64 product of the same
/// element factors on a harmonic mode with a symmetric split.
///
/// The exact fluctuation factor is `1 / (2 sinh(beta omega / 2))`.
pub fn dtn_scaling_stability_probe(
    beta_omega_values: &[f64],
    degree: usize,
) -> Result<Vec<DtnStabilityRow>, SiError> {
    let element = ReferenceElement::new(degree, degree.saturating_add(4))?;
    let unit = vec![Array2::<f64>::eye(1); element.nodes.len()];
    beta_omega_values
        .iter()
        .map(|&beta_omega| {
            if !(beta_omega.is_finite() && beta_omega > 0.0) {
                return Err(SiError::value("beta_omega must be positive"));
            }
            let half = 0.25 * beta_omega;
            let count = half.ceil().max(1.0) as usize;
            let block = condense_element(&element, half / count as f64, &unit)?;
            let exact = -(LN_2 + log_sinh_positive(0.5 * beta_omega));
            let factor = |log_delta: f64, neumann: f64, dirichlet: f64| {
                0.5 * (2.0 * log_delta - 4.0 * LN_2 - neumann.ln() - dirichlet.ln())
            };
            let error = |value: f64| ((value - exact) / exact.abs().max(1.0)).abs();

            let sweep = sweep_panel(&vec![block.clone(); count], half)?;
            let scaled = factor(
                sweep.log_det_neg_delta,
                sweep.neumann[[0, 0]],
                sweep.dirichlet[[0, 0]],
            );

            let square = block.coupling[[0, 0]].powi(2);
            let (outer, inner) = (block.outer[[0, 0]], block.inner[[0, 0]]);
            let mut delta = square / outer;
            let (mut dirichlet, mut neumann) = (inner, inner - delta);
            for _ in 1..count {
                let (held, free) = (dirichlet + outer, neumann + outer);
                delta *= square / (held * free);
                dirichlet = inner - square / held;
                neumann = inner - square / free;
            }
            let raw = factor(delta.ln(), neumann, dirichlet);
            let raw_log_prefactor = raw.is_finite().then_some(raw);
            Ok(DtnStabilityRow {
                beta_omega,
                exact_log_prefactor: exact,
                scaled_log_prefactor: scaled,
                scaled_rel_err: error(scaled),
                raw_log_prefactor,
                raw_rel_err: raw_log_prefactor.map(error),
                delta_log_scale: sweep.log_det_neg_delta,
            })
        })
        .collect()
}
