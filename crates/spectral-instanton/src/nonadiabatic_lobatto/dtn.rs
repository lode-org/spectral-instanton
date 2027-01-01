//! Fluctuation determinant from Dirichlet--to--Neumann sweeps of both panels.
//!
//! Each panel is swept from its turning point to the hop by the reduction of a
//! chain of elements in `dtn_chain`, with the turning point held (`Lambda_D`)
//! and free (`Lambda_N`). `ln|det(-Delta)|` with `Delta = Lambda_N - Lambda_D` is
//! a sum of logarithms of well-conditioned element pivots. Nothing is multiplied
//! up to `exp(-omega T)`, so a stiff mode neither underflows nor hides a soft
//! one.
//!
//! The pivots also count the unstable fluctuations of the path. The free sweep
//! together with `S_+ = Lambda_N0 + Lambda_N1` counts the fluctuations that are
//! even about the turning points, and the held sweep with
//! `S_- = Lambda_D0 + Lambda_D1` counts the odd ones.
//!
//! A mode with a small `omega T` leaves `Lambda_N` far below the entries of the
//! elements, and a mode of the inverted regime that is the same on both surfaces has
//! nearly opposite operators on the two panels. The rounding error of `S_+` and `S_-` is
//! therefore the one that the sweeps carry along, and not that of their own size.

use std::collections::BTreeMap;

use ndarray::{Array1, Array2};
use rgsafemath_core::{exact_sum_f64, gamma, log_sinh_positive};

use super::dense::{from_row_major, mass_weighted, row_major, symmetrize};
use super::mesh::{OrbitSamples, PanelMesh, Shares, SurfaceCalls, TimeCurvature};
use super::noise::SweptHessians;
use super::partition::RigidSplit;
use super::path_curvature::{nodal_hessians, Curvature};
use super::path_hessian::{all_diagonal, bytes, only_diagonal, LARGEST_ARRAY, LARGEST_PANEL};
use super::LobattoGoldenOptions;
use crate::dtn_chain::{condense, resolve, row_sum, shifted, ChainEnd, Element, Ends, LobattoRef};
use crate::error::{DtnRefusal, DtnStage, GoldenRefusal, SiError};
use crate::golden::DiabaticPair;
use crate::linalg;
use crate::outward::neg_ln_one_minus_up;
use crate::pes::Pes;
use crate::spectral::principal_inertia;
use crate::ward::mass_center;

const LN_2: f64 = std::f64::consts::LN_2;

/// Fluctuation determinant of a two-panel path and the numbers behind it.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct DtnTwoPanelResult {
    /// Logarithm of the fluctuation factor of the rate,
    /// `1/2 ln(2^(r - 2d) det(-Delta_0) det(-Delta_1) det G / (det' S_+ det S_-))`.
    pub log_prefactor_ratio: f64,
    /// Bound of the rounding error of `log_prefactor_ratio`, to first order in the
    /// rounding of the elements.
    pub rounding: f64,
    /// `ln|det(-Delta)|` of the reactant and the product panel.
    pub log_det_neg_delta: [f64; 2],
    /// `ln det' S_+` without the rigid motions. With
    /// [`LobattoGoldenOptions::hop_held`] `S_+` has the coupling of the hop to `tau` in it.
    pub log_det_s_plus: f64,
    /// `ln|det S_-|`.
    pub log_det_s_minus: f64,
    /// `ln det G`, the Gram determinant of the rigid motions at the hop.
    pub log_det_g_rigid_hop: f64,
    /// `ln det G` with the moment of inertia of the whole path in place of that at the hop.
    /// Not a number where a turn of the path does not raise its action.
    pub log_det_g_rigid_path: f64,
    /// Principal moments of inertia of the whole path from the smallest one: `beta hbar` times
    /// the second derivative of its action by the angle between its two ends, in the units of the
    /// masses. They are zero for coordinates without rigid motions.
    pub moments_path: [f64; 3],
    /// Number `r` of rigid motions.
    pub rigid_modes: usize,
    /// Elements of each panel after the split for the stiffest mode. Many uncoupled
    /// coordinates are swept one by one, and a softer one has fewer elements there.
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

/// Boundary operators of one panel at the hop.
struct Panel {
    dirichlet: Array2<f64>,
    neumann: Array2<f64>,
    /// `dirichlet - neumann`, which can be far smaller than both.
    transfer: Array2<f64>,
    /// `H` with `-H <= dLambda <= H` for the rounding error of each operator.
    majorant: Ends<Array2<f64>>,
    /// `ln|det(-Delta)|` and a bound of its rounding error.
    log_det_neg_delta: (f64, f64),
    /// Unstable fluctuations with the turning point free and held.
    even: usize,
    odd: usize,
}

/// Sweep of one panel from its turning point, element by element.
///
/// The operator of a panel is odd in its duration. The elements therefore have
/// positive lengths for either sign of the duration: the kinetic term is positive,
/// a negative pivot is an unstable fluctuation, and only the boundary operators
/// of a panel of negative duration are negated.
#[derive(Default)]
struct PanelSweep {
    end: Option<ChainEnd>,
    bubbles: usize,
}

impl PanelSweep {
    /// Adds the next element towards the hop.
    fn push(&mut self, element: &Element) -> Result<(), SiError> {
        self.bubbles += element.bubble_negative;
        self.end = Some(ChainEnd::after(self.end.take(), &element.link(false))?);
        Ok(())
    }

    fn finish(self, duration: f64) -> Result<Panel, SiError> {
        let end = self
            .end
            .ok_or_else(|| SiError::value("a panel needs at least one element"))?;
        let log_det_neg_delta = end.log_abs_det_delta();
        let state = end.state;
        Ok(Panel {
            dirichlet: &state.lambda * duration.signum(),
            neumann: (&state.lambda + &state.delta.value()) * duration.signum(),
            transfer: state.delta.value() * -duration.signum(),
            majorant: state.majorant,
            log_det_neg_delta,
            even: self.bubbles + state.negative.neumann,
            odd: self.bubbles + state.negative.dirichlet,
        })
    }
}

/// Sweeps the elements of one panel, given from the hop to the turning point.
fn sweep_panel(elements: &[Element], duration: f64) -> Result<Panel, SiError> {
    let mut sweep = PanelSweep::default();
    for element in elements.iter().rev() {
        sweep.push(element)?;
    }
    sweep.finish(duration)
}

impl Panel {
    /// The panel of all coordinates from those of each one, when they are not coupled.
    fn of_coordinates(panels: &[Self]) -> Self {
        let diagonal = |entry: fn(&Self) -> &Array2<f64>| {
            let entries: Array1<f64> = panels.iter().map(|panel| entry(panel)[[0, 0]]).collect();
            Array2::from_diag(&entries)
        };
        let logs =
            |entry: fn(&Self) -> f64| exact_sum_f64(&panels.iter().map(entry).collect::<Vec<_>>());
        let size: f64 = panels.iter().map(|p| p.log_det_neg_delta.0.abs()).sum();
        Self {
            dirichlet: diagonal(|panel| &panel.dirichlet),
            neumann: diagonal(|panel| &panel.neumann),
            transfer: diagonal(|panel| &panel.transfer),
            majorant: Ends {
                dirichlet: diagonal(|panel| &panel.majorant.dirichlet),
                neumann: diagonal(|panel| &panel.majorant.neumann),
            },
            log_det_neg_delta: (
                logs(|panel| panel.log_det_neg_delta.0),
                logs(|panel| panel.log_det_neg_delta.1) + linalg::EPS * size,
            ),
            even: panels.iter().map(|panel| panel.even).sum(),
            odd: panels.iter().map(|panel| panel.odd).sum(),
        }
    }
}

/// Largest part of the panel of negative duration in an unstable direction of the hop.
///
/// For the well of four orders in `testdata/model_beside_barrier.json` and cubic products, the
/// leading rate is within 17% of the exact one up to a part of 0.37, as for a straight product.
/// It is 2.2 times too small at 0.56 and 4.6 times at 0.94.
const LARGEST_BACKWARD: f64 = 0.25;

/// Whether the hop of an inverted path is unstable because of a barrier. The surface of the
/// panel of positive duration then curves down along enough of the path. A steep wall under
/// the other panel does the same, behind a branch point of the flux correlation function, and
/// the leading rate is wrong there.
fn unstable_by_barrier(
    [forward, backward]: [&Panel; 2],
    reduce: impl Fn(&Array2<f64>) -> Array2<f64>,
) -> Result<bool, SiError> {
    let wall = reduce(&backward.neumann);
    let d = wall.nrows();
    let (values, vectors) = linalg::eigh(&row_major(&(reduce(&forward.neumann) + &wall)), d)?;
    let mut unstable = forward.even > 0;
    for (k, value) in values.iter().enumerate().filter(|(_, value)| **value < 0.0) {
        let direction: Array1<f64> = vectors.iter().skip(k).step_by(d).copied().collect();
        if direction.dot(&wall.dot(&direction)) < LARGEST_BACKWARD * value {
            return Ok(false);
        }
        unstable = true;
    }
    Ok(unstable && backward.even == 0)
}

/// Sum of the boundary operators of both panels for one condition at the turning points.
struct Matching {
    /// `ln|det|` between the kept directions.
    log_det: f64,
    /// Bound of its rounding error.
    rounding: f64,
    negative: usize,
}

impl Matching {
    /// `panels` has the operator of each panel and its majorant, and `reduce` keeps the
    /// block between orthonormal directions.
    ///
    /// With the trace `t` of `|S|^-1 H` for the rounding error `H` of the block `S`, no
    /// eigenvalue changes its sign and `ln|det S|` is off by at most `-ln(1 - t)`, as long
    /// as `t` is below one. Otherwise the block is refused.
    fn new(
        panels: [(&Array2<f64>, &Array2<f64>); 2],
        reduce: impl Fn(&Array2<f64>) -> Array2<f64>,
        stage: DtnStage,
    ) -> Result<Self, SiError> {
        let [(first, first_majorant), (second, second_majorant)] = panels;
        let block = resolve(&reduce(&(first + second)), stage)?;
        // The sums, and products with a matrix whose square has at most the trace `d`.
        let d = first.nrows();
        let products = gamma(2 * d + 2) * d as f64 * (row_sum(first) + row_sum(second));
        let majorant = shifted(
            reduce(&(first_majorant + second_majorant)),
            products + block.backward_error(),
        );
        let (change, inverse) = block.sensitivity(&majorant)?;
        if change < 1.0 {
            Ok(Self {
                log_det: block.log_abs,
                rounding: neg_ln_one_minus_up(change),
                negative: block.negative,
            })
        } else {
            let value = inverse.recip();
            Err(SiError::dtn(DtnRefusal::InertiaUnresolved {
                stage,
                value,
                margin: change * value,
            }))
        }
    }
}

/// The path with a rigid motion between its two ends: `beta` times the second derivative of
/// the action by the motions in the columns of `rigid`, which start at the hop.
///
/// Half of the motion goes to each end of the product part. Its operators act on the mean `s`
/// and on half the difference `d` of the ends, and by the time reversal of the path `s` stays
/// zero. With `a` for the motion, `M = D - N` of the product and `S_-` the sum of both `D`, the
/// action has the part `d S_- d + d M a + a M a / 4`: the torque at the ends is `N a`. The hop
/// follows with `d = -S_-^-1 M a / 2`.
fn twisted(panels: &[Panel], rigid: &Array2<f64>, beta: f64) -> Result<Array2<f64>, SiError> {
    let (d, count) = rigid.dim();
    let moved = panels[1].transfer.dot(rigid);
    let matching = row_major(&(&panels[0].dirichlet + &panels[1].dirichlet));
    let hop = linalg::solve_columns(&matching, d, &row_major(&moved), count)?;
    let hop = from_row_major(d, count, hop)?;
    Ok(symmetrize(&(rigid.t().dot(&moved) - moved.t().dot(&hop))) * (0.5 * beta))
}

/// Mass-weighted turns of the atoms at `x` around its principal axes, from the one with the smallest
/// moment.
fn turns(x: &[f64], masses: &[f64]) -> Result<Array2<f64>, SiError> {
    let centre = mass_center(x, masses)?;
    let axes = principal_inertia(x, masses)?.axes;
    Ok(Array2::from_shape_fn((x.len(), 3), |(row, k)| {
        let (atom, component) = (row / 3, row % 3);
        let [next, last] = [1, 2].map(|step| (component + step) % 3);
        let arm = |axis: usize| x[3 * atom + axis] - centre[axis];
        masses[row].sqrt() * (axes[k][next] * arm(last) - axes[k][last] * arm(next))
    }))
}

/// Eigenvalues from the smallest one of a tensor about the axes of [`turns`].
///
/// The solver has the rounding error of the largest eigenvalue. That hides the moment of an almost
/// linear molecule about its line, or makes it negative. The entries of the first axis are as small
/// as this moment, so the determinant over the two other eigenvalues has it to all digits.
fn principal_moments(tensor: &Array2<f64>) -> Result<[f64; 3], SiError> {
    let values = linalg::eigvalsh_values(&row_major(tensor), 3)?;
    let [line, b, c] = [0, 1, 2].map(|k| tensor[[k, k]]);
    let [to_b, to_c, mixed] = [tensor[[0, 1]], tensor[[0, 2]], tensor[[1, 2]]];
    let across = b * c - mixed * mixed;
    let pull = to_b * to_b * c - 2.0 * to_b * to_c * mixed + to_c * to_c * b;
    let smallest = (line * across - pull) / (values[1] * values[2]);
    let resolved = values[1] > 0.0 && smallest.is_finite();
    Ok([
        if resolved { smallest } else { values[0] },
        values[1],
        values[2],
    ])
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

/// Quadrature nodes of a panel whose elements are split into equal parts, `parts` for each
/// element, as `(element, xi)` of the unsplit elements.
pub(super) fn split_nodes(parts: &[usize], nodes: &[f64]) -> Vec<(usize, f64)> {
    let mut refined = Vec::with_capacity(parts.iter().sum::<usize>() * nodes.len());
    for (element, &split) in parts.iter().enumerate() {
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
#[derive(Debug, Clone)]
pub(super) struct SweepMesh {
    /// Lengths of the elements of the path on each panel.
    pub shares: [Shares; 2],
    /// Equal parts of each of them.
    pub parts: [Vec<usize>; 2],
    /// The parts that each coordinate needs of its own, when the coordinates are not
    /// coupled and can be swept one by one.
    pub by_coordinate: Option<Vec<[Vec<usize>; 2]>>,
    pub degree: usize,
    /// Quadrature nodes of an element beyond `degree + 1`.
    pub extra_nodes: usize,
    /// See [`LobattoGoldenOptions::known_instanton`].
    pub known_instanton: bool,
}

impl SweepMesh {
    /// Parts whose length times the stiffest frequency is below `dtn_max_phase` and
    /// below [`resolved_phase`], because a polynomial cannot represent a transfer
    /// `omega / sinh(omega h)` that is far below one. `hessians` are those at the
    /// quadrature nodes of a path of the signed half `durations`.
    pub fn new(
        shares: &[Shares; 2],
        durations: [f64; 2],
        masses: &[f64],
        hessians: &[Vec<Vec<f64>>; 2],
        path_degree: usize,
        options: &LobattoGoldenOptions,
    ) -> Result<Self, SiError> {
        let degree = options.dtn_degree.unwrap_or(path_degree.max(8));
        let mut mesh = Self {
            shares: shares.clone(),
            parts: [Vec::new(), Vec::new()],
            by_coordinate: None,
            degree,
            extra_nodes: options.extra_quad_nodes.max(3),
            known_instanton: options.known_instanton,
        };
        for alpha in 0..2 {
            let stiffest = stiffest_frequency(&hessians[alpha], masses)?;
            mesh.parts[alpha] = mesh.resolved_parts(alpha, durations[alpha], stiffest, options);
        }
        let elements = mesh
            .parts
            .iter()
            .map(|parts| parts.iter().sum::<usize>())
            .max();
        let nodes = elements.unwrap_or(0) * (degree + 1 + mesh.extra_nodes);
        let d = masses.len();
        if nodes as f64 * bytes(d) > LARGEST_ARRAY && all_diagonal(hessians, d) {
            mesh.separate(durations, masses, hessians, options);
        }
        Ok(mesh)
    }

    /// The mesh for the determinant of the rate itself. Its coordinates are swept one by one
    /// only on a panel above [`LARGEST_PANEL`], because the rounding is another one.
    fn of_the_rate(&self) -> Self {
        let elements = |alpha: usize| self.parts[alpha].iter().sum::<usize>();
        let nodes = elements(0).max(elements(1)) * (self.degree + 1 + self.extra_nodes);
        let mut mesh = self.clone();
        mesh.by_coordinate = mesh
            .by_coordinate
            .filter(|parts| nodes as f64 * bytes(parts.len()) > LARGEST_PANEL);
        mesh
    }

    /// Equal parts of the elements of a panel that resolve the `frequency`.
    fn resolved_parts(
        &self,
        alpha: usize,
        duration: f64,
        frequency: f64,
        options: &LobattoGoldenOptions,
    ) -> Vec<usize> {
        let largest_phase = options.dtn_max_phase.min(resolved_phase(self.degree));
        self.shares[alpha]
            .iter()
            .map(|share| {
                let phase = duration.abs() * share * frequency;
                (phase / largest_phase).ceil().max(1.0) as usize
            })
            .collect()
    }

    /// Sweeps the coordinates one by one, each with the elements for its own stiffest
    /// frequency. All `hessians` have to be diagonal.
    pub fn separate(
        &mut self,
        durations: [f64; 2],
        masses: &[f64],
        hessians: &[Vec<Vec<f64>>; 2],
        options: &LobattoGoldenOptions,
    ) {
        let d = masses.len();
        let parts = |coordinate: usize| {
            [0, 1].map(|alpha| {
                let stiffest = hessians[alpha]
                    .iter()
                    .map(|hessian| hessian[coordinate * (d + 1)].abs() / masses[coordinate])
                    .fold(0.0, f64::max)
                    .sqrt();
                self.resolved_parts(alpha, durations[alpha], stiffest, options)
            })
        };
        self.by_coordinate = Some((0..d).map(parts).collect());
    }
}

/// Bytes of the Hessians that a sweep holds at the same time.
const LARGEST_BATCH: f64 = 1.6e7;

/// What a sweep needs of a row-major Hessian.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SurfacePart {
    Whole,
    /// The diagonal of a Hessian without other entries.
    Diagonal,
}

/// Cartesian Hessians of a panel at points `(element, xi)` of the elements of a path.
type PanelHessians<'a> =
    dyn FnMut(usize, &[(usize, f64)], SurfacePart) -> Result<Vec<Vec<f64>>, SiError> + 'a;

/// The Hessians at the nodes of an element, its length and its parts for each coordinate.
type Condensed<'a> = (&'a [Vec<f64>], f64, Vec<Element>);

/// Sweeps the elements of the panel `alpha`, those of the path in equal `parts`. The result
/// is one panel of all coordinates, or one for each of the `separate` ones.
///
/// The Hessians and the elements are made in batches from the turning point to the hop, so
/// their memory does not grow with the number of elements.
#[allow(clippy::too_many_arguments)]
fn sweep_elements(
    element: &LobattoRef,
    shares: &Shares,
    parts: &[usize],
    alpha: usize,
    duration: f64,
    masses: &[f64],
    separate: Option<&[usize]>,
    hessians: &mut PanelHessians<'_>,
) -> Result<Vec<Panel>, SiError> {
    let (d, order) = (masses.len(), element.nodes.len());
    let lengths: Vec<f64> = shares
        .iter()
        .zip(parts)
        .flat_map(|(share, &split)| {
            std::iter::repeat_n(duration.abs() * share / split as f64, split)
        })
        .collect();
    let nodes = split_nodes(parts, &element.nodes);
    let batch = ((LARGEST_BATCH / bytes(d)) as usize / order).max(1);
    let part = separate.map_or(SurfacePart::Whole, |_| SurfacePart::Diagonal);
    let condensed = |block: &[Vec<f64>], length: f64| -> Result<Vec<Element>, SiError> {
        let Some(coordinates) = separate else {
            let weighted = block
                .iter()
                .map(|hessian| mass_weighted(hessian, masses))
                .collect::<Result<Vec<_>, _>>()?;
            return Ok(vec![condense(element, length, d, &weighted)?]);
        };
        coordinates
            .iter()
            .map(|&a| {
                let weighted: Vec<_> = block
                    .iter()
                    .map(|diagonal| Array2::from_elem((1, 1), diagonal[a] / masses[a]))
                    .collect();
                condense(element, length, 1, &weighted)
            })
            .collect()
    };
    let mut sweeps: Vec<PanelSweep> = Vec::new();
    sweeps.resize_with(separate.map_or(1, <[usize]>::len), Default::default);
    let mut last = lengths.len();
    while last > 0 {
        let first = last.saturating_sub(batch);
        let hessians = hessians(alpha, &nodes[first * order..last * order], part)?;
        let mut before = None::<Condensed<'_>>;
        let elements = hessians
            .chunks_exact(order)
            .zip(&lengths[first..last])
            .map(|(block, &length)| {
                let elements = match before.take() {
                    // A harmonic surface has the same Hessian everywhere.
                    Some((same, long, elements)) if long == length && same == block => elements,
                    _ => condensed(block, length)?,
                };
                before = Some((block, length, elements.clone()));
                Ok(elements)
            })
            .collect::<Result<Vec<_>, SiError>>()?;
        for elements in elements.iter().rev() {
            for (sweep, element) in sweeps.iter_mut().zip(elements) {
                sweep.push(element)?;
            }
        }
        last = first;
    }
    sweeps
        .into_iter()
        .map(|sweep| sweep.finish(duration))
        .collect()
}

/// [`sweep_elements`] of each coordinate with its own parts. Coordinates with the same ones
/// share the Hessians.
fn sweep_coordinates(
    element: &LobattoRef,
    shares: &Shares,
    by_coordinate: &[[Vec<usize>; 2]],
    alpha: usize,
    duration: f64,
    masses: &[f64],
    hessians: &mut PanelHessians<'_>,
) -> Result<Panel, SiError> {
    let mut groups: BTreeMap<&[usize], Vec<usize>> = BTreeMap::new();
    for (a, parts) in by_coordinate.iter().enumerate() {
        groups.entry(&parts[alpha]).or_default().push(a);
    }
    let mut panels = Vec::with_capacity(masses.len());
    for (parts, group) in groups {
        let own = Some(&group[..]);
        let swept = sweep_elements(
            element, shares, parts, alpha, duration, masses, own, hessians,
        )?;
        panels.extend(group.into_iter().zip(swept));
    }
    panels.sort_by_key(|(coordinate, _)| *coordinate);
    let panels: Vec<_> = panels.into_iter().map(|(_, panel)| panel).collect();
    Ok(Panel::of_coordinates(&panels))
}

/// Determinant of the fluctuations about a path at fixed `tau`, with the unstable ones.
pub(super) struct Fluctuations {
    pub determinant: DtnTwoPanelResult,
    /// Unstable fluctuations that are even and odd about the turning points.
    pub even: usize,
    pub odd: usize,
}

/// [`path_fluctuations`] of a path with the index of a golden-rule instanton.
///
/// Refused with [`GoldenRefusal::OrbitIndex`] unless every fluctuation is stable and the
/// action is a maximum in `tau`, or one even fluctuation is unstable and the action is a
/// minimum in `tau` at the held hop. In the inverted regime the second kind is refused with
/// [`GoldenRefusal::NonMaximumCurvature`] unless a barrier makes the hop unstable or the path
/// is a [`LobattoGoldenOptions::known_instanton`]. Refused with
/// [`DtnRefusal::InertiaUnresolved`] when the rounding error of `S_+` or `S_-` can
/// change the sign of an eigenvalue.
pub(super) fn sweep_path(
    mesh: &SweepMesh,
    hop: &[f64],
    durations: [f64; 2],
    masses: &[f64],
    free: bool,
    time: &TimeCurvature,
    hessians: &mut PanelHessians<'_>,
) -> Result<DtnTwoPanelResult, SiError> {
    let Fluctuations {
        determinant,
        even,
        odd,
    } = path_fluctuations(mesh, hop, durations, masses, free, time, hessians)?;
    // Over the path and `tau` together the action has one unstable direction.
    let minimum = time.value > 0.0;
    if minimum && even + odd == 0 {
        let curvature = time.value;
        return Err(SiError::golden(GoldenRefusal::NonMaximumCurvature {
            curvature,
        }));
    }
    if odd > 0 || even != usize::from(minimum) {
        return Err(SiError::golden(GoldenRefusal::OrbitIndex { even, odd }));
    }
    Ok(determinant)
}

/// Fluctuations about a path at fixed `tau`.
///
/// The path is given by its `hop`, the signed half `durations` and the Hessians
/// along it. `time` is its second derivative by `tau`, which has to be known before when
/// the hop is held. An inverted path that is a minimum in `tau` at the held hop is refused with
/// [`GoldenRefusal::NonMaximumCurvature`] unless a barrier makes the hop unstable or the path
/// is a [`LobattoGoldenOptions::known_instanton`].
pub(super) fn path_fluctuations(
    mesh: &SweepMesh,
    hop: &[f64],
    durations: [f64; 2],
    masses: &[f64],
    free: bool,
    time: &TimeCurvature,
    hessians: &mut PanelHessians<'_>,
) -> Result<Fluctuations, SiError> {
    let d = masses.len();
    let element = LobattoRef::new(mesh.degree, mesh.extra_nodes)?;
    let elements = [0, 1].map(|alpha| mesh.parts[alpha].iter().sum());
    let mut panels = Vec::with_capacity(2);
    for (alpha, duration) in durations.into_iter().enumerate() {
        let (shares, parts) = (&mesh.shares[alpha], &mesh.parts[alpha]);
        if let Some(own) = &mesh.by_coordinate {
            panels.push(sweep_coordinates(
                &element, shares, own, alpha, duration, masses, hessians,
            )?);
        } else {
            panels.extend(sweep_elements(
                &element, shares, parts, alpha, duration, masses, None, hessians,
            )?);
        }
    }

    let place = hop;
    let hop = RigidSplit::new(place, masses, free)?;
    let normal = durations[0] * durations[1] > 0.0;
    if time.value > 0.0 && !normal && !mesh.known_instanton {
        let forward = usize::from(durations[0] < 0.0);
        let order = [&panels[forward], &panels[1 - forward]];
        if !unstable_by_barrier(order, |a| hop.reduce(a))? {
            let curvature = time.value;
            return Err(SiError::golden(GoldenRefusal::NonMaximumCurvature {
                curvature,
            }));
        }
    }
    if let Some(coupled) = time.on_hop(masses) {
        panels[0].neumann += &coupled;
    }
    let plus = Matching::new(
        [0, 1].map(|alpha| (&panels[alpha].neumann, &panels[alpha].majorant.neumann)),
        |a| hop.reduce(a),
        DtnStage::NeumannComplement,
    )?;
    let minus = Matching::new(
        [0, 1].map(|alpha| (&panels[alpha].dirichlet, &panels[alpha].majorant.dirichlet)),
        symmetrize,
        DtnStage::DirichletComplement,
    )?;
    let even = panels[0].even + panels[1].even + plus.negative;
    // For durations of opposite sign a stable `S_-` is negative definite.
    let unstable_minus = if normal {
        minus.negative
    } else {
        d - minus.negative
    };
    let odd = panels[0].odd + panels[1].odd + unstable_minus;
    let [(first, first_error), (second, second_error)] =
        [0, 1].map(|alpha| panels[alpha].log_det_neg_delta);
    let terms = [
        (hop.modes as f64 - 2.0 * d as f64) * LN_2,
        first,
        second,
        hop.log_det,
        -plus.log_det,
        -minus.log_det,
    ];
    let log_prefactor_ratio = 0.5 * exact_sum_f64(&terms);
    let size: f64 = terms.iter().map(|term| term.abs()).sum();
    let errors = first_error + second_error + plus.rounding + minus.rounding;
    if !log_prefactor_ratio.is_finite() {
        return Err(SiError::runtime(
            "the fluctuation determinant is not finite",
        ));
    }
    let beta = 2.0 * (durations[0] + durations[1]);
    let (mut log_det_g_rigid_path, mut moments_path) = (hop.log_det, [0.0; 3]);
    if hop.modes > 0 {
        let own = row_major(&twisted(&panels, &hop.rigid, beta)?);
        let logs: Vec<f64> = linalg::eigvalsh_values(&own, hop.modes)?
            .iter()
            .map(|value| {
                if *value > 0.0 {
                    rgsafemath_core::ln_certified(*value)
                } else {
                    f64::NAN
                }
            })
            .collect();
        log_det_g_rigid_path += exact_sum_f64(&logs);
        moments_path = principal_moments(&twisted(&panels, &turns(place, masses)?, beta)?)?;
    }
    let determinant = DtnTwoPanelResult {
        log_prefactor_ratio,
        rounding: 0.5 * (errors + linalg::EPS * size),
        log_det_neg_delta: [first, second],
        log_det_s_plus: plus.log_det,
        log_det_s_minus: minus.log_det,
        log_det_g_rigid_hop: hop.log_det,
        log_det_g_rigid_path,
        moments_path,
        rigid_modes: hop.modes,
        elements,
        degree: mesh.degree,
    };
    Ok(Fluctuations {
        determinant,
        even,
        odd,
    })
}

/// [`sweep_path`] for the path `z` of `mesh`, with the surface Hessians that
/// `curvature` stands for. `orbit_hessians` are those at the quadrature nodes of the
/// path itself. `kept` gets the Hessians that the elements take.
#[allow(clippy::too_many_arguments)]
pub(super) fn two_panel_determinant<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    mesh: &PanelMesh,
    z: &[f64],
    samples: &OrbitSamples,
    sweep: &SweepMesh,
    free: bool,
    time: &TimeCurvature,
    curvature: Curvature<'_>,
    orbit_hessians: &[Vec<Vec<f64>>; 2],
    calls: &mut SurfaceCalls,
    mut kept: Option<&mut SweptHessians>,
) -> Result<DtnTwoPanelResult, SiError> {
    let masses = pair.masses.clone();
    let durations = mesh.half_durations(z, pair.period);
    let hop = &z[..mesh.layout.dim];
    sweep_path(
        &sweep.of_the_rate(),
        hop,
        durations,
        &masses,
        free,
        time,
        &mut |alpha, nodes, part| {
            let own = mesh.nodes(alpha);
            let known = own.windows(nodes.len()).position(|own| own == nodes);
            let hessians = match known {
                Some(first) => orbit_hessians[alpha][first..first + nodes.len()].to_vec(),
                None => {
                    nodal_hessians(pair, mesh, z, samples, alpha, nodes, curvature, free, calls)?
                }
            };
            if let Some(kept) = kept.as_deref_mut() {
                kept.add(alpha, nodes, &hessians);
            }
            match part {
                SurfacePart::Whole => Ok(hessians),
                SurfacePart::Diagonal => hessians
                    .iter()
                    .map(|hessian| only_diagonal(hessian, masses.len()))
                    .collect(),
            }
        },
    )
}

/// Compare the sum of logarithms with the plain binary64 product of the same
/// element factors on a harmonic mode with a symmetric split.
///
/// The exact fluctuation factor is `1 / (2 sinh(beta omega / 2))`.
pub fn dtn_scaling_stability_probe(
    beta_omega_values: &[f64],
    degree: usize,
) -> Result<Vec<DtnStabilityRow>, SiError> {
    let element = LobattoRef::new(degree, 3)?;
    let unit = vec![Array2::<f64>::eye(1); element.nodes.len()];
    beta_omega_values
        .iter()
        .map(|&beta_omega| {
            if !(beta_omega.is_finite() && beta_omega > 0.0) {
                return Err(SiError::value("beta_omega must be positive"));
            }
            let half = 0.25 * beta_omega;
            let count = half.ceil().max(1.0) as usize;
            let block = condense(&element, half / count as f64, 1, &unit)?;
            let exact = -(LN_2 + log_sinh_positive(0.5 * beta_omega));
            let factor = |log_delta: f64, neumann: f64, dirichlet: f64| {
                0.5 * (2.0 * log_delta
                    - 4.0 * LN_2
                    - rgsafemath_core::ln_certified(neumann)
                    - rgsafemath_core::ln_certified(dirichlet))
            };
            let error = |value: f64| ((value - exact) / exact.abs().max(1.0)).abs();

            let panel = sweep_panel(&vec![block.clone(); count], half)?;
            let scaled = factor(
                panel.log_det_neg_delta.0,
                panel.neumann[[0, 0]],
                panel.dirichlet[[0, 0]],
            );

            let link = block.link(false);
            let square = link.oi[[0, 0]].powi(2);
            let (outer, inner) = (link.oo[[0, 0]], link.ii[[0, 0]]);
            let mut delta = square / outer;
            let (mut dirichlet, mut neumann) = (inner, inner - delta);
            for _ in 1..count {
                let (held, free) = (dirichlet + outer, neumann + outer);
                delta *= square / (held * free);
                dirichlet = inner - square / held;
                neumann = inner - square / free;
            }
            let raw = factor(rgsafemath_core::ln_certified(delta), neumann, dirichlet);
            let raw_log_prefactor = raw.is_finite().then_some(raw);
            Ok(DtnStabilityRow {
                beta_omega,
                exact_log_prefactor: exact,
                scaled_log_prefactor: scaled,
                scaled_rel_err: error(scaled),
                raw_log_prefactor,
                raw_rel_err: raw_log_prefactor.map(error),
                delta_log_scale: panel.log_det_neg_delta.0,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;
    use crate::dtn_chain::sweep;
    use crate::nonadiabatic_lobatto::mesh::equal_shares;
    use crate::state_count::tests::almost_straight_chain;

    /// Elements of one coordinate from the hop to the turning point, with the
    /// curvature `w` at the time from the turning point.
    fn elements(h: f64, count: usize, w: &dyn Fn(f64) -> f64) -> Result<Vec<Element>, SiError> {
        let element = LobattoRef::new(12, 3)?;
        (0..count)
            .map(|e| {
                let hop_side = (count - e) as f64 * h;
                let samples: Vec<_> = element
                    .nodes
                    .iter()
                    .map(|xi| Array2::from_elem((1, 1), w(hop_side - 0.5 * h * (xi + 1.0))))
                    .collect();
                condense(&element, h, 1, &samples)
            })
            .collect()
    }

    /// Roundoff bounds of `Lambda_D`, `Lambda_N` and `ln|det(-Delta)|`.
    fn bounds(elements: &[Element]) -> Result<[f64; 3], SiError> {
        let links: Vec<_> = elements.iter().rev().map(|e| e.link(false)).collect();
        let chain = sweep(&links)?;
        let majorant = &chain.states[links.len() - 1].majorant;
        let log = chain.log_abs_det_delta(links.len() - 1).1;
        Ok([majorant.dirichlet[[0, 0]], majorant.neumann[[0, 0]], log])
    }

    #[test]
    fn a_panel_of_either_duration_has_the_closed_operators_and_counts() -> Result<(), SiError> {
        // With the turning point held or free the field is `sinh wt` or `cosh wt`,
        // for a negative curvature `sin wt` or `cos wt`, whose zeros inside the
        // panel are the unstable fluctuations.
        for curvature in [7.3, 1.0, 1e-3, 1e-9, -0.4, -3.1, -7.7] {
            let omega = f64::abs(curvature).sqrt();
            for (h, count) in [(0.3, 1), (0.31, 4), (0.17, 25)] {
                let chain = elements(h, count, &|_| curvature)?;
                let x = omega * h * count as f64;
                let (held, free, log_delta, even, odd) = if curvature > 0.0 {
                    let log_delta = (2.0 * omega).ln() - log_sinh_positive(2.0 * x);
                    (omega / x.tanh(), omega * x.tanh(), log_delta, 0, 0)
                } else {
                    (
                        omega / x.tan(),
                        -omega * x.tan(),
                        (2.0 * omega / (2.0 * x).sin()).abs().ln(),
                        (x / PI + 0.5).floor() as usize,
                        (x / PI).floor() as usize,
                    )
                };
                let bounds = bounds(&chain)?;
                for sign in [1.0, -1.0] {
                    let panel = sweep_panel(&chain, sign * h * count as f64)?;
                    assert_eq!((panel.even, panel.odd), (even, odd), "{curvature} {x}");
                    let errors = [
                        panel.dirichlet[[0, 0]] - sign * held,
                        panel.neumann[[0, 0]] - sign * free,
                        panel.log_det_neg_delta.0 - log_delta,
                    ];
                    for (error, bound) in errors.iter().zip(bounds) {
                        assert!(
                            error.abs() <= bound && bound < 1e-9,
                            "{curvature} {x}: {errors:?} {bounds:?}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn a_sweep_in_batches_has_the_bits_of_a_stored_one() -> Result<(), SiError> {
        // One batch has 80 elements of this size. The Hessian is the same in the middle.
        let (d, count, masses) = (64, 100, vec![1.0; 64]);
        let hessian = |(element, xi): (usize, f64)| -> Vec<f64> {
            let away = (element as f64 + 0.5 * xi - 70.0).abs().max(20.0);
            let entry = |a: usize, b: usize| (away * 0.01).cos() / (1.0 + a.abs_diff(b) as f64);
            (0..d * d).map(|k| entry(k / d, k % d)).collect()
        };
        let element = LobattoRef::new(2, 3)?;
        let nodes = split_nodes(&vec![1; count], &element.nodes);
        let length = 3.0 / count as f64;
        let links = nodes
            .chunks_exact(element.nodes.len())
            .map(|nodes| {
                let weighted: Result<Vec<_>, _> = nodes
                    .iter()
                    .map(|&node| mass_weighted(&hessian(node), &masses))
                    .collect();
                Ok(condense(&element, length, d, &weighted?)?.link(false))
            })
            .rev()
            .collect::<Result<Vec<_>, SiError>>()?;
        let chain = sweep(&links)?;
        let mut batches = Vec::new();
        let swept = sweep_elements(
            &element,
            &vec![1.0 / count as f64; count],
            &vec![1; count],
            0,
            3.0,
            &masses,
            None,
            &mut |_, nodes, _| {
                batches.push(nodes.len() / element.nodes.len());
                Ok(nodes.iter().map(|&node| hessian(node)).collect())
            },
        )?;
        assert_eq!((batches.len(), batches.iter().sum()), (2, count));
        let [panel] = &swept[..] else {
            panic!("one panel of all coordinates")
        };
        let state = &chain.states[count - 1];
        assert_eq!(panel.dirichlet, state.lambda);
        assert_eq!(panel.neumann, &state.lambda + &state.delta.value());
        assert_eq!(panel.majorant.neumann, state.majorant.neumann);
        assert_eq!(panel.log_det_neg_delta, chain.log_abs_det_delta(count - 1));
        Ok(())
    }

    #[test]
    fn the_last_element_of_a_panel_is_at_the_turning_point() -> Result<(), SiError> {
        // `t exp(c t^2)` and `exp(c t^2)` solve the equation for the curvatures
        // `6c + 4c^2 t^2` and `2c + 4c^2 t^2`.
        for c in [0.7, -0.7] {
            for (h, count) in [(0.8, 1), (0.2, 7)] {
                let end = h * count as f64;
                let held = elements(h, count, &|t| 6.0 * c + (2.0 * c * t).powi(2))?;
                let free = elements(h, count, &|t| 2.0 * c + (2.0 * c * t).powi(2))?;
                let [bound_held, _, _] = bounds(&held)?;
                let [_, bound_free, _] = bounds(&free)?;
                assert!(bound_held.max(bound_free) < 1e-10);
                let (held, free) = (sweep_panel(&held, end)?, sweep_panel(&free, end)?);
                let error_held = held.dirichlet[[0, 0]] - (1.0 / end + 2.0 * c * end);
                let error_free = free.neumann[[0, 0]] - 2.0 * c * end;
                assert!(error_held.abs() <= bound_held, "{c} {end}: {error_held:e}");
                assert!(error_free.abs() <= bound_free, "{c} {end}: {error_free:e}");
                assert_eq!((held.odd, free.even), (0, 0));
            }
        }
        Ok(())
    }

    /// `ln F` of two modes with the frequencies `omega` on both surfaces, turned against the
    /// coordinates, and its error against `F = prod 1 / (2 sinh(omega (T_0 + T_1)))`.
    fn equal_modes(
        omega: [f64; 2],
        durations: [f64; 2],
    ) -> Result<(DtnTwoPanelResult, f64), SiError> {
        let (sin, cos) = 0.6_f64.sin_cos();
        let [a, b] = omega.map(|w| w * w);
        let mixed = (a - b) * sin * cos;
        let hessian = vec![
            a * cos * cos + b * sin * sin,
            mixed,
            mixed,
            a * sin * sin + b * cos * cos,
        ];
        let masses = [1.0, 1.0];
        let options = LobattoGoldenOptions {
            dtn_max_phase: 1.0,
            ..Default::default()
        };
        let along = [0, 1].map(|_| vec![hessian.clone()]);
        let mesh = SweepMesh::new(
            &equal_shares([2, 2]),
            durations,
            &masses,
            &along,
            8,
            &options,
        )?;
        let mut hessians = |_: usize, nodes: &[(usize, f64)], _: SurfacePart| {
            Ok(vec![hessian.clone(); nodes.len()])
        };
        let got = sweep_path(
            &mesh,
            &[0.0; 2],
            durations,
            &masses,
            false,
            &(-1.0).into(),
            &mut hessians,
        )?;
        let exact: f64 = omega
            .iter()
            .map(|w| -LN_2 - log_sinh_positive(w * (durations[0] + durations[1])))
            .sum();
        let error = (got.log_prefactor_ratio - exact).abs();
        Ok((got, error))
    }

    #[test]
    fn sums_that_cancel_at_the_hop_have_an_error_bound_or_are_refused() {
        // `S_+` is about `omega^2 (T_0 + T_1)` for the soft mode, and both sums have the
        // size `2 omega exp(-2 omega |T_1|)` for the stiff mode of the inverted regime.
        let soft: Vec<_> = (1..=9)
            .map(|power| ([10.0_f64.powi(-power), 1.0], [1.3, 0.9]))
            .collect();
        let stiff: Vec<_> = (1..=10)
            .map(|k| ([0.7, 2.0 * k as f64], [3.0, -1.0]))
            .collect();
        let (even, odd) = (DtnStage::NeumannComplement, DtnStage::DirichletComplement);
        for (cases, resolved, unresolved, stages) in
            [(soft, 5, 9, &[even][..]), (stiff, 5, 10, &[even, odd])]
        {
            for (k, (omega, durations)) in (1..).zip(cases) {
                match equal_modes(omega, durations) {
                    Ok((got, error)) => {
                        let bound = got.rounding;
                        assert!(
                            error <= bound + 1e-13,
                            "{omega:?} {durations:?}: {error:.2e} above {bound:.2e}"
                        );
                        assert!(k < unresolved, "{omega:?} {durations:?}: {bound:.2e}");
                    }
                    Err(SiError::Dtn(DtnRefusal::InertiaUnresolved { stage, .. })) => {
                        assert!(k > resolved, "{omega:?} {durations:?}");
                        assert!(stages.contains(&stage), "{omega:?}: {stage:?}");
                    }
                    Err(error) => panic!("{omega:?} {durations:?}: {error}"),
                }
            }
        }
    }

    /// The tensor of a path has the entries of its turns. About the axes of space, its rounding is
    /// larger than the moment of the long chain about its line.
    #[test]
    fn an_almost_straight_path_has_its_smallest_moment() {
        for atoms in [3, 20, 400] {
            for from in [0.0, 128.0, 1024.0] {
                let (x, expected) = almost_straight_chain(atoms, 2.0_f64.powi(-18), from);
                let turns = turns(&x, &vec![12.0 * crate::AMU; x.len()]).unwrap();
                let [smallest, ..] = principal_moments(&turns.t().dot(&turns)).unwrap();
                let error = smallest / expected - 1.0;
                assert!(error.abs() < 1e-7, "{atoms} {from}: {error}");
            }
        }
    }
}
