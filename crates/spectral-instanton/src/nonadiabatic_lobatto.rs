//! Golden-rule instanton on two folded Gauss--Lobatto panels.
//!
//! The path spends the imaginary time `tau` on the reactant surface and
//! `beta hbar - tau` on the product surface, and hops at one geometry. It is
//! symmetric about its turning points, so half of each duration is enough:
//! `T_0 = tau / 2` and `T_1 = (beta hbar - tau) / 2`. A negative duration is the
//! inverted regime of Heller and Richardson, J. Chem. Phys. 152, 034106 (2020).
//!
//! The acceleration jumps at the hop, where the gradients of the two surfaces
//! differ, and the path is smooth everywhere else. Each half is one panel from
//! the hop to its turning point, divided into elements with a hierarchical
//! Lobatto basis. The jump lies on an element boundary, so the action converges
//! exponentially in the degree of the basis (Babuška, Szabó and Katz, SIAM J.
//! Numer. Anal. 18, 515 (1981), doi:10.1137/0718033).
//!
//! # Rate
//!
//! With the action `S`, its second derivative `S''` by `tau` along relaxed
//! paths, and the coupling `Delta` at the hop, the rate of Richardson, Bauer and
//! Thoss, J. Chem. Phys. 143, 134115 (2015), Eqs. (50) and (51), is
//! ```text
//! k Z_R = sqrt(2 pi hbar) (Delta / hbar)^2 (-S'')^(-1/2) F exp(-S / hbar).
//! ```
//! The fluctuation factor `F` comes from the boundary operators of the panels at
//! the hop, `Lambda_D` with the turning point held and `Lambda_N` with it free:
//! ```text
//! F^2 = 2^(r - 2d) det(-D_0) det(-D_1) det G / (det' S_+ det S_-)
//! D = Lambda_N - Lambda_D,  S_+ = Lambda_N0 + Lambda_N1,  S_- = Lambda_D0 + Lambda_D1.
//! ```
//! A free molecule has `r` rigid motions with the Gram matrix `G` at the hop, and
//! `det'` leaves them out. The formula is exact for curved paths, because the
//! rigid motions of a whole path are rigid motions of its hop.
//!
//! # Parts
//!
//! A solve has two steps that can be used on their own. An orbit function finds
//! the stationary path, and [`lobatto_golden_rule_prefactor`] adds the
//! determinant and the reactant. The surface Hessians of the second step come
//! from the surfaces, from the fit of learning surfaces, or from a few true
//! Hessians along the path, see [`Curvature`]. Every rate has an estimate of its
//! error, see [`LogRateError`].

mod adapt;
mod branch_point;
mod broken;
mod dense;
mod dtn;
mod element_hessian;
mod guided;
mod mesh;
mod newton;
mod noise;
mod partition;
mod path_curvature;
mod path_hessian;
mod refine;
mod refused;
mod ring;
mod sparse;
mod start;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use crate::error::{GoldenRefusal, SiError};
use crate::golden::DiabaticPair;
use crate::pes::{Pes, Phase};
use crate::quad::lobatto_shapes_at;

use dtn::{two_panel_determinant, SweepMesh};
use mesh::{
    equal_shares, path_time_curvature, split_allowed, surface, surface_gradients, LobattoAction,
    OrbitSamples, PanelMesh, Shares, TimeCurvature,
};
use newton::{find_stationary_path, improve, NewtonOptions, StationaryPath, LARGEST_TOLERANCE};
use noise::{SweptHessians, TakenHessians};
use partition::{log_unnormalized_rate, reactant_factor, rigid_force, ReactantFactor};
use path_curvature::{hessian_sources, orbit_hessians, sample_path_curvature};
use refine::Tube;
use start::{search_split, SplitSearch};

pub(crate) use adapt::ElementLengths;
pub(crate) use branch_point::{counts, fall_of_theta};
pub use branch_point::BranchCrossing;
pub use broken::lobatto_golden_rule_broken_orbit;
pub use dtn::{dtn_scaling_stability_probe, DtnStabilityRow, DtnTwoPanelResult};
pub(crate) use dense::{mass_weighted, row_major};
pub(crate) use guided::{lobatto_golden_rule_guided_rate, lobatto_golden_rule_recorded_rate, Guide};
pub(crate) use mesh::PanelSamples;
pub(crate) use partition::{
    harmonic_minimum, height_of_minimum, largest_component, log_extra_turn, log_rigid_factor,
    minimum_offset, per_root_mass, raised_by_noise, reactant_partition, rigid_part, RigidSplit,
    RIGID_FORCE,
};
pub use mesh::SurfaceCalls;
pub use partition::{na_tst_and_wc_rate, CrossingPoint, NaTstWcRate, ReactantCheck, ReactantWell};
pub use path_curvature::{
    lobatto_golden_rule_path_rate, Curvature, CurvatureLevel, CurvatureSample, HessianSource,
    OrbitCurvature, PathCurvatureOptions, PathCurvatureRate, PathHessians, PathPoint,
};
pub(crate) use refine::{path_error, StoredPath};
pub(crate) use refused::RefusedPaths;
pub(crate) use sparse::{lobatto_golden_rule_sparse_rate, NearbyHessians, PlacedHessian};
pub use ring::{rpi_golden_rule_rate, RpiGoldenRate};

/// Discretization, tolerances and physics of a two-panel solve.
#[derive(Debug, Clone)]
pub struct LobattoGoldenOptions {
    /// Elements of the reactant panel.
    pub elements_reactant: usize,
    /// Elements of the product panel.
    pub elements_product: usize,
    /// Lengths of the elements of the reactant and of the product panel as parts of the
    /// panel, from the hop to the turning point. They replace the two numbers of elements,
    /// which stand for elements of one length.
    pub element_shares: Option<[Vec<f64>; 2]>,
    /// Polynomial degree of an element, at least 2.
    pub degree: usize,
    /// Quadrature nodes of an element beyond `degree + 1`.
    pub extra_quad_nodes: usize,
    /// Largest accepted component of the gradient of `S / hbar` by the path
    /// coordinates and by `tau / (beta hbar)`, without the rigid motions of a
    /// free molecule. It is raised to the rounding error of that gradient when
    /// it is smaller. Neither is accepted above 0.1, where the energies of the
    /// surfaces differ by a tenth of `k_B T` at the hop.
    pub newton_tolerance: f64,
    /// Smaller residual to which [`lobatto_golden_rule_orbit`] goes on from a path that meets
    /// `newton_tolerance`. It stops where the noise of the surfaces keeps the residual from
    /// falling, and does not refuse the path there.
    pub newton_goal: Option<f64>,
    pub max_iterations: usize,
    /// The coordinates are Cartesian and the surfaces do not change under
    /// translations and rotations. Surfaces that do are refused, see
    /// [`LobattoGoldenOrbit::rigid_force`].
    pub free_cartesian: bool,
    /// Electronic degeneracy `g_R` of the reactant state.
    pub spin_degeneracy_reactant: f64,
    /// Row-major Hessian of the reactant surface at the reactant minimum.
    pub reactant_hessian_override: Option<Vec<f64>>,
    /// How the reactant geometry of the seed is shown to be the minimum.
    pub reactant_check: ReactantCheck,
    /// Smallest duration on either surface as a fraction of `beta hbar`. The search for the
    /// path keeps a larger one where a soft mode or a transition without a barrier needs it.
    pub min_split: f64,
    /// Largest `omega |h|` of an element of the determinant. The elements of the
    /// path are split until the stiffest mode of the panel is below it, and below
    /// `p - 1` for elements of degree `p`, which do not resolve more.
    pub dtn_max_phase: f64,
    /// Degree of the elements of the determinant. `None` takes the degree of
    /// the path, and at least 8.
    pub dtn_degree: Option<usize>,
    /// Take the second derivative by `tau` with the hop held, and its coupling to the hop
    /// into the determinant.
    ///
    /// The rate is the same number. This form also has a value where both surfaces are flat
    /// or straight along a direction, as for two lines that cross. A path of such surfaces
    /// is not fixed by `tau` alone, so the hop cannot be relaxed. In the inverted regime
    /// only a path next to a barrier has a rate in this form, see [`Self::known_instanton`].
    pub hop_held: bool,
    /// The seed is an instanton by another proof, such as a path that was followed from its
    /// crossing point at a high temperature without meeting another one. An inverted path with
    /// [`Self::hop_held`] then needs no barrier. Its rate is that of its own crossing also where
    /// the integral over the real time belongs to another path.
    pub known_instanton: bool,
    /// Take the branch points of the flux correlation function into the rate of an inverted
    /// path, see [`LobattoGoldenRate::branch`]. It has no effect together with
    /// [`Self::hop_held`], and with Hessians that are not those of the surfaces.
    pub branch_points: bool,
    /// The time of the seed is close to the stationary one. In the inverted regime the search
    /// then begins there, and not where one surface has no time. From there it can come to
    /// another path of an anharmonic surface.
    pub near_seed: bool,
    /// Give a path whose elements are too coarse for an estimate of its error, with an
    /// infinite error in place of [`GoldenRefusal::CoarsePath`].
    pub keep_coarse: bool,
    /// Keep the Hessians of the path and of its determinant with the rate. Only the noise of an
    /// engine needs them, and for a path of many modes they are most of the memory.
    pub keep_hessians: bool,
}

impl Default for LobattoGoldenOptions {
    fn default() -> Self {
        Self {
            elements_reactant: 2,
            elements_product: 2,
            element_shares: None,
            degree: 8,
            extra_quad_nodes: 3,
            newton_tolerance: 1e-11,
            newton_goal: None,
            max_iterations: 60,
            free_cartesian: false,
            spin_degeneracy_reactant: 1.0,
            reactant_hessian_override: None,
            reactant_check: ReactantCheck::Surface,
            min_split: 1e-8,
            dtn_max_phase: 2.5,
            dtn_degree: None,
            hop_held: false,
            known_instanton: false,
            branch_points: false,
            near_seed: false,
            keep_coarse: false,
            keep_hessians: false,
        }
    }
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

impl LobattoGoldenOptions {
    fn validate(&self) -> Result<(), SiError> {
        let goal = self.newton_goal.unwrap_or(self.newton_tolerance);
        if !(positive(self.newton_tolerance) && self.newton_tolerance <= LARGEST_TOLERANCE)
            || !positive(goal)
        {
            return Err(SiError::golden(GoldenRefusal::NewtonTolerance));
        }
        if !(positive(self.min_split) && self.min_split < 0.5 && positive(self.dtn_max_phase)) {
            return Err(SiError::value(
                "the smallest split is between 0 and 1/2 and the largest element phase is positive",
            ));
        }
        for shares in self.element_shares.iter().flatten() {
            let whole = shares.iter().sum::<f64>();
            if !(shares.iter().all(|share| positive(*share)) && (whole - 1.0).abs() < 1e-12) {
                return Err(SiError::value(
                    "the lengths of the elements are positive parts of a panel and add up to one",
                ));
            }
        }
        Ok(())
    }

    /// Lengths of the elements of both panels.
    fn shares(&self) -> [Shares; 2] {
        let equal = || equal_shares([self.elements_reactant, self.elements_product]);
        self.element_shares.clone().unwrap_or_else(equal)
    }

    fn mesh(&self, dim: usize) -> Result<PanelMesh, SiError> {
        PanelMesh::new(dim, self.shares(), self.degree, self.extra_quad_nodes)
    }

    fn newton(&self) -> NewtonOptions {
        NewtonOptions {
            tolerance: self.newton_tolerance,
            max_iterations: self.max_iterations,
            min_split: self.min_split,
            whole_steps: false,
            trace: trace_label("SI_TRACE_LOBATTO", "lobatto"),
        }
    }
}

/// Settings of [`lobatto_golden_rule_surrogate_orbit`].
#[derive(Debug, Clone)]
pub struct LobattoSurrogateOptions {
    /// Discretization and physics. Its `newton_tolerance` holds for the
    /// gradient of the true surfaces.
    pub base: LobattoGoldenOptions,
    /// Largest number of passes. A pass solves the path on the fit and then
    /// evaluates the true surfaces once along it.
    pub max_surrogate_passes: usize,
    /// `newton_tolerance` of a solve on the fit.
    pub surrogate_tolerance: f64,
    pub surrogate_max_iterations: usize,
    /// Largest change of a coordinate in one pass. It keeps the path near the
    /// data while the fit has few of them.
    pub max_pass_coord_step: f64,
    /// A pass has stalled when its residual is above this fraction of the smaller
    /// one of the two passes before it. Three stalled passes in a row end the
    /// passes.
    pub stall_ratio: f64,
    /// Newton iterations with the gradients of the true surfaces after the
    /// passes, if these have not converged. Zero turns them off.
    pub direct_iterations: usize,
    /// Hessians along a nearby path, for example at the previous temperature,
    /// for the Newton matrix of those iterations. They only propose the steps, so
    /// the distance of that path is not checked.
    pub initial_curvature: Option<OrbitCurvature>,
}

impl Default for LobattoSurrogateOptions {
    fn default() -> Self {
        Self {
            base: LobattoGoldenOptions::default(),
            max_surrogate_passes: 12,
            surrogate_tolerance: 1e-9,
            surrogate_max_iterations: 40,
            max_pass_coord_step: 0.75,
            stall_ratio: 0.85,
            direct_iterations: 12,
            initial_curvature: None,
        }
    }
}

impl LobattoSurrogateOptions {
    fn validate(&self) -> Result<(), SiError> {
        self.base.validate()?;
        if !positive(self.surrogate_tolerance) {
            return Err(SiError::golden(GoldenRefusal::NewtonTolerance));
        }
        if !positive(self.max_pass_coord_step) || !positive(self.stall_ratio) {
            return Err(SiError::value(
                "the largest step of a pass and the stall ratio have to be positive",
            ));
        }
        Ok(())
    }
}

/// Start of a solve and the reactant minimum.
#[derive(Debug, Clone)]
pub struct LobattoGoldenSeed {
    /// Geometry of the hop.
    pub hop: Vec<f64>,
    /// Time on the reactant surface. It is negative or above `beta hbar` in the
    /// inverted regime.
    pub tau: f64,
    /// Geometry of the reactant minimum, see [`ReactantCheck`].
    pub reactant: Vec<f64>,
    /// Energy of the reactant minimum. Without it the surface is evaluated at
    /// `reactant`.
    pub reactant_energy_override: Option<f64>,
    /// Turning point on the reactant surface, the hop when it is `None`.
    pub turning_reactant: Option<Vec<f64>>,
    /// Turning point on the product surface, the hop when it is `None`.
    pub turning_product: Option<Vec<f64>>,
}

/// Largest difference between a pair and the surfaces that a path was found on: of
/// an energy over `k_B T`, and of a component of the gradient over the largest one
/// along the path. An energy that is off by it changes `S / hbar` by at most 0.01.
const SAME_SURFACE: f64 = 0.01;

/// A stationary path, with the surfaces along it and the masses and units of its
/// pair.
#[derive(Debug, Clone)]
pub struct LobattoGoldenOrbit {
    dofs: Vec<f64>,
    action: f64,
    residual: f64,
    tolerance: f64,
    iterations: usize,
    direct_iterations: usize,
    calls: SurfaceCalls,
    masses: Vec<f64>,
    hbar: f64,
    period: f64,
    mesh: PanelMesh,
    samples: OrbitSamples,
    rigid_force: Option<f64>,
    /// The split is the one beside a surface without time that stands for the stationary
    /// one.
    beside_stop: bool,
}

impl LobattoGoldenOrbit {
    /// Coefficients of the path, then `tau`.
    pub fn dofs(&self) -> &[f64] {
        &self.dofs
    }

    /// Action `S` of the whole period.
    pub fn action(&self) -> f64 {
        self.action
    }

    /// Time on the reactant surface.
    pub fn tau(&self) -> f64 {
        self.dofs[self.mesh.layout.n_coord]
    }

    /// Geometry of the hop.
    pub fn hop(&self) -> &[f64] {
        &self.dofs[..self.mesh.layout.dim]
    }

    /// Velocities in imaginary time with which the path leaves the hop, on the reactant and
    /// on the product. They are opposite to each other at a stationary hop.
    pub fn hop_velocities(&self) -> Result<[Vec<f64>; 2], SiError> {
        let shapes = lobatto_shapes_at(self.mesh.element.degree, -1.0)?;
        Ok([0, 1].map(|alpha| {
            let (length, _) = self.mesh.element_length(&self.dofs, self.period, alpha, 0);
            let slopes = self.mesh.combine(&self.dofs, alpha, 0, &shapes.derivatives);
            slopes.iter().map(|slope| 2.0 * slope / length).collect()
        }))
    }

    /// Turning point on the reactant surface.
    pub fn turning_reactant(&self) -> &[f64] {
        self.mesh.turning_point(&self.dofs, 0)
    }

    /// Turning point on the product surface.
    pub fn turning_product(&self) -> &[f64] {
        self.mesh.turning_point(&self.dofs, 1)
    }

    /// Geometry on a surface at a part of the way in time from the hop to the turning point, and
    /// its derivative by that part.
    pub(crate) fn at(&self, alpha: usize, part: f64) -> Result<[Vec<f64>; 2], SiError> {
        let shares = &self.mesh.shares[alpha];
        let (mut element, mut first) = (0, 0.0);
        while element + 1 < shares.len() && part > first + shares[element] {
            first += shares[element];
            element += 1;
        }
        let rate = 2.0 / shares[element];
        let xi = (rate * (part - first) - 1.0).clamp(-1.0, 1.0);
        let shapes = lobatto_shapes_at(self.mesh.element.degree, xi)?;
        let combine = |shape: &[f64]| self.mesh.combine(&self.dofs, alpha, element, shape);
        let slope = combine(&shapes.derivatives);
        Ok([
            combine(&shapes.values),
            slope.iter().map(|slope| rate * slope).collect(),
        ])
    }

    /// Energy that the path keeps, `V - m v^2 / 2` in imaginary time.
    pub(crate) fn energy(&self) -> f64 {
        // Next to the turning point nearly all of it is that of the surface.
        let panel = &self.samples[0];
        let last = self.mesh.layout.elements[0] - 1;
        let (length, _) = self.mesh.element_length(&self.dofs, self.period, 0, last);
        let slope = &panel.dx[panel.dx.len() - self.mesh.layout.dim..];
        let kinetic = 0.5 * mesh::weighted_square(&self.masses, slope) * (2.0 / length).powi(2);
        panel.energy[panel.energy.len() - 1] - kinetic
    }

    /// Largest component of the scaled gradient, see
    /// [`LobattoGoldenOptions::newton_tolerance`].
    pub fn residual(&self) -> f64 {
        self.residual
    }

    /// Tolerance that the residual meets.
    pub fn tolerance(&self) -> f64 {
        self.tolerance
    }

    /// Largest component of the rigid part of the gradient along the path, over the
    /// largest component of the gradient there. `None` for a path without
    /// [`LobattoGoldenOptions::free_cartesian`].
    ///
    /// A net force and a net torque make it, for example those of an integration grid. It
    /// is not in [`Self::residual`]. More than 0.01 is refused, because such a molecule is
    /// not free.
    pub fn rigid_force(&self) -> Option<f64> {
        self.rigid_force
    }

    /// Newton iterations, or passes on a fit.
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Newton iterations with true gradients after the passes on a fit.
    pub fn direct_iterations(&self) -> usize {
        self.direct_iterations
    }

    /// Calls for the path.
    pub fn calls(&self) -> SurfaceCalls {
        self.calls
    }

    /// Times from the hop and coordinates at the quadrature nodes of one panel,
    /// `0` for the reactant and `1` for the product.
    pub fn path(&self, alpha: usize) -> Vec<(f64, Vec<f64>)> {
        self.mesh
            .times(&self.dofs, self.period, alpha)
            .into_iter()
            .zip(self.samples[alpha].x.chunks_exact(self.mesh.layout.dim))
            .map(|(time, x)| (time, x.to_vec()))
            .collect()
    }

    /// Standard error of the action when the surface energies at the quadrature nodes
    /// have independent errors with the standard deviation `energy_error`.
    pub fn action_error(&self, energy_error: f64) -> f64 {
        let square = |alpha: usize| -> f64 {
            let weights: f64 = self.mesh.element.weights.iter().map(|w| w * w).sum();
            let lengths = (0..self.mesh.layout.elements[alpha]).map(|element| {
                self.mesh
                    .element_length(&self.dofs, self.period, alpha, element)
                    .0
            });
            weights * lengths.map(|length| length * length).sum::<f64>()
        };
        energy_error * (square(0) + square(1)).sqrt()
    }

    /// Orbit of a converged path, or the refusal of one that is not. `free` is
    /// [`LobattoGoldenOptions::free_cartesian`].
    fn new<R, P>(
        pair: &DiabaticPair<R, P>,
        mesh: PanelMesh,
        z: Vec<f64>,
        path: StationaryPath<OrbitSamples>,
        calls: SurfaceCalls,
        free: bool,
    ) -> Result<Self, SiError> {
        if !path.converged() {
            return Err(path.refusal());
        }
        let rigid_force = free
            .then(|| rigid_force_along(&path.samples, &pair.masses))
            .transpose()?;
        Ok(Self {
            rigid_force,
            action: path.action,
            residual: path.residual,
            tolerance: path.tolerance,
            iterations: path.iterations,
            direct_iterations: 0,
            calls,
            dofs: z,
            masses: pair.masses.clone(),
            hbar: pair.hbar,
            period: pair.period,
            mesh,
            samples: path.samples,
            beside_stop: false,
        })
    }

    /// Largest component of the gradient along the path.
    fn steepest(&self) -> f64 {
        self.samples
            .iter()
            .flat_map(|panel| &panel.gradient)
            .fold(0.0, |largest, value| largest.max(value.abs()))
    }

    /// Refuse a pair that the path was not found on, and with `free` a path of surfaces
    /// that hold the molecule.
    ///
    /// Each surface is asked for the energy and the gradient at the two ends of its
    /// panel, in the phase it is in.
    fn require_pair<R: Pes, P: Pes>(
        &self,
        pair: &mut DiabaticPair<R, P>,
        free: bool,
        calls: &mut SurfaceCalls,
    ) -> Result<(), SiError> {
        if free && self.rigid_force.is_none() {
            rigid_force_along(&self.samples, &self.masses)?;
        }
        if pair.masses != self.masses || (pair.period, pair.hbar) != (self.period, self.hbar) {
            return Err(SiError::value(
                "the path belongs to a pair with other masses, another period or another hbar",
            ));
        }
        let d = self.masses.len();
        let largest_gap = |a: &[f64], b: &[f64]| {
            a.iter()
                .zip(b)
                .fold(0.0_f64, |gap, (a, b)| gap.max((a - b).abs()))
        };
        let (mut energy_gap, mut gradient_gap) = (0.0_f64, 0.0_f64);
        for (alpha, panel) in self.samples.iter().enumerate() {
            let last = panel.energy.len() - 1;
            let ends = |rows: &[f64], width: usize| -> Vec<f64> {
                [&rows[..width], &rows[last * width..]].concat()
            };
            let (energy, gradient) =
                surface_gradients(surface(pair, alpha), &ends(&panel.x, d), d, calls)?;
            energy_gap = energy_gap.max(largest_gap(&energy, &ends(&panel.energy, 1)));
            gradient_gap = gradient_gap.max(largest_gap(&gradient, &ends(&panel.gradient, d)));
        }
        let (thermal, steepest) = (self.hbar / self.period, self.steepest());
        if energy_gap <= SAME_SURFACE * thermal && gradient_gap <= SAME_SURFACE * steepest {
            return Ok(());
        }
        Err(SiError::value(format!(
            "the path belongs to other surfaces: at its ends an energy differs by {energy_gap:.3e}, with \
             k_B T = {thermal:.3e}, and a component of the gradient by {gradient_gap:.3e}, where the \
             largest one along the path is {steepest:.3e}"
        )))
    }
}

/// [`rigid_force`] of a sampled path.
fn rigid_force_along(samples: &OrbitSamples, masses: &[f64]) -> Result<f64, SiError> {
    let surfaces = samples.each_ref();
    rigid_force(
        surfaces.map(|panel| (&panel.x[..], &panel.gradient[..])),
        masses,
    )
}

/// Estimated error of `ln k` in parts that are added.
///
/// Except for [`Self::rounding`] they are estimates and not bounds. The surfaces are
/// interpolated between the quadrature nodes of the path, so a change of a Hessian that
/// is narrower than the distance of the nodes is not seen.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct LogRateError {
    /// Elements and quadrature nodes of the path, and the gradient that its solve has
    /// left. The path is solved again on finer elements, with an expansion of the surfaces
    /// about it that comes from the energies, gradients and Hessians at its nodes. This
    /// takes no evaluation of a surface.
    pub path: f64,
    /// Elements of the determinant. It is compared with those of two and of four more
    /// degrees, which take the Hessians between the nodes of the path.
    pub determinant: f64,
    /// Rounding of the determinant and of `Z_R`, as a bound of first order. It is large
    /// for a mode whose frequency is close to zero, and in the inverted regime for a stiff
    /// mode that is the same on both surfaces.
    pub rounding: f64,
    /// Hessians between the points where they are known. It is zero with
    /// [`HessianSource::Surface`]. From [`lobatto_golden_rule_path_rate`] it contains the
    /// last refinement and, for a free molecule, the noise of the Hessians with the one of
    /// the reactant. It is `None` with Hessians from a fit and with
    /// those that the caller brings along in [`Curvature::Path`].
    pub hessians: Option<f64>,
    /// Energy of the reactant geometry above the harmonic minimum, over `k_B T`. With
    /// the energy of that minimum `ln k` would be smaller by this number. `None` with
    /// [`ReactantCheck::OtherSurface`].
    pub reactant: Option<f64>,
}

impl LogRateError {
    /// Sum of the parts, or `None` when one of them is not known.
    pub fn total(&self) -> Option<f64> {
        Some(self.path + self.determinant + self.rounding + self.hessians? + self.reactant?)
    }

    /// [`Self::total`] without [`Self::hessians`], which finer elements do not make smaller.
    pub(crate) fn of_elements(&self) -> Option<f64> {
        Some(self.path + self.determinant + self.rounding + self.reactant?)
    }
}

/// What a branch point of the flux correlation function does to the rate of an inverted path.
///
/// Ansari, Heller, Trenins and Richardson, Nat. Commun. 15, 4335 (2024),
/// doi:10.1038/s41467-024-48463-2.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum BranchPart {
    /// The rate is that of the integral over real time in front of the branch point.
    Close(BranchCrossing),
    /// The rate is that of the leading formula. A branch point may be close, but the integral
    /// in front of it was not found.
    Unknown,
}

/// Golden-rule rate of a stationary path.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct LobattoGoldenRate {
    pub orbit: LobattoGoldenOrbit,
    pub rate: f64,
    pub log_rate: f64,
    /// `k Z_R`, without the volume of the translations and the angular factor
    /// of the rotations. It has the factor `exp(-beta E)` of the reactant energy `E`
    /// and overflows with total electronic energies.
    pub rate_times_zr: f64,
    /// `ln(k Z_R)`, which is finite with total electronic energies too.
    pub log_rate_times_zr: f64,
    /// `S''`, the second derivative of the action by `tau` along relaxed paths, or at the
    /// held hop with [`LobattoGoldenOptions::hop_held`].
    pub tau_curvature: f64,
    /// `ln Z_R` with the same factors left out.
    pub log_partition: f64,
    /// Estimated error of `ln k`.
    pub error: LogRateError,
    pub dtn: DtnTwoPanelResult,
    /// The part of a branch point in the rate, with [`LobattoGoldenOptions::branch_points`].
    /// `None` when none is near.
    pub branch: Option<BranchPart>,
    /// Source of the Hessians along the path on the reactant and on the product.
    pub hessian_source: [HessianSource; 2],
    /// Evaluations for the path, the determinant and the reactant. Hessians that the
    /// caller brings along with [`Curvature::Path`] are not among them.
    pub calls: SurfaceCalls,
    hessians: Option<Arc<TakenHessians>>,
}

impl LobattoGoldenRate {
    /// Where the integral of a rate next to a branch point crosses the real axis.
    pub fn branch_crossing(&self) -> Option<&BranchCrossing> {
        match self.branch.as_ref()? {
            BranchPart::Close(crossing) => Some(crossing),
            BranchPart::Unknown => None,
        }
    }

    /// The rate of the same path when the energy of the product is lower by `shift`.
    ///
    /// The path is stationary only with the higher product. The integral over the real time has
    /// the same value on every line `beta - tau + i t`, so its leading order can be taken here too.
    pub(crate) fn with_lower_product(mut self, shift: f64) -> Self {
        let gain = shift * (self.orbit.period - self.orbit.tau());
        self.orbit.action -= gain;
        let gain = gain / self.orbit.hbar;
        self.log_rate += gain;
        self.log_rate_times_zr += gain;
        self.rate = rgsafemath_core::exp_certified(self.log_rate);
        self.rate_times_zr = rgsafemath_core::exp_certified(self.log_rate_times_zr);
        self
    }
}

fn trace_label(variable: &str, label: &'static str) -> Option<&'static str> {
    std::env::var_os(variable).map(|_| label)
}

fn set_phase<R: Pes, P: Pes>(pair: &mut DiabaticPair<R, P>, phase: Phase) {
    pair.reactant.set_phase(phase);
    pair.product.set_phase(phase);
}

/// Stationary path with the gradients and Hessians of the surfaces.
///
/// A search along the split of the period brings the seed close to the path, so the time
/// of the seed may be far from the stationary one and may leave a surface no time at all.
pub fn lobatto_golden_rule_orbit<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    seed: &LobattoGoldenSeed,
    options: &LobattoGoldenOptions,
) -> Result<LobattoGoldenOrbit, SiError> {
    options.validate()?;
    let mesh = options.mesh(pair.masses.len())?;
    let period = pair.period;
    let straight = mesh.seed(seed, period, 0.0)?;
    let mut z = straight.clone();
    let mut action = LobattoAction {
        pair,
        mesh: &mesh,
        free_cartesian: options.free_cartesian,
        curvature: Curvature::Surface,
        calls: SurfaceCalls::default(),
    };
    let mut newton = options.newton();
    let search = match search_split(&mut action, &mut z, options.near_seed, &newton) {
        Ok(search) => search,
        // Without a maximum on the way the iteration of all variables still finds the
        // path from a seed that is close to it.
        Err(_) if split_allowed(seed.tau, period, options.min_split) => {
            z = straight;
            SplitSearch::default()
        }
        Err(error) => return Err(error),
    };
    if search.at_stop.is_some() {
        newton.max_iterations = 0;
    }
    let mut path = find_stationary_path(&mut action, &mut z, None, &newton)?;
    path.iterations += search.iterations;
    if let Some(resolution) = search.at_stop {
        path.tolerance = path.tolerance.max(resolution).min(LARGEST_TOLERANCE);
    } else if let Some(goal) = options.newton_goal {
        path = improve(&mut action, &mut z, path, goal, options.min_split);
    }
    let calls = action.calls;
    let mut orbit = LobattoGoldenOrbit::new(pair, mesh, z, path, calls, options.free_cartesian)?;
    orbit.beside_stop = search.at_stop.is_some();
    Ok(orbit)
}

/// Shorten the change of one pass to `reach` in every coordinate and to a third
/// of the period in `tau`. A split that is not allowed keeps the old `tau`.
fn limit_pass(from: &[f64], to: &mut [f64], reach: f64, period: f64, min_split: f64) {
    let n = from.len() - 1;
    let moved = from[..n]
        .iter()
        .zip(&to[..n])
        .fold(0.0_f64, |largest, (a, b)| largest.max((b - a).abs()));
    let split = (to[n] - from[n]).abs();
    let scale = (reach / moved).min(period / 3.0 / split).min(1.0);
    if scale < 1.0 {
        for (value, start) in to.iter_mut().zip(from) {
            *value = start + scale * (*value - start);
        }
    }
    if !split_allowed(to[n], period, min_split) {
        to[n] = from[n];
    }
}

/// Counts the passes in a row that do not lower the residual.
///
/// A pass is measured by the smaller residual of the two passes before it, so a
/// residual that goes up and down does not count as falling. The best residual
/// of all passes is no measure. A path can come close to the true one while the
/// fit around it is still wrong, and the next passes then start higher and fall.
struct Stall {
    ratio: f64,
    /// Residuals of the last two passes, the later one second.
    last: [f64; 2],
    passes: usize,
}

impl Stall {
    /// `residual` is the one of the path before the first pass.
    fn new(ratio: f64, residual: f64) -> Self {
        Self {
            ratio,
            last: [residual; 2],
            passes: 0,
        }
    }

    fn record(&mut self, residual: f64) {
        let [before, previous] = self.last;
        self.passes = if residual <= self.ratio * previous.min(before) {
            0
        } else {
            self.passes + 1
        };
        self.last = [previous, residual];
    }
}

/// Stationary path of the true surfaces found on surfaces that learn.
///
/// Every pass solves the path on the fit in [`Phase::Surrogate`], without a call
/// to the true surfaces, and then evaluates energies and gradients of the true
/// surfaces once along that path, which the fit learns. The path is accepted by
/// the true gradient. If the passes stall above the tolerance, Newton iterations
/// with true gradients finish the path. Their matrix uses `initial_curvature`,
/// else six Hessians from `hessians`, else the fit.
///
/// Laude, Calderini, Tew and Richardson, Faraday Discuss. 212, 237 (2018),
/// doi:10.1039/c8fd00085a, find an instanton on a Gaussian process that learns along the
/// path. Their process also learns Hessians, and its own path is the result.
///
/// The surfaces are left in [`Phase::Saddle`], the phase of a new surface, also
/// after a refusal. In every other phase a learning surface may answer a Hessian
/// from its fit.
pub fn lobatto_golden_rule_surrogate_orbit<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    seed: &LobattoGoldenSeed,
    options: &LobattoSurrogateOptions,
    hessians: Option<&mut PathHessians<'_, R, P>>,
) -> Result<LobattoGoldenOrbit, SiError> {
    let orbit = surrogate_orbit(pair, seed, options, hessians);
    set_phase(pair, Phase::Saddle);
    orbit
}

fn surrogate_orbit<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    seed: &LobattoGoldenSeed,
    options: &LobattoSurrogateOptions,
    hessians: Option<&mut PathHessians<'_, R, P>>,
) -> Result<LobattoGoldenOrbit, SiError> {
    options.validate()?;
    let base = &options.base;
    let mesh = base.mesh(pair.masses.len())?;
    if let Some(curvature) = &options.initial_curvature {
        curvature.require_dimension(mesh.layout.dim)?;
    }
    let z = mesh.seed(seed, pair.period, base.min_split)?;
    surrogate_orbit_from(pair, mesh, z, options, hessians, SurfaceCalls::default())
}

/// Passes that start at the path coordinates `z`. `calls` are the evaluations of the
/// surfaces before them.
fn surrogate_orbit_from<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    mesh: PanelMesh,
    mut z: Vec<f64>,
    options: &LobattoSurrogateOptions,
    hessians: Option<&mut PathHessians<'_, R, P>>,
    calls: SurfaceCalls,
) -> Result<LobattoGoldenOrbit, SiError> {
    let base = &options.base;
    let period = pair.period;
    let sampled;
    let mut action = LobattoAction {
        pair,
        mesh: &mesh,
        free_cartesian: base.free_cartesian,
        curvature: Curvature::Surface,
        calls,
    };
    let direct = base.newton();
    let measure = NewtonOptions {
        max_iterations: 0,
        ..direct
    };
    let fit = NewtonOptions {
        tolerance: options.surrogate_tolerance,
        max_iterations: options.surrogate_max_iterations,
        min_split: base.min_split,
        whole_steps: false,
        trace: trace_label("SI_TRACE_SURR", "surrogate"),
    };

    set_phase(action.pair, Phase::Orbit);
    let mut best = find_stationary_path(&mut action, &mut z, None, &measure)?;
    let mut reach = options.max_pass_coord_step;
    let mut stall = Stall::new(options.stall_ratio, best.residual);
    let mut passes = 0;
    while !best.converged() && passes < options.max_surrogate_passes && stall.passes < 3 {
        set_phase(action.pair, Phase::Surrogate);
        let mut next = z.clone();
        let solved = find_stationary_path(&mut action, &mut next, None, &fit);
        set_phase(action.pair, Phase::Orbit);
        if let Err(error) = solved {
            if direct.trace.is_some() {
                eprintln!("[lobatto] the solve on the fit was refused: {error}");
            }
            break;
        }
        limit_pass(&z, &mut next, reach, period, base.min_split);
        let trial = find_stationary_path(&mut action, &mut next, None, &measure)?;
        passes += 1;
        if direct.trace.is_some() {
            eprintln!(
                "[lobatto] pass {passes:>2} reach={reach:.2} max={:.3e} S/hbar={:.8} tau/B={:.6} gradients={}",
                trial.residual,
                trial.action / action.pair.hbar,
                next[mesh.layout.n_coord] / period,
                action.calls.gradients,
            );
        }
        stall.record(trial.residual);
        if trial.residual < best.residual {
            (best, z) = (trial, next);
            reach = (1.5 * reach).min(options.max_pass_coord_step);
        } else {
            reach = (0.5 * reach).max(0.08);
        }
    }

    let mut direct_iterations = 0;
    if !best.converged() && options.direct_iterations > 0 {
        action.curvature = match (&options.initial_curvature, hessians) {
            (Some(curvature), _) => Curvature::Path(curvature),
            (None, Some(hessians)) => {
                let (curvature, _) = sample_path_curvature(
                    action.pair,
                    &mesh,
                    &z,
                    &best.samples,
                    base.free_cartesian,
                    2,
                    None,
                    hessians,
                )?;
                set_phase(action.pair, Phase::Orbit);
                action.calls.hessians += curvature.hessians();
                sampled = curvature;
                Curvature::Path(&sampled)
            }
            (None, None) => Curvature::Surrogate,
        };
        let newton = NewtonOptions {
            max_iterations: options.direct_iterations,
            ..direct
        };
        best = find_stationary_path(&mut action, &mut z, Some(best.samples), &newton)?;
        direct_iterations = best.iterations;
    }
    let calls = action.calls;
    let mut orbit = LobattoGoldenOrbit::new(pair, mesh, z, best, calls, base.free_cartesian)?;
    (orbit.iterations, orbit.direct_iterations) = (passes, direct_iterations);
    Ok(orbit)
}

/// Rate of a stationary path with surface Hessians from `curvature`.
///
/// The path has to belong to `pair`. The masses, the period and `hbar` have to be
/// those of the pair it was found on, and each surface is asked for its energy and
/// gradient at the hop side and at the turning point of its panel. An energy that
/// differs by more than 0.01 `k_B T`, or a gradient by more than 0.01 of the largest
/// component along the path, is refused. With [`Curvature::Surrogate`] and
/// [`Curvature::Path`] the surfaces are in [`Phase::Saddle`] for this check and for
/// the reactant, and stay in it.
///
/// Refused with [`GoldenRefusal::OrbitIndex`] when a fluctuation at fixed `tau`
/// is unstable, and with [`GoldenRefusal::NonMaximumCurvature`] when the action
/// is not a maximum in `tau`. A path that passes both has the index of the
/// leading golden-rule instanton. A path with one unstable even fluctuation and a
/// minimum in `tau` has that index too. With [`LobattoGoldenOptions::hop_held`] it is
/// accepted when it has a positive time on both surfaces, as a path over the top of a
/// barrier next to the crossing (Ye et al., J. Chem. Theory Comput. (2025),
/// doi:10.1021/acs.jctc.5c01040). In the inverted regime a barrier has such paths too, and
/// so has a crossing on the inner side of a steep wall, behind a branch point of the flux
/// correlation function. The second kind is refused because its rate can be far too small,
/// unless [`LobattoGoldenOptions::branch_points`] takes the branch point into account, or
/// the path is a [`LobattoGoldenOptions::known_instanton`].
///
/// Refused with [`GoldenRefusal::CoarsePath`] when the elements are too coarse for an
/// error of the path in [`LogRateError`]: on finer elements no path is found, `S''`
/// changes by more than a quarter, or the error is one or more.
pub fn lobatto_golden_rule_prefactor<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    orbit: &LobattoGoldenOrbit,
    seed: &LobattoGoldenSeed,
    options: &LobattoGoldenOptions,
    curvature: Curvature<'_>,
) -> Result<LobattoGoldenRate, SiError> {
    options.validate()?;
    if !matches!(curvature, Curvature::Surface) {
        set_phase(pair, Phase::Saddle);
    }
    let mut calls = orbit.calls;
    orbit.require_pair(pair, options.free_cartesian, &mut calls)?;
    if let Curvature::Path(sampled) = curvature {
        sampled.require_path(&orbit.mesh, &orbit.dofs, &pair.masses, pair.period)?;
    }
    prefactor(pair, orbit, seed, options, curvature, calls)
}

/// Rate of a path that belongs to `pair`, with `calls` before the first Hessian.
fn prefactor<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    orbit: &LobattoGoldenOrbit,
    seed: &LobattoGoldenSeed,
    options: &LobattoGoldenOptions,
    curvature: Curvature<'_>,
    calls: SurfaceCalls,
) -> Result<LobattoGoldenRate, SiError> {
    let leading =
        path_rate(pair, orbit, seed, options, curvature, calls).and_then(|(factor, mut rate)| {
            factor.estimate(pair, options, &mut rate)?;
            Ok(rate)
        });
    if options.branch_points && !options.hop_held && matches!(curvature, Curvature::Surface) {
        return branch_point::with_branch_points(pair, orbit, seed, options, leading);
    }
    leading
}

/// Rate without the errors of its path and its determinant, and the factor that
/// estimates them.
fn path_rate<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    orbit: &LobattoGoldenOrbit,
    seed: &LobattoGoldenSeed,
    options: &LobattoGoldenOptions,
    curvature: Curvature<'_>,
    mut calls: SurfaceCalls,
) -> Result<(PathFactor, LobattoGoldenRate), SiError> {
    // A learning surface learns the reactant, so its fit answers the path first.
    let factor = PathFactor::new(pair, orbit, options, curvature, &mut calls)?;
    let reactant = reactant_factor(pair, seed, options, &mut calls)?;
    let rate = factor.rate(pair, orbit, reactant, calls)?;
    Ok((factor, rate))
}

/// What the Hessians along a path contribute to its rate.
struct PathFactor {
    dtn: DtnTwoPanelResult,
    time: TimeCurvature,
    hessian_source: [HessianSource; 2],
    hessians: Arc<TakenHessians>,
    keep_hessians: bool,
}

impl PathFactor {
    fn new<R: Pes, P: Pes>(
        pair: &mut DiabaticPair<R, P>,
        orbit: &LobattoGoldenOrbit,
        options: &LobattoGoldenOptions,
        curvature: Curvature<'_>,
        calls: &mut SurfaceCalls,
    ) -> Result<Self, SiError> {
        let (mesh, z, samples) = (&orbit.mesh, &orbit.dofs, &orbit.samples);
        let free = options.free_cartesian;
        let hessian_source = hessian_sources(pair, curvature);
        let hessians = orbit_hessians(pair, mesh, z, samples, curvature, free, calls)?;
        let sweep = SweepMesh::new(
            &mesh.shares,
            mesh.half_durations(z, pair.period),
            &pair.masses,
            &hessians,
            mesh.layout.degree,
            options,
        )?;
        let (masses, period, held) = (pair.masses.clone(), pair.period, options.hop_held);
        let curvature_by_time =
            || path_time_curvature(&masses, period, mesh, z, samples, &hessians, free, held);
        // Without a held hop an unstable fluctuation is the first thing to be refused.
        let held = held.then(curvature_by_time).transpose()?;
        let time = held.clone().unwrap_or_else(|| 0.0.into());
        let mut swept = SweptHessians::default();
        let kept = options.keep_hessians.then_some(&mut swept);
        let dtn = two_panel_determinant(
            pair, mesh, z, samples, &sweep, free, &time, curvature, &hessians, calls, kept,
        )?;
        let time = match held {
            Some(time) => time,
            None => curvature_by_time()?,
        };
        let sampled = match curvature {
            Curvature::Path(sampled) if options.keep_hessians => Some(sampled.clone()),
            _ => None,
        };
        Ok(Self {
            dtn,
            time,
            hessian_source,
            hessians: Arc::new(TakenHessians {
                path: hessians,
                sampled,
                swept,
                sweep,
                free,
                hop_held: options.hop_held,
            }),
            keep_hessians: options.keep_hessians,
        })
    }

    /// Rate of the path with the partition function of the reactant. The errors of the
    /// path and of the determinant are infinite until [`Self::estimate`] replaces them.
    fn rate<R: Pes, P: Pes>(
        &self,
        pair: &mut DiabaticPair<R, P>,
        orbit: &LobattoGoldenOrbit,
        reactant: ReactantFactor,
        calls: SurfaceCalls,
    ) -> Result<LobattoGoldenRate, SiError> {
        let extra_turn = reactant.log_extra_turn(self.dtn.rigid_modes)?;
        let log_rate_times_zr = log_unnormalized_rate(
            pair,
            orbit.hop(),
            orbit.action,
            self.time.value,
            self.dtn.log_prefactor_ratio,
        )?;
        let log_rate = log_rate_times_zr - reactant.log_partition + extra_turn;
        let everywhere = self.hessian_source == [HessianSource::Surface; 2];
        let error = LogRateError {
            path: f64::INFINITY,
            determinant: f64::INFINITY,
            rounding: self.dtn.rounding + reactant.rounding,
            hessians: everywhere.then_some(0.0),
            reactant: reactant.offset,
        };
        Ok(LobattoGoldenRate {
            orbit: orbit.clone(),
            rate: rgsafemath_core::exp_certified(log_rate),
            log_rate,
            rate_times_zr: rgsafemath_core::exp_certified(log_rate_times_zr),
            log_rate_times_zr,
            tau_curvature: self.time.value,
            log_partition: reactant.log_partition,
            error,
            dtn: self.dtn.clone(),
            branch: None,
            hessian_source: self.hessian_source,
            calls,
            hessians: self.keep_hessians.then(|| Arc::clone(&self.hessians)),
        })
    }

    /// Errors of the path and of the determinant of `rate`. A path that is too coarse for
    /// them is refused, or keeps its infinite error with
    /// [`LobattoGoldenOptions::keep_coarse`].
    fn estimate<R: Pes, P: Pes>(
        &self,
        pair: &mut DiabaticPair<R, P>,
        options: &LobattoGoldenOptions,
        rate: &mut LobattoGoldenRate,
    ) -> Result<(), SiError> {
        match self.errors(pair, options.free_cartesian, rate) {
            Err(SiError::Golden(GoldenRefusal::CoarsePath { .. })) if options.keep_coarse => Ok(()),
            estimated => estimated,
        }
    }

    fn errors<R: Pes, P: Pes>(
        &self,
        pair: &mut DiabaticPair<R, P>,
        free: bool,
        rate: &mut LobattoGoldenRate,
    ) -> Result<(), SiError> {
        let orbit = &rate.orbit;
        let path = StoredPath {
            masses: &orbit.masses,
            period: orbit.period,
            hbar: orbit.hbar,
            free,
            hop: orbit.hop(),
            tau: orbit.tau(),
            action: orbit.action,
            time: self.time.clone(),
            beside_stop: orbit.beside_stop,
            nodes: &orbit.mesh.element.nodes,
            shares: &orbit.mesh.shares,
            samples: &orbit.samples,
            hessians: &self.hessians.path,
            clock: &|time| Ok((time, 1.0)),
        };
        let (tube, degree) = (Tube::new(&path)?, orbit.mesh.layout.degree);
        let sweep = &self.hessians.sweep;
        let determinant = tube.determinant_error(sweep, self.dtn.log_prefactor_ratio)?;
        let finest = SweepMesh {
            degree: sweep.degree + 4,
            ..sweep.clone()
        };
        let whole = orbit.mesh.layout.elements.map(|count| vec![1; count]);
        let mut coupling = |hop: &[f64]| pair.resolve_coupling(hop);
        rate.error.path = tube.path_error(&finest, &whole, degree, &mut coupling)?;
        rate.error.determinant = determinant;
        Ok(())
    }
}

/// [`lobatto_golden_rule_orbit`] and its prefactor from the same surfaces.
pub fn lobatto_golden_rule_rate<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    seed: &LobattoGoldenSeed,
    options: &LobattoGoldenOptions,
) -> Result<LobattoGoldenRate, SiError> {
    let orbit = lobatto_golden_rule_orbit(pair, seed, options)?;
    prefactor(pair, &orbit, seed, options, Curvature::Surface, orbit.calls)
}

/// [`lobatto_golden_rule_rate`] for a caller that compares two meshes. The errors of the
/// path and of the determinant are infinite, and no mesh is refused as too coarse.
pub(crate) fn lobatto_rate_of_one_mesh<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    seed: &LobattoGoldenSeed,
    options: &LobattoGoldenOptions,
) -> Result<LobattoGoldenRate, SiError> {
    let orbit = lobatto_golden_rule_orbit(pair, seed, options)?;
    let surfaces = Curvature::Surface;
    let (_, rate) = path_rate(pair, &orbit, seed, options, surfaces, orbit.calls)?;
    Ok(rate)
}

/// [`lobatto_golden_rule_surrogate_orbit`] and its prefactor from the fit.
///
/// The action is the one of the true surfaces. The curvature of the fit is not
/// checked, so [`lobatto_golden_rule_path_rate`] is the better choice where
/// true Hessians can be had.
pub fn lobatto_golden_rule_surrogate_rate<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    seed: &LobattoGoldenSeed,
    options: &LobattoSurrogateOptions,
) -> Result<LobattoGoldenRate, SiError> {
    let orbit = lobatto_golden_rule_surrogate_orbit(pair, seed, options, None)?;
    let (base, fit) = (&options.base, Curvature::Surrogate);
    prefactor(pair, &orbit, seed, base, fit, orbit.calls)
}
