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
//! Hessians along the path, see [`Curvature`].

mod broken;
mod dense;
mod dtn;
mod mesh;
mod newton;
mod partition;
mod path_curvature;
mod ring;
#[cfg(test)]
mod tests;

use crate::error::{GoldenRefusal, SiError};
use crate::golden::DiabaticPair;
use crate::pes::{Pes, Phase};

use dtn::two_panel_determinant;
use mesh::{
    assemble_hessian, split_allowed, total_time_curvature, LobattoAction, OrbitSamples, PanelMesh,
};
use newton::{find_stationary_path, NewtonOptions, StationaryPath};
use partition::{log_unnormalized_rate, reactant_factor};
use path_curvature::{orbit_hessians, sample_path_curvature};

pub use broken::lobatto_golden_rule_broken_orbit;
pub use dtn::{dtn_scaling_stability_probe, DtnStabilityRow, DtnTwoPanelResult};
pub use mesh::SurfaceCalls;
pub use partition::{na_tst_and_wc_rate, CrossingPoint, NaTstWcRate, ReactantWell};
pub use path_curvature::{
    lobatto_golden_rule_path_rate, Curvature, CurvatureLevel, CurvatureSample, OrbitCurvature,
    PathCurvatureOptions, PathCurvatureRate, PathHessians, PathPoint,
};
pub use ring::{rpi_golden_rule_rate, RpiGoldenRate};

/// Discretization, tolerances and physics of a two-panel solve.
#[derive(Debug, Clone)]
pub struct LobattoGoldenOptions {
    /// Elements of the reactant panel.
    pub elements_reactant: usize,
    /// Elements of the product panel.
    pub elements_product: usize,
    /// Polynomial degree of an element, at least 2.
    pub degree: usize,
    /// Quadrature nodes of an element beyond `degree + 1`.
    pub extra_quad_nodes: usize,
    /// Largest accepted component of the gradient of `S / hbar` by the path
    /// coordinates and by `tau / (beta hbar)`, without the rigid motions of a
    /// free molecule. It is raised to the rounding error of that gradient when
    /// it is smaller.
    pub newton_tolerance: f64,
    pub max_iterations: usize,
    /// The coordinates are Cartesian and the surfaces do not change under
    /// translations and rotations.
    pub free_cartesian: bool,
    /// Electronic degeneracy `g_R` of the reactant state.
    pub spin_degeneracy_reactant: f64,
    /// Row-major Hessian of the reactant surface at the reactant minimum.
    pub reactant_hessian_override: Option<Vec<f64>>,
    /// Smallest duration on either surface as a fraction of `beta hbar`.
    pub min_split: f64,
    /// Largest `omega |h|` of an element of the determinant. The elements of the
    /// path are split until the stiffest mode of the panel is below it.
    pub dtn_max_phase: f64,
    /// Degree of the elements of the determinant. `None` takes the degree of
    /// the path, and at least 8.
    pub dtn_degree: Option<usize>,
}

impl Default for LobattoGoldenOptions {
    fn default() -> Self {
        Self {
            elements_reactant: 2,
            elements_product: 2,
            degree: 8,
            extra_quad_nodes: 3,
            newton_tolerance: 1e-11,
            max_iterations: 60,
            free_cartesian: false,
            spin_degeneracy_reactant: 1.0,
            reactant_hessian_override: None,
            min_split: 1e-8,
            dtn_max_phase: 2.5,
            dtn_degree: None,
        }
    }
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

impl LobattoGoldenOptions {
    fn validate(&self) -> Result<(), SiError> {
        if !positive(self.newton_tolerance) {
            return Err(SiError::golden(GoldenRefusal::NewtonTolerance));
        }
        if !(positive(self.min_split) && self.min_split < 0.5 && positive(self.dtn_max_phase)) {
            return Err(SiError::value(
                "the smallest split is between 0 and 1/2 and the largest element phase is positive",
            ));
        }
        Ok(())
    }

    fn mesh(&self, dim: usize) -> Result<PanelMesh, SiError> {
        PanelMesh::new(
            dim,
            [self.elements_reactant, self.elements_product],
            self.degree,
            self.extra_quad_nodes,
        )
    }

    fn newton(&self) -> NewtonOptions {
        NewtonOptions {
            tolerance: self.newton_tolerance,
            max_iterations: self.max_iterations,
            min_split: self.min_split,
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
    /// for the Newton matrix of those iterations.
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
    /// Geometry of the reactant minimum.
    pub reactant: Vec<f64>,
    /// Energy of the reactant minimum. Without it the surface is evaluated at
    /// `reactant`, which then has to be the minimum.
    pub reactant_energy_override: Option<f64>,
    /// Turning point on the reactant surface, the hop when it is `None`.
    pub turning_reactant: Option<Vec<f64>>,
    /// Turning point on the product surface, the hop when it is `None`.
    pub turning_product: Option<Vec<f64>>,
}

/// A stationary path.
#[derive(Debug, Clone)]
pub struct LobattoGoldenOrbit {
    /// Coefficients of the path, then `tau`.
    pub dofs: Vec<f64>,
    /// Action `S` of the whole period.
    pub action: f64,
    /// Time on the reactant surface.
    pub tau: f64,
    pub hop: Vec<f64>,
    pub turning_reactant: Vec<f64>,
    pub turning_product: Vec<f64>,
    /// Largest component of the scaled gradient, see
    /// [`LobattoGoldenOptions::newton_tolerance`].
    pub residual: f64,
    /// Tolerance that the residual meets.
    pub tolerance: f64,
    /// Newton iterations, or passes on a fit.
    pub iterations: usize,
    /// Newton iterations with true gradients after the passes on a fit.
    pub direct_iterations: usize,
    pub calls: SurfaceCalls,
    period: f64,
    mesh: PanelMesh,
    samples: OrbitSamples,
}

impl LobattoGoldenOrbit {
    /// Times from the hop and coordinates at the quadrature nodes of one panel,
    /// `0` for the reactant and `1` for the product.
    pub fn path(&self, alpha: usize) -> Vec<(f64, Vec<f64>)> {
        self.mesh
            .times(&self.dofs, self.period, alpha)
            .into_iter()
            .zip(self.samples[alpha].x.chunks_exact(self.hop.len()))
            .map(|(time, x)| (time, x.to_vec()))
            .collect()
    }

    /// Standard error of the action when the surface energies at the quadrature nodes
    /// have independent errors with the standard deviation `energy_error`.
    pub fn action_error(&self, energy_error: f64) -> f64 {
        let square = |alpha: usize| -> f64 {
            let (length, _) = self.mesh.element_length(&self.dofs, self.period, alpha);
            let weights = &self.mesh.element.weights;
            let element: f64 = weights.iter().map(|w| (length * w).powi(2)).sum();
            self.mesh.layout.elements[alpha] as f64 * element
        };
        energy_error * (square(0) + square(1)).sqrt()
    }

    /// Orbit of a converged path, or the refusal of one that is not.
    fn new(
        mesh: PanelMesh,
        z: Vec<f64>,
        period: f64,
        path: StationaryPath<OrbitSamples>,
        calls: SurfaceCalls,
    ) -> Result<Self, SiError> {
        if !path.converged() {
            return Err(path.refusal());
        }
        Ok(Self {
            action: path.action,
            tau: z[mesh.layout.n_coord],
            hop: z[..mesh.layout.dim].to_vec(),
            turning_reactant: mesh.turning_point(&z, 0).to_vec(),
            turning_product: mesh.turning_point(&z, 1).to_vec(),
            residual: path.residual,
            tolerance: path.tolerance,
            iterations: path.iterations,
            direct_iterations: 0,
            calls,
            dofs: z,
            period,
            mesh,
            samples: path.samples,
        })
    }
}

/// Golden-rule rate of a stationary path.
#[derive(Debug, Clone)]
pub struct LobattoGoldenRate {
    pub orbit: LobattoGoldenOrbit,
    pub rate: f64,
    pub log_rate: f64,
    /// `k Z_R`, without the volume of the translations and the angular factor
    /// of the rotations.
    pub rate_times_zr: f64,
    pub log_rate_times_zr: f64,
    /// `S''`, the second derivative of the action by `tau` along relaxed paths.
    pub tau_curvature: f64,
    /// `ln Z_R` with the same factors left out.
    pub log_partition: f64,
    pub dtn: DtnTwoPanelResult,
    /// Calls for the path, the determinant and the reactant.
    pub calls: SurfaceCalls,
}

fn trace_label(variable: &str, label: &'static str) -> Option<&'static str> {
    std::env::var_os(variable).map(|_| label)
}

fn set_phase<R: Pes, P: Pes>(pair: &mut DiabaticPair<R, P>, phase: Phase) {
    pair.reactant.set_phase(phase);
    pair.product.set_phase(phase);
}

/// Stationary path with the gradients and Hessians of the surfaces.
pub fn lobatto_golden_rule_orbit<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    seed: &LobattoGoldenSeed,
    options: &LobattoGoldenOptions,
) -> Result<LobattoGoldenOrbit, SiError> {
    options.validate()?;
    let mesh = options.mesh(pair.masses.len())?;
    let period = pair.period;
    let mut z = mesh.seed(seed, period, options.min_split)?;
    let mut action = LobattoAction {
        pair,
        mesh: &mesh,
        free_cartesian: options.free_cartesian,
        curvature: Curvature::Surface,
        calls: SurfaceCalls::default(),
    };
    let path = find_stationary_path(&mut action, &mut z, None, &options.newton())?;
    let calls = action.calls;
    LobattoGoldenOrbit::new(mesh, z, period, path, calls)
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
        trace: trace_label("SI_TRACE_SURR", "surrogate"),
    };

    set_phase(action.pair, Phase::Orbit);
    let mut best = find_stationary_path(&mut action, &mut z, None, &measure)?;
    let mut reach = options.max_pass_coord_step;
    let mut stall = Stall::new(options.stall_ratio, best.residual);
    let mut passes = 0;
    while !best.converged() && passes < options.max_surrogate_passes && stall.passes < 3 {
        set_phase(action.pair, Phase::Surrogate);
        let calls = action.calls;
        let mut next = z.clone();
        let solved = find_stationary_path(&mut action, &mut next, None, &fit);
        action.calls = calls;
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
    let mut orbit = LobattoGoldenOrbit::new(mesh, z, period, best, calls)?;
    (orbit.iterations, orbit.direct_iterations) = (passes, direct_iterations);
    Ok(orbit)
}

/// Rate of a stationary path with surface Hessians from `curvature`.
///
/// Refused with [`GoldenRefusal::OrbitIndex`] when a fluctuation at fixed `tau`
/// is unstable, and with [`GoldenRefusal::NonMaximumCurvature`] when the action
/// is not a maximum in `tau`. A path that passes both has the index of the
/// leading golden-rule instanton. The converse does not hold. A path with one
/// unstable even fluctuation and a minimum in `tau` has that index too. It occurs
/// in the inverted regime at a crossing on the inner side of a steep wall, behind
/// a branch point of the flux correlation function, and is refused because its
/// rate can be far too small.
pub fn lobatto_golden_rule_prefactor<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    orbit: &LobattoGoldenOrbit,
    seed: &LobattoGoldenSeed,
    options: &LobattoGoldenOptions,
    curvature: Curvature<'_>,
) -> Result<LobattoGoldenRate, SiError> {
    options.validate()?;
    if pair.period != orbit.period {
        return Err(SiError::value(
            "the path belongs to a pair with another period",
        ));
    }
    let (mesh, z, samples) = (&orbit.mesh, &orbit.dofs, &orbit.samples);
    let free = options.free_cartesian;
    let mut calls = orbit.calls;
    let hessians = orbit_hessians(pair, mesh, z, samples, curvature, free, &mut calls)?;
    let dtn = two_panel_determinant(
        pair, mesh, z, samples, options, curvature, &hessians, &mut calls,
    )?;
    let rigid = free
        .then(|| mesh.rigid_basis(z, &pair.masses))
        .transpose()?;
    let second = assemble_hessian(&pair.masses, pair.period, mesh, z, samples, &hessians);
    let tau_curvature = total_time_curvature(&second, rigid.as_ref())?;
    let (log_partition, reactant_modes) = reactant_factor(
        pair,
        seed,
        free,
        options.spin_degeneracy_reactant,
        options.reactant_hessian_override.as_deref(),
        &mut calls,
    )?;
    if dtn.rigid_modes != reactant_modes {
        return Err(SiError::value(
            "the hop and the reactant minimum have different rigid motions",
        ));
    }
    let log_rate_times_zr = log_unnormalized_rate(
        pair,
        &orbit.hop,
        orbit.action,
        tau_curvature,
        dtn.log_prefactor_ratio,
    )?;
    let log_rate = log_rate_times_zr - log_partition;
    Ok(LobattoGoldenRate {
        orbit: orbit.clone(),
        rate: log_rate.exp(),
        log_rate,
        rate_times_zr: log_rate_times_zr.exp(),
        log_rate_times_zr,
        tau_curvature,
        log_partition,
        dtn,
        calls,
    })
}

/// [`lobatto_golden_rule_orbit`] and its prefactor from the same surfaces.
pub fn lobatto_golden_rule_rate<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    seed: &LobattoGoldenSeed,
    options: &LobattoGoldenOptions,
) -> Result<LobattoGoldenRate, SiError> {
    let orbit = lobatto_golden_rule_orbit(pair, seed, options)?;
    lobatto_golden_rule_prefactor(pair, &orbit, seed, options, Curvature::Surface)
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
    lobatto_golden_rule_prefactor(pair, &orbit, seed, &options.base, Curvature::Surrogate)
}
