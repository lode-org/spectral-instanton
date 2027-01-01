//! Surface Hessians along a converged path.
//!
//! The Hessian of a surface varies slowly along an instanton path compared with
//! the fluctuations it governs. A few true Hessians on each panel therefore fix
//! it as a polynomial in the mass-weighted arc length, and the determinant is
//! then solved on its own mesh to any accuracy. Calculations of tunnelling
//! splittings interpolate Hessians along the arc length in the same way: Cvitaš,
//! J. Chem. Theory Comput. 14, 1487 (2018), doi:10.1021/acs.jctc.7b00881;
//! Eraković, Vaillant and Cvitaš, J. Chem. Phys. 152, 084111 (2020),
//! doi:10.1063/1.5145278.
//!
//! The sample points are the Chebyshev--Lobatto points of the panel. They contain
//! the hop and the turning point and are nested when the order doubles, so each
//! refinement keeps all earlier Hessians. On an analytic surface the path is
//! analytic in the arc length up to both ends of the panel, and the interpolant
//! converges geometrically in the order (Trefethen, Approximation Theory and
//! Approximation Practice, SIAM 2019, Theorem 8.2,
//! doi:10.1137/1.9781611975949). Once it does, the change of `ln k` between two
//! orders is an estimate of the error of the lower one, see
//! [`OrbitCurvature::errors`] for changes that cancel. It is not a bound: a
//! change of the curvature that is narrower than the distance of the points is
//! not seen.

use rgsafemath_core::blue_norm2;

use super::dense::combination;
use super::mesh::{surface, surface_hessians, weighted_square, OrbitSamples, PanelMesh, SurfaceCalls};
use super::partition::{internal_velocity, raised_by_noise};
use super::path_hessian::require_hessians;
use super::{
    positive, reactant_factor, set_phase, LobattoGoldenOptions, LobattoGoldenOrbit,
    LobattoGoldenRate, LobattoGoldenSeed, PathFactor,
};
use crate::error::{GoldenRefusal, PathCurvatureRefusal, SiError};
use crate::golden::DiabaticPair;
use crate::pes::{Pes, Phase};
use crate::quad::{
    barycentric_weights, gauss_legendre_rule, lagrange_cardinals, lobatto_shapes_at, QuadratureRule,
};
use crate::ward::ward_project_hessian;

/// Quadrature nodes for the arc length inside one element.
const LENGTH_NODES: usize = 24;

/// Smallest order whose agreement with the order before it is accepted. Orders 1
/// and 2 give the same Hessians whenever the one in the middle of a panel is the
/// mean of the two at its ends, whatever lies between.
const FIRST_ACCEPTED_ORDER: usize = 4;

/// Newton steps to the place on the curve through the samples that is closest to a point.
const CLOSEST_STEPS: usize = 3;

/// Step of the fraction of a panel for the slope of that curve.
const SLOPE_STEP: f64 = 1e-4;

/// Largest distance between the geometry of a Hessian and its place on the path,
/// as a fraction of the mass-weighted length of the path. The Hessian changes over
/// it by about this fraction of its change along the whole path.
const SAME_PLACE: f64 = 1e-3;

/// Source of the surface Hessians along a path.
#[derive(Debug, Clone, Copy)]
pub enum Curvature<'a> {
    /// The surfaces themselves, in the phase they are in.
    Surface,
    /// The fit of learning surfaces, without a call to the true ones.
    Surrogate,
    /// True Hessians at a few points of each panel, interpolated along it. They
    /// have to be those of this path.
    Path(&'a OrbitCurvature),
}

/// Where the Hessians of one surface along a path come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum HessianSource {
    /// The surface itself, at every node.
    Surface,
    /// The fit of a surface that learns, at every node. No bar contains the
    /// error of its curvature.
    Surrogate,
    /// True Hessians at `order + 1` points of the panel, interpolated along it.
    Path { order: usize },
}

/// A point of a path and the surface it lies on.
#[derive(Debug, Clone)]
pub struct PathPoint {
    /// `0` for the reactant and `1` for the product.
    pub surface: usize,
    pub coordinates: Vec<f64>,
}

/// Cartesian gradient and row-major Hessian of one surface at one point.
#[derive(Debug, Clone)]
pub struct CurvatureSample {
    pub gradient: Vec<f64>,
    pub hessian: Vec<f64>,
}

/// Evaluates true Hessians at points of a path, in the order of the points.
pub type PathHessians<'a, R, P> =
    dyn FnMut(&mut DiabaticPair<R, P>, &[PathPoint]) -> Result<Vec<CurvatureSample>, SiError> + 'a;

/// True Hessians at the Chebyshev--Lobatto points of both panels, and the path
/// they belong to.
#[derive(Debug, Clone)]
pub struct OrbitCurvature {
    panels: [Vec<CurvatureSample>; 2],
    /// Geometries of the samples.
    points: [Vec<Vec<f64>>; 2],
    /// Masses and `beta hbar` of the path. A stationary path with the same
    /// geometries, masses and period has the same gradients along it.
    masses: Vec<f64>,
    period: f64,
    /// Whether the path is one of a free molecule.
    free: bool,
}

impl OrbitCurvature {
    /// These Hessians with one of the last refinement replaced by the value that those of
    /// half the order have there.
    fn with_predicted(&self, alpha: usize, t: usize) -> Result<Self, SiError> {
        let fractions = self.fractions();
        let coarse: Vec<f64> = fractions.iter().copied().step_by(2).collect();
        let cardinals = lagrange_cardinals(&coarse, &barycentric_weights(&coarse)?, fractions[t])?;
        let samples = &self.panels[alpha];
        let mut predicted = self.clone();
        predicted.panels[alpha][t].hessian = combination(
            samples.iter().step_by(2).map(|sample| &sample.hessian[..]),
            &cardinals,
            samples[t].hessian.len(),
        );
        Ok(predicted)
    }

    /// These Hessians with one of them [`raised_by_noise`].
    fn with_noise(&self, alpha: usize, t: usize) -> Result<Self, SiError> {
        let (sample, point) = (&self.panels[alpha][t], &self.points[alpha][t]);
        let raised = raised_by_noise(point, &sample.gradient, &sample.hessian, &self.masses)?;
        let mut noisy = self.clone();
        noisy.panels[alpha][t].hessian = raised;
        Ok(noisy)
    }

    /// Hessians between those of a panel, at its points `(element, xi)`.
    pub(super) fn interpolated(
        &self,
        mesh: &PanelMesh,
        z: &[f64],
        alpha: usize,
        nodes: &[(usize, f64)],
    ) -> Result<Vec<Vec<f64>>, SiError> {
        let shares = self.shares(mesh, z, alpha, nodes)?;
        Ok(shares
            .iter()
            .map(|shares| self.with_shares(alpha, shares))
            .collect())
    }

    /// The Hessian of a panel with these `shares` of its samples.
    pub(super) fn with_shares(&self, alpha: usize, shares: &[f64]) -> Vec<f64> {
        let samples = self.panels[alpha].iter().map(|sample| &sample.hessian[..]);
        combination(samples, shares, self.masses.len().pow(2))
    }

    /// Shares of the samples of a panel in the Hessian at its points `(element, xi)`.
    ///
    /// The interpolation is that of the place on the curve through the samples that is closest
    /// to the point. The length of the path is only the start of the search for it. Where a cold
    /// path rests, a coarse element swings about the place of rest and noise in the forces
    /// moves it to and fro. All this adds to the length, and the Hessian of a wrong place would
    /// stay for most of the time.
    pub(super) fn shares(
        &self,
        mesh: &PanelMesh,
        z: &[f64],
        alpha: usize,
        nodes: &[(usize, f64)],
    ) -> Result<Vec<Vec<f64>>, SiError> {
        let (d, masses) = (self.masses.len(), &self.masses);
        let fractions = self.fractions();
        let weights = barycentric_weights(&fractions)?;
        let length = PanelLength::new(mesh, z, masses, self.free, alpha)?;
        let shares = |at: f64| lagrange_cardinals(&fractions, &weights, at);
        let curve =
            |shares: &[f64]| combination(self.points[alpha].iter().map(|x| &x[..]), shares, d);
        let product = |a: &[f64], b: &[f64]| -> f64 {
            masses
                .iter()
                .zip(a.iter().zip(b))
                .map(|(m, (a, b))| m * a * b)
                .sum()
        };
        let points = path_points(mesh, z, alpha, nodes)?;
        let mut found = Vec::with_capacity(nodes.len());
        for (&(element, xi), x) in nodes.iter().zip(points.chunks_exact(d)) {
            let mut at = length.fraction(element, xi)?;
            for _ in 0..CLOSEST_STEPS {
                let [before, after] = [at - SLOPE_STEP, at + SLOPE_STEP].map(&shares);
                let along: Vec<f64> = (curve(&before?).iter().zip(curve(&after?)))
                    .map(|(a, b)| (b - a) / (2.0 * SLOPE_STEP))
                    .collect();
                let mut away: Vec<f64> = x
                    .iter()
                    .zip(curve(&shares(at)?))
                    .map(|(x, c)| x - c)
                    .collect();
                if self.free {
                    away = internal_velocity(x, &away, masses)?;
                }
                let square = product(&along, &along);
                if square == 0.0 {
                    break;
                }
                at = (at + product(&along, &away) / square).clamp(0.0, 1.0);
            }
            found.push(shares(at)?);
        }
        Ok(found)
    }

    /// Noise in place of each Hessian, as `noise` draws it on the reactant, `0`, or the product.
    pub(super) fn only_noise(&self, noise: &mut dyn FnMut(usize) -> Vec<f64>) -> Self {
        let mut drawn = self.clone();
        for (alpha, panel) in drawn.panels.iter_mut().enumerate() {
            for sample in panel {
                sample.hessian = noise(alpha);
            }
        }
        drawn
    }

    /// What the interpolation and the noise of these Hessians change in `log_rate`, the
    /// value of `rate` for them.
    ///
    /// Each is the root of the sum of the squares of what single Hessians change: those of
    /// the last refinement when they are replaced by the interpolation without them, and all
    /// of them when they are changed by their own noise. The sum of the former is the change
    /// of `ln k` in the refinement. Changes of both signs cancel in it, so it can be small
    /// by chance. Both are infinite when a changed path is refused.
    fn errors(
        &self,
        log_rate: f64,
        free: bool,
        rate: &mut dyn FnMut(&Self) -> Result<f64, SiError>,
    ) -> Result<[f64; 2], SiError> {
        let mut effect = |changed: Self| match rate(&changed) {
            Ok(other) => Ok(log_rate - other),
            Err(SiError::Golden(_)) => Ok(f64::INFINITY),
            Err(error) => Err(error),
        };
        let (mut spread, mut noise) = (Vec::new(), Vec::new());
        for alpha in 0..2 {
            for t in 0..=self.order() {
                if t % 2 == 1 {
                    spread.push(effect(self.with_predicted(alpha, t)?)?);
                }
                if free {
                    noise.push(effect(self.with_noise(alpha, t)?)?);
                }
            }
        }
        Ok([blue_norm2(&spread), blue_norm2(&noise)])
    }

    /// Polynomial degree of the interpolation on each panel.
    pub fn order(&self) -> usize {
        self.panels[0].len() - 1
    }

    /// Number of Hessians behind it.
    pub fn hessians(&self) -> usize {
        self.panels[0].len() + self.panels[1].len()
    }

    /// Fractions of the length of a panel where its samples are.
    pub(super) fn fractions(&self) -> Vec<f64> {
        chebyshev_fractions(self.order())
    }

    /// Samples of one panel from the hop to the turning point.
    pub fn panel(&self, alpha: usize) -> &[CurvatureSample] {
        &self.panels[alpha]
    }

    /// Refuse Hessians of a path with another number of coordinates than `d`.
    pub(super) fn require_dimension(&self, d: usize) -> Result<(), SiError> {
        let found = self.masses.len();
        if found == d {
            return Ok(());
        }
        Err(SiError::value(format!(
            "the Hessians along the path have {found} coordinates and the pair has {d}"
        )))
    }

    /// Refuse Hessians that were not calculated on the path `z`.
    pub(super) fn require_path(
        &self,
        mesh: &PanelMesh,
        z: &[f64],
        masses: &[f64],
        period: f64,
    ) -> Result<(), SiError> {
        self.require_dimension(mesh.layout.dim)?;
        if self.masses != masses || self.period != period {
            return Err(SiError::value(
                "the Hessians belong to a path with other masses or another period",
            ));
        }
        let fractions = chebyshev_fractions(self.order());
        let (mut total, mut away) = (0.0, 0.0_f64);
        for (alpha, stored) in self.points.iter().enumerate() {
            let length = PanelLength::new(mesh, z, masses, self.free, alpha)?;
            total += length.total();
            let places = length.points(&fractions)?;
            for (place, point) in places.chunks_exact(mesh.layout.dim).zip(stored) {
                let step: Vec<f64> = place.iter().zip(point).map(|(a, b)| a - b).collect();
                away = away.max(weighted_square(masses, &step).sqrt());
            }
        }
        if away <= SAME_PLACE * total {
            return Ok(());
        }
        Err(SiError::value(format!(
            "the Hessians belong to another path: a geometry is {away:.3e} away from its place, and \
             the path has the length {total:.3e} in mass-weighted coordinates"
        )))
    }
}

/// Refinement of the interpolated Hessian in [`lobatto_golden_rule_path_rate`].
#[derive(Debug, Clone, Copy)]
pub struct PathCurvatureOptions {
    /// Largest order, a power of two and at least four. Order `m` uses
    /// `2 (m + 1)` Hessians. No order below four counts as converged.
    pub max_order: usize,
    /// Accepted error of `ln k` from the interpolation. A larger one is accepted when the
    /// noise of the Hessians of a free molecule has more effect.
    pub tolerance: f64,
    /// Accepted [`CurvatureLevel::gradient_gap`] as a fraction of the largest
    /// component of the gradient along the path.
    ///
    /// The default of 0.01 comes from density-functional calculations (B3LYP) of
    /// a molecule with 13 atoms on paths with elements of degree 4. The gap was
    /// 7e-5 to 2e-4 of the largest component at 300 K. It grows with the length
    /// of the elements in imaginary time, because the gradient of the path is
    /// interpolated between its quadrature nodes, and reached 3.6e-3 at 50 K. The
    /// default leaves a factor of almost three.
    pub gradient_tolerance: f64,
}

impl Default for PathCurvatureOptions {
    fn default() -> Self {
        Self {
            max_order: 8,
            tolerance: 0.01,
            gradient_tolerance: 0.01,
        }
    }
}

/// One order of the interpolated Hessian.
#[derive(Debug, Clone, PartialEq)]
pub struct CurvatureLevel {
    pub order: usize,
    pub hessians: usize,
    /// `None` when this order has no stable path, and for the last order of a
    /// [`PathCurvatureRefusal::GradientGap`].
    pub log_rate: Option<f64>,
    /// Largest difference between a component of the gradient at the new points
    /// of this order and the gradient of the path there. A jump to another
    /// electronic state shows up here.
    pub gradient_gap: f64,
}

/// Rate with interpolated true Hessians and its refinement.
#[derive(Debug, Clone)]
pub struct PathCurvatureRate {
    pub rate: LobattoGoldenRate,
    /// All orders. The last one is accepted.
    pub levels: Vec<CurvatureLevel>,
    /// Hessians of the last order.
    pub curvature: OrbitCurvature,
}

/// Chebyshev--Lobatto points on `[0, 1]`.
fn chebyshev_fractions(order: usize) -> Vec<f64> {
    (0..=order)
        .map(|t| {
            rgsafemath_core::sin_certified(std::f64::consts::FRAC_PI_2 * (t as f64 / order as f64))
                .powi(2)
        })
        .collect()
}

/// Mass-weighted arc length of one panel from the hop.
///
/// A free molecule does not move or turn on its path. Where the forces have noise, the path
/// has a little of both, because no force holds it against them. A cold path rests near its
/// turning points for most of its time, and these motions would be nearly all of its length
/// there. They are left out, or every Hessian there would come from a place before the turning
/// point.
pub(super) struct PanelLength<'a> {
    mesh: &'a PanelMesh,
    z: &'a [f64],
    masses: &'a [f64],
    free: bool,
    alpha: usize,
    rule: QuadratureRule,
    /// Length at the start of every element, then the total.
    starts: Vec<f64>,
}

impl<'a> PanelLength<'a> {
    pub(super) fn new(
        mesh: &'a PanelMesh,
        z: &'a [f64],
        masses: &'a [f64],
        free: bool,
        alpha: usize,
    ) -> Result<Self, SiError> {
        let mut length = Self {
            mesh,
            z,
            masses,
            free,
            alpha,
            rule: gauss_legendre_rule(LENGTH_NODES)?,
            starts: vec![0.0],
        };
        let mut total = 0.0;
        for element in 0..mesh.layout.elements[alpha] {
            total += length.within(element, 1.0)?;
            length.starts.push(total);
        }
        Ok(length)
    }

    fn total(&self) -> f64 {
        self.starts[self.starts.len() - 1]
    }

    /// Length from the start of an element to its reference coordinate `xi`.
    fn within(&self, element: usize, xi: f64) -> Result<f64, SiError> {
        let half = 0.5 * (xi + 1.0);
        let mut sum = 0.0;
        for (node, weight) in self.rule.nodes.iter().zip(&self.rule.weights) {
            let shape = lobatto_shapes_at(self.mesh.element.degree, half * (node + 1.0) - 1.0)?;
            let at = |coefficients: &[f64]| {
                (self.mesh).combine(self.z, self.alpha, element, coefficients)
            };
            let mut velocity = at(&shape.derivatives);
            if self.free {
                velocity = internal_velocity(&at(&shape.values), &velocity, self.masses)?;
            }
            sum += weight * weighted_square(self.masses, &velocity).sqrt();
        }
        Ok(half * sum)
    }

    pub(super) fn fraction(&self, element: usize, xi: f64) -> Result<f64, SiError> {
        if self.total() == 0.0 {
            return Ok(0.0);
        }
        Ok(((self.starts[element] + self.within(element, xi)?) / self.total()).min(1.0))
    }

    /// Element and reference coordinate at a fraction of the total length.
    fn locate(&self, fraction: f64) -> Result<(usize, f64), SiError> {
        let last = self.mesh.layout.elements[self.alpha] - 1;
        if fraction <= 0.0 || self.total() == 0.0 {
            return Ok((0, -1.0));
        }
        if fraction >= 1.0 {
            return Ok((last, 1.0));
        }
        let target = fraction * self.total();
        let element = (0..last)
            .find(|&e| self.starts[e + 1] >= target)
            .unwrap_or(last);
        let (mut low, mut high) = (-1.0, 1.0);
        for _ in 0..60 {
            let middle = 0.5 * (low + high);
            if self.starts[element] + self.within(element, middle)? < target {
                low = middle;
            } else {
                high = middle;
            }
        }
        Ok((element, 0.5 * (low + high)))
    }

    /// Coordinates at fractions of the total length, one row per point.
    fn points(&self, fractions: &[f64]) -> Result<Vec<f64>, SiError> {
        let nodes = self.locate_all(fractions)?;
        path_points(self.mesh, self.z, self.alpha, &nodes)
    }

    fn locate_all(&self, fractions: &[f64]) -> Result<Vec<(usize, f64)>, SiError> {
        fractions
            .iter()
            .map(|&fraction| self.locate(fraction))
            .collect()
    }
}

/// Gradient of the sampled path at other points `(element, xi)` of a panel.
fn path_gradients(
    mesh: &PanelMesh,
    samples: &OrbitSamples,
    alpha: usize,
    nodes: &[(usize, f64)],
) -> Result<Vec<Vec<f64>>, SiError> {
    let d = mesh.layout.dim;
    let quadrature = &mesh.element.nodes;
    let weights = barycentric_weights(quadrature)?;
    nodes
        .iter()
        .map(|&(element, xi)| {
            let rows = samples[alpha].gradient[element * quadrature.len() * d..].chunks_exact(d);
            let cardinals = lagrange_cardinals(quadrature, &weights, xi)?;
            Ok(combination(rows, &cardinals, d))
        })
        .collect()
}

/// Coordinates at points `(element, xi)` of a panel, one row per point.
pub(super) fn path_points(
    mesh: &PanelMesh,
    z: &[f64],
    alpha: usize,
    nodes: &[(usize, f64)],
) -> Result<Vec<f64>, SiError> {
    let mut points = Vec::with_capacity(nodes.len() * mesh.layout.dim);
    for &(element, xi) in nodes {
        let shape = lobatto_shapes_at(mesh.element.degree, xi)?;
        points.extend(mesh.combine(z, alpha, element, &shape.values));
    }
    Ok(points)
}

/// Answer of a surface in [`Phase::Surrogate`], which is left in [`Phase::Saddle`].
fn on_the_fit<T>(pes: &mut dyn Pes, ask: impl FnOnce(&mut dyn Pes) -> T) -> T {
    pes.set_phase(Phase::Surrogate);
    let answer = ask(pes);
    pes.set_phase(Phase::Saddle);
    answer
}

/// Sources of the Hessians that `curvature` stands for on the two surfaces. A
/// surface that does not learn answers itself in every phase.
pub(super) fn hessian_sources<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    curvature: Curvature<'_>,
) -> [HessianSource; 2] {
    [0, 1].map(|alpha| {
        let pes = surface(pair, alpha);
        let fitted = match curvature {
            Curvature::Surface => pes.curvature_without_surface_calls(),
            Curvature::Surrogate => on_the_fit(pes, |pes| pes.curvature_without_surface_calls()),
            Curvature::Path(sampled) => {
                return HessianSource::Path {
                    order: sampled.order(),
                }
            }
        };
        if fitted {
            HessianSource::Surrogate
        } else {
            HessianSource::Surface
        }
    })
}

/// Cartesian Hessians at points `(element, xi)` of one panel.
///
/// `complete` replaces the rigid rows and columns by the exact ones of a free
/// molecule, [`ward_project_hessian`], with the gradient of the same surface.
#[allow(clippy::too_many_arguments)]
pub(super) fn nodal_hessians<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    mesh: &PanelMesh,
    z: &[f64],
    samples: &OrbitSamples,
    alpha: usize,
    nodes: &[(usize, f64)],
    curvature: Curvature<'_>,
    complete: bool,
    calls: &mut SurfaceCalls,
) -> Result<Vec<Vec<f64>>, SiError> {
    let d = mesh.layout.dim;
    let points = path_points(mesh, z, alpha, nodes)?;
    let (gradients, mut hessians) = match curvature {
        Curvature::Surface => {
            let (_, gradient, hessians) =
                surface_hessians(surface(pair, alpha), &points, d, calls)?;
            (
                gradient.chunks_exact(d).map(<[f64]>::to_vec).collect(),
                hessians,
            )
        }
        Curvature::Surrogate => {
            let (_, _, hessians) = on_the_fit(surface(pair, alpha), |pes| {
                surface_hessians(pes, &points, d, calls)
            })?;
            (path_gradients(mesh, samples, alpha, nodes)?, hessians)
        }
        Curvature::Path(sampled) => {
            let hessians = sampled.interpolated(mesh, z, alpha, nodes)?;
            (path_gradients(mesh, samples, alpha, nodes)?, hessians)
        }
    };
    if complete {
        for ((point, gradient), hessian) in
            points.chunks_exact(d).zip(&gradients).zip(&mut hessians)
        {
            *hessian = ward_project_hessian(point, gradient, &pair.masses, hessian)?;
        }
    }
    Ok(hessians)
}

/// [`nodal_hessians`] at the quadrature nodes of both panels.
pub(super) fn orbit_hessians<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    mesh: &PanelMesh,
    z: &[f64],
    samples: &OrbitSamples,
    curvature: Curvature<'_>,
    complete: bool,
    calls: &mut SurfaceCalls,
) -> Result<[Vec<Vec<f64>>; 2], SiError> {
    let points = [0, 1].map(|alpha| mesh.nodes(alpha).len());
    require_hessians(mesh.layout.dim, points.iter().sum())?;
    let mut panel = |alpha: usize| {
        let nodes = mesh.nodes(alpha);
        nodal_hessians(
            pair, mesh, z, samples, alpha, &nodes, curvature, complete, calls,
        )
    };
    Ok([panel(0)?, panel(1)?])
}

/// Entries of one panel in the order of its points. The new ones of a doubled
/// order lie between the `kept` ones.
fn interleave<T>(order: usize, kept: Vec<T>, new: &mut impl Iterator<Item = T>) -> Vec<T> {
    let doubled = !kept.is_empty();
    let mut kept = kept.into_iter();
    (0..=order)
        .filter_map(|t| {
            if doubled && t % 2 == 0 {
                kept.next()
            } else {
                new.next()
            }
        })
        .collect()
}

/// True Hessians of order `order` along the path `z`. Those of `coarse`, at half
/// the order, are kept.
pub(super) fn sample_path_curvature<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    mesh: &PanelMesh,
    z: &[f64],
    samples: &OrbitSamples,
    free: bool,
    order: usize,
    coarse: Option<OrbitCurvature>,
    hessians: &mut PathHessians<'_, R, P>,
) -> Result<(OrbitCurvature, f64), SiError> {
    let d = mesh.layout.dim;
    let fractions = chebyshev_fractions(order);
    let stride = if coarse.is_some() { 2 } else { 1 };
    let new: Vec<f64> = fractions
        .iter()
        .copied()
        .skip(stride - 1)
        .step_by(stride)
        .collect();
    let mut points = Vec::with_capacity(2 * new.len());
    let mut expected = Vec::with_capacity(2 * new.len());
    for alpha in 0..2 {
        let nodes = PanelLength::new(mesh, z, &pair.masses, free, alpha)?.locate_all(&new)?;
        points.extend(
            path_points(mesh, z, alpha, &nodes)?
                .chunks_exact(d)
                .map(|point| PathPoint {
                    surface: alpha,
                    coordinates: point.to_vec(),
                }),
        );
        expected.extend(path_gradients(mesh, samples, alpha, &nodes)?);
    }
    // `hessians` may ask the surfaces of the pair.
    set_phase(pair, Phase::Saddle);
    let sampled = hessians(pair, &points)?;
    let valid = sampled.len() == points.len()
        && sampled.iter().all(|sample| {
            sample.gradient.len() == d
                && sample.hessian.len() == d * d
                && sample
                    .gradient
                    .iter()
                    .chain(&sample.hessian)
                    .all(|value| value.is_finite())
        });
    if !valid {
        return Err(SiError::runtime(
            "a path Hessian is missing, has the wrong size, or is not finite",
        ));
    }
    let gap = sampled
        .iter()
        .zip(&expected)
        .flat_map(|(sample, gradient)| sample.gradient.iter().zip(gradient))
        .fold(0.0_f64, |gap, (a, b)| gap.max((a - b).abs()));
    let mut sampled = sampled.into_iter();
    let mut geometries = points.into_iter().map(|point| point.coordinates);
    let (panels, points) =
        coarse.map_or_else(Default::default, |coarse| (coarse.panels, coarse.points));
    let curvature = OrbitCurvature {
        panels: panels.map(|kept| interleave(order, kept, &mut sampled)),
        points: points.map(|kept| interleave(order, kept, &mut geometries)),
        masses: pair.masses.clone(),
        period: pair.period,
        free,
    };
    Ok((curvature, gap))
}

/// Rate of a converged path from true Hessians at a few of its points.
///
/// `hessians` evaluates the two surfaces at the requested points, with the
/// surfaces of `pair` in [`Phase::Saddle`]. The order starts at one, with the hop
/// and the turning point of each panel, and doubles until it is at least four and
/// the error of the interpolation is at most `refinement.tolerance`, or below the effect
/// of the noise of the Hessians. The surfaces of `pair` are
/// asked for the ends of the path and once for the reactant minimum, before the
/// first Hessian along the path, but not for one of its Hessians.
///
/// Refused with [`PathCurvatureRefusal::NotConverged`] when `refinement.max_order`
/// is reached first, and with [`PathCurvatureRefusal::GradientGap`] as soon as a
/// gradient from `hessians` does not belong to the path. Both carry the orders
/// that were tried. A path of another pair, one that is unstable at the largest
/// order, and one with elements that are too coarse are refused as in
/// [`lobatto_golden_rule_prefactor`](super::lobatto_golden_rule_prefactor).
pub fn lobatto_golden_rule_path_rate<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    orbit: &LobattoGoldenOrbit,
    seed: &LobattoGoldenSeed,
    options: &LobattoGoldenOptions,
    refinement: &PathCurvatureOptions,
    hessians: &mut PathHessians<'_, R, P>,
) -> Result<PathCurvatureRate, SiError> {
    let valid = refinement.max_order.is_power_of_two()
        && refinement.max_order >= FIRST_ACCEPTED_ORDER
        && positive(refinement.tolerance)
        && positive(refinement.gradient_tolerance);
    if !valid {
        return Err(SiError::value(format!(
            "the largest order of the path curvature is a power of two from {FIRST_ACCEPTED_ORDER} on, \
             and its tolerances are positive"
        )));
    }
    options.validate()?;
    set_phase(pair, Phase::Saddle);
    let mut calls = orbit.calls;
    orbit.require_pair(pair, options.free_cartesian, &mut calls)?;
    let reactant = reactant_factor(pair, seed, options, &mut calls)?;
    let largest = orbit.steepest();
    let mut levels: Vec<CurvatureLevel> = Vec::new();
    let mut coarse = None;
    let mut order = 1;
    loop {
        let (curvature, gradient_gap) = sample_path_curvature(
            pair,
            &orbit.mesh,
            &orbit.dofs,
            &orbit.samples,
            options.free_cartesian,
            order,
            coarse.take(),
            hessians,
        )?;
        let mut level = CurvatureLevel {
            order,
            hessians: curvature.hessians(),
            log_rate: None,
            gradient_gap,
        };
        if gradient_gap > refinement.gradient_tolerance * largest {
            levels.push(level);
            return Err(SiError::path_curvature(PathCurvatureRefusal::GradientGap {
                levels,
                largest,
                tolerance: refinement.gradient_tolerance,
            }));
        }
        let last = order >= refinement.max_order;
        let path = Curvature::Path(&curvature);
        let factor = match PathFactor::new(pair, orbit, options, path, &mut calls) {
            Ok(factor) => Some(factor),
            Err(SiError::Golden(
                GoldenRefusal::OrbitIndex { .. } | GoldenRefusal::NonMaximumCurvature { .. },
            )) if !last => None,
            Err(error) => return Err(error),
        };
        let mut spent = calls;
        spent.hessians += curvature.hessians();
        let rate = factor
            .as_ref()
            .map(|factor| factor.rate(pair, orbit, reactant, spent))
            .transpose()?;
        level.log_rate = rate.as_ref().map(|rate| rate.log_rate);
        let coarser = levels.last().and_then(|coarser| coarser.log_rate);
        levels.push(level);
        if let (Some(factor), Some(mut rate), Some(coarser)) = (factor, rate, coarser) {
            let mut without = |curvature: &OrbitCurvature| -> Result<f64, SiError> {
                let path = Curvature::Path(curvature);
                let factor = PathFactor::new(pair, orbit, options, path, &mut calls)?;
                Ok(factor.rate(pair, orbit, reactant, spent)?.log_rate)
            };
            let free = options.free_cartesian;
            if order >= FIRST_ACCEPTED_ORDER {
                let change = (rate.log_rate - coarser).abs();
                let [spread, noise] = curvature.errors(rate.log_rate, free, &mut without)?;
                let interpolation = change.max(spread);
                if interpolation <= refinement.tolerance.max(noise) && noise.is_finite() {
                    factor.estimate(pair, options, &mut rate)?;
                    rate.error.hessians = Some(blue_norm2(&[interpolation, noise, reactant.noise]));
                    return Ok(PathCurvatureRate {
                        rate,
                        levels,
                        curvature,
                    });
                }
            }
        }
        if last {
            return Err(SiError::path_curvature(
                PathCurvatureRefusal::NotConverged {
                    levels,
                    tolerance: refinement.tolerance,
                },
            ));
        }
        coarse = Some(curvature);
        order *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nonadiabatic_lobatto::mesh::equal_shares;

    #[test]
    fn arc_length_of_a_parabola() {
        // One element of degree 2 is the parabola (xi, xi^2).
        let mesh = PanelMesh::new(2, equal_shares([1, 1]), 2, 3).unwrap();
        let bubble = lobatto_shapes_at(2, 0.0).unwrap().values[2];
        let mut z = vec![0.0; mesh.layout.n_coord + 1];
        let offsets = mesh.layout.element_offsets(0, 0);
        for (offset, point) in offsets
            .iter()
            .zip([[-1.0, 1.0], [1.0, 1.0], [0.0, -1.0 / bubble]])
        {
            z[*offset..offset + 2].copy_from_slice(&point);
        }
        let masses = [1.0, 0.25];
        let length = PanelLength::new(&mesh, &z, &masses, false, 0).unwrap();
        // With these masses the length is the integral of sqrt(1 + xi^2).
        let exact = |xi: f64| 0.5 * (xi * (1.0 + xi * xi).sqrt() + xi.asinh());
        let total = exact(1.0) - exact(-1.0);
        assert!((length.total() - total).abs() < 1e-14 * total);
        for fraction in [0.0, 0.1, 0.5, 0.85, 1.0] {
            let (element, xi) = length.locate(fraction).unwrap();
            assert_eq!(element, 0);
            assert!(((exact(xi) - exact(-1.0)) / total - fraction).abs() < 1e-14);
            assert!((length.fraction(element, xi).unwrap() - fraction).abs() < 1e-14);
        }
    }

    /// The path goes from 0 to 1 in its first element and swings about 1 in the second one. The
    /// swing makes most of its length, and every point there has the Hessian of its own place.
    #[test]
    fn a_path_that_swings_at_rest_has_the_hessian_of_its_place() {
        let mesh = PanelMesh::new(1, equal_shares([2, 1]), 2, 3).unwrap();
        let bubble = lobatto_shapes_at(2, 0.0).unwrap().values[2];
        let swing = 0.8;
        let mut z = vec![0.0; mesh.layout.n_coord + 1];
        // The ends of an element and its middle.
        for (element, [start, end, middle]) in [[0.0, 1.0, 0.5], [1.0, 1.0, 1.0 - swing]]
            .into_iter()
            .enumerate()
        {
            let offsets = mesh.layout.element_offsets(0, element);
            let parts = [start, end, (middle - 0.5 * (start + end)) / bubble];
            offsets
                .iter()
                .zip(parts)
                .for_each(|(offset, part)| z[*offset] = part);
        }
        let sample = |place: &f64| CurvatureSample {
            gradient: vec![0.0],
            hessian: vec![2.0 + place * place],
        };
        let fractions = chebyshev_fractions(4);
        let points: Vec<Vec<f64>> = fractions.iter().map(|place| vec![*place]).collect();
        let panel: Vec<_> = fractions.iter().map(sample).collect();
        let curvature = OrbitCurvature {
            panels: [panel.clone(), panel],
            points: [points.clone(), points],
            masses: vec![1.0],
            period: 1.0,
            free: false,
        };
        let nodes = [(0, -0.5), (0, 0.3), (1, -0.9), (1, 0.0), (1, 0.7)];
        let found = curvature.interpolated(&mesh, &z, 0, &nodes).unwrap();
        let at = path_points(&mesh, &z, 0, &nodes).unwrap();
        for (x, hessian) in at.iter().zip(&found) {
            assert!((hessian[0] - 2.0 - x * x).abs() < 1e-9, "{x}: {hessian:?}");
        }
    }

    #[test]
    fn chebyshev_points_are_nested() {
        for order in [1, 2, 4, 8] {
            let (coarse, fine) = (chebyshev_fractions(order), chebyshev_fractions(2 * order));
            for (t, fraction) in coarse.iter().enumerate() {
                assert!((fraction - fine[2 * t]).abs() < 1e-15);
            }
        }
    }
}
