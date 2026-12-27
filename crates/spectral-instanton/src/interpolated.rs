//! The cold rate with its fluctuation Hessians interpolated along the orbit.
//!
//! The Morse index, the turning-point modes and the sector determinant of
//! [`cold_ln_kappa_with_options`](crate::cold_ln_kappa_with_options) ask the
//! surface for a Hessian-vector product at every time step and direction. The
//! Hessian depends on the time only through the place on the path, and it is
//! smooth in the mass-weighted length of the path. This route measures it at
//! nested Chebyshev–Lobatto points of that length, interpolates it with the
//! barycentric formula (Berrut and Trefethen, SIAM Review 46, 2004,
//! doi:10.1137/S0036144502417715).
//!
//! The change of `ln κ` at the last doubling of the points joins the bar, and
//! the points double until that bar meets the target. Two sets of points can
//! agree by chance. The change therefore counts at least as much as the part of
//! the Hessian that the points still miss, by the fall of its Chebyshev
//! coefficients and by what the part before it did to `ln κ`. The noise of an
//! engine does not fall, and it is taken out of that part. This is an estimate
//! and not a bound: a feature of the curvature that is narrower than the
//! spacing of the points is not seen.
//!
//! In a molecule that moves freely the gradient gives the Hessian along the
//! rigid motions, so a point takes six products fewer than coordinates.
//!
//! The orbit search is the one of the caller's [`ColdCurvature`]. Its surface
//! answers are kept and replayed when the determinant is formed again on more
//! points, so the search is paid once.

use std::cell::RefCell;
use std::f64::consts::PI;
use std::hash::{DefaultHasher, Hash, Hasher};

use rgsafemath_core::{blue_norm2, dot2, Neumaier};
use serde::{Deserialize, Serialize};

use crate::bound::publish_cold_split;
use crate::chirp::ChirpMap;
use crate::cold::{
    orbit_rate, ColdCurvature, ColdFluctuation, ColdOptions, ColdRate, ColdSystem, CountedPes,
};
use crate::counter::CallCounter;
use crate::dct::cc_project;
use crate::error::SiError;
use crate::node_hessians::{measured_at, rigid_motions_are_free, NodeHessians};
use crate::orbit_hessians::{self, LastOrbit};
use crate::pes::{DirectionalProduct, Pes, PesDeriv, Phase};
use crate::quad::{barycentric_weights, lagrange_cardinals};
use crate::rigid::RigidSymmetry;

/// Nested point counts. The even points of a level are the level before. The
/// third level is the first that can end the doubling, because the check of a
/// level reads the change of `ln κ` at the one before.
const LEVELS: [usize; 7] = [5, 9, 17, 33, 65, 129, 257];

/// The part of the Hessian that the points miss counts this many times, because
/// its size is extrapolated.
const MISSING_MARGIN: f64 = 3.0;

/// A refusal on fewer points may come from the interpolation. From this level
/// on it is returned when the level before refused as well.
const TRUSTED_REFUSAL: usize = 65;

/// Samples of the path that measure its length.
const LENGTH_SAMPLES: usize = 20_000;

/// Cells of equal length that locate a geometry on the path.
const PATH_CELLS: usize = 4_000;

/// Largest distance from the path, in cells, where a search from the last place
/// ends. A geometry of the orbit is closer unless the path bends within ten
/// cells, and then every cell is looked at.
const NEXT_TO_PATH: f64 = 0.05;

/// How the cold rate gets the Hessians of its fluctuation determinant.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum DeterminantRoute {
    /// The surface answers every Hessian-vector product.
    #[default]
    Direct,
    /// [`cold_ln_kappa_interpolated`].
    Interpolated,
}

/// The rate of [`cold_ln_kappa_interpolated`].
#[derive(Clone, Debug)]
pub struct InterpolatedRate {
    /// `det_bar` and `bar` contain [`Self::change`]. `det_hvps` counts the
    /// products that the surface answered after the orbit was found. A
    /// [`Pes::whole_hessian`] is not among them. `forces` has the gradients of
    /// the search and those of the points.
    pub rate: ColdRate,
    /// Points on the path where the Hessian was measured.
    pub nodes: usize,
    /// `|Δ ln κ|` between the last two sets of points, or the estimate of what
    /// the last one still misses if that is larger.
    pub change: f64,
}

/// [`cold_ln_kappa_with_options`](crate::cold_ln_kappa_with_options) with the
/// Hessians of the determinant interpolated along the orbit.
///
/// The surface has to give the same answer to the same question, because the
/// answers of the orbit search are used again. The strict route, the Jacobi
/// flow, carried curvature and the Dirichlet-to-Neumann determinant are
/// refused: they need the surface's own curvature or were not tested here. The
/// route is refused with [`SiError::Coarse`] when the bar with the last change
/// of `ln κ` is still above the target at 257 points.
pub fn cold_ln_kappa_interpolated<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    options: ColdOptions<'_>,
) -> Result<InterpolatedRate, SiError> {
    interpolated_with_orbit(pes, system, beta, options, |_, _, _| Ok(()))
}

/// [`cold_ln_kappa_interpolated`] that hands out the orbit before each
/// determinant, so also when its Morse index is refused.
pub(crate) fn interpolated_with_orbit<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    mut options: ColdOptions<'_>,
    mut observe: impl FnMut(&[f64], usize, ChirpMap) -> Result<(), SiError>,
) -> Result<InterpolatedRate, SiError> {
    if options.certify.strict
        || options.certify.jacobi_flow
        || options.curvature == ColdCurvature::Carried
        || options.fluctuation != ColdFluctuation::Shooting
    {
        return Err(SiError::value(
            "the interpolated determinant needs the shooting route with surface curvature and \
             without strict certification or the Jacobi flow",
        ));
    }
    if !orbit_hessians::can_retry(&options) {
        return converged(pes, system, beta, &mut options, &mut observe);
    }
    let mut orbit = LastOrbit::default();
    let found = orbit_hessians::or_on_the_surface(pes, &mut options, |pes, options| {
        orbit.forget();
        converged(pes, system, beta, options, |coeff, k_count, map| {
            orbit.keep(coeff, k_count, map)
        })
    });
    let handed = orbit.hand_to(observe);
    let (mut found, abandoned) = found?;
    handed?;
    if abandoned.is_some() {
        found.rate.carried_fallback = abandoned;
    }
    Ok(found)
}

fn converged<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    options: &mut ColdOptions<'_>,
    mut observe: impl FnMut(&[f64], usize, ChirpMap) -> Result<(), SiError>,
) -> Result<InterpolatedRate, SiError> {
    let session = RefCell::new(Session::new(pes, system));
    // `ln κ` at the last points that gave a rate. A change since then spans more
    // than one doubling where points in between gave none.
    let mut previous: Option<f64> = None;
    // The change of `ln κ` for a unit of the part of the Hessian that the
    // points before added.
    let mut response: Option<f64> = None;
    let mut refusal: Option<SiError> = None;
    let mut above: Option<SiError> = None;
    let mut searched = options.curvature;
    let limit = options.ln_kappa_target;
    for (level, &nodes) in LEVELS.iter().enumerate() {
        above = None;
        session.borrow_mut().rewind();
        let mut pass = options.reborrow(level == 0);
        let attempt = orbit_rate(
            &mut Interpolating(&session),
            system,
            beta,
            &mut pass,
            |coeff, k_count, map| {
                observe(coeff, k_count, map)?;
                session.borrow_mut().measure(coeff, k_count, map, nodes)
            },
        );
        searched = pass.curvature;
        match attempt {
            Ok(mut rate) => {
                let session = session.borrow();
                let change = previous.map(|before| (rate.log_kappa - before).abs());
                let missed = response.map(|response| response * session.fit.missing);
                previous = Some(rate.log_kappa);
                response = change.map(|change| change / session.fit.added);
                refusal = None;
                if let (Some(change), Some(missed)) = (change, missed) {
                    // Where the points before added nothing and these miss
                    // nothing, the product is no number and `max` takes the change.
                    let change = change.max(MISSING_MARGIN * missed);
                    rate.forces += session.asked.gradient;
                    match settled(rate, nodes, change, session.asked.hessian, limit) {
                        Ok(found) => return Ok(found),
                        Err(error) => above = Some(error),
                    }
                }
            }
            Err(error) => {
                let final_refusal = {
                    let session = session.borrow();
                    session.path.is_none() || session.surface_refused
                } || (nodes >= TRUSTED_REFUSAL && refusal.is_some());
                if final_refusal {
                    options.curvature = searched;
                    return Err(error);
                }
                refusal = Some(error);
            }
        }
    }
    options.curvature = searched;
    Err(refusal.or(above).unwrap_or_else(|| {
        SiError::coarse(
            "fewer than three sets of points on the orbit gave a rate, so the error of the \
             interpolation is not known; use the direct determinant",
        )
    }))
}

fn settled(
    mut rate: ColdRate,
    nodes: usize,
    change: f64,
    products: u64,
    limit: f64,
) -> Result<InterpolatedRate, SiError> {
    let split = publish_cold_split(
        rate.det_bar + change,
        rate.orbit_bar,
        rate.roundoff_bar,
        rate.symmetry_bar,
    );
    if !split.total.is_finite() || split.total > limit {
        return Err(SiError::coarse(format!(
            "the Hessians between {nodes} points of the orbit leave an error of about \
             {change:.3e} in ln kappa, and the bar {:.6e} with it exceeds {limit:.6e}; use the \
             direct determinant",
            split.total
        )));
    }
    rate.bar = split.total;
    rate.det_bar = split.det_bar;
    rate.orbit_bar = split.orbit_bar;
    rate.roundoff_bar = split.roundoff_bar;
    rate.symmetry_bar = split.symmetry_bar;
    rate.det_hvps = products;
    rate.hvps = rate.saddle_hvps + rate.orbit_hvps + products;
    rate.index_products = 0;
    Ok(InterpolatedRate {
        rate,
        nodes,
        change,
    })
}

/// The length of the polygon through `positions` up to each of them.
pub(crate) fn lengths_along(positions: impl IntoIterator<Item = Vec<f64>>) -> Vec<f64> {
    let mut length = Neumaier::new();
    let mut lengths = Vec::new();
    let mut last: Option<Vec<f64>> = None;
    for next in positions {
        if let Some(last) = &last {
            let step: Vec<f64> = next.iter().zip(last).map(|(a, b)| a - b).collect();
            length.add(blue_norm2(&step));
        }
        lengths.push(length.total());
        last = Some(next);
    }
    lengths
}

/// `count` Chebyshev–Lobatto points from 1 to -1.
pub(crate) fn chebyshev_lobatto(count: usize) -> Vec<f64> {
    (0..count)
        .map(|j| (PI * j as f64 / (count - 1) as f64).cos())
        .collect()
}

/// Equal cells of mass-weighted length along the orbit from one turning point
/// to the other.
struct Path {
    roots: Vec<f64>,
    /// Mass-weighted positions of the cell ends, `(cells + 1) × d`.
    ends: Vec<f64>,
    cell: f64,
}

impl Path {
    fn new(
        roots: &[f64],
        coeff: &[f64],
        k_count: usize,
        map: ChirpMap,
        samples: usize,
        cells: usize,
    ) -> Result<Self, SiError> {
        let d = roots.len();
        let position = |phi: f64| -> Vec<f64> {
            let mut out = vec![0.0; d];
            for k in 0..k_count {
                let sample = map.basis(k, phi, 0);
                for a in 0..d {
                    out[a] += coeff[k * d + a] * sample;
                }
            }
            out.iter().zip(roots).map(|(x, root)| x * root).collect()
        };
        let phase = |sample: f64| PI * sample / samples as f64;
        let lengths = lengths_along((0..=samples).map(|sample| position(phase(sample as f64))));
        let total = lengths[samples];
        if !(total.is_finite() && total > 0.0) {
            return Err(SiError::runtime(
                "the orbit has no finite positive length to interpolate along",
            ));
        }
        let mut ends = Vec::with_capacity((cells + 1) * d);
        let mut below = 0;
        for end in 0..=cells {
            let target = total * end as f64 / cells as f64;
            while below + 2 < lengths.len() && lengths[below + 1] < target {
                below += 1;
            }
            let step = lengths[below + 1] - lengths[below];
            let part = if step > 0.0 {
                ((target - lengths[below]) / step).clamp(0.0, 1.0)
            } else {
                0.0
            };
            ends.extend(position(phase(below as f64 + part)));
        }
        Ok(Self {
            roots: roots.to_vec(),
            ends,
            cell: total / cells as f64,
        })
    }

    fn cells(&self) -> usize {
        self.ends.len() / self.roots.len() - 1
    }

    fn end(&self, index: usize) -> &[f64] {
        let d = self.roots.len();
        &self.ends[index * d..(index + 1) * d]
    }

    /// The geometry at `u`, which runs over the length of the path as `[-1, 1]`.
    fn position(&self, u: f64) -> Vec<f64> {
        let cells = self.cells();
        let along = (0.5 * (u + 1.0) * cells as f64).clamp(0.0, cells as f64);
        let cell = (along as usize).min(cells - 1);
        let part = along - cell as f64;
        self.end(cell)
            .iter()
            .zip(self.end(cell + 1))
            .zip(&self.roots)
            .map(|((a, b), root)| (a + part * (b - a)) / root)
            .collect()
    }

    /// The inverse of [`Self::position`], and the cell end next to `x`. `None`
    /// for a geometry farther from the path than one cell. The search starts at
    /// the end `near`: a determinant goes along the path.
    fn locate(&self, x: &[f64], near: usize) -> Option<(f64, usize)> {
        let point: Vec<f64> = x
            .iter()
            .zip(&self.roots)
            .map(|(x, root)| x * root)
            .collect();
        let gap = |index: usize| -> f64 {
            self.end(index)
                .iter()
                .zip(&point)
                .map(|(end, at)| (at - end) * (at - end))
                .sum()
        };
        let cells = self.cells();
        // The place next to an end, if the path is at most `off` cells away there.
        let place_at = |(nearest, squared): (usize, f64), off: f64| -> Option<(f64, usize)> {
            let (low, high) = (nearest.saturating_sub(1), (nearest + 1).min(cells));
            let (mut along, mut chord) = (0.0, 0.0);
            for ((at, end), (a, b)) in point
                .iter()
                .zip(self.end(nearest))
                .zip(self.end(low).iter().zip(self.end(high)))
            {
                along += (at - end) * (b - a);
                chord += (b - a) * (b - a);
            }
            let across = squared - along * along / chord;
            let square = self.cell * self.cell;
            let place = nearest as f64 + (high - low) as f64 * along / chord;
            (across <= off * off * square && squared <= 4.0 * square)
                .then(|| ((2.0 * place / cells as f64 - 1.0).clamp(-1.0, 1.0), nearest))
        };
        let mut nearest = near.min(cells);
        let mut squared = gap(nearest);
        let ahead = |from: usize| (from < cells).then(|| gap(from + 1));
        while let Some(next) = ahead(nearest).filter(|next| *next < squared) {
            (nearest, squared) = (nearest + 1, next);
        }
        let behind = |from: usize| (from > 0).then(|| gap(from - 1));
        while let Some(next) = behind(nearest).filter(|next| *next <= squared) {
            (nearest, squared) = (nearest - 1, next);
        }
        place_at((nearest, squared), NEXT_TO_PATH).or_else(|| {
            let ends = (0..=cells).map(|index| (index, gap(index)));
            place_at(ends.min_by(|a, b| a.1.total_cmp(&b.1))?, 1.0)
        })
    }
}

/// Hessians measured at points of `[-1, 1]`, interpolated between them with the
/// barycentric formula.
#[derive(Default)]
pub(crate) struct HessianTable {
    nodes: Vec<f64>,
    weights: Vec<f64>,
    /// The values of one matrix entry at all nodes side by side.
    entries: Vec<f64>,
}

impl HessianTable {
    pub(crate) fn new(nodes: Vec<f64>, measured: &[&[f64]]) -> Result<Self, SiError> {
        let size = measured.first().map_or(0, |hessian| hessian.len());
        if nodes.len() != measured.len() || measured.iter().any(|h| h.len() != size) {
            return Err(SiError::value(
                "the interpolated Hessians do not match their points",
            ));
        }
        Ok(Self {
            weights: barycentric_weights(&nodes)?,
            nodes,
            entries: (0..size)
                .flat_map(|entry| measured.iter().map(move |hessian| hessian[entry]))
                .collect(),
        })
    }

    pub(crate) fn at(&self, place: f64) -> Result<Vec<f64>, SiError> {
        let cardinals = lagrange_cardinals(&self.nodes, &self.weights, place)?;
        Ok(self
            .entries
            .chunks_exact(cardinals.len())
            .map(|entry| dot2(entry, &cardinals))
            .collect())
    }
}

/// Cartesian Hessians at Chebyshev–Lobatto points of the path length.
#[derive(Default)]
struct HessianFit {
    /// One symmetric `d × d` Hessian for each point.
    measured: Vec<Vec<f64>>,
    table: HessianTable,
    /// See [`added_and_missing`]. `missing` is without the noise of the products.
    added: f64,
    missing: f64,
    /// See [`HessianFit::noise_of_products`]. `None` until the first points are
    /// measured.
    noise: Option<f64>,
    /// The geometry whose Hessian is in `hessian`, and the cell end next to it.
    at: Vec<f64>,
    near: usize,
    hessian: Vec<f64>,
    /// Whether the gradient gives the Hessian along the rigid motions. `None`
    /// in a molecule until its first point is measured.
    free: Option<bool>,
}

impl HessianFit {
    fn new(molecule: bool) -> Self {
        Self {
            free: if molecule { None } else { Some(false) },
            ..Self::default()
        }
    }

    /// The Hessian at each of `points`, see [`measured_at`]. The first point of a
    /// molecule shows whether its rigid motions are free. Where they are not, it
    /// is measured again with a product along every coordinate.
    fn measure<P: Pes>(
        &mut self,
        surface: &mut P,
        roots: &[f64],
        points: &[Vec<f64>],
        asked: &mut CallCounter,
    ) -> Result<Vec<Vec<f64>>, SiError> {
        let mut hessians = Vec::with_capacity(points.len());
        if self.free.is_none() {
            let first = measured_at(surface, &points[..1], true, asked)?;
            let free = !first.whole && {
                let masses: Vec<f64> = roots.iter().map(|root| root * root).collect();
                let entries = weighted(&first.hessians[0], roots);
                let stiffest = entries.fold(0.0_f64, |most, h| most.max(h.abs()));
                let mut counted = CountedPes::new(surface);
                let (x, gradient) = (&points[0], &first.gradients);
                let free = rigid_motions_are_free(&mut counted, &masses, x, gradient, stiffest)?;
                asked.hessian += counted.counter.hessian;
                free
            };
            if first.whole || free {
                hessians = first.hessians;
            }
            self.free = Some(free);
        }
        let left = &points[hessians.len()..];
        hessians.extend(measured_at(surface, left, self.free == Some(true), asked)?.hessians);
        Ok(hessians)
    }

    fn refine<P: Pes>(
        &mut self,
        surface: &mut P,
        path: &Path,
        count: usize,
        asked: &mut CallCounter,
    ) -> Result<(), SiError> {
        let nodes = chebyshev_lobatto(count);
        let nested = 2 * self.measured.len() == count + 1;
        let known = |j: usize| nested && j % 2 == 0;
        let fresh = nodes.iter().enumerate().filter(|(j, _)| !known(*j));
        let fresh: Vec<Vec<f64>> = fresh.map(|(_, &node)| path.position(node)).collect();
        let kept = std::mem::take(&mut self.measured);
        let fresh = self.measure(surface, &path.roots, &fresh, asked)?;
        let (mut kept, mut fresh) = (kept.into_iter(), fresh.into_iter());
        self.measured = (0..count)
            .filter_map(|j| if known(j) { kept.next() } else { fresh.next() })
            .collect();
        let noise = match self.noise {
            Some(noise) => noise,
            // An engine that makes whole Hessians is asked for no product.
            None if asked.hessian == 0 => 0.0,
            None => self.noise_of_products(surface, path, asked)?,
        };
        self.noise = Some(noise);
        let measured: Vec<&[f64]> = self.measured.iter().map(Vec::as_slice).collect();
        let (added, missing) = added_and_missing(&measured, &path.roots)?;
        self.added = added;
        // A quarter of the coefficients has `(count - 1) / 4` of them, and in
        // each one the noise is smaller by `√(2 / (count - 1))` than in a Hessian.
        self.missing = (missing - ((count - 1) as f64 / 8.0).sqrt() * noise).max(0.0);
        self.table = HessianTable::new(nodes, &measured)?;
        self.at.clear();
        Ok(())
    }

    /// The norm of the noise in a mass-weighted Hessian, by a product from other
    /// evaluations of the surface along one coordinate of the first point. That
    /// one has more noise than a measured one, so the result is rather too large.
    fn noise_of_products<P: Pes>(
        &self,
        surface: &mut P,
        path: &Path,
        asked: &mut CallCounter,
    ) -> Result<f64, SiError> {
        let mut axis = vec![0.0; path.roots.len()];
        axis[0] = 1.0;
        let Some(other) = surface.independent_product(&path.position(1.0), &axis)? else {
            return Ok(0.0);
        };
        asked.add_products(1);
        if other.len() != axis.len() {
            return Err(SiError::value("directional product length"));
        }
        let gaps = self.measured[0].iter().zip(&other).map(|(a, b)| a - b);
        let noise = blue_norm2(&gaps.collect::<Vec<_>>()) / (axis.len() as f64).sqrt();
        if !noise.is_finite() {
            return Err(SiError::runtime("a repeated product is not finite"));
        }
        Ok(path.roots.iter().map(|root| noise / (root * root)).sum())
    }

    /// `H(x) v`, or `None` for a geometry off the path.
    fn product(&mut self, path: &Path, x: &[f64], v: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        if self.at != x {
            let Some((place, near)) = path.locate(x, self.near) else {
                return Ok(None);
            };
            self.near = near;
            self.hessian = self.table.at(place)?;
            self.at = x.to_vec();
        }
        Ok(Some(
            self.hessian
                .chunks_exact(v.len())
                .map(|row| dot2(row, v))
                .collect(),
        ))
    }
}

/// The entries of `hessian` in mass-weighted coordinates.
fn weighted<'a>(hessian: &'a [f64], roots: &'a [f64]) -> impl Iterator<Item = f64> + 'a {
    let rows = hessian.chunks_exact(roots.len()).zip(roots);
    rows.flat_map(move |(row, a)| row.iter().zip(roots).map(move |(h, b)| h / (a * b)))
}

/// Sizes of two parts of the mass-weighted Hessian between the points, each a sum
/// of the norms of its Chebyshev coefficients: the part that half as many points
/// could not hold, and the part that these points still miss.
///
/// The second one goes on with the fall between the last two quarters of the
/// coefficients, and it is at most as large as the last quarter.
fn added_and_missing(measured: &[&[f64]], roots: &[f64]) -> Result<(f64, f64), SiError> {
    let (panels, d) = (measured.len() - 1, roots.len());
    let entries: Vec<f64> = measured
        .iter()
        .flat_map(|hessian| weighted(hessian, roots))
        .collect();
    // A period of 2 gives the projection the scale of Chebyshev coefficients.
    let coefficients = cc_project(&entries, panels, panels + 1, d * d, 2.0)?;
    let norms: Vec<f64> = coefficients.chunks_exact(d * d).map(blue_norm2).collect();
    let (upper, last) = (panels / 2 + 1, 3 * panels / 4 + 1);
    let near: f64 = norms[upper..last].iter().sum();
    let far: f64 = norms[last..].iter().sum();
    let missing = if 2.0 * far < near {
        far * far / (near - far)
    } else {
        far
    };
    Ok((near + far, missing))
}

/// One surface answer.
#[derive(Clone)]
enum Answer {
    Hessian(Result<Option<Vec<f64>>, SiError>),
    Values(Result<PesDeriv, SiError>),
    Product(Result<Vec<f64>, SiError>),
    Directional(Result<DirectionalProduct, SiError>),
}

/// The surface, its recorded answers and the Hessians along the orbit.
struct Session<'p, P> {
    surface: &'p mut P,
    roots: Vec<f64>,
    /// Every answer of a pass in its order, with the hash of its question.
    record: Vec<(u64, Answer)>,
    next: usize,
    /// Set by the first pass that converges an orbit.
    path: Option<Path>,
    fit: HessianFit,
    /// The orbit of this pass is found and its determinant is next.
    on_orbit: bool,
    /// Gradients and products since the orbit was found.
    asked: CallCounter,
    /// The surface refused a question about the determinant.
    surface_refused: bool,
}

impl<'p, P: Pes> Session<'p, P> {
    fn new(surface: &'p mut P, system: &ColdSystem<'_>) -> Self {
        let molecule = NodeHessians::turns_freely(&*surface, system.molecule);
        Self {
            surface,
            roots: system.masses.iter().map(|mass| mass.sqrt()).collect(),
            record: Vec::new(),
            next: 0,
            path: None,
            fit: HessianFit::new(molecule),
            on_orbit: false,
            asked: CallCounter::default(),
            surface_refused: false,
        }
    }

    fn rewind(&mut self) {
        self.next = 0;
        self.on_orbit = false;
    }

    fn measure(
        &mut self,
        coeff: &[f64],
        k_count: usize,
        map: ChirpMap,
        nodes: usize,
    ) -> Result<(), SiError> {
        if self.path.is_none() {
            self.path = Some(Path::new(
                &self.roots,
                coeff,
                k_count,
                map,
                LENGTH_SAMPLES,
                PATH_CELLS,
            )?);
        }
        if let Some(path) = &self.path {
            self.surface.set_phase(Phase::Hill);
            self.fit
                .refine(&mut *self.surface, path, nodes, &mut self.asked)
                .inspect_err(|_| self.surface_refused = true)?;
        }
        self.on_orbit = true;
        Ok(())
    }

    /// The recorded answer to the same question at the same place of the pass,
    /// or a new one from the surface. A pass that leaves the record drops the
    /// rest of it.
    fn answer(&mut self, question: u64, ask: impl FnOnce(&mut P) -> Answer) -> Answer {
        if let Some((known, answer)) = self.record.get(self.next) {
            if *known == question {
                self.next += 1;
                return answer.clone();
            }
        }
        let answer = ask(&mut *self.surface);
        if self.on_orbit {
            self.asked.hessian += u64::from(matches!(
                answer,
                Answer::Product(_) | Answer::Directional(_)
            ));
            self.surface_refused |= matches!(
                answer,
                Answer::Values(Err(_)) | Answer::Product(Err(_)) | Answer::Directional(Err(_))
            );
        }
        self.record.truncate(self.next);
        self.record.push((question, answer.clone()));
        self.next += 1;
        answer
    }
}

fn question(kind: u8, shape: [usize; 2], arrays: [&[f64]; 2]) -> u64 {
    let mut hasher = DefaultHasher::new();
    (kind, shape).hash(&mut hasher);
    for value in arrays.into_iter().flatten() {
        value.to_bits().hash(&mut hasher);
    }
    hasher.finish()
}

/// The surface that the cold solver sees: the recorded one, with the products
/// on the orbit answered from the fit once the orbit is found.
struct Interpolating<'s, 'p, P>(&'s RefCell<Session<'p, P>>);

impl<P: Pes> Pes for Interpolating<'_, '_, P> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        let asked = question(deriv, [n_geom, n_dof], [xs, &[]]);
        let answer = self.0.borrow_mut().answer(asked, |surface| {
            Answer::Values(Ok(surface.evaluate(xs, n_geom, n_dof, deriv)))
        });
        match answer {
            Answer::Values(Ok(values)) => values,
            _ => PesDeriv {
                energy: vec![f64::NAN; n_geom],
                gradient: None,
                hessian: None,
            },
        }
    }

    fn try_evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<PesDeriv, SiError> {
        let asked = question(0x10 | deriv, [n_geom, n_dof], [xs, &[]]);
        let answer = self.0.borrow_mut().answer(asked, |surface| {
            Answer::Values(surface.try_evaluate(xs, n_geom, n_dof, deriv))
        });
        match answer {
            Answer::Values(values) => values,
            _ => Err(SiError::runtime("a replayed answer has another kind")),
        }
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let session = &mut *self.0.borrow_mut();
        if let (true, Some(path)) = (session.on_orbit, &session.path) {
            if let Some(product) = session.fit.product(path, x, v)? {
                return Ok(product);
            }
        }
        match session.answer(question(0x20, [x.len(), v.len()], [x, v]), |surface| {
            Answer::Product(surface.product(x, v))
        }) {
            Answer::Product(product) => product,
            _ => Err(SiError::runtime("a replayed answer has another kind")),
        }
    }

    /// Nothing while the answers come from the fit or from the record.
    fn expect_products(&mut self, pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>) -> bool {
        let session = &mut *self.0.borrow_mut();
        !session.on_orbit
            && session.next == session.record.len()
            && session.surface.expect_products(pairs)
    }

    fn expect_independent_products(
        &mut self,
        pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>,
    ) -> bool {
        let session = &mut *self.0.borrow_mut();
        !session.on_orbit
            && session.next == session.record.len()
            && session.surface.expect_independent_products(pairs)
    }

    /// The orbit search only: on the orbit the products of the fit are cheaper.
    fn whole_hessian(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        let session = &mut *self.0.borrow_mut();
        if session.on_orbit {
            return Ok(None);
        }
        match session.answer(question(0x22, [x.len(), 0], [x, &[]]), |surface| {
            Answer::Hessian(surface.whole_hessian(x))
        }) {
            Answer::Hessian(hessian) => hessian,
            _ => Err(SiError::runtime("a replayed answer has another kind")),
        }
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        let asked = question(0x21, [x.len(), v.len()], [x, v]);
        match self.0.borrow_mut().answer(asked, |surface| {
            Answer::Directional(surface.directional(x, v))
        }) {
            Answer::Directional(product) => product,
            _ => Err(SiError::runtime("a replayed answer has another kind")),
        }
    }

    /// The fit has no jet, so the determinant reads [`Self::product`].
    fn has_directional_second_derivative(&self) -> bool {
        let session = self.0.borrow();
        !session.on_orbit && session.surface.has_directional_second_derivative()
    }

    fn curvature_without_surface_calls(&self) -> bool {
        let session = self.0.borrow();
        session.on_orbit || session.surface.curvature_without_surface_calls()
    }

    fn curvature_depends_on_phase(&self) -> bool {
        self.0.borrow().surface.curvature_depends_on_phase()
    }

    fn values_without_surface_calls(&self) -> bool {
        self.0.borrow().surface.values_without_surface_calls()
    }

    fn set_phase(&mut self, phase: Phase) {
        self.0.borrow_mut().surface.set_phase(phase);
    }

    fn generation(&self) -> u64 {
        self.0.borrow().surface.generation()
    }

    fn linear_product(&self) -> bool {
        let session = self.0.borrow();
        !session.on_orbit && session.surface.linear_product()
    }

    fn spatial_dimension(&self) -> Option<usize> {
        self.0.borrow().surface.spatial_dimension()
    }

    fn periodic(&self) -> bool {
        self.0.borrow().surface.periodic()
    }

    fn rigid_symmetry(&self, x: &[f64], masses: &[f64]) -> Result<RigidSymmetry, SiError> {
        self.0.borrow().surface.rigid_symmetry(x, masses)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cold::{cold_ln_kappa_with_options, CertifyOptions};
    use crate::hill::LN_KAPPA_CERTIFICATION_BAR;
    use crate::{coupled_masses, dense_hessian, directional_force, CoupledWell, Dual, KB_DEFAULT};

    /// [`CoupledWell`] with a count of every call.
    struct Counted {
        well: CoupledWell,
        gradients: u64,
        products: u64,
        /// Products from this one on are refused.
        limit: u64,
        /// Whether the surface makes whole Hessians, and how many it made.
        whole: bool,
        hessians: u64,
    }

    impl Counted {
        fn new() -> Self {
            Self {
                well: CoupledWell::new(1.0),
                gradients: 0,
                products: 0,
                limit: u64::MAX,
                whole: false,
                hessians: 0,
            }
        }
    }

    impl Pes for Counted {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            if deriv > 0 {
                self.gradients += n_geom as u64;
            }
            self.well.evaluate(xs, n_geom, n_dof, deriv)
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            self.products += 1;
            if self.products > self.limit {
                return Err(SiError::runtime("the surface is gone"));
            }
            self.well.directional(x, v)
        }

        fn whole_hessian(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
            if !self.whole {
                return Ok(None);
            }
            self.hessians += 1;
            dense_hessian(&mut self.well, x).map(Some)
        }

        fn set_phase(&mut self, phase: Phase) {
            self.well.set_phase(phase);
        }
    }

    fn proton<R>(run: impl FnOnce(&ColdSystem<'_>, f64) -> R) -> R {
        let masses = coupled_masses();
        let x_ts = [0.0, 0.0];
        let e_ts = CoupledWell::new(1.0).evaluate(&x_ts, 1, 2, 0).energy[0];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts,
            molecule: false,
            periodic: false,
        };
        run(&system, 1.0 / (KB_DEFAULT * 150.0))
    }

    #[test]
    fn the_proton_rate_agrees_with_the_direct_determinant() {
        proton(|system, beta| {
            let mut surface = Counted::new();
            let direct =
                cold_ln_kappa_with_options(&mut surface, system, beta, ColdOptions::default())
                    .expect("direct rate");
            let (gradients, products) = (surface.gradients, surface.products);

            let mut surface = Counted::new();
            let found =
                cold_ln_kappa_interpolated(&mut surface, system, beta, ColdOptions::default())
                    .expect("interpolated rate");
            let rate = &found.rate;
            let miss = (rate.log_kappa - direct.log_kappa).abs();
            assert!(
                miss <= rate.bar,
                "{miss:.3e} beside the bar {:.3e}",
                rate.bar
            );
            assert_eq!(rate.action.to_bits(), direct.action.to_bits());
            assert_eq!(rate.orbit_hvps, direct.orbit_hvps);
            assert_eq!(rate.index_one_count, 1);
            assert_eq!(
                rate.bar,
                ((rate.det_bar + rate.orbit_bar) + rate.roundoff_bar) + rate.symmetry_bar
            );
            assert!(rate.det_bar >= found.change);

            assert_eq!(surface.gradients, gradients);
            assert_eq!(surface.products, rate.hvps);
            assert_eq!(rate.det_hvps, 2 * found.nodes as u64);
            assert_eq!(
                rate.hvps,
                rate.saddle_hvps + rate.orbit_hvps + rate.det_hvps
            );
            assert!(surface.products < products);
        });
    }

    /// Three atoms on springs. `field` pulls the first one to the origin. With
    /// `noise` the products are those of an engine without second derivatives.
    struct Trimer {
        field: f64,
        noise: f64,
        gradients: u64,
        products: u64,
    }

    impl Trimer {
        fn new(field: f64, noise: f64) -> Self {
            Self {
                field,
                noise,
                gradients: 0,
                products: 0,
            }
        }

        fn differenced(&mut self, x: &[f64], v: &[f64], noise: f64) -> Result<Vec<f64>, SiError> {
            self.products += 1;
            let mut change = directional_force(x, v, |x| self.gradient(x))?.value;
            for (i, entry) in change.iter_mut().enumerate() {
                let draw = (1.7 * (9 * self.products + i as u64) as f64).sin();
                *entry += noise * blue_norm2(v) * draw;
            }
            Ok(change)
        }

        fn gradient(&self, x: &[Dual]) -> Vec<Dual> {
            let real = Dual::real;
            let mut g = vec![real(0.0); 9];
            for (slope, &place) in g.iter_mut().zip(&x[..3]) {
                *slope = real(self.field) * place;
            }
            for (a, b, stiffness, length) in [(0, 1, 0.3, 1.5), (1, 2, 0.4, 1.7), (0, 2, 0.2, 2.1)]
            {
                let arm = [0, 1, 2].map(|c| x[3 * b + c] - x[3 * a + c]);
                let r = (arm[0] * arm[0] + arm[1] * arm[1] + arm[2] * arm[2]).sqrt();
                let pull = real(stiffness) * (r - real(length)) / r;
                for c in 0..3 {
                    g[3 * b + c] = g[3 * b + c] + pull * arm[c];
                    g[3 * a + c] = g[3 * a + c] - pull * arm[c];
                }
            }
            g
        }
    }

    impl Pes for Trimer {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, _: u8) -> PesDeriv {
            self.gradients += n_geom as u64;
            let gradients = xs.chunks_exact(n_dof).flat_map(|x| {
                let x: Vec<Dual> = x.iter().map(|&v| Dual::real(v)).collect();
                self.gradient(&x)
            });
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: Some(gradients.map(|g| g.re).collect()),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            self.differenced(x, v, self.noise)
        }

        fn independent_product(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<Option<Vec<f64>>, SiError> {
            if self.noise == 0.0 {
                return Ok(None);
            }
            self.differenced(x, v, 2.0 * self.noise).map(Some)
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            self.products += 1;
            directional_force(x, v, |x| self.gradient(x))
        }

        fn has_directional_second_derivative(&self) -> bool {
            self.noise == 0.0
        }
    }

    const BENT: [f64; 9] = [0.1, -0.3, 0.2, 1.4, 0.5, -0.1, 2.3, 1.9, 0.4];
    const MOVED: [f64; 9] = [0.0, -0.2, 0.3, 1.6, 0.4, -0.2, 2.2, 2.1, 0.5];

    #[test]
    fn the_gradient_gives_the_hessian_along_free_rigid_motions() {
        // On a line one rotation moves no atom.
        let line = [0.3, -0.2, 0.5, 1.7, -0.2, 0.5, 3.4, -0.2, 0.5];
        // One more product at the first point shows whether the motions are free.
        for (molecule, field, products, gradients) in [
            (true, 0.0, [3 + 1, 3, 4], [1, 1, 1]),
            (true, 0.05, [3 + 1 + 9, 9, 9], [1, 0, 0]),
            (false, 0.0, [9, 9, 9], [0, 0, 0]),
        ] {
            let mut surface = Trimer::new(field, 0.0);
            let mut fit = HessianFit::new(molecule);
            let points = [BENT, MOVED, line].into_iter();
            for (x, expected) in points.zip(products.into_iter().zip(gradients)) {
                let (hessian, asked) = measured_alone(&mut fit, &mut surface, x);
                assert_eq!((asked.hessian, asked.gradient), expected);
                let expected =
                    dense_hessian(&mut Trimer::new(field, 0.0), &x).expect("whole Hessian");
                for (entry, expected) in hessian.iter().zip(&expected) {
                    assert!((entry - expected).abs() < 1e-14, "{entry} {expected}");
                }
            }
        }
    }

    /// The Hessian at `x` for atoms of mass 1, and what it took.
    fn measured_alone(
        fit: &mut HessianFit,
        surface: &mut Trimer,
        x: [f64; 9],
    ) -> (Vec<f64>, CallCounter) {
        let before = (surface.products, surface.gradients);
        let mut asked = CallCounter::default();
        let mut hessians = fit
            .measure(surface, &[1.0; 9], &[x.to_vec()], &mut asked)
            .expect("measured Hessian");
        let made = (surface.products - before.0, surface.gradients - before.1);
        assert_eq!((asked.hessian, asked.gradient), made);
        assert_eq!(hessians.len(), 1);
        (hessians.remove(0), asked)
    }

    /// The noise is far above the misfit that exact products may have, and the
    /// field far above the noise.
    #[test]
    fn the_noise_of_an_engine_does_not_pass_for_an_outer_field() {
        for (field, first, second) in [(0.0, 3 + 2, 3), (0.05, 3 + 2 + 9, 9)] {
            let mut surface = Trimer::new(field, 2e-4);
            let mut fit = HessianFit::new(true);
            for (x, products) in [(BENT, first), (MOVED, second)] {
                let (_, asked) = measured_alone(&mut fit, &mut surface, x);
                assert_eq!(asked.hessian, products, "{field}");
            }
        }
    }

    /// Five points miss more of the Hessian than the noise. Of 17 points only the
    /// noise is left in the upper half of the coefficients.
    #[test]
    fn the_noise_of_an_engine_is_no_missing_part() {
        let path = Path {
            roots: vec![1.0; 9],
            ends: [BENT, MOVED].concat(),
            cell: 1.0,
        };
        let parts = |noise: f64| {
            let mut surface = Trimer::new(0.0, noise);
            let mut fit = HessianFit::new(false);
            let mut asked = CallCounter::default();
            [5, 9, 17].map(|count| {
                fit.refine(&mut surface, &path, count, &mut asked)
                    .expect("measured Hessians");
                let repeated = u64::from(noise > 0.0);
                assert_eq!(asked.hessian, 9 * count as u64 + repeated);
                assert_eq!(asked.hessian, surface.products);
                (fit.added, fit.missing)
            })
        };
        let (exact, noisy) = (parts(0.0), parts(1.0e-7));
        let kept = noisy[0].1 / exact[0].1;
        assert!((0.8..1.0).contains(&kept), "{kept}");
        assert!(noisy[2].0 > 1.0e3 * exact[2].0);
        assert_eq!(noisy[2].1, 0.0);
    }

    #[test]
    fn a_product_that_is_not_finite_ends_the_measurement() {
        let mut surface = Trimer::new(0.0, 2e-4);
        let mut fit = HessianFit::new(true);
        measured_alone(&mut fit, &mut surface, BENT);
        surface.noise = f64::NAN;
        let mut asked = CallCounter::default();
        let refused = fit.measure(&mut surface, &[1.0; 9], &[MOVED.to_vec()], &mut asked);
        assert!(refused.is_err());
    }

    #[test]
    fn whole_hessians_replace_the_products_and_keep_the_rate() {
        proton(|system, beta| {
            let run = |whole| {
                let mut surface = Counted {
                    whole,
                    ..Counted::new()
                };
                let found =
                    cold_ln_kappa_interpolated(&mut surface, system, beta, ColdOptions::default())
                        .expect("interpolated rate");
                (surface, found)
            };
            let (products, expected) = run(false);
            let (surface, found) = run(true);
            let miss = (found.rate.log_kappa - expected.rate.log_kappa).abs();
            assert!(miss < 1e-10, "{miss:.3e}");
            assert_eq!(found.nodes, expected.nodes);
            assert_eq!(products.hessians, 0);
            assert_eq!(surface.products, found.rate.hvps);
            assert_eq!(found.rate.det_hvps, 0);
            // The orbit search asks for products at its saddle only.
            assert_eq!(found.rate.orbit_hvps, 0);
            assert!(surface.hessians > found.nodes as u64);
            assert!(10 * surface.products < products.products);
        });
    }

    #[test]
    fn whole_hessians_replace_the_products_of_the_interpolated_search() {
        proton(|system, beta| {
            let run = |whole, curvature| {
                let mut surface = Counted {
                    whole,
                    ..Counted::new()
                };
                let options = ColdOptions {
                    curvature,
                    ..ColdOptions::default()
                };
                let found = cold_ln_kappa_interpolated(&mut surface, system, beta, options)
                    .expect("interpolated rate");
                assert!(found.rate.carried_fallback.is_none());
                (surface, found.rate)
            };
            let (_, expected) = run(false, ColdCurvature::Interpolated);
            let (direct, _) = run(true, ColdCurvature::Surface);
            let (surface, rate) = run(true, ColdCurvature::Interpolated);
            // The two searches stop at different points inside the target of the
            // orbit. From 60 to 240 K that moves the rate by up to 3.5e-7.
            let miss = (rate.log_kappa - expected.log_kappa).abs();
            assert!(miss < 0.01 * rate.bar, "{miss:.3e}");
            assert!(expected.orbit_hvps > 0);
            assert_eq!((rate.orbit_hvps, rate.det_hvps), (0, 0));
            assert_eq!(surface.products, rate.hvps);
            assert!(2 * surface.hessians < direct.hessians);
        });
    }

    #[test]
    fn a_surface_refusal_ends_the_run() {
        proton(|system, beta| {
            let mut surface = Counted::new();
            let found =
                cold_ln_kappa_interpolated(&mut surface, system, beta, ColdOptions::default())
                    .expect("interpolated rate");
            for allowed in [1, found.rate.hvps - 1] {
                let mut surface = Counted::new();
                surface.limit = allowed;
                let error =
                    cold_ln_kappa_interpolated(&mut surface, system, beta, ColdOptions::default())
                        .expect_err("a refused product");
                assert!(error.to_string().contains("the surface is gone"), "{error}");
                assert_eq!(surface.products, allowed + 1);
            }
        });
    }

    #[test]
    fn strict_certification_is_refused_before_a_surface_call() {
        proton(|system, beta| {
            let mut surface = Counted::new();
            let options = ColdOptions {
                certify: CertifyOptions {
                    strict: true,
                    jacobi_flow: false,
                },
                ..ColdOptions::default()
            };
            let refused = cold_ln_kappa_interpolated(&mut surface, system, beta, options);
            assert!(matches!(refused, Err(SiError::Value(_))));
            assert_eq!(surface.gradients + surface.products, 0);
        });
    }

    /// The last change of `ln κ` may take what the orbit leaves of the target,
    /// and that is half. Where it needs more, the points double once more.
    #[test]
    fn the_points_double_until_the_bar_meets_the_target() {
        proton(|system, beta| {
            let rate_to = |target: f64| {
                let options = ColdOptions {
                    ln_kappa_target: target,
                    ..ColdOptions::default()
                };
                let found = cold_ln_kappa_interpolated(&mut Counted::new(), system, beta, options)
                    .expect("interpolated rate");
                assert!(found.rate.bar <= target, "{:.3e}", found.rate.bar);
                assert!(found.rate.det_bar >= found.change);
                (found.nodes, found.change)
            };
            let (nodes, change) = rate_to(1.0e-2);
            assert_eq!(nodes, 17);
            assert_eq!(rate_to(2.5 * change).0, 17);
            let (nodes, finer) = rate_to(1.5 * change);
            assert_eq!(nodes, 33);
            assert!(finer < 1.0e-2 * change, "{finer:.3e} after {change:.3e}");
        });
    }

    const PROTONS: [f64; 2] = [1837.15; 2];
    const BARRIER: f64 = 0.015;

    /// An Eckart barrier along `x` and a vibration along `y`, which is softer in
    /// a place beside the top of the barrier.
    struct SoftPlace {
        frequency: f64,
        width: f64,
    }

    impl SoftPlace {
        /// The energy, its gradient, and its second derivatives `xx`, `xy`, `yy`.
        fn local(&self, x: f64, y: f64) -> (f64, [f64; 2], [f64; 3]) {
            let bell = |place: f64, width: f64| {
                let t = (place / width).tanh();
                let s = 1.0 - t * t;
                [
                    s,
                    -2.0 * s * t / width,
                    (4.0 * s * t * t - 2.0 * s * s) / (width * width),
                ]
            };
            let top = bell(x, 0.6);
            let soft = bell(x - 0.1, self.width).map(|part| -0.6 * part);
            let spring = PROTONS[1] * self.frequency.powi(2);
            let stretch = 0.5 * spring * y * y;
            (
                BARRIER * top[0] + stretch * (1.0 + soft[0]),
                [
                    BARRIER * top[1] + stretch * soft[1],
                    spring * y * (1.0 + soft[0]),
                ],
                [
                    BARRIER * top[2] + stretch * soft[2],
                    spring * y * soft[1],
                    spring * (1.0 + soft[0]),
                ],
            )
        }
    }

    impl Pes for SoftPlace {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, deriv: u8) -> PesDeriv {
            let local: Vec<_> = xs
                .chunks_exact(2)
                .map(|at| self.local(at[0], at[1]))
                .collect();
            PesDeriv {
                energy: local.iter().map(|point| point.0).collect(),
                gradient: (deriv > 0).then(|| local.iter().flat_map(|point| point.1).collect()),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let [xx, xy, yy] = self.local(x[0], x[1]).2;
            Ok(vec![xx * v[0] + xy * v[1], xy * v[0] + yy * v[1]])
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// Asserts that the interpolated rate over the barrier with a soft place has
    /// the direct one inside its bar.
    fn meets_the_direct_rate(wavenumber: f64, width: f64, temperature: f64, target: f64) {
        let system = ColdSystem {
            masses: &PROTONS,
            x_ts: &[0.0, 0.0],
            e_ts: BARRIER,
            molecule: false,
            periodic: false,
        };
        let beta = 1.0 / (KB_DEFAULT * temperature);
        let mut surface = SoftPlace {
            frequency: wavenumber / 219_474.631_363_2,
            width,
        };
        let direct =
            cold_ln_kappa_with_options(&mut surface, &system, beta, ColdOptions::default())
                .expect("direct rate");
        let options = ColdOptions {
            ln_kappa_target: target,
            ..ColdOptions::default()
        };
        let found = cold_ln_kappa_interpolated(&mut surface, &system, beta, options)
            .expect("interpolated rate");
        let miss = (found.rate.log_kappa - direct.log_kappa).abs();
        assert!(
            miss <= found.rate.bar,
            "{} points: {miss:.3e} beside the bar {:.3e}",
            found.nodes,
            found.rate.bar
        );
    }

    /// The soft place is so narrow that 9 and 17 points give `ln κ` almost the
    /// same error. A bar from their agreement is more than four times too small.
    #[test]
    fn points_that_agree_by_chance_do_not_end_the_doubling() {
        meets_the_direct_rate(1500.0, 0.25, 93.4, LN_KAPPA_CERTIFICATION_BAR);
        meets_the_direct_rate(3000.0, 0.12, 114.0, 1.0e-2);
    }

    /// The table of time steps with the Hessians from 65 points stalls here, and
    /// those before and after it do not.
    #[test]
    fn points_without_a_rate_do_not_hide_the_change_across_them() {
        meets_the_direct_rate(1500.0, 0.25, 93.0, LN_KAPPA_CERTIFICATION_BAR);
    }

    /// The coefficients of `1 / (5/4 - u)` halve from one to the next, so what
    /// the points miss is known. Entries that do not fall miss their last quarter.
    #[test]
    fn the_fall_of_the_coefficients_shows_what_the_points_miss() {
        let roots = [1.0, 2.0];
        let parts = |hessian: &dyn Fn(f64) -> [f64; 4]| {
            let measured: Vec<[f64; 4]> = chebyshev_lobatto(17).into_iter().map(hessian).collect();
            let measured: Vec<&[f64]> = measured.iter().map(|h| h.as_slice()).collect();
            added_and_missing(&measured, &roots).expect("coefficients")
        };
        let (added, missing) = parts(&|u| [1.0, 0.0, 0.0, 4.0].map(|size| size / (1.25 - u)));
        // Both diagonal entries are the same after the division by the masses.
        let after = |order: i32| 2.0_f64.sqrt() * (8.0 / 3.0) * 0.5_f64.powi(order);
        assert!((added / after(8) - 1.0).abs() < 0.01, "{added:.3e}");
        assert!((1.0..1.5).contains(&(missing / after(16))), "{missing:.3e}");

        let (added, missing) = parts(&|u| [(16.0 * u.acos()).cos(), 0.0, 0.0, 0.0]);
        assert!((added - 2.0).abs() < 1.0e-12, "{added}");
        assert!((missing - 2.0).abs() < 1.0e-12, "{missing}");

        let (added, missing) = parts(&|u| [u * u, u, u, 3.0]);
        assert!(
            added < 1.0e-14 && missing < 1.0e-14,
            "{added:.1e} {missing:.1e}"
        );
    }

    #[test]
    fn a_bar_above_the_limit_is_refused() {
        proton(|system, beta| {
            let rate = cold_ln_kappa_interpolated(
                &mut Counted::new(),
                system,
                beta,
                ColdOptions::default(),
            )
            .expect("interpolated rate")
            .rate;
            let room = LN_KAPPA_CERTIFICATION_BAR - rate.bar;
            assert!(settled(rate.clone(), 9, 0.5 * room, 0, LN_KAPPA_CERTIFICATION_BAR).is_ok());
            assert!(settled(rate.clone(), 9, 2.0 * room, 0, LN_KAPPA_CERTIFICATION_BAR).is_err());
            assert!(settled(rate, 9, f64::NAN, 0, LN_KAPPA_CERTIFICATION_BAR).is_err());
        });
    }

    #[test]
    fn a_place_on_the_path_is_found_again() {
        // x = cos φ, y = cos 2φ: a parabola from (1, 1) over (0, −1) to (−1, 1).
        let coeff = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let map = ChirpMap::plain(0.5 * PI).expect("map");
        let path = Path::new(&[2.0, 1.0], &coeff, 3, map, 2_000, 400).expect("path");
        for u in [-1.0, -0.999, -0.3, 0.0, 0.41, 0.9, 1.0] {
            let x = path.position(u);
            assert!((x[1] - (2.0 * x[0] * x[0] - 1.0)).abs() < 1e-4, "{x:?}");
            let (place, _) = path.locate(&x, 0).expect("on the path");
            assert!((place - u).abs() < 1e-5, "{u}: {place}");
        }
        assert_eq!(path.locate(&[0.0, 0.0], 0), None);
        assert_eq!(path.locate(&[f64::NAN, 0.0], 0), None);
        assert!(Path::new(&[1.0, 1.0], &coeff[..2], 1, map, 100, 10).is_err());
    }

    /// The path crosses itself, and its bends come next to geometries of another
    /// part of it. A search that ends in such a bend looks at every cell.
    #[test]
    fn a_geometry_is_found_from_every_end_of_the_path() {
        // x = cos 2φ, y = cos 3φ.
        let coeff = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let map = ChirpMap::plain(0.5 * PI).expect("map");
        let path = Path::new(&[1.0, 1.0], &coeff, 4, map, 4_000, 400).expect("path");
        for step in 0..=60 {
            let x = path.position(f64::from(step) / 30.0 - 1.0);
            for start in 0..=400 {
                let (place, end) = path.locate(&x, start).expect("on the path");
                let back = path.position(place);
                let miss = blue_norm2(&[back[0] - x[0], back[1] - x[1]]);
                assert!(
                    miss < NEXT_TO_PATH * path.cell,
                    "{x:?} from {start}: {miss:.3e}"
                );
                assert_eq!(path.locate(&x, end), Some((place, end)));
            }
        }
    }

    /// The filter `hill` of the job with the H + CH4 surface selects this test.
    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn h_ch4_hill_hessians_interpolate_along_the_path() {
        let _serial = crate::cbe::cbe_test_guard();
        let saddle = include_bytes!("../testdata/cbe_saddle_x.f64");
        let x_ts: Vec<f64> = saddle
            .chunks_exact(8)
            .map(|bytes| f64::from_le_bytes(bytes.try_into().expect("eight bytes")))
            .collect();
        let masses = crate::cbe::masses();
        let mut pes = crate::CbePes::open_located().expect("the H + CH4 surface");
        let e_ts = pes.evaluate(&x_ts, 1, x_ts.len(), 0).energy[0];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts,
            molecule: true,
            periodic: false,
        };
        for (temperature, referee) in [(300.0, 2.273_406_079_128_106_8), (150.0, 11.45022621209)] {
            let beta = 1.0 / (KB_DEFAULT * crate::spectral::pre_codata_kelvin(temperature));
            let found = cold_ln_kappa_interpolated(&mut pes, &system, beta, ColdOptions::default())
                .expect("interpolated rate");
            let miss = (found.rate.log_kappa - referee).abs();
            assert!(miss <= found.rate.bar, "{temperature} K: {miss:.3e}");
            assert!(found.nodes <= 65, "{temperature} K: {}", found.nodes);
            assert_eq!(found.rate.det_hvps, 18 * found.nodes as u64);
        }
    }
}
