//! The cold rate with its fluctuation Hessians interpolated along the orbit.
//!
//! The Morse index, the turning-point modes and the sector determinant of
//! [`cold_ln_kappa_with_options`](crate::cold_ln_kappa_with_options) ask the
//! surface for a Hessian-vector product at every time step and direction. The
//! Hessian depends on the time only through the place on the path, and it is
//! smooth in the mass-weighted length of the path. This route measures it at
//! nested Chebyshev–Lobatto points of that length, interpolates it with the
//! barycentric formula (Berrut and Trefethen, SIAM Review 46, 2004,
//! doi:10.1137/S0036144502417715). Where the curvature has a corner the points
//! on both sides of it get a formula each. Where more points would cost more than
//! the direct determinant, or do not help, the surface answers for the determinant
//! of the same orbit.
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
//! Every set of points has the Hessians of the one before, and so their noise,
//! which the change therefore shows only in part. The noise is what is not
//! smooth in the course of the Hessians over the points. While the points are
//! too far apart to tell, Hessians close to a few of them do. The determinant
//! is then formed again with other noise of that size, as for stored Hessians
//! (`node_hessians`), and what that does to `ln κ` is in the bar in place of a
//! smaller change. More points do not make the noise much smaller, so a change
//! that the noise explains ends the doubling. The saddle is measured with the
//! same noise, and only once: its share is the larger one at most temperatures.
//!
//! The orbit search is the one of the caller's [`ColdCurvature`]. It runs once,
//! and every set of points takes the determinant on its orbit. The Morse index is
//! tested with the points whose rate is accepted.

use std::collections::HashSet;
use std::f64::consts::PI;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::ops::Range;

use rgsafemath_core::{blue_norm2, cospi_certified, gemv_dot2_colmajor, Neumaier};
use serde::{Deserialize, Serialize};

use crate::bound::{add_bar, publish_cold_split, widen_bar, ColdBarSplit};
use crate::carried::rigid_basis;
use crate::chirp::{cosine_series, ChirpMap};
use crate::cold::leave::NearOrbit;
use crate::cold::{
    CarriedFallback, ColdCurvature, ColdFluctuation, ColdOptions, ColdRate, ColdSystem, CountedPes,
    FoundOrbit,
};
use crate::counter::CallCounter;
use crate::dct::cc_project;
use crate::error::SiError;
use crate::node_hessians::{
    corners_of, measured_at, noise_in, rigid_motions_are_free, with_noise, NodeHessians, Noise,
    EXACT, POINTS_FOR_CORNERS,
};
use crate::orbit_hessians::{self, LastOrbit, Missed};
use crate::pes::{Pes, PesDeriv, Phase};
use crate::quad::{barycentric_weights, lagrange_cardinals};
use crate::rigid::RigidSymmetry;

/// Points at first, on each piece between two corners. The even points of a level
/// are the level before. The third level is the first that can end the doubling,
/// because the check of a level reads the change of `ln κ` at the one before.
const FIRST_POINTS: usize = 5;

/// Most points between two corners or turning points.
const MOST_POINTS: usize = 257;

/// Points on each side that say where a corner is.
const POINTS_TO_A_CORNER: usize = 8;

/// Places tried between the two points around a corner.
const CORNER_PLACES: usize = 1_000;

/// The part of the Hessian that the points miss counts this many times, because
/// its size is extrapolated.
const MISSING_MARGIN: f64 = 3.0;

/// Noise that adds less than this part of the largest bar is not charged. The
/// probes of an exact surface leave up to that much.
const NEGLIGIBLE_NOISE: f64 = 0.01;

/// Independent matrix entries that measure the noise at least.
const PROBED_ENTRIES: usize = 12;

/// Rounding of a probe, in that of a measured Hessian. The probe is compared
/// with the fit, which has more.
const PROBE_ROUNDING: f64 = 16.0;

/// How many times less noise beside the points says that a course shows none.
const LESS_NOISE: f64 = 3.0;

/// Distance of a probe from its point, in spacings of the points. The error of
/// the fit is a thousandth there of what it is half a spacing away.
const PROBE_STEP: f64 = 1.0 / 64.0;

/// A refusal on fewer points may come from the interpolation. From this level
/// on it is returned when the level before refused as well, and one of the Morse
/// index at once ([`wrong_index_is_final`]).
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
    /// `det_bar` and `bar` contain the larger one of [`Self::change`] and
    /// [`Self::noise`]. `det_hvps` counts the products that the surface
    /// answered after the orbit was found. A [`Pes::whole_hessian`] is not
    /// among them. `forces` has the gradients of the search and those of the
    /// points.
    pub rate: ColdRate,
    /// Points on the path where the Hessian was measured.
    pub nodes: usize,
    /// `|Δ ln κ|` between the last two sets of points, or the estimate of what
    /// the last one still misses if that is larger.
    pub change: f64,
    /// Estimated error of `ln κ` from noise in the Hessians of the orbit and
    /// the saddle, at most 0.01. Zero where none was found.
    pub noise: f64,
    /// Why the determinant was taken from the surface in the end. The rate and
    /// its bar are then those of the direct determinant, and [`Self::change`]
    /// and [`Self::noise`] are zero.
    pub direct: Option<String>,
}

/// [`cold_ln_kappa_with_options`](crate::cold_ln_kappa_with_options) with the
/// Hessians of the determinant interpolated along the orbit.
///
/// The strict route, the Jacobi flow, carried curvature and the
/// Dirichlet-to-Neumann determinant are refused: they need the surface's own
/// curvature or were not tested here.
///
/// Where the interpolation gives no rate, because the bar with the last change of
/// `ln κ` is still above the target at 257 points or the determinant is refused,
/// the determinant of the same orbit is taken from the surface,
/// [`InterpolatedRate::direct`]. Its refusal is then that of the direct route.
pub fn cold_ln_kappa_interpolated<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    options: ColdOptions<'_>,
) -> Result<InterpolatedRate, SiError> {
    let missed = Missed::Searched;
    interpolated_with_orbit(pes, system, beta, options, missed, None, |_, _, _| Ok(()))
}

/// [`cold_ln_kappa_interpolated`] that hands out the orbit before its
/// determinant, so also when its Morse index is refused. With `most`, a rate that does
/// not settle with so many points is refused: neither the direct determinant follows, nor
/// another search for the orbit.
pub(crate) fn interpolated_with_orbit<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    mut options: ColdOptions<'_>,
    missed: Missed,
    most: Option<usize>,
    observe: impl FnMut(&[f64], usize, ChirpMap) -> Result<(), SiError>,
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
    let mut orbit = LastOrbit::default();
    let mut run = |pes: &mut CountedPes<'_>, options: &mut ColdOptions<'_>, start: Option<&_>| {
        orbit.forget();
        let keep = |coeff: &[f64], k_count, map| orbit.keep(coeff, k_count, map);
        converged(pes, system, beta, options, start, most, keep)
    };
    let found = if most.is_some() {
        run(&mut CountedPes::new(pes), &mut options, None).map(|found| (found, None))
    } else {
        orbit_hessians::or_on_the_surface(pes, (system, beta), &mut options, missed, run)
    };
    let handed = orbit.hand_to(observe);
    let (mut found, abandoned) = found?;
    handed?;
    found.rate.carried_fallback = CarriedFallback::both(abandoned, found.rate.carried_fallback);
    Ok(found)
}

fn converged<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    options: &mut ColdOptions<'_>,
    start: Option<&NearOrbit>,
    most: Option<usize>,
    observe: impl FnOnce(&[f64], usize, ChirpMap) -> Result<(), SiError>,
) -> Result<InterpolatedRate, SiError> {
    // One type for every surface, so that the solver is compiled once for them.
    let mut surface: &mut dyn Pes = pes;
    let pes = &mut surface;
    let orbit = match start {
        Some(start) => FoundOrbit::next_to(pes, system, beta, options, start)?,
        None => FoundOrbit::with_options(pes, system, beta, options)?,
    };
    let (coeff, k_count, map) = orbit.path();
    observe(coeff, k_count, map)?;
    let mut fitted = Fitted::new(pes, system, &orbit)?;
    let refused = match on_points(&mut fitted, &orbit, system, beta, options, most) {
        Err(error) if most.is_none() && !fitted.surface_refused => error,
        found => return found,
    };
    // Products with different steps scatter in the Hessians, and would in the
    // direct determinant. The row starts again when the step became shorter.
    let scatters = refused.has_no_series() || refused.is_product_noise();
    if scatters && fitted.surface.shorten_a_mixed_step()? {
        return Err(refused);
    }
    let (nodes, asked) = (fitted.fit.asked, fitted.asked);
    let mut rate = orbit.rate_on_the_surface(pes, system, beta, options)?;
    rate.forces += asked.gradient;
    rate.det_hvps += asked.hessian;
    rate.hvps += asked.hessian;
    Ok(InterpolatedRate {
        rate,
        nodes,
        change: 0.0,
        noise: 0.0,
        direct: Some(refused.to_string()),
    })
}

/// The rate from Hessians at more and more points of the orbit.
fn on_points<P: Pes>(
    fitted: &mut Fitted<'_, P>,
    orbit: &FoundOrbit,
    system: &ColdSystem<'_>,
    beta: f64,
    options: &ColdOptions<'_>,
    most: Option<usize>,
) -> Result<InterpolatedRate, SiError> {
    let most = most.unwrap_or(usize::MAX);
    let mut course = Doubling::default();
    let mut points = FIRST_POINTS;
    loop {
        // Points across a corner of the curvature say nothing of those beside it.
        let last_word = match course.rate_at(points, fitted, orbit, system, beta, options) {
            Ok(Some(found)) => return Ok(found),
            Err(error) if fitted.surface_refused => return Err(error),
            Ok(None) => None,
            Err(error) => Some(error),
        };
        if fitted.fit.splits() {
            (course, points) = (Doubling::default(), FIRST_POINTS);
            continue;
        }
        if let Some(error) = last_word {
            return Err(error);
        }
        points = 2 * points - 1;
        let dearer = fitted.is_dearer_with(points);
        if dearer || points > MOST_POINTS || fitted.fit.asked_with(points) > most {
            return Err(course.refused(fitted.fit.asked, dearer));
        }
    }
}

/// What the sets of points before have shown.
#[derive(Default)]
struct Doubling {
    /// `ln κ` at the last points that gave a rate. A change since then spans more
    /// than one doubling where points in between gave none.
    previous: Option<f64>,
    /// The change of `ln κ` for a unit of the part of the Hessian that the
    /// points before added.
    response: Option<f64>,
    /// Why the last points gave no rate.
    refusal: Option<SiError>,
    /// Why the rate of the last points was not accepted.
    above: Option<SiError>,
}

impl Doubling {
    /// The rate with `points` Hessians on each piece. `None` where more of them may
    /// help, and an error where they do not.
    fn rate_at<P: Pes>(
        &mut self,
        points: usize,
        fitted: &mut Fitted<'_, P>,
        orbit: &FoundOrbit,
        system: &ColdSystem<'_>,
        beta: f64,
        options: &ColdOptions<'_>,
    ) -> Result<Option<InterpolatedRate>, SiError> {
        self.above = None;
        let refused_before = self.refusal.take().is_some();
        let mut found = None;
        fitted.measure(points)?;
        let nodes = fitted.fit.points();
        match orbit.rate_of_index_one(fitted, system, beta, options) {
            Ok(rate) => {
                let limit = rate
                    .force_noise
                    .map_or(options.ln_kappa_target, |noise| noise.target);
                let last = self.previous.map(|before| (rate.log_kappa - before).abs());
                let missed = self.response.map(|response| response * fitted.fit.missing);
                self.previous = Some(rate.log_kappa);
                self.response = last.map(|last| last / fitted.fit.added);
                if let (Some(last), Some(missed)) = (last, missed) {
                    fitted.confirms_noise()?;
                    // Where the points before added nothing and these miss
                    // nothing, the product is no number and `max` takes the change.
                    let change = last.max(MISSING_MARGIN * missed);
                    // More points do not lower what is below the noise, so the
                    // noise has to be known before they are asked for.
                    let settles = limited_bar(&rate, last).total <= limit;
                    let noise = charged_noise(fitted, orbit, system, beta, options, settles)?;
                    let change = Change { change, noise };
                    match settled(rate, fitted.fit.asked, change, fitted.asked.hessian, limit) {
                        Ok(rate) => found = Some(rate),
                        Err(error) => self.above = Some(error),
                    }
                }
            }
            Err(error) if fitted.surface_refused => return Err(error),
            Err(error) => self.refusal = Some(error),
        }
        // The index takes two spectra of a matrix with a row for every coefficient
        // of the path. So it is tested on a rate that meets the target, and from
        // the points on whose refusal is trusted.
        if let Some(mut found) = found {
            let path = &found.rate.coeff;
            match orbit.test_index(fitted, system, beta, options, path) {
                Ok((hessian_cond, kink_schur)) => {
                    found.rate.morse_hessian_cond = hessian_cond;
                    found.rate.morse_kink_schur = kink_schur;
                    count(&mut found.rate, orbit, &fitted.asked);
                    return Ok(Some(found));
                }
                Err(error) if fitted.surface_refused || wrong_index_is_final(&error, nodes) => {
                    return Err(error)
                }
                Err(error) => self.refusal = Some(error),
            }
        }
        if nodes >= TRUSTED_REFUSAL {
            orbit.test_index(fitted, system, beta, options, orbit.path().0)?;
            if refused_before {
                if let Some(error) = self.refusal.take() {
                    return Err(error);
                }
            }
        }
        Ok(None)
    }

    /// Why no more than `asked` points are taken: they cost more than the direct
    /// determinant (`dearer`), or there are as many as there may be.
    fn refused(self, asked: usize, dearer: bool) -> SiError {
        let refusal = self.refusal.or(self.above).unwrap_or_else(|| {
            SiError::coarse(format!(
                "ln kappa still changes with the Hessians interpolated between {asked} points of \
                 the orbit"
            ))
        });
        if dearer {
            SiError::coarse(format!(
                "{refusal}. More points cost more than the direct determinant"
            ))
        } else {
            refusal
        }
    }
}

/// Whether a wrong index of a rate that meets its target ends the doubling.
///
/// The rate holds the size of every eigenvalue, so a second negative one is on
/// the surface as well. The lowest is an exception. In a cold double well it is
/// as small as an error of the interpolation, and the determinant takes that
/// error out. Where it is missing, more points decide.
fn wrong_index_is_final(refusal: &SiError, nodes: usize) -> bool {
    nodes >= TRUSTED_REFUSAL || matches!(refusal, SiError::Index { found, .. } if *found > 1)
}

/// What the noise of the Hessians may do to `ln κ`, from another rate on the
/// same points. Zero where there is none or next to none.
fn charged_noise<P: Pes>(
    fitted: &mut Fitted<'_, P>,
    orbit: &FoundOrbit,
    system: &ColdSystem<'_>,
    beta: f64,
    options: &ColdOptions<'_>,
    settles: bool,
) -> Result<f64, SiError> {
    if !fitted.finds_noise(settles)? {
        return Ok(0.0);
    }
    fitted.priced = true;
    fitted.charged = 0.0;
    let priced = orbit.rate_of_index_one(fitted, system, beta, options);
    fitted.priced = false;
    fitted.fit.redrawn = None;
    // The noise can keep this rate from the last correction of the orbit, and
    // the other parts of its bar are then those of another orbit.
    priced?;
    let noise = fitted.charged;
    let counts = noise > NEGLIGIBLE_NOISE * options.ln_kappa_target;
    Ok(if counts { noise } else { 0.0 })
}

/// What the interpolation leaves open in `ln κ`.
#[derive(Clone, Copy)]
struct Change {
    /// The change at the last doubling, or the estimate of what the points still
    /// miss.
    change: f64,
    /// The part that the noise of the Hessians may have in the error.
    noise: f64,
}

/// The bar of `rate` with `left` more for its determinant, without the part of
/// the energies, which the target does not limit.
fn limited_bar(rate: &ColdRate, left: f64) -> ColdBarSplit {
    let mut split = publish_cold_split(
        rate.det_bar + left,
        rate.orbit_bar,
        rate.roundoff_bar,
        rate.symmetry_bar,
    );
    split.total = add_bar(split.total, widen_bar(rate.spectrum_bar));
    split
}

fn settled(
    mut rate: ColdRate,
    nodes: usize,
    Change { change, noise }: Change,
    products: u64,
    limit: f64,
) -> Result<InterpolatedRate, SiError> {
    let explained = noise >= change;
    let split = limited_bar(&rate, if explained { noise } else { change });
    // The noise has a limit of its own, which its rate has checked.
    let exempt = if explained { noise } else { 0.0 };
    if !split.total.is_finite() || split.total - exempt > limit {
        return Err(SiError::coarse(format!(
            "the Hessians between {nodes} points of the orbit leave an error of about \
             {change:.3e} in ln kappa, and the bar {:.6e} with it exceeds {limit:.6e}",
            split.total
        )));
    }
    rate.bar = rate
        .energy_bar
        .map_or(split.total, |energies| add_bar(split.total, energies));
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
        noise,
        direct: None,
    })
}

/// Counts what the surface gave. The rate itself counts products of the fit
/// where the determinant moved the orbit, and it does not know the forces that
/// only the points before asked for.
fn count(rate: &mut ColdRate, orbit: &FoundOrbit, asked: &CallCounter) {
    rate.forces = orbit.forces() + asked.gradient;
    rate.orbit_hvps = orbit.products();
    rate.det_hvps = asked.hessian;
    rate.hvps = rate.saddle_hvps + rate.orbit_hvps + rate.det_hvps;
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
        .map(|j| cospi_certified(j as f64 / (count - 1) as f64))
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
            let x = cosine_series(coeff, k_count, d, map, phi, 0);
            x.iter().zip(roots).map(|(x, root)| x * root).collect()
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

    /// The inverse of [`Self::position`], and the cell end next to `x`. The path
    /// goes straight on at its ends, so a geometry past a turning point has a
    /// place beyond `[-1, 1]`. `None` for a geometry farther from the path than
    /// one cell. The search starts at the end `near`: a determinant goes along
    /// the path.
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
        // Only the search over all ends (`far`) may put it far past a turning point.
        let place_at = |(nearest, squared): (usize, f64), off: f64, far: bool| {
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
            let past = far && (place < 0.0 || place > cells as f64);
            (across <= off * off * square && (squared <= 4.0 * square || past))
                .then(|| (2.0 * place / cells as f64 - 1.0, nearest))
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
        place_at((nearest, squared), NEXT_TO_PATH, false).or_else(|| {
            let ends = (0..=cells).map(|index| (index, gap(index)));
            place_at(ends.min_by(|a, b| a.1.total_cmp(&b.1))?, 1.0, true)
        })
    }
}

/// Hessians measured at points of `[-1, 1]`, interpolated between them with the
/// barycentric formula.
#[derive(Default)]
pub(crate) struct HessianTable {
    nodes: Vec<f64>,
    weights: Vec<f64>,
    /// The Hessians one after another.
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
            entries: measured.concat(),
        })
    }

    /// How far past its first and last point the table may be read, in half the
    /// distance between these two.
    ///
    /// The values at the points have the largest effect on the value at `1 + e`
    /// when they alternate in sign, and their polynomial is then the Chebyshev
    /// polynomial `T_n`. At `e = 2 / n²` it is below `cosh 2 = 3.8`, so an error
    /// of the Hessians grows by no more than that. Farther out it grows
    /// exponentially.
    fn reach(&self) -> f64 {
        let degree = self.nodes.len().saturating_sub(1).max(1) as f64;
        2.0 / (degree * degree)
    }

    /// The Hessian on an orbit that the determinant has moved, which can turn
    /// past the end of the path. A Hessian that stays constant there has a kink
    /// in time, and the grids of the determinant do not converge on one.
    fn at_or_past_the_end(&self, place: f64) -> Result<Vec<f64>, SiError> {
        let (Some(high), Some(low)) = (self.nodes.first(), self.nodes.last()) else {
            return self.at(place);
        };
        let past = (place - high).max(low - place) / (0.5 * (high - low));
        if past > self.reach() {
            return Err(SiError::coarse(format!(
                "the determinant moved the orbit, and it turns past the {} points where the \
                 Hessians were measured, by {past:.1e} of half the path between them. They can be \
                 extrapolated by {:.1e}; use the direct determinant",
                self.nodes.len(),
                self.reach()
            )));
        }
        self.at(place)
    }

    pub(crate) fn at(&self, place: f64) -> Result<Vec<f64>, SiError> {
        let cardinals = lagrange_cardinals(&self.nodes, &self.weights, place)?;
        let nodes = cardinals.len();
        let mut hessian = vec![0.0; self.entries.len() / nodes];
        gemv_dot2_colmajor(
            &self.entries,
            hessian.len(),
            nodes,
            &cardinals,
            &mut hessian,
        );
        Ok(hessian)
    }
}

/// Cartesian Hessians at Chebyshev–Lobatto points of the path length, on each
/// piece between two corners of the curvature.
#[derive(Default)]
struct HessianFit {
    /// Where the curvature has a corner, from -1 to 1.
    corners: Vec<f64>,
    /// One symmetric `d × d` Hessian for each point, piece by piece.
    measured: Vec<Vec<Vec<f64>>>,
    fit: Course,
    /// Points where the Hessian was measured, also those that a split left.
    asked: usize,
    /// See [`added_and_missing`]. Each is the mean over the pieces by their length,
    /// and `missing` is without the noise of the products.
    added: f64,
    missing: f64,
    /// See [`HessianFit::noise_of_products`]. `None` until the first points are
    /// measured.
    of_products: Option<f64>,
    /// Noise in `measured`.
    noise: Option<Noise>,
    /// The fit of the same Hessians with other noise of that size.
    redrawn: Option<Course>,
    /// Whether the gradient gives the Hessian along the rigid motions. `None`
    /// in a molecule until its first point is measured.
    free: Option<bool>,
}

/// The ends of a piece between two `corners` or turning points. The pieces go from
/// 1 to -1, as the points do.
fn ends_of(corners: &[f64], piece: usize) -> (f64, f64) {
    let from_the_top = |n: usize| corners.len().checked_sub(n).map(|n| corners[n]);
    let high = match piece {
        0 => 1.0,
        _ => from_the_top(piece).unwrap_or(1.0),
    };
    (from_the_top(piece + 1).unwrap_or(-1.0), high)
}

/// `place`, from -1 to 1 along a piece, on the whole path.
fn within((low, high): (f64, f64), place: f64) -> f64 {
    if (low, high) == (-1.0, 1.0) {
        return place;
    }
    (low + 0.5 * (place + 1.0) * (high - low)).clamp(low, high)
}

/// `count` Chebyshev–Lobatto points of a piece.
fn points_of(corners: &[f64], piece: usize, count: usize) -> Vec<f64> {
    let ends = ends_of(corners, piece);
    let points = chebyshev_lobatto(count).into_iter();
    points.map(|place| within(ends, place)).collect()
}

fn slices(hessians: &[Vec<f64>]) -> Vec<&[f64]> {
    hessians.iter().map(Vec::as_slice).collect()
}

/// Hessians by the number of their point.
fn course_of(measured: &[Vec<f64>]) -> Vec<(f64, &[f64])> {
    let points = measured.iter().enumerate();
    points
        .map(|(j, hessian)| (j as f64, hessian.as_slice()))
        .collect()
}

/// Where the smooth courses through the points before and after a corner come
/// closest to each other. `None` with too few points on one side.
fn place_of_a_corner(
    nodes: &[f64],
    measured: &[Vec<f64>],
    before: Range<usize>,
    after: Range<usize>,
) -> Option<f64> {
    let first = before.end.saturating_sub(POINTS_TO_A_CORNER);
    let before = first.max(before.start)..before.end;
    let after = after.start..after.end.min(after.start + POINTS_TO_A_CORNER);
    if before.len().min(after.len()) < POINTS_TO_A_CORNER {
        return None;
    }
    let (high, low) = (nodes[before.end - 1], nodes[after.start]);
    let side = |points: Range<usize>| {
        let hessians = slices(&measured[points.clone()]);
        HessianTable::new(nodes[points].to_vec(), &hessians).ok()
    };
    let (before, after) = (side(before)?, side(after)?);
    let apart = |place: f64| -> Option<f64> {
        let (a, b) = (before.at(place).ok()?, after.at(place).ok()?);
        Some(a.iter().zip(&b).map(|(a, b)| (a - b) * (a - b)).sum())
    };
    (0..=CORNER_PLACES)
        .map(|n| low + (high - low) * n as f64 / CORNER_PLACES as f64)
        .filter_map(|place| Some((apart(place)?, place)))
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, place)| place)
}

/// Tables of Hessians, one for each piece, and the Hessian that was read last.
#[derive(Default)]
struct Course {
    tables: Vec<HessianTable>,
    /// The geometry whose Hessian is in `hessian`, and the cell end next to it.
    at: Vec<f64>,
    near: usize,
    hessian: Vec<f64>,
}

impl Course {
    fn new(corners: &[f64], measured: &[Vec<Vec<f64>>]) -> Result<Self, SiError> {
        let tables = (measured.iter().enumerate())
            .map(|(piece, measured)| {
                let nodes = points_of(corners, piece, measured.len());
                HessianTable::new(nodes, &slices(measured))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            tables,
            ..Self::default()
        })
    }

    /// The Hessian at `place` from the piece that has it, or from the last one next
    /// to a turning point.
    fn at_or_past_the_end(&self, place: f64) -> Result<Vec<f64>, SiError> {
        let reaches = |table: &&HessianTable| table.nodes.last().is_some_and(|end| place >= *end);
        let table = self.tables.iter().find(reaches).or(self.tables.last());
        table.map_or_else(|| Ok(Vec::new()), |table| table.at_or_past_the_end(place))
    }

    /// `H(x) v`, or `None` for a geometry off the path.
    fn product(&mut self, path: &Path, x: &[f64], v: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        if self.at != x {
            let Some((place, near)) = path.locate(x, self.near) else {
                return Ok(None);
            };
            self.near = near;
            self.hessian = self.at_or_past_the_end(place)?;
            self.at = x.to_vec();
        }
        // The points have symmetric Hessians, so this one is symmetric to the last
        // bit, and its columns are its rows.
        let d = v.len();
        let mut product = vec![0.0; d];
        gemv_dot2_colmajor(&self.hessian, d, d, v, &mut product);
        Ok(Some(product))
    }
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
        let pieces = self.corners.len() + 1;
        let half_as_many = |piece: &Vec<Vec<f64>>| 2 * piece.len() == count + 1;
        let nested = self.measured.len() == pieces && self.measured.iter().all(half_as_many);
        let known = |j: usize| nested && j % 2 == 0;
        let fresh: Vec<Vec<f64>> = (0..pieces)
            .flat_map(|piece| {
                points_of(&self.corners, piece, count)
                    .into_iter()
                    .enumerate()
            })
            .filter(|(j, _)| !known(*j))
            .map(|(_, node)| path.position(node))
            .collect();
        let kept = std::mem::take(&mut self.measured);
        self.asked += fresh.len();
        let fresh = self.measure(surface, &path.roots, &fresh, asked)?;
        let (mut kept, mut fresh) = (kept.into_iter().flatten(), fresh.into_iter());
        self.measured = (0..pieces)
            .map(|_| {
                (0..count)
                    .filter_map(|j| if known(j) { kept.next() } else { fresh.next() })
                    .collect()
            })
            .collect();
        let noise = match self.of_products {
            Some(noise) => noise,
            // An engine that makes whole Hessians is asked for no product.
            None if asked.hessian == 0 => 0.0,
            None => self.noise_of_products(surface, path, asked)?,
        };
        self.of_products = Some(noise);
        (self.added, self.missing) = (0.0, 0.0);
        for (piece, measured) in self.measured.iter().enumerate() {
            let (added, missing) = added_and_missing(&slices(measured), &path.roots)?;
            // A quarter of the coefficients has `(count - 1) / 4` of them, and in
            // each one the noise is smaller by `√(2 / (count - 1))` than in a Hessian.
            let missing = missing - ((count - 1) as f64 / 8.0).sqrt() * noise;
            let (low, high) = ends_of(&self.corners, piece);
            let part = 0.5 * (high - low);
            self.added += part * added;
            self.missing += part * missing.max(0.0);
        }
        self.fit = Course::new(&self.corners, &self.measured)?;
        self.redrawn = None;
        self.noise = self.measured_noise(path)?;
        Ok(())
    }

    /// Points that it takes in all when every piece has `points` of them next.
    fn asked_with(&self, points: usize) -> usize {
        self.asked + self.measured.len() * (points / 2)
    }

    /// Points that the fit has now.
    fn points(&self) -> usize {
        self.measured.iter().map(Vec::len).sum()
    }

    /// Puts the ends of the pieces at the corners that the points show, if they
    /// do and the orbit is still in one piece.
    fn splits(&mut self) -> bool {
        let [whole] = self.measured.as_slice() else {
            return false;
        };
        let Some(d) = whole.first().map(|hessian| hessian.len().isqrt()) else {
            return false;
        };
        let nodes = chebyshev_lobatto(whole.len());
        let mut between = corners_of(&course_of(whole), (whole.len() - 1) as f64, d);
        between.sort_by(|a, b| b.0.total_cmp(&a.0));
        let ends: Vec<usize> = between.iter().map(|(before, _)| *before as usize).collect();
        let corners: Option<Vec<f64>> = (ends.iter().enumerate())
            .map(|(n, &end)| {
                let first = ends.get(n + 1).map_or(0, |other| other + 1);
                let last = if n == 0 { whole.len() } else { ends[n - 1] + 1 };
                place_of_a_corner(&nodes, whole, first..end + 1, end + 1..last)
            })
            .collect();
        self.corners = corners.unwrap_or_default();
        !self.corners.is_empty()
    }

    /// How many products along orthonormal directions are in a Hessian at `x`.
    fn products_at(&self, x: &[f64]) -> Result<usize, SiError> {
        let known = if self.free == Some(true) {
            rigid_basis(x, &vec![0.0; x.len()])?.len()
        } else {
            0
        };
        Ok(x.len() - known)
    }

    /// The largest noise in the course of the Hessians along a piece. In the
    /// angle of the Chebyshev points the course turns at both ends of any piece,
    /// as it does in time at those of the orbit.
    fn measured_noise(&self, path: &Path) -> Result<Option<Noise>, SiError> {
        let products = self.products_at(&path.position(1.0))?;
        let noise = |piece: &Vec<Vec<f64>>| {
            let half = (piece.len() - 1) as f64;
            noise_in(&course_of(piece), &[], half, path.roots.len(), products)
        };
        let noises = self.measured.iter().filter_map(noise);
        Ok(noises.max_by(|a, b| a.size.total_cmp(&b.size)))
    }

    /// The noise of a product from Hessians close to the points on both sides.
    /// `None` where it is their rounding.
    /// The mean of the two is off the fit by their noise and by that of the
    /// point: the error of the fit has a node there and nearly cancels. The
    /// geometries are interpolated like the Hessians, because those of the
    /// points are off the orbit by the width of its cells.
    fn probed_noise<P: Pes>(
        &mut self,
        surface: &mut P,
        path: &Path,
        asked: &mut CallCounter,
    ) -> Result<Option<f64>, SiError> {
        // The narrowest piece has the least of the smooth course left beside its fit.
        let width = |piece: &usize| {
            let (low, high) = ends_of(&self.corners, *piece);
            high - low
        };
        let pieces = 0..self.measured.len();
        let Some(piece) = pieces.min_by(|a, b| width(a).total_cmp(&width(b))) else {
            return Ok(None);
        };
        let (count, d) = (self.measured[piece].len(), path.roots.len());
        let ends = ends_of(&self.corners, piece);
        let probes = PROBED_ENTRIES.div_ceil(d * (d + 1) / 2).min(count - 2);
        let nodes = &self.fit.tables[piece].nodes;
        let geometries: Vec<Vec<f64>> = nodes.iter().map(|&node| path.position(node)).collect();
        let geometries = HessianTable::new(nodes.clone(), &slices(&geometries))?;
        let places: Vec<f64> = (1..=probes)
            .map(|probe| ((probe * (count - 1)) / (probes + 1)) as f64)
            .flat_map(|node| [node - PROBE_STEP, node + PROBE_STEP])
            .map(|at| within(ends, cospi_certified(at / (count - 1) as f64)))
            .collect();
        let points: Result<Vec<_>, _> = places.iter().map(|&at| geometries.at(at)).collect();
        let points = points?;
        let products = self.products_at(&points[0])?;
        let hessians = self.measure(surface, &path.roots, &points, asked)?;
        let table = &self.fit.tables[piece];
        let mut squares = 0.0;
        for (places, hessians) in places.chunks_exact(2).zip(hessians.chunks_exact(2)) {
            let mut off = vec![0.0; d * d];
            for (&place, hessian) in places.iter().zip(hessians) {
                for ((off, h), fit) in off.iter_mut().zip(hessian).zip(table.at(place)?) {
                    *off += 0.5 * (h - fit);
                }
            }
            squares += off.iter().map(|off| off * off).sum::<f64>();
        }
        // The symmetric part of the products has this sum of squares, see
        // [`noise_in`], and the mean of the two and the point have 3/2 of that of
        // one.
        let expected = 1.5 * 0.5 * (products * (d + 1) * probes) as f64;
        let size = (squares / expected).sqrt();
        let entries = self.measured.iter().flatten().flatten();
        let largest = entries.fold(0.0_f64, |most, h| most.max(h.abs()));
        Ok((size > PROBE_ROUNDING * EXACT * largest).then_some(size))
    }

    fn redraw(&mut self, path: &Path, draw: u64) -> Result<bool, SiError> {
        let Some(Noise { size, .. }) = self.noise else {
            return Ok(false);
        };
        let free = self.free == Some(true);
        let mut seeds = (0_u64..).map(|j| (draw << 32) ^ j);
        let mut measured = Vec::with_capacity(self.measured.len());
        for (table, piece) in self.fit.tables.iter().zip(&self.measured) {
            let points = piece.iter().zip(&table.nodes).zip(&mut seeds);
            let redrawn = points.map(|((hessian, &node), seed)| {
                with_noise(hessian, &path.position(node), free, size, seed)
            });
            measured.push(redrawn.collect::<Result<Vec<_>, _>>()?);
        }
        self.redrawn = Some(Course::new(&self.corners, &measured)?);
        Ok(true)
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
        let gaps = self.measured[0][0].iter().zip(&other).map(|(a, b)| a - b);
        let noise = blue_norm2(&gaps.collect::<Vec<_>>()) / (axis.len() as f64).sqrt();
        if !noise.is_finite() {
            return Err(SiError::runtime("a repeated product is not finite"));
        }
        Ok(path.roots.iter().map(|root| noise / (root * root)).sum())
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

fn hash_of(x: &[f64]) -> u64 {
    let mut hasher = DefaultHasher::new();
    x.iter().for_each(|value| value.to_bits().hash(&mut hasher));
    hasher.finish()
}

/// The surface along its orbit, with the products answered from the Hessians at
/// a few points of the path.
struct Fitted<'p, P> {
    surface: &'p mut P,
    path: Path,
    fit: HessianFit,
    /// The forces that the determinant asked for, with their question. It can
    /// move the orbit by its last correction, and every set of points moves it to
    /// the same place.
    forces: Vec<(Vec<f64>, u8, PesDeriv)>,
    /// Gradients and products that the surface gave.
    asked: CallCounter,
    /// Whether the noise of the Hessians is charged.
    priced: bool,
    /// What the noise added to the bar in this pass.
    charged: f64,
    /// The surface refused a question about the determinant, or answers with
    /// another step from now on.
    surface_refused: bool,
    /// Geometries that the fit answered for with these points. The direct
    /// determinant takes a Hessian at each of them.
    answered: HashSet<u64>,
    /// The surface has shown the noise beside the points.
    confirmed: bool,
}

impl<'p, P: Pes> Fitted<'p, P> {
    fn new(
        surface: &'p mut P,
        system: &ColdSystem<'_>,
        orbit: &FoundOrbit,
    ) -> Result<Self, SiError> {
        let roots: Vec<f64> = system.masses.iter().map(|mass| mass.sqrt()).collect();
        let (coeff, k_count, map) = orbit.path();
        let path = Path::new(&roots, coeff, k_count, map, LENGTH_SAMPLES, PATH_CELLS)?;
        let free = NodeHessians::turns_freely(&*surface, system.molecule);
        Ok(Self::on(surface, path, free))
    }

    fn on(surface: &'p mut P, path: Path, molecule: bool) -> Self {
        Self {
            path,
            fit: HessianFit::new(molecule),
            surface,
            forces: Vec::new(),
            asked: CallCounter::default(),
            priced: false,
            charged: 0.0,
            surface_refused: false,
            answered: HashSet::new(),
            confirmed: false,
        }
    }

    /// Whether the points so far and those up to `points` on each piece are more
    /// than the direct determinant has times.
    fn is_dearer_with(&self, points: usize) -> bool {
        self.fit.asked_with(points) > self.answered.len()
    }

    fn known(&self, xs: &[f64], deriv: u8) -> Option<PesDeriv> {
        let mut forces = self.forces.iter();
        let known = forces.find(|(at, order, _)| *order == deriv && at == xs);
        known.map(|(_, _, answer)| answer.clone())
    }

    fn keep(&mut self, xs: &[f64], n_geom: usize, deriv: u8, answer: &PesDeriv) {
        self.asked.add(n_geom, deriv.min(1));
        self.forces.push((xs.to_vec(), deriv, answer.clone()));
    }

    fn measure(&mut self, nodes: usize) -> Result<(), SiError> {
        self.answered.clear();
        self.surface.set_phase(Phase::Hill);
        self.fit
            .refine(&mut *self.surface, &self.path, nodes, &mut self.asked)
            .inspect_err(|_| self.surface_refused = true)
    }

    /// The noise of the products beside the points.
    fn probed_noise(&mut self) -> Result<Option<f64>, SiError> {
        self.surface.set_phase(Phase::Hill);
        self.fit
            .probed_noise(&mut *self.surface, &self.path, &mut self.asked)
            .inspect_err(|_| self.surface_refused = true)
    }

    /// Leaves the noise open where the surface does not show as much of it beside
    /// the points. In a short course a corner passes for noise.
    fn confirms_noise(&mut self) -> Result<(), SiError> {
        let short = (self.fit.measured.iter()).all(|piece| piece.len() < POINTS_FOR_CORNERS);
        let Some(noise) = self.fit.noise else {
            return Ok(());
        };
        if noise.open || !short || self.confirmed {
            return Ok(());
        }
        self.confirmed = !self.surface.curvature_without_surface_calls()
            && (self.probed_noise()?).is_some_and(|size| size * LESS_NOISE > noise.size);
        self.fit.noise = Some(Noise {
            open: !self.confirmed,
            ..noise
        });
        Ok(())
    }

    /// Whether the Hessians have noise to charge. While their course does not
    /// tell, a `settled` rate asks the surface.
    fn finds_noise(&mut self, settled: bool) -> Result<bool, SiError> {
        let Some(noise) = self.fit.noise else {
            return Ok(false);
        };
        if noise.open {
            if !settled || self.surface.curvature_without_surface_calls() {
                return Ok(false);
            }
            let size = self.probed_noise()?;
            self.fit.noise = size.map(|size| Noise {
                size: size.min(noise.size),
                open: false,
            });
        }
        Ok(self.fit.noise.is_some())
    }
}

/// It draws other noise for [`Pes::independent_product`] itself and asks the
/// surface for none, so [`Pes::measure_again`], [`Pes::noise_is_open`],
/// [`Pes::expect_hessians`] and [`Pes::expect_jumps`] keep their defaults.
impl<P: Pes> Pes for Fitted<'_, P> {
    fn settled(&mut self, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        self.surface.settled(x)
    }

    fn check_orbit(&mut self, at: &dyn Fn(f64) -> Vec<f64>) -> Result<(), SiError> {
        self.surface.check_orbit(at)
    }

    /// The Hessians of the fit are made of the products of the surface, so
    /// different steps of those scatter in it too. No more points are measured
    /// after that: their Hessians would have another step than the rest.
    fn shorten_a_mixed_step(&mut self) -> Result<bool, SiError> {
        let shorter = self.surface.shorten_a_mixed_step()?;
        self.surface_refused |= shorter;
        Ok(shorter)
    }

    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        if let Some(answer) = self.known(xs, deriv) {
            return answer;
        }
        let answer = self.surface.evaluate(xs, n_geom, n_dof, deriv);
        self.keep(xs, n_geom, deriv, &answer);
        answer
    }

    fn try_evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<PesDeriv, SiError> {
        if let Some(answer) = self.known(xs, deriv) {
            return Ok(answer);
        }
        let answer = self
            .surface
            .try_evaluate(xs, n_geom, n_dof, deriv)
            .inspect_err(|_| self.surface_refused = true)?;
        self.keep(xs, n_geom, deriv, &answer);
        Ok(answer)
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let first = self.fit.fit.at != x;
        if let Some(product) = self.fit.fit.product(&self.path, x, v)? {
            if first {
                self.answered.insert(hash_of(x));
            }
            return Ok(product);
        }
        self.asked.add_products(1);
        self.surface
            .product(x, v)
            .inspect_err(|_| self.surface_refused = true)
    }

    /// `None` until [`Self::redraw_noise`] is asked, which happens on an accepted
    /// table. A table that stalls then goes on to a finer grid as in the rate
    /// without noise, and its time steps are not charged as noise.
    fn independent_product(&mut self, x: &[f64], v: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        match &mut self.fit.redrawn {
            Some(redrawn) if self.priced => redrawn.product(&self.path, x, v),
            _ => Ok(None),
        }
    }

    fn redraw_noise(&mut self, draw: u64) -> bool {
        self.priced && self.fit.redraw(&self.path, draw).unwrap_or(false)
    }

    fn product_noise(&self) -> Option<f64> {
        let noise = self.fit.noise.filter(|_| self.priced)?;
        Some(noise.size)
    }

    fn charge_noise(&mut self, noise: f64) {
        self.charged = noise;
    }

    /// The fit has no jet, so the determinant reads [`Self::product`].
    fn has_directional_second_derivative(&self) -> bool {
        false
    }

    fn curvature_without_surface_calls(&self) -> bool {
        true
    }

    fn curvature_depends_on_phase(&self) -> bool {
        self.surface.curvature_depends_on_phase()
    }

    fn values_without_surface_calls(&self) -> bool {
        self.surface.values_without_surface_calls()
    }

    fn set_phase(&mut self, phase: Phase) {
        self.surface.set_phase(phase);
    }

    fn generation(&self) -> u64 {
        self.surface.generation()
    }

    fn spatial_dimension(&self) -> Option<usize> {
        self.surface.spatial_dimension()
    }

    fn periodic(&self) -> bool {
        self.surface.periodic()
    }

    fn rigid_symmetry(&self, x: &[f64], masses: &[f64]) -> Result<RigidSymmetry, SiError> {
        self.surface.rigid_symmetry(x, masses)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cold::{cold_ln_kappa_with_options, CertifyOptions};
    use crate::hill::LN_KAPPA_CERTIFICATION_BAR;
    use crate::pes::DirectionalProduct;
    use crate::{coupled_masses, dense_hessian, directional_force, CoupledWell, Dual, KB_DEFAULT};
    use rgsafemath_core::dot2;

    const LEVELS: [usize; 7] = [5, 9, 17, 33, 65, 129, 257];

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
            // Two products at each point, and at two places beside four of them.
            assert_eq!(rate.det_hvps, 2 * (found.nodes as u64 + 8));
            assert_eq!(found.noise, 0.0);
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

    /// A surface that can always take a shorter step.
    struct Shortened;

    impl Pes for Shortened {
        fn evaluate(&mut self, _: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            unreachable!()
        }

        fn shorten_a_mixed_step(&mut self) -> Result<bool, SiError> {
            Ok(true)
        }
    }

    #[test]
    fn a_shorter_step_ends_the_points() {
        let map = ChirpMap::plain(0.5 * PI).expect("map");
        let path = Path::new(&[1.0], &[0.0, 1.0], 2, map, 2_000, 400).expect("path");
        let mut surface = Shortened;
        let mut fitted = Fitted::on(&mut surface, path, false);
        assert!(!fitted.surface_refused);
        assert!(fitted.shorten_a_mixed_step().expect("an answer"));
        assert!(fitted.surface_refused);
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

    /// [`CoupledWell`] with a symmetric noise matrix for each geometry, the same
    /// one for a repeated question.
    struct Noisy<P> {
        well: P,
        size: f64,
        seed: u64,
    }

    impl<P: Pes> Pes for Noisy<P> {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            self.well.evaluate(xs, n_geom, n_dof, deriv)
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            self.well.directional(x, v)
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let mut product = self.well.product(x, v)?;
            let places = x.iter().fold(0_u64, |bits, x| {
                (bits.rotate_left(29) ^ x.to_bits()).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            });
            let state = places.wrapping_add(self.seed);
            let noise = with_noise(&vec![0.0; x.len().pow(2)], x, false, self.size, state)?;
            for (value, row) in product.iter_mut().zip(noise.chunks_exact(v.len())) {
                *value += dot2(row, v);
            }
            Ok(product)
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    #[test]
    fn the_bar_holds_the_noise_of_the_hessians() {
        proton(|system, beta| {
            let run = |size, seed| {
                let mut surface = Noisy {
                    well: CoupledWell::new(1.0),
                    size,
                    seed,
                };
                cold_ln_kappa_interpolated(&mut surface, system, beta, ColdOptions::default())
                    .expect("interpolated rate")
            };
            let exact = run(0.0, 0);
            assert_eq!(exact.noise, 0.0);
            for (size, beyond) in [(1.0e-6, 0), (1.0e-5, 4)] {
                let mut outside_without = 0;
                for seed in 1..=8 {
                    let found = run(size, seed);
                    let miss = (found.rate.log_kappa - exact.rate.log_kappa).abs();
                    let bar = found.rate.bar;
                    assert!(miss <= bar, "{size:e}, {seed}: {miss:.3e} beside {bar:.3e}");
                    assert!(found.noise > 0.0 && found.nodes <= 65);
                    let without = bar - found.noise.max(found.change) + found.change;
                    outside_without += u32::from(miss > without);
                }
                assert!(outside_without >= beyond, "{size:e}: {outside_without}");
            }
        });
    }

    /// A second way to a product from the start would let a table that only
    /// stalls pass for a noisy one.
    #[test]
    fn other_noise_answers_only_once_it_is_drawn() {
        let mut surface = Noisy {
            well: CoupledWell::new(1.0),
            size: 1.0e-5,
            seed: 1,
        };
        let coeff = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let map = ChirpMap::plain(0.5 * PI).expect("map");
        let path = Path::new(&[1.0, 1.0], &coeff, 3, map, 2_000, 400).expect("path");
        let mut fitted = Fitted::on(&mut surface, path, false);
        fitted.priced = true;
        fitted.measure(17).expect("points");
        fitted.fit.noise = Some(Noise {
            size: 1.0e-5,
            open: false,
        });
        let mut product = |draw: Option<u64>| {
            let drawn = draw.map(|draw| fitted.redraw_noise(draw));
            assert_ne!(drawn, Some(false));
            fitted
                .independent_product(&[0.3, 0.0], &[1.0, 0.0])
                .expect("a product")
        };
        assert_eq!(product(None), None);
        let first = product(Some(1)).expect("other noise");
        assert_ne!(product(Some(2)).expect("other noise"), first);
        fitted.priced = false;
        assert!(!fitted.redraw_noise(1));
    }

    #[test]
    fn noise_above_its_limit_is_refused() {
        proton(|system, beta| {
            let mut surface = Noisy {
                well: CoupledWell::new(1.0),
                size: 1.0e-3,
                seed: 1,
            };
            let refused =
                cold_ln_kappa_interpolated(&mut surface, system, beta, ColdOptions::default());
            let refused = refused.expect_err("too much noise").to_string();
            assert!(refused.contains("product_noise"), "{refused}");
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

    const WAVENUMBER: f64 = 1.0 / 219_474.631_363_2;

    /// An Eckart barrier along `x` and a vibration along `y`, whose spring
    /// constant falls by the part `depth` of it at some places on the `x` axis.
    struct SoftPlace {
        frequency: f64,
        places: &'static [f64],
        width: f64,
        depth: f64,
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
            let mut soft = [0.0; 3];
            for place in self.places {
                for (sum, part) in soft.iter_mut().zip(bell(x - place, self.width)) {
                    *sum -= self.depth * part;
                }
            }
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

    const OVER_THE_SOFT_PLACE: ColdSystem<'static> = ColdSystem {
        masses: &PROTONS,
        x_ts: &[0.0, 0.0],
        e_ts: BARRIER,
        molecule: false,
        periodic: false,
    };

    /// Asserts that the interpolated rate over the barrier with a soft place beside
    /// its top has the direct one inside its bar.
    fn meets_the_direct_rate(wavenumber: f64, width: f64, temperature: f64, target: f64) {
        let system = OVER_THE_SOFT_PLACE;
        let beta = 1.0 / (KB_DEFAULT * temperature);
        let mut surface = SoftPlace {
            frequency: wavenumber * WAVENUMBER,
            places: &[0.1],
            width,
            depth: 0.6,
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

    /// The vibration is unstable at both ends of the path. Its two negative modes
    /// are even in time, so the determinant has the sign that it has for one.
    #[test]
    fn an_index_that_the_determinant_does_not_show_is_refused() {
        let system = OVER_THE_SOFT_PLACE;
        let beta = 1.0 / (KB_DEFAULT * 200.0);
        let mut surface = SoftPlace {
            frequency: 1500.0 * WAVENUMBER,
            places: &[-0.7, 0.7],
            width: 0.25,
            depth: 2.0,
        };
        let mut options = ColdOptions::default();
        let orbit = FoundOrbit::with_options(&mut surface, &system, beta, &mut options)
            .expect("the path along the axis");
        let rate = orbit.rate_of_index_one(&mut surface, &system, beta, &options);
        assert!(rate.is_ok(), "{:?}", rate.err());

        let direct =
            cold_ln_kappa_with_options(&mut surface, &system, beta, ColdOptions::default());
        let found = cold_ln_kappa_interpolated(&mut surface, &system, beta, ColdOptions::default());
        for refused in [direct.err(), found.err()] {
            assert!(
                matches!(
                    refused,
                    Some(SiError::Index {
                        expected: 1,
                        found: 3,
                        ..
                    })
                ),
                "{refused:?}"
            );
        }
    }

    #[test]
    fn few_points_do_not_refuse_an_index_of_zero() {
        for (refusal, few) in [
            (SiError::index(1, 3), true),
            (SiError::index(1, 2), true),
            (SiError::index(1, 0), false),
            (SiError::unresolved_morse(0, 1, 1.0e-12, 1.0e-14), false),
        ] {
            assert_eq!(wrong_index_is_final(&refusal, 33), few, "{refusal:?}");
            assert!(wrong_index_is_final(&refusal, 65), "{refusal:?}");
        }
    }

    /// The index is tested on the points of the accepted rate alone, and its
    /// condition number is the one of the direct route.
    #[test]
    fn an_accepted_rate_has_the_index_of_the_direct_one() {
        proton(|system, beta| {
            let mut well = CoupledWell::new(1.0);
            let direct =
                cold_ln_kappa_with_options(&mut well, system, beta, ColdOptions::default())
                    .expect("direct rate");
            let found = cold_ln_kappa_interpolated(&mut well, system, beta, ColdOptions::default())
                .expect("interpolated rate");
            let (here, there) = (found.rate.morse_hessian_cond, direct.morse_hessian_cond);
            assert!(there > 1.0, "{there:.6e}");
            assert!(
                (here / there - 1.0).abs() < 1.0e-3,
                "{here:.6e} beside {there:.6e}"
            );
            assert_eq!(found.rate.morse_kink_schur, direct.morse_kink_schur);
        });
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
            let change = |change| Change { change, noise: 0.0 };
            assert!(settled(
                rate.clone(),
                9,
                change(0.5 * room),
                0,
                LN_KAPPA_CERTIFICATION_BAR
            )
            .is_ok());
            assert!(settled(
                rate.clone(),
                9,
                change(2.0 * room),
                0,
                LN_KAPPA_CERTIFICATION_BAR
            )
            .is_err());
            assert!(settled(
                rate.clone(),
                9,
                change(f64::NAN),
                0,
                LN_KAPPA_CERTIFICATION_BAR
            )
            .is_err());
            // Noise may take the bar above the limit, and the larger one counts.
            let noisy = Change {
                change: 0.5 * room,
                noise: 2.0 * room,
            };
            let found = settled(rate.clone(), 9, noisy, 0, LN_KAPPA_CERTIFICATION_BAR)
                .expect("a noisy rate");
            assert!(found.rate.bar > LN_KAPPA_CERTIFICATION_BAR);
            assert!((found.rate.det_bar - rate.det_bar - noisy.noise).abs() < 1e-12);
        });
    }

    #[test]
    fn the_hessian_goes_on_past_a_turning_point() {
        // x = cos φ, so the path starts at x = 1.
        let map = ChirpMap::plain(0.5 * PI).expect("map");
        let path = Path::new(&[1.0], &[0.0, 1.0], 2, map, 2_000, 400).expect("path");
        let hessian = |u: f64| 1.0 + u + u * u * u;
        let nodes = chebyshev_lobatto(17);
        let measured: Vec<Vec<f64>> = nodes.iter().map(|&u| vec![hessian(u)]).collect();
        let mut fit = Course::new(&[], &[measured]).expect("table");
        let mut at = |x: f64| fit.product(&path, &[x], &[1.0]).expect("product");
        for beyond in [1.0e-6, 1.0e-4, 5.0e-3] {
            for side in [-1.0, 1.0] {
                let u = side * (1.0 + beyond);
                let found = at(-u).expect("next to the path")[0];
                // The ends of the cells are placed to about 1e-4 of a cell. A
                // Hessian that stays constant past the end misses by 4 `beyond`.
                let miss = (found - hessian(u)).abs();
                assert!(miss < 1.0e-3 * beyond, "{u}: {miss:e}");
            }
        }
    }

    #[test]
    fn a_turn_far_past_the_measured_path_is_refused() {
        let map = ChirpMap::plain(0.5 * PI).expect("map");
        let path = Path::new(&[1.0], &[0.0, 1.0], 2, map, 2_000, 400).expect("path");
        for &points in &LEVELS {
            // The measured values that grow fastest behind the end.
            let sign = |j: usize| if j % 2 == 0 { 1.0 } else { -1.0 };
            let measured: Vec<Vec<f64>> = (0..points).map(|j| vec![sign(j)]).collect();
            let mut fit = Course::new(&[], &[measured]).expect("table");
            let degree = (points - 1) as f64;
            for side in [-1.0, 1.0] {
                let mut at = |reaches: f64| {
                    let x = side * (1.0 + reaches * 2.0 / (degree * degree));
                    fit.product(&path, &[x], &[1.0])
                };
                for reaches in [0.0, 0.5, 0.99] {
                    let found = at(reaches).expect("a Hessian").expect("on the path")[0];
                    assert!(found.abs() < 2.0_f64.cosh(), "{points}, {reaches}: {found}");
                }
                for reaches in [1.01, 3.0, 100.0] {
                    let refusal = at(reaches).expect_err("too far").to_string();
                    assert!(refusal.contains("use the direct determinant"), "{refusal}");
                }
            }
        }
    }

    /// A short piece beside a corner has its points closer together, and what
    /// they say of a place past the end gets worse in a shorter distance.
    #[test]
    fn a_short_piece_is_read_past_its_end_by_its_own_length() {
        // x = cos φ, so the path starts at x = 1.
        let map = ChirpMap::plain(0.5 * PI).expect("map");
        let path = Path::new(&[1.0], &[0.0, 1.0], 2, map, LENGTH_SAMPLES, PATH_CELLS);
        let path = path.expect("path");
        let points = 17;
        let sign = |j: usize| if j % 2 == 0 { 1.0 } else { -1.0 };
        let steepest: Vec<Vec<f64>> = (0..points).map(|j| vec![sign(j)]).collect();
        let hessian = |u: f64| 1.0 + u + u * u * u;
        let degree = (points - 1) as f64;
        for (corner, side) in [(0.96, 1.0), (-0.96, -1.0), (0.96, -1.0)] {
            let half = 0.5 * (1.0 - corner * side);
            let place = |reaches: f64| side * (1.0 + reaches * half * 2.0 / (degree * degree));
            let read = |fit: &mut Course, reaches: f64| {
                let found = fit.product(&path, &[-place(reaches)], &[1.0]);
                found.map(|product| product.expect("on the path")[0])
            };
            let mut fit = Course::new(&[corner], &[steepest.clone(), steepest.clone()]);
            let fit = fit.as_mut().expect("tables");
            for reaches in [0.0, 0.5, 0.9] {
                let found = read(fit, reaches).expect("a Hessian");
                assert!(found.abs() < 2.0_f64.cosh(), "{corner} {reaches}: {found}");
            }
            for reaches in [1.1, 3.0, 40.0] {
                let refusal = read(fit, reaches).expect_err("too far").to_string();
                assert!(refusal.contains("use the direct determinant"), "{refusal}");
            }
            let smooth = [0, 1].map(|piece| {
                let points = points_of(&[corner], piece, points).into_iter();
                points.map(|u| vec![hessian(u)]).collect()
            });
            let mut fit = Course::new(&[corner], &smooth).expect("tables");
            let miss = (read(&mut fit, 0.9).expect("a Hessian") - hessian(place(0.9))).abs();
            assert!(
                miss < 0.02 * (place(0.9).abs() - 1.0),
                "{corner} {side}: {miss:e}"
            );
        }
    }

    /// `V(x) = h exp(-u² - 2u⁴)`, `u = x/a`, with its crossover at 300 K.
    struct SteepBarrier;

    impl SteepBarrier {
        const TOP: f64 = 2.0 * KB_DEFAULT * 300.0;

        /// `V` and its first four derivatives.
        fn jet(x: f64) -> [f64; 5] {
            let width = 2.0 / (PI * (2.0 * Self::TOP).sqrt());
            let u = x / width;
            let exponent = [
                -2.0 * u - 8.0 * u.powi(3),
                -2.0 - 24.0 * u * u,
                -48.0 * u,
                -48.0,
            ];
            let mut jet = [
                Self::TOP * (-u * u - 2.0 * u.powi(4)).exp(),
                0.0,
                0.0,
                0.0,
                0.0,
            ];
            for n in 0..4 {
                let mut binomial = 1.0;
                for k in 0..=n {
                    jet[n + 1] += binomial * exponent[k] * jet[n - k];
                    binomial *= (n - k) as f64 / (k + 1) as f64;
                }
            }
            std::array::from_fn(|n| jet[n] / width.powi(n as i32))
        }
    }

    impl Pes for SteepBarrier {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, deriv: u8) -> PesDeriv {
            let jets: Vec<_> = xs.iter().map(|&x| Self::jet(x)).collect();
            PesDeriv {
                energy: jets.iter().map(|jet| jet[0]).collect(),
                gradient: (deriv > 0).then(|| jets.iter().map(|jet| jet[1]).collect()),
                hessian: None,
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let (jet, v) = (Self::jet(x[0]), v[0]);
            Ok(DirectionalProduct {
                value: vec![jet[2] * v],
                cubic: vec![jet[3] * v * v],
                quartic: vec![jet[4] * v * v * v],
                ops: 60,
                scale: jet[2..].iter().fold(0.0, |most, term| term.abs().max(most)),
            })
        }
    }

    /// The determinant moves this orbit, and it then turns 8e-6 of the path past
    /// the ends of the one with the measured Hessians.
    #[test]
    fn an_orbit_that_turns_past_the_measured_path_has_a_rate() -> Result<(), SiError> {
        let system = ColdSystem {
            masses: &[1.0],
            x_ts: &[0.0],
            e_ts: SteepBarrier::TOP,
            molecule: false,
            periodic: false,
        };
        let beta = 1.0 / (KB_DEFAULT * 59.6);
        let usual = ColdOptions::default;
        let direct = cold_ln_kappa_with_options(&mut SteepBarrier, &system, beta, usual())?;
        let found = cold_ln_kappa_interpolated(&mut SteepBarrier, &system, beta, usual())?;
        let miss = (found.rate.log_kappa - direct.log_kappa).abs();
        assert!(miss < 1.0e-6, "{miss:e}");
        assert!(
            found.rate.bar <= LN_KAPPA_CERTIFICATION_BAR,
            "{:e}",
            found.rate.bar
        );
        Ok(())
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

    /// The barrier `V / (1 + q + c q²)` with `q = (x / a)²`.
    struct Lorentzian {
        height: f64,
        width: f64,
        quartic: f64,
    }

    impl Pes for Lorentzian {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, deriv: u8) -> PesDeriv {
            let at = |x: &f64| {
                let q = (x / self.width).powi(2);
                1.0 / (1.0 + q + self.quartic * q * q)
            };
            let slope = |x: &f64| {
                let steep = 1.0 + 2.0 * self.quartic * (x / self.width).powi(2);
                -2.0 * self.height * x / self.width.powi(2) * steep * at(x).powi(2)
            };
            PesDeriv {
                energy: xs.iter().map(|x| self.height * at(x)).collect(),
                gradient: (deriv > 0).then(|| xs.iter().map(slope).collect()),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let q = (x[0] / self.width).powi(2);
            let below = 1.0 + q + self.quartic * q * q;
            let steep = 1.0 + 2.0 * self.quartic * q;
            let curvature = 2.0 * self.height / (self.width * below).powi(2)
                * (4.0 * q * steep * steep / below - steep - 4.0 * self.quartic * q);
            Ok(vec![curvature * v[0]])
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// Here 17 points change `ln κ` by 4e-7 against 9 points and are still
    /// 1.3e-4 off.
    #[test]
    fn a_change_that_is_small_by_chance_does_not_settle() {
        let (opacity, crossover, kelvin) = (2.5906, 1132.66, 336.24);
        let height = opacity * KB_DEFAULT * crossover;
        let mut barrier = Lorentzian {
            height,
            width: (2.0 * height).sqrt() / (2.0 * PI * KB_DEFAULT * crossover),
            quartic: 0.0,
        };
        let system = ColdSystem {
            masses: &[1.0],
            x_ts: &[0.0],
            e_ts: height,
            molecule: false,
            periodic: false,
        };
        let beta = 1.0 / (KB_DEFAULT * kelvin);
        let strict = ColdOptions {
            certify: CertifyOptions {
                strict: true,
                jacobi_flow: false,
            },
            ..ColdOptions::default()
        };
        let exact = cold_ln_kappa_with_options(&mut barrier, &system, beta, strict)
            .expect("strict rate")
            .log_kappa;
        let found = cold_ln_kappa_interpolated(&mut barrier, &system, beta, ColdOptions::default())
            .expect("interpolated rate");
        let miss = (found.rate.log_kappa - exact).abs();
        assert!(
            miss <= found.rate.bar,
            "{miss:.3e} beside {:.3e}",
            found.rate.bar
        );
        assert!(found.nodes > 17, "{}", found.nodes);
    }

    /// In about one draw of the noise in five the estimate of what 33 points
    /// leave out is below the noise. With more points the time steps do not
    /// converge over it. Which draws those are depends on the rounding of the
    /// machine, and without the rule there are none.
    #[test]
    fn noise_above_what_is_left_asks_for_no_more_points() {
        let (opacity, crossover, kelvin) = (8.6741, 1366.712, 365.653686);
        let height = opacity * KB_DEFAULT * crossover;
        let width = (2.0 * height).sqrt() / (2.0 * PI * KB_DEFAULT * crossover);
        let system = ColdSystem {
            masses: &[1.0],
            x_ts: &[0.0],
            e_ts: height,
            molecule: false,
            periodic: false,
        };
        let beta = 1.0 / (KB_DEFAULT * kelvin);
        let run = |size: f64, seed: u64| {
            let mut surface = Noisy {
                well: Lorentzian {
                    height,
                    width,
                    quartic: 1.0,
                },
                size: size * height / width.powi(2),
                seed,
            };
            cold_ln_kappa_interpolated(&mut surface, &system, beta, ColdOptions::default())
        };
        let exact = run(0.0, 0).expect("a rate").rate.log_kappa;
        let found = (1..=60)
            .filter_map(|seed| run(1.0e-4, seed).ok())
            .inspect(|found| {
                let miss = (found.rate.log_kappa - exact).abs();
                assert!(miss <= found.rate.bar, "{miss:e}");
            })
            // The direct determinant in place of the points has no noise here.
            .find(|found| found.nodes == 33 && found.noise > 0.0 && found.change <= found.noise);
        assert!(found.is_some(), "no draw that 33 points settle");
    }

    /// The barrier `V / (1 + (x / a)²)` with a mode across it whose curvature and
    /// its slope are `across` at `x`.
    struct Across {
        barrier: Lorentzian,
        across: fn(f64) -> [f64; 2],
        hessians: u64,
    }

    impl Pes for Across {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, _: usize, deriv: u8) -> PesDeriv {
            let along: Vec<f64> = xs.iter().step_by(2).copied().collect();
            let mut out = self.barrier.evaluate(&along, n_geom, 1, deriv);
            let mut gradient = Vec::with_capacity(xs.len());
            for (j, x) in xs.chunks_exact(2).enumerate() {
                let [curvature, slope] = (self.across)(x[0]);
                out.energy[j] += 0.5 * curvature * x[1] * x[1];
                if let Some(along) = &out.gradient {
                    gradient.push(along[j] + 0.5 * slope * x[1] * x[1]);
                    gradient.push(curvature * x[1]);
                }
            }
            out.gradient = (deriv > 0).then_some(gradient);
            out
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let along = self.barrier.product(&x[..1], &v[..1])?[0];
            let [curvature, slope] = (self.across)(x[0]);
            let mixed = slope * x[1];
            Ok(vec![along + mixed * v[1], mixed * v[0] + curvature * v[1]])
        }

        fn whole_hessian(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
            self.hessians += 1;
            let [first, second] = [self.product(x, &[1.0, 0.0])?, self.product(x, &[0.0, 1.0])?];
            Ok(Some(vec![first[0], second[0], first[1], second[1]]))
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// The interpolated and the direct rate of an [`Across`] at 1.6 times the
    /// inverse temperature of its crossover, each with the Hessians it took.
    fn rates_across(across: fn(f64) -> [f64; 2]) -> (InterpolatedRate, u64, ColdRate, u64) {
        let height = 8.0;
        let surface = || Across {
            barrier: Lorentzian {
                height,
                width: (2.0 * height).sqrt() / (2.0 * PI),
                quartic: 0.0,
            },
            across,
            hessians: 0,
        };
        let system = ColdSystem {
            masses: &[1.0, 1.0],
            x_ts: &[0.0, 0.0],
            e_ts: height,
            molecule: false,
            periodic: false,
        };
        let mut direct = surface();
        let exact = cold_ln_kappa_with_options(&mut direct, &system, 1.6, Default::default())
            .expect("direct rate");
        let mut fitted = surface();
        let found = cold_ln_kappa_interpolated(&mut fitted, &system, 1.6, Default::default())
            .expect("interpolated rate");
        let miss = (found.rate.log_kappa - exact.log_kappa).abs();
        let bar = found.rate.bar + exact.bar;
        assert!(miss <= bar, "{miss:.3e} beside {bar:.3e}");
        (found, fitted.hessians, exact, direct.hessians)
    }

    /// The orbit passes the corner once, away from its middle and its ends.
    #[test]
    fn the_points_split_at_a_corner_of_the_curvature() {
        let (found, asked, _, direct) = rates_across(|x| {
            let from_the_corner = x - 0.15;
            let side = from_the_corner.signum();
            [40.0 + 60.0 * from_the_corner.abs(), 60.0 * side]
        });
        assert_eq!(found.direct, None);
        assert!(found.change <= 1.0e-3, "{:.3e}", found.change);
        assert!(4 * asked < 3 * direct, "{asked} {direct}");
    }

    /// A curvature with more detail than points: the direct determinant answers
    /// before the points cost more than it does.
    #[test]
    fn the_surface_answers_where_the_points_do_not_settle() {
        let (found, asked, exact, direct) =
            rates_across(|x| [40.0 + 4.0 * (60.0 * x).sin(), 240.0 * (60.0 * x).cos()]);
        assert!(found.direct.is_some(), "{} points", found.nodes);
        assert_eq!((found.change, found.noise), (0.0, 0.0));
        assert_eq!(found.rate.log_kappa.to_bits(), exact.log_kappa.to_bits());
        assert_eq!(found.rate.bar.to_bits(), exact.bar.to_bits());
        assert!(asked <= 2 * direct, "{asked} {direct}");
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
            // Twelve products at each point and at the two that show their noise,
            // and one that shows that the six rigid motions are free.
            assert_eq!(found.rate.det_hvps, 12 * (found.nodes as u64 + 2) + 1);
            assert_eq!(found.noise, 0.0);
        }
    }
}
