//! The cold rate with its fluctuation Hessians interpolated along the orbit.
//!
//! The Morse index, the turning-point modes and the sector determinant of
//! [`cold_ln_kappa_with_options`](crate::cold_ln_kappa_with_options) ask the
//! surface for a Hessian-vector product at every time step and direction. The
//! Hessian depends on the time only through the place on the path, and it is
//! smooth in the mass-weighted length of the path. This route measures it at
//! nested Chebyshev–Lobatto points of that length, interpolates it with the
//! barycentric formula (Berrut and Trefethen, SIAM Review 46, 2004,
//! doi:10.1137/S0036144502417715), and doubles the points until `ln κ` settles.
//! Where the curvature has a corner the points on both sides of it get a formula
//! each. Where more points would cost more than the direct determinant, or do
//! not help, the surface answers for the determinant of the same orbit.
//!
//! The change of `ln κ` at the last doubling joins the bar. It is an estimate
//! and not a bound: a feature of the curvature that is narrower than the
//! spacing of the points is not seen.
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
//! The orbit search is the one of the caller's [`ColdCurvature`]. Its surface
//! answers are kept and replayed when the determinant is formed again on more
//! points, so the search is paid once.

use std::cell::RefCell;
use std::collections::HashSet;
use std::f64::consts::PI;
use std::hash::{DefaultHasher, Hash, Hasher};

use rgsafemath_core::{blue_norm2, dot2, Neumaier};
use serde::{Deserialize, Serialize};

use crate::bound::{add_bar, publish_cold_split, widen_bar, ColdBarSplit};
use crate::chirp::ChirpMap;
use crate::cold::leave::{self, NearOrbit};
use crate::cold::{
    CountedPes, orbit_rate, ColdCurvature, ColdFluctuation, ColdOptions, ColdRate, ColdSystem,
};
use crate::error::SiError;
use crate::node_hessians::{corners_of, noise_in, with_noise, Noise, EXACT, POINTS_FOR_CORNERS};
use crate::orbit_hessians::{self, LastOrbit, Missed};
use crate::pes::{measured_hessians, DirectionalProduct, Pes, PesDeriv, Phase};
use crate::quad::{barycentric_weights, lagrange_cardinals};
use crate::rigid::RigidSymmetry;
use crate::sector_det::{self, SectorOptions};

/// Points at first. The even points of a level are the level before.
const FIRST_POINTS: usize = 9;

/// Most points between two corners or turning points.
const MOST_POINTS: usize = 257;

/// Points between two corners at first.
const POINTS_BESIDE_CORNERS: usize = 17;

/// Points on each side that say where a corner is.
const POINTS_TO_A_CORNER: usize = 8;

/// Places tried between the two points around a corner.
const CORNER_PLACES: usize = 1_000;

/// Largest accepted change of `ln κ` at a doubling, as a part of the largest
/// bar.
const SETTLED: f64 = 0.1;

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
/// on it is returned when the level before refused as well.
const TRUSTED_REFUSAL: usize = 65;

/// Samples of the path that measure its length.
const LENGTH_SAMPLES: usize = 20_000;

/// Cells of equal length that locate a geometry on the path.
const PATH_CELLS: usize = 4_000;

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
    /// among them.
    pub rate: ColdRate,
    /// Points on the path where the Hessian was measured.
    pub nodes: usize,
    /// `|Δ ln κ|` between the last two sets of points, or what more points may
    /// still change where the Hessians between them tell of more.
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
/// The surface has to give the same answer to the same question, because the
/// answers of the orbit search are used again. The strict route, the Jacobi
/// flow, carried curvature and the Dirichlet-to-Neumann determinant are
/// refused: they need the surface's own curvature or were not tested here.
///
/// Where the interpolation gives no rate, because `ln κ` still changes at 257
/// points or the determinant is refused, the determinant of the same orbit is
/// taken from the surface, [`InterpolatedRate::direct`]. Its refusal is then that
/// of the direct route.
pub fn cold_ln_kappa_interpolated<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    options: ColdOptions<'_>,
) -> Result<InterpolatedRate, SiError> {
    let missed = Missed::Searched;
    interpolated_with_orbit(pes, system, beta, options, missed, None, |_, _, _| Ok(()))
}

/// [`cold_ln_kappa_interpolated`] that hands out the orbit before each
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
    start: Option<&NearOrbit>,
    most: Option<usize>,
    mut observe: impl FnMut(&[f64], usize, ChirpMap) -> Result<(), SiError>,
) -> Result<InterpolatedRate, SiError> {
    // One type for every surface, so that the solver is compiled once for them.
    let mut surface: &mut dyn Pes = pes;
    let session = RefCell::new(Session::new(&mut surface, system.masses));
    let (refused, wide) =
        match on_points(&session, system, beta, options, start, most, &mut observe) {
            Err(error) if most.is_none() && session.borrow().has_orbit() => (error, None),
            Err(error) => return Err(error),
            Ok(found) => {
                // The bar has room for the scatter of products with different steps, too. One step
                // leaves less, where a shorter one fits the whole orbit.
                let quiet = SectorOptions {
                    noisy_forces: found.rate.force_noise.is_some(),
                    ..Default::default()
                };
                let limit = quiet.noise_limit();
                match sector_det::within_noise_limit(found.rate.det_levels, found.noise, limit) {
                    Err(error)
                        if most.is_some() || session.borrow_mut().shorten_a_mixed_step()? =>
                    {
                        return Err(error);
                    }
                    // A jump of the curvature passes for noise in the fit, but not on the surface.
                    Err(error) => (error, Some(found)),
                    Ok(_) => return Ok(found),
                }
            }
        };
    // Products with different steps scatter in the Hessians, and would in the
    // direct determinant. The row starts again when the step became shorter.
    let scatters = refused.has_no_series() || refused.is_product_noise();
    if scatters && session.borrow_mut().shorten_a_mixed_step()? {
        return Err(refused);
    }
    let (nodes, products) = {
        let mut session = session.borrow_mut();
        session.rewind(false);
        session.direct = true;
        (session.fit.points(), session.determinant_products)
    };
    let mut pass = options.reborrow(false);
    let direct = rate_from_or_found(
        &mut Interpolating(&session),
        system,
        beta,
        &mut pass,
        start,
        |coeff, k_count, map| {
            observe(coeff, k_count, map)?;
            session.borrow_mut().leave_the_record();
            Ok(())
        },
    );
    let mut rate = match (direct, wide) {
        (Ok(rate), Some(mut found)) if found.rate.bar <= rate.bar => {
            found.rate.det_hvps += rate.det_hvps;
            found.rate.hvps += rate.det_hvps;
            return Ok(found);
        }
        (Err(SiError::Sector(_)), Some(found)) => return Ok(found),
        (direct, _) => direct?,
    };
    rate.det_hvps += products;
    rate.hvps += products;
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
    session: &RefCell<Session<'_, P>>,
    system: &ColdSystem<'_>,
    beta: f64,
    options: &mut ColdOptions<'_>,
    start: Option<&NearOrbit>,
    most: Option<usize>,
    mut observe: impl FnMut(&[f64], usize, ChirpMap) -> Result<(), SiError>,
) -> Result<InterpolatedRate, SiError> {
    let most = most.map_or(MOST_POINTS, |most| most.min(MOST_POINTS));
    let mut previous: Option<f64> = None;
    let mut trend = Trend::default();
    let mut refusal: Option<SiError> = None;
    let mut first = true;
    let mut points = FIRST_POINTS;
    loop {
        session.borrow_mut().rewind(false);
        let mut pass = options.reborrow(std::mem::take(&mut first));
        let measure = |coeff: &[f64], k_count, map| {
            observe(coeff, k_count, map)?;
            session.borrow_mut().measure(coeff, k_count, map, points)
        };
        let surface = &mut Interpolating(session);
        let attempt = rate_from_or_found(surface, system, beta, &mut pass, start, measure);
        let searched = pass.curvature;
        let nodes = session.borrow().fit.points();
        let mut last_word = None;
        match attempt {
            Ok(rate) => {
                let limit = rate
                    .force_noise
                    .map_or(options.ln_kappa_target, |noise| noise.target);
                let small = |change: f64| change <= SETTLED * limit;
                let mut change = previous.map(|value| (rate.log_kappa - value).abs());
                // Whether the rate may settle on its change without the noise.
                let mut fits = true;
                if change.is_some() {
                    let confirmed = session.borrow_mut().confirms_noise();
                    confirmed.inspect_err(|_| options.curvature = searched)?;
                }
                if let (Some(last), Some(value)) = (change, previous) {
                    // The two last passes gave a rate, so these are their misses.
                    let misses = session.borrow().fit.misses.clone();
                    let [.., miss_before, miss] = misses[..] else {
                        return Err(SiError::runtime("a set of Hessians has no miss"));
                    };
                    trend.add(last, miss);
                    // Points that follow the surface down to its noise have
                    // nothing left between them.
                    if small(last) && !session.borrow().fit.reaches_the_noise() {
                        // More points do not lower a part below the noise, so
                        // the noise has to be known before they are asked for.
                        let asked = session.borrow_mut().finds_noise(true);
                        if asked.is_err() {
                            options.curvature = searched;
                        }
                        asked?;
                        if trend.changes < 2 {
                            let coarser = coarser_rate(session, system, beta, options, start);
                            if let Ok(coarser) = coarser {
                                trend.add((value - coarser).abs(), miss_before);
                            }
                        }
                        let left = trend.left(&misses);
                        // More points lower this part of the bar. It alone is no
                        // reason to refuse the rate.
                        let room = limit.max(limited_bar(&rate, last).total);
                        change = left.map(|left| last.max(left));
                        fits = change.is_some_and(|c| limited_bar(&rate, c).total <= room);
                    }
                }
                let settles = fits && change.is_some_and(small);
                let charged = match change {
                    Some(_) => charged_noise(session, system, beta, options, settles),
                    None => Ok(0.0),
                };
                match charged {
                    Ok(noise) => {
                        if let Some(change) = change.filter(|change| settles || *change <= noise) {
                            let products = session.borrow().determinant_products;
                            let change = Change { change, noise };
                            return settled(rate, nodes, change, products, limit);
                        }
                    }
                    Err(error) => last_word = Some(error),
                }
                previous = Some(rate.log_kappa);
                refusal = None;
            }
            Err(error) => {
                let trusted = session.borrow().fit.measured.len() * points >= TRUSTED_REFUSAL;
                if !session.borrow().has_orbit() || (trusted && refusal.is_some()) {
                    last_word = Some(error);
                } else {
                    refusal = Some(error);
                }
                previous = None;
            }
        }
        if session.borrow().has_orbit() && session.borrow_mut().fit.splits() {
            (previous, refusal, trend) = (None, None, Trend::default());
            points = POINTS_BESIDE_CORNERS;
            continue;
        }
        if let Some(error) = last_word {
            options.curvature = searched;
            return Err(error);
        }
        points = 2 * points - 1;
        let dearer = session.borrow().is_dearer_with(points);
        if dearer || points > most {
            options.curvature = searched;
            let why = if dearer {
                ", and more points cost more than the direct determinant"
            } else {
                ""
            };
            return Err(refusal.unwrap_or_else(|| {
                SiError::coarse(format!(
                    "ln kappa still changes with the Hessians interpolated between {nodes} points \
                     of the orbit{why}"
                ))
            }));
        }
    }
}

fn rate_from_or_found<P: Pes>(
    surface: &mut Interpolating<'_, '_, P>,
    system: &ColdSystem<'_>,
    beta: f64,
    options: &mut ColdOptions<'_>,
    start: Option<&NearOrbit>,
    measure: impl FnMut(&[f64], usize, ChirpMap) -> Result<(), SiError>,
) -> Result<ColdRate, SiError> {
    match start {
        Some(start) => {
            let sector = Default::default();
            leave::rate_from(surface, system, beta, options, start, sector, measure)
        }
        None => orbit_rate(surface, system, beta, options, Default::default(), measure),
    }
}

/// How `ln κ` and the interpolated Hessians changed from one set of points to
/// the next.
///
/// The change of `ln κ` is an integral over the error of the Hessians, which
/// changes its sign along the path. The integral can vanish by chance while the
/// error does not. The miss of the interpolation at the new points has no sign.
#[derive(Default)]
struct Trend {
    /// Changes of `ln κ` so far.
    changes: usize,
    /// The largest change of `ln κ` for the miss that made it.
    sensitivity: f64,
}

impl Trend {
    fn add(&mut self, change: f64, miss: f64) {
        self.changes += 1;
        // The exact Hessians of a harmonic surface have no miss.
        if change > 0.0 && miss > 0.0 {
            self.sensitivity = self.sensitivity.max(change / miss);
        }
    }

    /// What the next set of points may change, if the miss falls by as much as
    /// it did last. A series that converges falls faster at each doubling.
    /// `None` as long as there is no other change to compare with.
    fn left(&self, misses: &[f64]) -> Option<f64> {
        let [.., before, last] = *misses else {
            return None;
        };
        if self.changes < 2 {
            return None;
        }
        Some(if last > 0.0 {
            self.sensitivity * last * (last / before)
        } else {
            0.0
        })
    }
}

/// `ln κ` with every fourth of the Hessians, which is the set of points two
/// levels before. It asks the surface for nothing: where the solver has a new
/// question there is no such rate.
fn coarser_rate<P: Pes>(
    session: &RefCell<Session<'_, P>>,
    system: &ColdSystem<'_>,
    beta: f64,
    options: &mut ColdOptions<'_>,
    start: Option<&NearOrbit>,
) -> Result<f64, SiError> {
    session.borrow_mut().rewind(false);
    let coarser = session.borrow().fit.every(4)?;
    session.borrow_mut().fit.coarser = Some(coarser);
    let rate = rate_from_or_found(
        &mut Interpolating(session),
        system,
        beta,
        &mut options.reborrow(false),
        start,
        |_, _, _| {
            session.borrow_mut().on_orbit = true;
            Ok(())
        },
    );
    session.borrow_mut().fit.coarser = None;
    rate.map(|rate| rate.log_kappa)
}

/// What the noise of the Hessians may do to `ln κ`, from another pass over the
/// same points. Zero where there is none or next to none.
fn charged_noise<P: Pes>(
    session: &RefCell<Session<'_, P>>,
    system: &ColdSystem<'_>,
    beta: f64,
    options: &mut ColdOptions<'_>,
    settles: bool,
) -> Result<f64, SiError> {
    if !session.borrow_mut().finds_noise(settles)? {
        return Ok(0.0);
    }
    session.borrow_mut().rewind(true);
    orbit_rate(
        &mut Interpolating(session),
        system,
        beta,
        &mut options.reborrow(false),
        Default::default(),
        |_, _, _| {
            session.borrow_mut().on_orbit = true;
            Ok(())
        },
    )?;
    // The noise can keep this pass from the last correction of the orbit, and
    // the other parts of its bar are then those of another orbit.
    let noise = session.borrow().charged;
    let counts = noise > NEGLIGIBLE_NOISE * options.ln_kappa_target;
    Ok(if counts { noise } else { 0.0 })
}

/// What the interpolation leaves open in `ln κ`.
#[derive(Clone, Copy)]
struct Change {
    /// The change at the last doubling. The noise is in it.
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
    // The noise has a limit of its own, which its pass has checked.
    let exempt = if explained { noise } else { 0.0 };
    if !split.total.is_finite() || split.total - exempt > limit {
        return Err(SiError::runtime(format!(
            "cold ln kappa bar {:.6e} exceeds certification bar {limit:.6e}",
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
#[derive(Clone)]
pub(crate) struct Path {
    roots: Vec<f64>,
    /// Mass-weighted positions of the cell ends, `(cells + 1) × d`.
    ends: Vec<f64>,
    cell: f64,
}

impl Path {
    pub(crate) fn of_orbit(
        roots: &[f64],
        coeff: &[f64],
        k_count: usize,
        map: ChirpMap,
    ) -> Result<Self, SiError> {
        Self::new(roots, coeff, k_count, map, LENGTH_SAMPLES, PATH_CELLS)
    }

    /// Mass-weighted length of the path.
    pub(crate) fn length(&self) -> f64 {
        self.cell * self.cells() as f64
    }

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
    pub(crate) fn position(&self, u: f64) -> Vec<f64> {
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

    /// The inverse of [`Self::position`]. The path goes straight on at its ends,
    /// so a geometry past a turning point has a place beyond `[-1, 1]`. `None`
    /// for a geometry farther from the path than one cell.
    fn locate(&self, x: &[f64]) -> Option<f64> {
        let cells = self.cells() as f64;
        let (place, across, squared) = self.project(x)?;
        let past = place < 0.0 || place > cells;
        let near = squared <= 4.0 * self.cell * self.cell;
        if !(across <= self.cell * self.cell && (near || past)) {
            return None;
        }
        Some(2.0 * place / cells - 1.0)
    }

    /// The place on the path next to `x`, from -1 to 1.
    pub(crate) fn nearest(&self, x: &[f64]) -> Option<f64> {
        let (place, _, _) = self.project(x)?;
        Some((2.0 * place / self.cells() as f64 - 1.0).clamp(-1.0, 1.0))
    }

    /// The place next to `x` in cells from the start, with the squared distances
    /// to the path and to its nearest cell end.
    fn project(&self, x: &[f64]) -> Option<(f64, f64, f64)> {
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
        let (nearest, squared) = (0..=cells)
            .map(|index| (index, gap(index)))
            .min_by(|a, b| a.1.total_cmp(&b.1))?;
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
        let place = nearest as f64 + (high - low) as f64 * along / chord;
        Some((place, across, squared))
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
        Ok(self
            .entries
            .chunks_exact(cardinals.len())
            .map(|entry| dot2(entry, &cardinals))
            .collect())
    }
}

/// Degree of the polynomials that [`ScatteredTable`] blends.
const BLENDED: usize = 3;

/// Places of a [`ScatteredTable`] closer than this are one.
const SAME_PLACE: f64 = 1e-4;

/// Matrices known at any places of `[-1, 1]`, with the rational interpolant of
/// Floater and Hormann, Numer. Math. 107, 315 (2007), between them. It is smooth
/// and has no poles. A polynomial through all places would swing where they are
/// not Chebyshev points. Beyond the ends the matrices are constant.
pub(crate) struct ScatteredTable {
    places: Vec<f64>,
    weights: Vec<f64>,
    matrices: Vec<Vec<f64>>,
}

impl ScatteredTable {
    pub(crate) fn new(mut known: Vec<(f64, Vec<f64>)>) -> Result<Self, SiError> {
        if known.is_empty() || known.iter().any(|(place, _)| !place.is_finite()) {
            return Err(SiError::value("a table needs finite places"));
        }
        known.sort_by(|a, b| a.0.total_cmp(&b.0));
        known.dedup_by(|a, b| a.0 - b.0 < SAME_PLACE);
        let (places, matrices): (Vec<f64>, Vec<Vec<f64>>) = known.into_iter().unzip();
        let last = places.len() - 1;
        let degree = BLENDED.min(last);
        let weights = (0..=last)
            .map(|k| {
                let sum: f64 = (k.saturating_sub(degree)..=k.min(last - degree))
                    .map(|first| {
                        (first..=first + degree)
                            .filter(|&j| j != k)
                            .map(|j| 1.0 / (places[k] - places[j]).abs())
                            .product::<f64>()
                    })
                    .sum();
                if k % 2 == 0 {
                    sum
                } else {
                    -sum
                }
            })
            .collect();
        Ok(Self {
            places,
            weights,
            matrices,
        })
    }

    pub(crate) fn at(&self, place: f64) -> Vec<f64> {
        let place = place.clamp(self.places[0], self.places[self.places.len() - 1]);
        if let Some(k) = self.places.iter().position(|&known| known == place) {
            return self.matrices[k].clone();
        }
        let shares: Vec<f64> = (self.places.iter().zip(&self.weights))
            .map(|(known, weight)| weight / (place - known))
            .collect();
        let whole: f64 = shares.iter().sum();
        let mut out = vec![0.0; self.matrices[0].len()];
        for (share, matrix) in shares.iter().zip(&self.matrices) {
            for (sum, value) in out.iter_mut().zip(matrix) {
                *sum += share / whole * value;
            }
        }
        out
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
    /// Points where a Hessian was asked for.
    asked: usize,
    /// Noise in `measured`.
    noise: Option<Noise>,
    /// The fit of the same Hessians with other noise of that size.
    redrawn: Option<Course>,
    /// The fit of fewer of them, which answers in the place of `fit`.
    coarser: Option<Course>,
    /// For each set of points, what [`Self::missed`] says of it.
    misses: Vec<f64>,
}

/// The ends of a piece between two `corners` or turning points. The pieces go from
/// 1 to -1, as the points do.
fn ends_of(corners: &[f64], piece: usize) -> (f64, f64) {
    let from_the_top = |n: usize| corners.len().checked_sub(n).map(|n| corners[n]);
    (
        from_the_top(piece + 1).unwrap_or(-1.0),
        if piece == 0 {
            1.0
        } else {
            from_the_top(piece).unwrap_or(1.0)
        },
    )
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
    before: std::ops::Range<usize>,
    after: std::ops::Range<usize>,
) -> Option<f64> {
    let before = before
        .end
        .saturating_sub(POINTS_TO_A_CORNER)
        .max(before.start)..before.end;
    let after = after.start..after.end.min(after.start + POINTS_TO_A_CORNER);
    if before.len().min(after.len()) < POINTS_TO_A_CORNER {
        return None;
    }
    let (high, low) = (nodes[before.end - 1], nodes[after.start]);
    let side = |points: std::ops::Range<usize>| {
        let hessians: Vec<&[f64]> = measured[points.clone()].iter().map(Vec::as_slice).collect();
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
    /// The geometry whose Hessian is in `hessian`.
    at: Vec<f64>,
    hessian: Vec<f64>,
}

impl Course {
    fn new(corners: &[f64], measured: &[Vec<Vec<f64>>]) -> Result<Self, SiError> {
        let tables = (measured.iter().enumerate())
            .map(|(piece, measured)| {
                let hessians: Vec<&[f64]> = measured.iter().map(Vec::as_slice).collect();
                HessianTable::new(points_of(corners, piece, measured.len()), &hessians)
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            tables,
            ..Self::default()
        })
    }

    /// The Hessian at `place` from the piece that contains it, extrapolating
    /// slightly past the turning point when the determinant moved the orbit.
    fn at_or_past_the_end(&self, place: f64) -> Result<Vec<f64>, SiError> {
        let reaches = |table: &&HessianTable| table.nodes.last().is_some_and(|end| place >= *end);
        let table = self.tables.iter().find(reaches).or(self.tables.last());
        table.map_or_else(|| Ok(Vec::new()), |table| table.at_or_past_the_end(place))
    }

    /// `H(x) v`, or `None` for a geometry off the path.
    fn product(&mut self, path: &Path, x: &[f64], v: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        if self.at != x {
            let Some(place) = path.locate(x) else {
                return Ok(None);
            };
            self.hessian = self.at_or_past_the_end(place)?;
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

impl HessianFit {
    fn refine<P: Pes>(
        &mut self,
        surface: &mut P,
        path: &Path,
        count: usize,
        products: &mut u64,
    ) -> Result<(), SiError> {
        let pieces = self.corners.len() + 1;
        let nested = self.measured.len() == pieces
            && self
                .measured
                .iter()
                .all(|piece| 2 * piece.len() == count + 1);
        let known = |j: usize| nested && j % 2 == 0;
        let missing: Vec<Vec<f64>> = (0..pieces)
            .flat_map(|piece| {
                points_of(&self.corners, piece, count)
                    .into_iter()
                    .enumerate()
            })
            .filter(|(j, _)| !known(*j))
            .map(|(_, node)| path.position(node))
            .collect();
        let kept = std::mem::take(&mut self.measured);
        let (fresh, asked) = measured_hessians(surface, &missing)?;
        *products += asked;
        self.asked += missing.len();
        let (mut kept, mut fresh) = (kept.into_iter().flatten(), fresh.into_iter());
        self.measured = (0..pieces)
            .map(|_| {
                (0..count)
                    .filter_map(|j| if known(j) { kept.next() } else { fresh.next() })
                    .collect()
            })
            .collect();
        self.fit = Course::new(&self.corners, &self.measured)?;
        self.redrawn = None;
        self.noise = self.measured_noise();
        self.misses.push(self.missed(&path.roots)?);
        Ok(())
    }

    /// The fit of every `step`-th Hessian of each piece.
    fn every(&self, step: usize) -> Result<Course, SiError> {
        let kept: Vec<Vec<Vec<f64>>> = (self.measured.iter())
            .map(|piece| piece.iter().step_by(step).cloned().collect())
            .collect();
        Course::new(&self.corners, &kept)
    }

    /// What the interpolation between every second point misses at the others:
    /// the root mean square of the mass-weighted Hessian.
    fn missed(&self, roots: &[f64]) -> Result<f64, SiError> {
        let half = self.every(2)?;
        let d = roots.len();
        let (mut squares, mut count) = (Neumaier::new(), 0);
        for (table, (half, measured)) in
            (self.fit.tables.iter()).zip(half.tables.iter().zip(&self.measured))
        {
            let points = table.nodes.iter().zip(measured);
            for (&node, hessian) in points.skip(1).step_by(2) {
                for (at, (h, fit)) in hessian.iter().zip(half.at(node)?).enumerate() {
                    squares.add(((h - fit) / (roots[at / d] * roots[at % d])).powi(2));
                }
                count += 1;
            }
        }
        Ok((squares.total() / f64::from(count)).sqrt())
    }

    /// Whether the course of the Hessians shows their noise.
    fn reaches_the_noise(&self) -> bool {
        self.noise.is_some_and(|noise| !noise.open)
    }

    /// Points where the Hessian was measured, also those that a split left.
    fn points(&self) -> usize {
        self.asked
    }

    /// Coordinates of the surface.
    fn dimension(&self) -> usize {
        let first = self.measured.first().and_then(|piece| piece.first());
        first.map_or(0, |hessian| hessian.len().isqrt())
    }

    /// The largest noise in the course of the Hessians along a piece. In the
    /// angle of the Chebyshev points the course turns at both ends of any piece,
    /// as it does in time at those of the orbit.
    fn measured_noise(&self) -> Option<Noise> {
        let d = self.dimension();
        (self.measured.iter())
            .filter_map(|piece| noise_in(&course_of(piece), &[], (piece.len() - 1) as f64, d, d))
            .max_by(|a, b| a.size.total_cmp(&b.size))
    }

    /// Puts the ends of the pieces at the corners that the points show, if they
    /// do and the orbit is still in one piece.
    fn splits(&mut self) -> bool {
        let [whole] = self.measured.as_slice() else {
            return false;
        };
        let nodes = chebyshev_lobatto(whole.len());
        let mut between = corners_of(
            &course_of(whole),
            (whole.len() - 1) as f64,
            self.dimension(),
        );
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
        if self.corners.is_empty() {
            return false;
        }
        self.misses.clear();
        true
    }

    /// The noise of a product from Hessians close to the points on both sides.
    /// `None` where it is their rounding.
    /// The mean of the two is off the fit by their noise and by that of the
    /// point: the error of the fit has a node there and nearly cancels. The
    /// geometries are interpolated like the Hessians, because those of the
    /// points are off the orbit by the width of its cells.
    fn probed_noise<P: Pes>(
        &self,
        surface: &mut P,
        path: &Path,
        products: &mut u64,
    ) -> Result<Option<f64>, SiError> {
        // The narrowest piece has the least of the smooth course left beside its fit.
        let d = self.dimension();
        let width = |piece: usize| {
            let ends = ends_of(&self.corners, piece);
            ends.1 - ends.0
        };
        let Some(piece) = (0..self.measured.len()).min_by(|a, b| width(*a).total_cmp(&width(*b)))
        else {
            return Ok(None);
        };
        let (count, table) = (self.measured[piece].len(), &self.fit.tables[piece]);
        let ends = ends_of(&self.corners, piece);
        let probes = PROBED_ENTRIES
            .div_ceil((d * (d + 1) / 2).max(1))
            .min(count - 2);
        let geometries: Vec<Vec<f64>> = (table.nodes.iter())
            .map(|&node| path.position(node))
            .collect();
        let geometries: Vec<&[f64]> = geometries.iter().map(Vec::as_slice).collect();
        let geometries = HessianTable::new(table.nodes.clone(), &geometries)?;
        let places: Vec<f64> = (1..=probes)
            .map(|probe| ((probe * (count - 1)) / (probes + 1)) as f64)
            .flat_map(|node| [node - PROBE_STEP, node + PROBE_STEP])
            .map(|at| within(ends, (PI * at / (count - 1) as f64).cos()))
            .collect();
        let points: Result<Vec<_>, _> = places.iter().map(|&at| geometries.at(at)).collect();
        let (hessians, asked) = measured_hessians(surface, &points?)?;
        *products += asked;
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
        // A symmetrized entry has half of the variance beside the diagonal, and
        // the mean of the two and the point have 3/2 of that of one.
        let expected = 1.5 * 0.5 * (d * (d + 1) * probes) as f64;
        let size = (squares / expected).sqrt();
        let entries = self.measured.iter().flatten().flatten();
        let largest = entries.fold(0.0_f64, |most, h| most.max(h.abs()));
        Ok((size > PROBE_ROUNDING * EXACT * largest).then_some(size))
    }

    fn redraw(&mut self, draw: u64) -> Result<bool, SiError> {
        let Some(Noise { size, .. }) = self.noise else {
            return Ok(false);
        };
        let place = vec![0.0; self.dimension()];
        let mut j = 0_u64;
        let mut redrawn = |hessian: &Vec<f64>| {
            let seed = (draw << 32) ^ j;
            j += 1;
            with_noise(hessian, &place, false, size, seed)
        };
        let measured = (self.measured.iter())
            .map(|piece| piece.iter().map(&mut redrawn).collect())
            .collect::<Result<Vec<Vec<_>>, _>>()?;
        self.redrawn = Some(Course::new(&self.corners, &measured)?);
        Ok(true)
    }
}

const NOT_RECORDED: &str = "the record of the surface has no such answer";

/// One surface answer.
#[derive(Clone)]
enum Answer {
    Hessian(Result<Option<Vec<f64>>, SiError>),
    Values(Result<PesDeriv, SiError>),
    Product(Result<Vec<f64>, SiError>),
    Directional(Result<DirectionalProduct, SiError>),
    /// The question is not in the record, and this pass has no other answers.
    Unknown,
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
    determinant_products: u64,
    /// Whether this pass charges the noise of the Hessians.
    priced: bool,
    /// What the noise added to the bar in this pass.
    charged: f64,
    /// The surface refused a question about the determinant.
    surface_refused: bool,
    /// The surface answers for the determinant too.
    direct: bool,
    /// Geometries that the fit answered for in this pass. The direct determinant
    /// takes a Hessian at each of them.
    fitted: HashSet<u64>,
    /// The surface has shown the noise beside the points.
    confirmed: bool,
}

impl<'p, P: Pes> Session<'p, P> {
    fn new(surface: &'p mut P, masses: &[f64]) -> Self {
        Self {
            surface,
            roots: masses.iter().map(|mass| mass.sqrt()).collect(),
            record: Vec::new(),
            next: 0,
            path: None,
            fit: HessianFit::default(),
            on_orbit: false,
            determinant_products: 0,
            priced: false,
            charged: 0.0,
            surface_refused: false,
            direct: false,
            fitted: HashSet::new(),
            confirmed: false,
        }
    }

    /// Whether the points so far and those up to `points` on each piece are more
    /// than the direct determinant has times.
    fn is_dearer_with(&self, points: usize) -> bool {
        self.fit.points() + self.fit.measured.len() * (points / 2) > self.fitted.len()
    }

    /// Whether an orbit was found and the surface still answers.
    fn has_orbit(&self) -> bool {
        self.path.is_some() && !self.surface_refused
    }

    /// [`Pes::shorten_a_mixed_step`], for which the surface sees the orbit first. A shorter
    /// step does not help where the surface jumps there.
    fn shorten_a_mixed_step(&mut self) -> Result<bool, SiError> {
        if let Some(path) = &self.path {
            let at = |angle: f64| path.position(-angle.cos());
            self.surface.check_orbit(&at)?;
        }
        self.surface.shorten_a_mixed_step()
    }

    /// Whether the fit answers for the determinant.
    fn fitted(&self) -> bool {
        self.on_orbit && !self.direct
    }

    /// Whether the surface answers for the determinant.
    fn asks_directly(&self) -> bool {
        self.on_orbit && self.direct
    }

    /// The questions about the determinant are new ones for the surface.
    fn leave_the_record(&mut self) {
        self.on_orbit = true;
        self.record.truncate(self.next);
    }

    /// Starts another pass. With `priced` it charges the noise of the Hessians.
    fn rewind(&mut self, priced: bool) {
        self.next = 0;
        self.on_orbit = false;
        self.priced = priced;
        self.charged = 0.0;
        self.fitted.clear();
        self.fit.redrawn = None;
        self.fit.coarser = None;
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
            let Some(path) = &self.path else {
                return Ok(false);
            };
            self.surface.set_phase(Phase::Hill);
            let size = self
                .fit
                .probed_noise(&mut *self.surface, path, &mut self.determinant_products)
                .inspect_err(|_| self.surface_refused = true)?;
            self.fit.noise = size.map(|size| Noise {
                size: size.min(noise.size),
                open: false,
            });
        }
        Ok(self.fit.noise.is_some())
    }

    /// Leaves the noise open where the surface does not show as much of it beside
    /// the points. In a short course a corner passes for noise.
    fn confirms_noise(&mut self) -> Result<(), SiError> {
        let short = (self.fit.measured.iter()).all(|piece| piece.len() < POINTS_FOR_CORNERS);
        let (Some(noise), Some(path)) = (self.fit.noise, &self.path) else {
            return Ok(());
        };
        if noise.open || !short || self.confirmed {
            return Ok(());
        }
        self.confirmed = !self.surface.curvature_without_surface_calls() && {
            self.surface.set_phase(Phase::Hill);
            let probed = (self.fit)
                .probed_noise(&mut *self.surface, path, &mut self.determinant_products)
                .inspect_err(|_| self.surface_refused = true)?;
            probed.is_some_and(|size| size * LESS_NOISE > noise.size)
        };
        self.fit.noise = Some(Noise {
            open: !self.confirmed,
            ..noise
        });
        Ok(())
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
                .refine(
                    &mut *self.surface,
                    path,
                    nodes,
                    &mut self.determinant_products,
                )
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
        if self.fit.coarser.is_some() {
            return Answer::Unknown;
        }
        let answer = ask(&mut *self.surface);
        if self.on_orbit {
            self.determinant_products += u64::from(matches!(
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
///
/// While the fit answers it draws other noise for [`Pes::independent_product`]
/// itself, and the surface hears nothing of the determinant: what is asked about
/// its noise goes on to it only where it answers for the determinant too.
struct Interpolating<'s, 'p, P>(&'s RefCell<Session<'p, P>>);

impl<P: Pes> Pes for Interpolating<'_, '_, P> {
    fn settled(&mut self, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        self.0.borrow_mut().surface.settled(x)
    }

    fn check_orbit(&mut self, at: &dyn Fn(f64) -> Vec<f64>) -> Result<(), SiError> {
        self.0.borrow_mut().surface.check_orbit(at)
    }

    /// Those at the saddle, which no fit answers.
    fn force_differences(
        &mut self,
        x: &[f64],
        v: &[f64],
        widths: &[f64],
    ) -> Result<Option<Vec<crate::pes::ForceDifference>>, SiError> {
        (self.0.borrow_mut().surface).force_differences(x, v, widths)
    }

    /// Only for the direct determinant. The caller asks for the one from the fit.
    fn shorten_a_mixed_step(&mut self) -> Result<bool, SiError> {
        let session = &mut *self.0.borrow_mut();
        if !session.asks_directly() {
            return Ok(false);
        }
        session.shorten_a_mixed_step()
    }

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
            _ => Err(SiError::runtime(NOT_RECORDED)),
        }
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let session = &mut *self.0.borrow_mut();
        if let (true, Some(path)) = (session.fitted(), &session.path) {
            let fit = session.fit.coarser.as_mut().unwrap_or(&mut session.fit.fit);
            if let Some(product) = fit.product(path, x, v)? {
                session.fitted.insert(question(0, [0, 0], [x, &[]]));
                return Ok(product);
            }
        }
        match session.answer(question(0x20, [x.len(), v.len()], [x, v]), |surface| {
            Answer::Product(surface.product(x, v))
        }) {
            Answer::Product(product) => product,
            _ => Err(SiError::runtime(NOT_RECORDED)),
        }
    }

    /// Nothing while the answers come from the fit or from the record.
    fn expect_products(&mut self, pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>) -> bool {
        let session = &mut *self.0.borrow_mut();
        !session.fitted()
            && session.next == session.record.len()
            && session.surface.expect_products(pairs)
    }

    fn expect_independent_products(
        &mut self,
        pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>,
    ) -> bool {
        let session = &mut *self.0.borrow_mut();
        !session.fitted()
            && session.next == session.record.len()
            && session.surface.expect_independent_products(pairs)
    }

    /// `None` until [`Self::redraw_noise`] is asked, which happens on an accepted
    /// table. A table that stalls then goes on to a finer grid as in the pass
    /// without noise, and its time steps are not charged as noise.
    fn independent_product(&mut self, x: &[f64], v: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        let session = &mut *self.0.borrow_mut();
        if session.asks_directly() {
            let product = session.surface.independent_product(x, v);
            session.surface_refused |= product.is_err();
            return product;
        }
        if !(session.on_orbit && session.priced) {
            return Ok(None);
        }
        match (&mut session.fit.redrawn, &session.path) {
            (Some(redrawn), Some(path)) => redrawn.product(path, x, v),
            _ => Ok(None),
        }
    }

    fn redraw_noise(&mut self, draw: u64) -> bool {
        let session = &mut *self.0.borrow_mut();
        if session.asks_directly() {
            return session.surface.redraw_noise(draw);
        }
        session.on_orbit && session.priced && session.fit.redraw(draw).unwrap_or(false)
    }

    fn product_step(&self) -> Option<f64> {
        self.0.borrow().surface.product_step()
    }

    fn product_noise(&self) -> Option<f64> {
        let session = self.0.borrow();
        if session.asks_directly() {
            return session.surface.product_noise();
        }
        let noise = session.fit.noise.filter(|_| session.priced)?;
        Some(noise.size)
    }

    fn measure_again(&mut self) {
        let session = &mut *self.0.borrow_mut();
        if session.asks_directly() {
            session.surface.measure_again();
        }
    }

    fn noise_is_open(&self) -> bool {
        let session = self.0.borrow();
        session.asks_directly() && session.surface.noise_is_open()
    }

    fn products_are_smooth(&self) -> bool {
        let session = self.0.borrow();
        session.fitted() || session.surface.products_are_smooth()
    }

    fn expect_hessians(
        &mut self,
        course: &mut dyn Iterator<Item = (f64, Result<Vec<f64>, SiError>)>,
        half: f64,
    ) -> Result<(), SiError> {
        let session = &mut *self.0.borrow_mut();
        if session.asks_directly() {
            return session.surface.expect_hessians(course, half);
        }
        Ok(())
    }

    fn expect_jumps(&mut self, jumps: &[(f64, f64)]) {
        let session = &mut *self.0.borrow_mut();
        if session.asks_directly() {
            session.surface.expect_jumps(jumps);
        }
    }

    fn charge_noise(&mut self, noise: f64) {
        let session = &mut *self.0.borrow_mut();
        if session.asks_directly() {
            session.surface.charge_noise(noise);
        } else {
            session.charged = noise;
        }
    }

    /// The orbit search only: on the orbit the products of the fit are cheaper.
    fn whole_hessian(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        let session = &mut *self.0.borrow_mut();
        if session.fitted() {
            return Ok(None);
        }
        match session.answer(question(0x22, [x.len(), 0], [x, &[]]), |surface| {
            Answer::Hessian(surface.whole_hessian(x))
        }) {
            Answer::Hessian(hessian) => hessian,
            _ => Err(SiError::runtime(NOT_RECORDED)),
        }
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        let asked = question(0x21, [x.len(), v.len()], [x, v]);
        match self.0.borrow_mut().answer(asked, |surface| {
            Answer::Directional(surface.directional(x, v))
        }) {
            Answer::Directional(product) => product,
            _ => Err(SiError::runtime(NOT_RECORDED)),
        }
    }

    /// The fit has no jet, so the determinant reads [`Self::product`].
    fn has_directional_second_derivative(&self) -> bool {
        let session = self.0.borrow();
        !session.fitted() && session.surface.has_directional_second_derivative()
    }

    fn curvature_without_surface_calls(&self) -> bool {
        let session = self.0.borrow();
        session.fitted() || session.surface.curvature_without_surface_calls()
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
        !session.fitted() && session.surface.linear_product()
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
    use crate::{coupled_masses, dense_hessian, CoupledWell, KB_DEFAULT};

    const LEVELS: [usize; 6] = [9, 17, 33, 65, 129, 257];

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
    fn a_scattered_table_keeps_cubics_and_stays_calm_off_chebyshev_points() {
        let cubic = |u: f64| 1.0 + u * (0.5 - u * (2.0 - 3.0 * u));
        let table = ScatteredTable::new(
            [0.3, -1.0, 0.31, 1.0, -0.4, 0.8, 0.3]
                .map(|u| (u, vec![cubic(u)]))
                .to_vec(),
        )
        .expect("table");
        for step in 0..=40 {
            let u = f64::from(step) / 20.0 - 1.0;
            assert!((table.at(u)[0] - cubic(u)).abs() < 1e-12, "{u}");
        }
        // Equal steps, where the polynomial through all places swings to 60.
        let runge = |u: f64| 1.0 / (1.0 + 25.0 * u * u);
        let equal = (0..=20).map(|k| f64::from(k) / 10.0 - 1.0);
        let table =
            ScatteredTable::new(equal.map(|u| (u, vec![runge(u)])).collect()).expect("table");
        for step in 0..=200 {
            let u = f64::from(step) / 100.0 - 1.0;
            assert!((table.at(u)[0] - runge(u)).abs() < 5e-3, "{u}");
        }
        let single = ScatteredTable::new(vec![(0.2, vec![4.0])]).expect("table");
        assert_eq!(single.at(-1.0), vec![4.0]);
        assert!(ScatteredTable::new(Vec::new()).is_err());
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
            let state = question(0, [0, 0], [x, &[]]).wrapping_add(self.seed);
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
        let session = RefCell::new(Session::new(&mut surface, &[1.0, 1.0]));
        session
            .borrow_mut()
            .measure(&coeff, 3, map, 17)
            .expect("points");
        session.borrow_mut().fit.noise = Some(Noise {
            size: 1.0e-5,
            open: false,
        });
        session.borrow_mut().rewind(true);
        session.borrow_mut().on_orbit = true;
        let place = [0.3, 0.0];
        let product = || {
            Interpolating(&session)
                .independent_product(&place, &[1.0, 0.0])
                .expect("a product")
        };
        assert_eq!(product(), None);
        assert!(Interpolating(&session).redraw_noise(1));
        let first = product().expect("other noise");
        assert!(Interpolating(&session).redraw_noise(2));
        assert_ne!(product().expect("other noise"), first);
        session.borrow_mut().rewind(false);
        session.borrow_mut().on_orbit = true;
        assert!(!Interpolating(&session).redraw_noise(1));
    }

    #[test]
    fn noise_far_above_the_target_is_in_the_bar() {
        proton(|system, beta| {
            let rate = |size: f64| {
                let mut surface = Noisy {
                    well: CoupledWell::new(1.0),
                    size,
                    seed: 1,
                };
                cold_ln_kappa_interpolated(&mut surface, system, beta, ColdOptions::default())
                    .expect("interpolated rate")
                    .rate
            };
            let (quiet, noisy) = (rate(0.0), rate(1.0e-3));
            let error = (noisy.log_kappa - quiet.log_kappa).abs();
            assert!(error < noisy.bar, "{error:e} {:e}", noisy.bar);
            assert!(noisy.bar > 100.0 * quiet.bar, "{:e}", noisy.bar);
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
                    feast_hill: false,
                },
                ..ColdOptions::default()
            };
            let refused = cold_ln_kappa_interpolated(&mut surface, system, beta, options);
            assert!(matches!(refused, Err(SiError::Value(_))));
            assert_eq!(surface.gradients + surface.products, 0);
        });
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
        let points = POINTS_BESIDE_CORNERS;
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
            let place = path.locate(&x).expect("on the path");
            assert!((place - u).abs() < 1e-5, "{u}: {place}");
        }
        assert_eq!(path.locate(&[0.0, 0.0]), None);
        assert_eq!(path.locate(&[f64::NAN, 0.0]), None);
        assert!(Path::new(&[1.0, 1.0], &coeff[..2], 1, map, 100, 10).is_err());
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
                feast_hill: false,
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

    /// The set of points after a refused one has nothing to compare with, and
    /// the refused one has no miss.
    #[test]
    fn a_pass_that_is_refused_before_its_hessians_is_left_out() {
        let height = 2.5906 * KB_DEFAULT * 1132.66;
        let mut barrier = Lorentzian {
            height,
            width: (2.0 * height).sqrt() / (2.0 * PI * KB_DEFAULT * 1132.66),
            quartic: 0.0,
        };
        let system = ColdSystem {
            masses: &[1.0],
            x_ts: &[0.0],
            e_ts: height,
            molecule: false,
            periodic: false,
        };
        let beta = 1.0 / (KB_DEFAULT * 336.24);
        let mut run = |refused: usize| {
            let mut pass = 0;
            let mut options = ColdOptions::default();
            converged(
                &mut barrier,
                &system,
                beta,
                &mut options,
                None,
                None,
                |_, _, _| {
                    pass += 1;
                    match pass == refused {
                        true => Err(SiError::runtime("refused")),
                        false => Ok(()),
                    }
                },
            )
            .expect("a rate")
        };
        let (whole, left_out) = (run(0), run(2));
        let apart = (whole.rate.log_kappa - left_out.rate.log_kappa).abs();
        assert!(apart <= left_out.rate.bar, "{apart:e}");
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

    #[test]
    fn the_miss_of_the_hessians_tells_what_is_left() {
        let mut trend = Trend::default();
        trend.add(1.0e-9, 1.0e-3);
        assert_eq!(trend.left(&[1.0e-2, 1.0e-3]), None);
        trend.add(1.0e-1, 1.0e-2);
        let left = trend.left(&[1.0e-2, 1.0e-3]).expect("two changes");
        assert!((left - 1.0e-3).abs() < 1e-15, "{left:e}");
        assert_eq!(trend.left(&[1.0e-2, 0.0]), Some(0.0));
        assert_eq!(trend.left(&[0.0, 1.0e-3]), Some(f64::INFINITY));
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
            assert_eq!(found.rate.det_hvps, 18 * (found.nodes as u64 + 2));
            assert_eq!(found.noise, 0.0);
        }
    }
}
