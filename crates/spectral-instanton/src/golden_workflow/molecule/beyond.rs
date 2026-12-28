//! What a thermal rate of a molecule has beyond its instanton.
//!
//! On quadratic surfaces that do not turn, the rate is the integral of a correlation function in
//! closed form. The surfaces of the files turn with the molecule, which paths at a few times on
//! the product add to it. Engines have no closed form, and there the paths alone give the leading
//! order at the time where the whole integrand is smallest.

use super::super::correlation::{Behaviour, Correlation, FreeRotation, Settled};
use super::super::hop_time::{hop_time, reached, Lifted, Polynomial};
use super::later_passes::AllPasses;
use super::*;
use crate::spectral::inertia_tensor;

/// Hessians of an engine along a path at another time. It needs no more digits than the
/// leading order has.
pub(super) const LIFTED_HESSIANS: PathCurvatureOptions = PathCurvatureOptions {
    tolerance: 2.0 * FINE_ENOUGH,
    ..PATH_HESSIANS
};
/// Most paths at other times.
const MOST_LIFTS: usize = 4;
/// Lift of the first one, in roots of the curvature of the action. The paths then have about
/// this distance in widths of the integrand.
const FIRST_LIFT: f64 = 0.5;
/// Largest lift, and the smallest distance between two of them.
const LARGEST_LIFT: f64 = 2.0;
const SMALLEST_STEP: f64 = 0.15;
/// Change of `ln k` below which one other path is enough, and share of the correlation function
/// that can come back without a look at the later passes.
const SMALL: f64 = 0.01;
/// Part of the change of `ln k` that the leading order can leave. The comparison with exact
/// rates of a light atom in the field of heavy ones has it.
const LEFT: f64 = 0.1;
/// Largest distance of the path from that of the harmonic surfaces, in widths of the integrand,
/// for an integral of these surfaces that belongs to the path.
const SAME_PATH: f64 = 0.5;
/// Error of `ln k` from which a rate is not `ok`.
pub(super) const LARGE_ERROR: f64 = 0.5;

/// What the rate has beyond its instanton.
#[derive(Clone, Copy, Debug)]
pub(super) struct Beyond {
    /// Logarithm of the rate over the instanton.
    pub log: f64,
    /// `None` where it is not known.
    pub error: Option<f64>,
    /// The part of the error that the first pass has. `None` where nothing checks it.
    pub first_pass: Option<f64>,
    /// Return of the correlation function on the line of the integral.
    pub returned: Option<f64>,
    /// Whether the rate has every later pass.
    pub settled: bool,
    /// Standard deviation of the logarithm of the rate by the noise of all paths. `None` for
    /// the instanton alone and without noise.
    pub deviation: Option<f64>,
    /// Energy by which the product is higher for the path of the row, where this is not the
    /// instanton. The search for the time then came first, see [`super::time_first`].
    pub lift: Option<f64>,
    /// Whether the product holds the molecule in a direction where it bends down at the crossing,
    /// and nothing in the rate has this.
    pub wall_unknown: bool,
    pub calls: SurfaceCalls,
}

impl Beyond {
    pub fn is_certain(&self) -> bool {
        self.error.is_some_and(|error| error < LARGE_ERROR)
    }
}

/// The integral over the time of quadratic surfaces that turn.
struct Carried {
    /// The correlation function with the first-order change of the turning.
    correlation: Correlation,
    /// The time where it is smallest.
    time: f64,
    /// What the turning adds to the logarithm of its integral.
    turning: f64,
    behaviour: Behaviour,
}

impl Carried {
    /// `turning` is the logarithm of the integrand of the paths over that of the correlation
    /// function. Its slope is a higher product, and its curvature a change of the width.
    fn new(correlation: &Correlation, from: f64, turning: Option<&Polynomial>) -> Option<Self> {
        let more = |order: usize, s: f64| turning.map_or(0.0, |found| found.derivative(order, s));
        let time = correlation.smallest(from, |s| more(0, s))?;
        let [value, slope, bend] = [0, 1, 2].map(|order| more(order, time));
        let correlation = correlation.lifted(-slope);
        let wider = 1.0 + bend / correlation.curvature(time)?;
        (wider > 0.0).then_some(())?;
        Some(Self {
            behaviour: correlation.behaviour(time)?,
            correlation,
            time,
            turning: value - slope * time - 0.5 * ln_certified(wider),
        })
    }

    fn log(&self) -> Option<f64> {
        Some(self.behaviour.log_integral? + self.turning)
    }
}

/// What the integrand of the paths has besides that of the correlation function.
fn beyond_harmonic(points: &[Lifted], correlation: &Correlation) -> Option<Polynomial> {
    Polynomial::of_values(points, |point| {
        Some(point.log_integrand() - correlation.log_start(point.time)?)
    })
}

/// A rate from the paths so far.
#[derive(Clone, Copy)]
struct Estimate {
    /// As [`Lifted::log`].
    log: f64,
    /// The time that a path should have next.
    time: f64,
    lift: f64,
    error: f64,
}

impl Channel<'_> {
    /// The function of the quadratic surfaces that do not turn, and the time of their path.
    pub(super) fn fixed_correlation(&self, beta: f64) -> Option<(Correlation, f64)> {
        // An inverted path has a negative time on one surface and no closed form.
        let time = match closed_path(&self.internal, beta) {
            Some(path) => beta * (1.0 - path.share),
            None => self.quadratic_path(beta, 1.0).leading?.product_time,
        };
        let surfaces = self.internal.each_ref().map(Quadratic::parts);
        Some((Correlation::new(surfaces, beta).ok()?, time))
    }

    /// Logarithm of the integral over the first pass on quadratic surfaces that do not turn over
    /// its leading order.
    pub(super) fn fixed_factor(&self, beta: f64) -> Option<f64> {
        let (correlation, time) = self.fixed_correlation(beta)?;
        let leading = correlation.log_leading(time)?;
        Some(Carried::new(&correlation, time, None)?.log()? - leading)
    }

    /// The rate without paths at other times.
    ///
    /// The integral of the harmonic surfaces has what their own instanton misses, and in models
    /// of bent molecules this is most of what the first pass misses. The whole of it is the error.
    fn beyond_one_path(&self, first: Option<&Lifted>, check: &Check, beta: f64) -> Beyond {
        let belongs = check
            .quadratic
            .as_ref()
            .is_none_or(|own| matches!(own.integral, Integral::OfPath(_)));
        let log = first.filter(|_| belongs).and_then(|first| {
            let (_, time) = self.fixed_correlation(beta)?;
            let distance = (first.time - time).abs() * first.curvature.sqrt();
            self.fixed_factor(beta).filter(|_| distance < SAME_PATH)
        });
        let error = log.map(f64::abs);
        Beyond {
            log: log.unwrap_or(0.0),
            error,
            first_pass: error,
            returned: None,
            settled: false,
            deviation: None,
            lift: None,
            wall_unknown: false,
            calls: SurfaceCalls::default(),
        }
    }

    /// Puts the later passes of an engine into the error, which has the first one until then.
    ///
    /// Their phase depends on the energy of the product, so what they change on the harmonic
    /// surfaces counts with and without the shift of this energy that the paths say.
    fn with_later_passes(
        &self,
        mut beyond: Beyond,
        points: &[Lifted],
        check: &Check,
        beta: f64,
        all: Option<&Result<AllPasses, NoResult>>,
    ) -> Beyond {
        if let Some(all) = all {
            let later = all.as_ref().ok().and_then(AllPasses::change);
            beyond.error = beyond.error.zip(later).map(|(first, later)| first + later);
            return beyond;
        }
        if !check.returns() {
            return beyond;
        }
        // Where the product bends down, its harmonic surface takes the molecule away for good,
        // and the product itself holds it.
        if check.held.is_some() {
            beyond.error = None;
            return beyond;
        }
        let later = || -> Option<f64> {
            let (correlation, time) = self.fixed_correlation(beta)?;
            let rotation = self.free_rotation()?;
            let change = |turning: Option<&Polynomial>| -> Option<f64> {
                let one = Carried::new(&correlation, time, turning)?;
                let all = one.correlation.log_settled(one.time, &rotation);
                let all = all.filter(Settled::is_settled)?;
                // The rate has the leading order or the first integral of the paths.
                let first = [one.behaviour.log_leading?, one.behaviour.log_integral?];
                let furthest = first.map(|first| (all.log - first).abs());
                Some(furthest[0].max(furthest[1]) + all.spread)
            };
            let fixed = change(None)?;
            match beyond_harmonic(points, &correlation).filter(|_| points.len() > 1) {
                Some(turning) => Some(fixed.max(change(Some(&turning))?)),
                None => Some(fixed),
            }
        };
        beyond.error = beyond
            .error
            .zip(later())
            .map(|(first, later)| first + later);
        beyond
    }

    /// A path at another time on the product.
    fn at_another_time(
        &self,
        path: &LobattoGoldenRate,
        lift: f64,
        beta: f64,
        coupling: f64,
    ) -> Option<LobattoGoldenRate> {
        let options = LobattoGoldenOptions {
            element_shares: Some(ElementLengths::of_path(&path.orbit).shares()),
            keep_coarse: true,
            ..self.options(beta)
        };
        let closed = self.molecule.engines.is_none().then(|| {
            let mut surfaces = self.internal.clone();
            surfaces[1].energy += lift;
            closed_path(&surfaces, beta).map(|start| self.placed(start))
        });
        let mut starts = closed
            .flatten()
            .into_iter()
            .chain([Start::of_path(path, beta)]);
        starts.find_map(|start| self.lifted(lift, start, beta, coupling, &options).ok())
    }

    /// The rate beyond the instanton. A refusal says that the molecule has no rate, because it
    /// comes back to the crossing and the integral over the time does not settle.
    ///
    /// `all` has the later passes on engines, see [`Channel::all_passes`]. The rate stays that of
    /// the first pass, and its error holds them. It is not known where they have no number.
    pub(super) fn beyond(
        &self,
        path: &LobattoGoldenRate,
        check: &Check,
        beta: f64,
        coupling: f64,
        all: Option<&Result<AllPasses, NoResult>>,
    ) -> Result<Beyond, NoResult> {
        let log_coupling = ln_certified(coupling.abs());
        let mut calls = SurfaceCalls::default();
        let Some(first) = Lifted::of_path(path, 0.0, beta, log_coupling) else {
            let alone = self.beyond_one_path(None, check, beta);
            return Ok(self.with_later_passes(alone, &[], check, beta, all));
        };
        let fixed = self.fixed_correlation(beta);
        // The whole integral of the surfaces themselves, where it belongs to this path.
        let own = fixed.as_ref().filter(|(correlation, time)| {
            self.molecule.engines.is_none() && correlation.log_start(*time).is_some()
        });
        let carried = |points: &[Lifted]| {
            let (correlation, time) = own?;
            let turning = beyond_harmonic(points, correlation)?;
            Carried::new(correlation, *time, Some(&turning))
        };
        let estimate = |points: &[Lifted]| {
            let leading = hop_time(points);
            let Some(_) = own else {
                return leading.map(|found| Estimate {
                    log: found.log,
                    time: found.time,
                    lift: found.lift,
                    error: found.next_order.abs(),
                });
            };
            let found = carried(points)?;
            Some(Estimate {
                log: found.log()?,
                time: found.time,
                lift: first.curvature * (found.time - first.time),
                error: 0.0,
            })
        };
        let unit = first.curvature.sqrt();
        let mut points = vec![first];
        let mut drawn = vec![self.molecule.changes_by_noise(path, 0)];
        let mut found = estimate(&points);
        let mut change = f64::INFINITY;
        let mut left = 0.0_f64;
        // The fluctuations mostly grow towards the reactant.
        let mut lift = match found.filter(|_| own.is_some()) {
            Some(found) => {
                found.lift.abs().clamp(0.5 * FIRST_LIFT * unit, unit) * found.lift.signum()
            }
            None => -FIRST_LIFT * unit,
        };
        for _ in 0..MOST_LIFTS {
            let path = self.at_another_time(path, lift, beta, coupling);
            let point = path.and_then(|path| {
                calls += path.calls;
                left = left.max(path.error.total()?);
                let point = Lifted::of_path(&path, lift, beta, log_coupling)?;
                Some((point, self.molecule.changes_by_noise(&path, points.len())))
            });
            let Some((point, noise)) = point else {
                lift = another(&points, 0.5 * lift / unit) * unit;
                continue;
            };
            points.push(point);
            drawn.push(noise);
            let next = estimate(&points);
            change = match (found, next) {
                (Some(before), Some(after)) => (after.log - before.log).abs(),
                _ => f64::INFINITY,
            };
            found = next;
            let wanted = match next {
                Some(next) => {
                    let small = (next.log - first.log).abs() < SMALL && change < SMALL;
                    let enough = small || points.len() > 2 && change.is_finite();
                    if reached(&points, next.time) && enough {
                        break;
                    }
                    next.lift
                }
                None => downhill(&points),
            };
            lift = another(&points, wanted / unit) * unit;
        }
        let mut points = &points[..];
        let far = found;
        let mut found = found.filter(|found| points.len() > 1 && reached(points, found.time));
        if own.is_some() && found.is_none() {
            // Far from the paths their polynomial means nothing. The first path has what the
            // turning adds at its own time.
            points = &points[..1];
            found = estimate(points);
            change = found.map_or(f64::INFINITY, |found| {
                let others = far.filter(|_| change.is_finite());
                let moved = (found.log - first.log).abs();
                others.map_or(moved, |far| moved.min((far.log - found.log).abs()))
            });
        }
        let alone = || {
            let alone = Beyond {
                calls,
                ..self.beyond_one_path(Some(&first), check, beta)
            };
            Ok(self.with_later_passes(alone, &points[..1], check, beta, all))
        };
        // One estimate alone says nothing about its error.
        let Some(found) = found.filter(|_| own.is_some() || change.is_finite()) else {
            return alone();
        };
        let numerical = found.error + change + left;
        let log = found.log - first.log;
        if own.is_none() {
            let error = numerical + LEFT * log.abs();
            // Few paths can say less than the harmonic surfaces. The error of these then has the
            // difference to the paths too.
            let harmonic = || self.beyond_one_path(Some(&first), check, beta);
            let other = (error >= LARGE_ERROR).then(harmonic).and_then(|other| {
                let wide = other.error?.max((other.log - log).abs());
                (wide < error).then_some(Beyond {
                    error: Some(wide),
                    first_pass: Some(wide),
                    calls,
                    ..other
                })
            });
            if let Some(other) = other {
                return Ok(self.with_later_passes(other, &points[..1], check, beta, all));
            }
            let beyond = Beyond {
                log,
                error: Some(error),
                first_pass: Some(error),
                returned: None,
                settled: false,
                deviation: deviation_by_paths(points, drawn),
                lift: None,
                wall_unknown: false,
                calls,
            };
            return Ok(self.with_later_passes(beyond, points, check, beta, all));
        }
        let (Some(carried), Some((correlation, time))) = (carried(points), own) else {
            return alone();
        };
        // The files do not say how the second order turns, so the difference is a part of the
        // error.
        let still = Carried::new(correlation, *time, None);
        let Some((still, fixed)) = still.and_then(|still| Some((still.log()?, still))) else {
            return alone();
        };
        let rigid = log_rigid_factor(self.split.modes, self.split.log_det, beta);
        let turned = (found.log - still - rigid).abs();
        let returned = match (carried.behaviour.returned, check.returned()) {
            (Some(own), Some(first)) => Some(own.max(first)),
            (own, _) => own,
        };
        let mut beyond = Beyond {
            log,
            error: Some(numerical + turned),
            first_pass: Some(numerical + turned),
            returned,
            settled: false,
            deviation: None,
            lift: None,
            wall_unknown: false,
            calls,
        };
        let much = check.returns() || returned.is_some_and(|share| share > DOUBTFUL_RETURN);
        let some = returned.is_none_or(|share| share > SMALL);
        if !much && !some {
            return Ok(beyond);
        }
        // The turning shifts the energy of the product, and with it the phase of every later pass.
        // The files say this shift to first order only, so an integral that settles with or without
        // it is a rate, whose error has what the other one leaves open.
        let all = self.free_rotation().and_then(|rotation| {
            let [own, fixed] =
                [&carried, &fixed].map(|one| one.correlation.log_settled(one.time, &rotation));
            let both = own.zip(fixed);
            both.filter(|(own, fixed)| own.is_settled() || fixed.is_settled())
        });
        match all {
            Some((own, fixed)) => {
                let log = own.log + carried.turning;
                let turned = (log - fixed.log - rigid).abs();
                // A small part that comes back leaves a rate without the rotation too.
                let later = if much { 0.0 } else { (log - found.log).abs() };
                beyond.log = log - first.log;
                beyond.settled = true;
                beyond.error = Some(numerical + turned + own.spread.max(fixed.spread) + later);
            }
            None if much => {
                return Err(NoResult::new(
                    "no-rate",
                    "the molecule vibrates in the product and comes back to the crossing point, and \
                     the integral over the time does not settle on its quadratic surfaces, also \
                     when the molecule turns: no number is known for the rate",
                ));
            }
            None => beyond.error = returned.map(|share| numerical + turned + share),
        }
        Ok(beyond)
    }

    /// The rotation with each state at the bottom of its bound vibrations.
    fn free_rotation(&self) -> Option<FreeRotation> {
        let bottoms = self.internal.each_ref().map(|surface| {
            let state = Principal::new(surface).ok()?;
            let mut bottom = vec![0.0; surface.gradient.len()];
            let modes = state.curvatures.iter().zip(&state.slopes);
            for ((curvature, slope), direction) in modes.zip(&state.directions) {
                if *curvature > 0.0 {
                    for (value, part) in bottom.iter_mut().zip(direction) {
                        *value -= slope / curvature * part;
                    }
                }
            }
            Some(bottom)
        });
        let [reactant, product] = bottoms;
        self.rotation_between([reactant?, product?])
    }

    /// The rotation with the states at these places.
    pub(super) fn rotation_between(&self, places: [Vec<f64>; 2]) -> Option<FreeRotation> {
        let masses: Vec<f64> = self.masses.iter().step_by(3).copied().collect();
        let [reactant, product] =
            places.map(|place| inertia_tensor(&self.geometry(&place), &masses));
        if self.split.modes == 5 {
            let [reactant, product] = [reactant, product].map(|tensor| {
                let moments = linalg::eigvalsh_values(&tensor, 3).ok()?;
                Some(moments[2])
            });
            return Some(FreeRotation {
                ratios: vec![reactant? / product?; 2],
                constant: 0.5 / reactant?,
            });
        }
        let own = linalg::eigvalsh_values(&reactant, 3).ok()?;
        let (moments, axes) = linalg::eigh(&product, 3).ok()?;
        let ratio = |i: usize, j: usize| -> f64 {
            let parts =
                (0..9).map(|cell| axes[cell / 3 * 3 + i] * reactant[cell] * axes[cell % 3 * 3 + j]);
            parts.sum::<f64>() / (moments[i] * moments[j]).sqrt()
        };
        let ratios: Vec<f64> = (0..9).map(|cell| ratio(cell / 3, cell % 3)).collect();
        let ratios = linalg::eigvalsh_values(&ratios, 3).ok()?;
        let bent = |values: &[f64]| values.iter().all(|value| value.is_finite() && *value > 0.0);
        (bent(&ratios) && bent(&own)).then(|| FreeRotation {
            ratios,
            constant: 0.5 / own.iter().product::<f64>().cbrt(),
        })
    }
}

/// [`deviation_of_draws`] of [`hop_time`].
fn deviation_by_paths(points: &[Lifted], drawn: Vec<Option<DrawnChanges>>) -> Option<f64> {
    deviation_of_draws(points, drawn, |points| Some(hop_time(points)?.log))
}

/// Standard deviation of the rate by the noise of all its paths. That of one path alone is
/// smaller, because the time and the width of the integrand come from their differences.
pub(super) fn deviation_of_draws(
    points: &[Lifted],
    drawn: Vec<Option<DrawnChanges>>,
    log: impl Fn(&[Lifted]) -> Option<f64>,
) -> Option<f64> {
    let drawn: Vec<DrawnChanges> = drawn.into_iter().collect::<Option<_>>()?;
    let scale = drawn
        .iter()
        .fold(1.0, |least: f64, one| least.min(one.scale));
    let expected = log(points)?;
    let changes: Result<Vec<Vec<HessianChange>>, SiError> =
        drawn.into_iter().map(|one| one.changes).collect();
    let changes = changes.and_then(|changes| {
        let change = |draw: usize| {
            let paths = points.iter().zip(&changes);
            let noisy: Vec<Lifted> = paths
                .map(|(point, all)| point.changed(&all[draw]))
                .collect();
            let found = log(&noisy).ok_or_else(|| {
                SiError::value("the integral over the time has no saddle with this noise")
            })?;
            Ok(found - expected)
        };
        (0..DRAWS).map(change).collect()
    });
    Some(deviation_of(changes, scale))
}

/// The lift of a path beyond the one with the smallest integrand, for paths without a minimum
/// between them.
fn downhill(points: &[Lifted]) -> f64 {
    let value = |point: &&Lifted| point.log_integrand();
    let by_value = |a: &&Lifted, b: &&Lifted| value(a).total_cmp(&value(b));
    let lowest = points
        .iter()
        .min_by(by_value)
        .map_or(0.0, |point| point.lift);
    let step = FIRST_LIFT * points[0].curvature.sqrt();
    if points.iter().all(|point| point.lift <= lowest) {
        lowest + step
    } else if points.iter().all(|point| point.lift >= lowest) {
        lowest - step
    } else {
        lowest
    }
}

/// A lift near `wanted` with enough distance from those of the paths, all in roots of the
/// curvature.
fn another(points: &[Lifted], wanted: f64) -> f64 {
    let unit = points[0].curvature.sqrt();
    let wanted = wanted.clamp(-LARGEST_LIFT, LARGEST_LIFT);
    let free = |lift: &f64| {
        points
            .iter()
            .all(|point| (point.lift / unit - lift).abs() > SMALLEST_STEP)
    };
    let side = if wanted < 0.0 { -1.0 } else { 1.0 };
    let steps = (0..=2 * MOST_LIFTS).map(|k| wanted + side * 2.0 * SMALLEST_STEP * k as f64);
    let mut steps = steps.filter(free);
    steps.next().unwrap_or(wanted)
}
