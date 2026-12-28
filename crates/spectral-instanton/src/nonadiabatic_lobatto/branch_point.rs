//! Rate next to a branch point of the flux correlation function.
//!
//! In the inverted regime a path has a negative time `-u` on one surface. With the path
//! relaxed at that time, the correlation function is
//! ```text
//! c(u) = Theta(u)^(-1/2) exp(-phi(u)),   phi = S / hbar,   Theta = F^-2,
//! ```
//! and the thermal rate is its integral over real time, `k Z = Delta^2 int dt c(u + i t)`. The
//! leading rate takes `Theta` as a constant at the stationary time, where `phi` is largest.
//! `Theta` is positive at `u = 0`. Where it falls through zero a fluctuation of the hop becomes
//! unstable, and `c` has a branch point there. Close to it the leading rate goes to infinity.
//! Behind it the contour of the integral cannot reach the stationary time without going around
//! the branch point, which then has most of the rate. See Ansari, Heller, Trenins and
//! Richardson, Nat. Commun. 15, 4335 (2024), doi:10.1038/s41467-024-48463-2.
//!
//! On the real axis `c` has a minimum in front of the branch point in either case, because it
//! falls from `u = 0` and is infinite at the branch point. The contour goes through this minimum
//! at a right angle, and the rate is that of steepest descent of the whole `c` there,
//! ```text
//! k Z = Delta^2 c sqrt(2 pi / f'') (1 + f''''/(8 f''^2) - 5 f'''^2/(24 f''^3)),   f = ln c.
//! ```
//! It needs no form of `Theta` and `phi`. `phi` has a pole at the branch point when the soft
//! fluctuation moves the hop along the path.
//!
//! `Theta` can also go to zero because two paths merge there, as on an anharmonic wall. It is
//! then a square root of the distance. The infinite `c` is a fault of steepest descent in the
//! hop, and the correlation function itself goes on without a branch point. A minimum that
//! only this zero makes is no minimum of the correlation function.

use std::f64::consts::PI;
use std::sync::Arc;

use super::dtn::{path_fluctuations, DtnTwoPanelResult, Fluctuations, SurfacePart, SweepMesh};
use super::path_hessian::only_diagonal;
use super::noise::{SweptHessians, TakenHessians};
use super::mesh::{path_time_curvature, LobattoAction, PanelMesh, SurfaceCalls};
use super::newton::{find_stationary_path, DiscreteAction, NewtonOptions};
use super::partition::{log_unnormalized_rate, reactant_factor};
use super::path_curvature::{nodal_hessians, orbit_hessians, Curvature};
use super::start::FixedSplit;
use super::{
    lobatto_golden_rule_orbit, BranchPart, HessianSource, LobattoGoldenOptions, LobattoGoldenOrbit,
    LobattoGoldenRate, LobattoGoldenSeed, LogRateError,
};
use crate::error::{GoldenRefusal, SiError};
use crate::golden::DiabaticPair;
use crate::linalg;
use crate::line::different_rigid_motions;
use crate::pes::Pes;
use crate::quad::gauss_legendre_rule;

/// Part of the leading rate that `Theta` as a straight line may change before it counts.
const FAR: f64 = 0.03;
/// Relative step of `u` for a slope.
const DIFFERENCE: f64 = 1e-3;
/// Largest step of the search, relative to the stationary time.
const REACH: f64 = 0.25;
const MOST_STEPS: usize = 60;
/// Error of the minimum that the search leaves, relative to the distances from zero and from
/// the branch point.
const NEAR: f64 = 0.03;
/// Points on each side of the minimum, and their distance in the same unit.
const SIDE: usize = 4;
const SPACING: f64 = 0.08;
/// Most times that the points move closer together.
const CLOSER: usize = 3;
/// Largest next order with a rate. On a steep wall it can be larger than steepest descent, and
/// the sum of both is then no rate.
const LARGEST_NEXT_ORDER: f64 = 0.5;
/// Part of `f''` from `Theta` from which the kind of its zero counts.
const FROM_THETA: f64 = 0.2;
/// Power of the distance with which `Theta` goes to zero. It is 1 at a branch point and 1/2
/// where two paths merge.
const MERGE: f64 = 0.75;
/// Steps towards the zero, relative to the distance of a zero with the power 1, and their
/// number.
const APPROACH: f64 = 0.3;
const APPROACHES: usize = 6;
/// Degrees that the elements of the path for the error have more.
const MORE_DEGREES: usize = 2;

/// A path that is relaxed at a fixed time.
struct HeldPath {
    /// Time on the surface of negative time, without its sign.
    time: f64,
    z: Vec<f64>,
    /// `phi`.
    action: f64,
    /// `dphi/du`.
    slope: f64,
    determinant: DtnTwoPanelResult,
    stable: bool,
    /// [`LobattoGoldenRate::relaxed_time_curvature`].
    relaxed: Option<f64>,
    hessians: Option<Arc<TakenHessians>>,
}

impl HeldPath {
    /// `ln c`.
    fn log(&self) -> f64 {
        self.determinant.log_prefactor_ratio - self.action
    }
}

/// Where the integral over real time crosses the real axis in front of a branch point.
#[derive(Debug, Clone)]
pub struct BranchCrossing {
    /// Whether the stationary time of the action lies behind the branch point.
    pub passed: bool,
    /// `ln` of the rate over that of the leading formula, in front of the branch point.
    pub log_factor: Option<f64>,
    /// The next order of the integral, which is in the rate, relative to steepest descent.
    pub next_order: f64,
    /// Time on the reactant.
    pub tau: f64,
    /// Geometry of the hop.
    pub hop: Vec<f64>,
}

/// The rate at the minimum of `c`.
struct Minimum {
    tau: f64,
    hop: Vec<f64>,
    log_rate_times_zr: f64,
    next_order: f64,
    /// Change of `ln k` with fewer points.
    error: f64,
    determinant: DtnTwoPanelResult,
    /// `S''` of the whole `c`.
    curvature: f64,
    /// [`LobattoGoldenRate::relaxed_time_curvature`].
    relaxed: Option<f64>,
    hessians: Option<Arc<TakenHessians>>,
}

/// Paths of one pair at fixed times.
struct Correlation<'a, R, P> {
    pair: &'a mut DiabaticPair<R, P>,
    mesh: &'a PanelMesh,
    options: &'a LobattoGoldenOptions,
    calls: SurfaceCalls,
    /// The reactant is the surface of negative time.
    backward_reactant: bool,
}

/// `int ds Re (1 + i delta s)^(-1/2) exp(-s^2 / 2) / sqrt(2 pi)` over all real `s`.
///
/// With `s = x^2` the integrand is smooth for every `delta`.
fn real_time_average(delta: f64) -> Result<f64, SiError> {
    /// `x^4 / 2` is above 40 there.
    const END: f64 = 3.1;
    let rule = gauss_legendre_rule(16)?;
    let value = |x: f64| {
        let size = 1.0_f64.hypot(delta * x * x);
        x * (0.5 * (size + 1.0)).sqrt() / size * (-0.5 * x.powi(4)).exp()
    };
    let (mut from, mut width) = (0.0, (0.5 / delta.sqrt()).min(0.25));
    let mut sum = 0.0;
    while from < END {
        let half = 0.5 * width.min(END - from);
        for (node, weight) in rule.nodes.iter().zip(&rule.weights) {
            sum += half * weight * value(from + half * (node + 1.0));
        }
        from += 2.0 * half;
        width = (2.0 * width).min(0.25);
    }
    Ok(4.0 * sum / (2.0 * PI).sqrt())
}

/// Coefficients of the polynomial through `values` at the whole numbers around zero.
fn polynomial(values: &[f64]) -> Result<Vec<f64>, SiError> {
    let n = values.len();
    let place = |row: usize| row as f64 - (n / 2) as f64;
    let powers: Vec<f64> = (0..n * n)
        .map(|cell| place(cell / n).powi((cell % n) as i32))
        .collect();
    linalg::solve(&powers, n, values)
}

/// `f` and its derivatives up to the fourth one at the minimum near zero, and its place.
fn minimum(values: &[f64]) -> Result<(f64, [f64; 5]), SiError> {
    let mut coefficients = polynomial(values)?;
    let mut place = 0.0;
    for _ in 0..20 {
        let step = -coefficients[1] / (2.0 * coefficients[2]);
        // The coefficients around the next place.
        for first in 0..coefficients.len() {
            for k in (first..coefficients.len() - 1).rev() {
                coefficients[k] += step * coefficients[k + 1];
            }
        }
        place += step;
        if step.abs() < 1e-12 {
            break;
        }
    }
    let factorials = [1.0, 1.0, 2.0, 6.0, 24.0];
    let derivatives = std::array::from_fn(|k| factorials[k] * coefficients[k]);
    if !(derivatives[2] > 0.0 && f64::abs(place) < 1.0) {
        return Err(no_minimum());
    }
    Ok((place, derivatives))
}

fn no_minimum() -> SiError {
    SiError::runtime(
        "the flux correlation function has no minimum in front of its branch point, so the \
         integral over real time was not found",
    )
}

/// The next order of steepest descent from the derivatives of `f`.
fn next_order_of(derivatives: &[f64; 5]) -> f64 {
    let [_, _, second, third, fourth] = derivatives;
    fourth / (8.0 * second.powi(2)) - 5.0 * third.powi(2) / (24.0 * second.powi(3))
}

impl<'a, R: Pes, P: Pes> Correlation<'a, R, P> {
    /// `None` for a path of the normal regime.
    fn new(
        pair: &'a mut DiabaticPair<R, P>,
        orbit: &'a LobattoGoldenOrbit,
        options: &'a LobattoGoldenOptions,
    ) -> Option<Self> {
        let tau = orbit.tau();
        let backward_reactant = tau < 0.0;
        (backward_reactant || tau > pair.period).then_some(Self {
            pair,
            mesh: &orbit.mesh,
            options,
            calls: orbit.calls,
            backward_reactant,
        })
    }

    fn tau(&self, time: f64) -> f64 {
        if self.backward_reactant {
            -time
        } else {
            self.pair.period + time
        }
    }

    fn time(&self, orbit: &LobattoGoldenOrbit) -> f64 {
        if self.backward_reactant {
            -orbit.tau()
        } else {
            orbit.tau() - self.pair.period
        }
    }

    /// The path at `time` that relaxes from `start`.
    fn at(&mut self, time: f64, start: &[f64]) -> Result<HeldPath, SiError> {
        let (mesh, options) = (self.mesh, self.options);
        let free = options.free_cartesian;
        let last = mesh.layout.n_coord;
        let mut z = start.to_vec();
        z[last] = self.tau(time);
        let mut action = LobattoAction {
            pair: &mut *self.pair,
            mesh,
            free_cartesian: free,
            curvature: Curvature::Surface,
            calls: self.calls,
        };
        let newton = NewtonOptions {
            whole_steps: true,
            ..options.newton()
        };
        let found = find_stationary_path(&mut FixedSplit(&mut action), &mut z, None, &newton)?;
        let by_tau = action.gradient(&z, &found.samples).gradient[last];
        self.calls = action.calls;
        if !found.converged() {
            return Err(found.refusal());
        }
        let hbar = self.pair.hbar;
        let masses = self.pair.masses.clone();
        let samples = found.samples;
        let surfaces = Curvature::Surface;
        let (pair, calls) = (&mut *self.pair, &mut self.calls);
        let hessians = orbit_hessians(pair, mesh, &z, &samples, surfaces, free, calls)?;
        let durations = mesh.half_durations(&z, pair.period);
        let sweep = SweepMesh::new(
            &mesh.shares,
            durations,
            &masses,
            &hessians,
            mesh.layout.degree,
            options,
        )?;
        let mut swept = SweptHessians::default();
        let Fluctuations {
            determinant,
            even,
            odd,
        } = path_fluctuations(
            &sweep,
            &z[..mesh.layout.dim],
            durations,
            &masses,
            free,
            &0.0.into(),
            &mut |alpha, nodes, part| {
                let own = mesh.nodes(alpha);
                let known = own.windows(nodes.len()).position(|own| own == nodes);
                let found = match known {
                    Some(first) => hessians[alpha][first..first + nodes.len()].to_vec(),
                    None => nodal_hessians(
                        &mut *pair, mesh, &z, &samples, alpha, nodes, surfaces, free, calls,
                    )?,
                };
                if options.keep_hessians {
                    swept.add(alpha, nodes, &found);
                }
                match part {
                    SurfacePart::Whole => Ok(found),
                    SurfacePart::Diagonal => found
                        .iter()
                        .map(|hessian| only_diagonal(hessian, masses.len()))
                        .collect(),
                }
            },
        )?;
        let period = self.pair.period;
        let relaxed =
            path_time_curvature(&masses, period, mesh, &z, &samples, &hessians, free, false);
        Ok(HeldPath {
            time,
            relaxed: relaxed.ok().map(|time| time.value),
            action: found.action / hbar,
            slope: if self.backward_reactant {
                -by_tau
            } else {
                by_tau
            } / hbar,
            z,
            determinant,
            stable: even + odd == 0,
            hessians: options.keep_hessians.then(|| {
                Arc::new(TakenHessians {
                    path: hessians,
                    swept,
                    sweep,
                    free,
                    hop_held: options.hop_held,
                })
            }),
        })
    }

    /// A path that is stable, or `None` behind the branch point.
    fn stable_at(&mut self, time: f64, start: &[f64]) -> Result<Option<HeldPath>, SiError> {
        match self.at(time, start) {
            Ok(path) => Ok(Some(path).filter(|path| path.stable)),
            Err(SiError::Golden(_) | SiError::Dtn(_)) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// How fast `Theta` falls at a stationary path, `-d ln Theta / du / sqrt(-d^2 phi / du^2)`.
    fn fall(&mut self, own: &HeldPath) -> Result<f64, SiError> {
        let step = DIFFERENCE * own.time;
        let low = self.at(own.time - step, &own.z)?;
        let high = self.at(own.time + step, &own.z)?;
        let bend = (low.slope - high.slope) / (2.0 * step);
        let fall =
            (high.determinant.log_prefactor_ratio - low.determinant.log_prefactor_ratio) / step;
        if !(bend > 0.0) {
            return Err(SiError::runtime("the path is no maximum in the time"));
        }
        Ok(fall / bend.sqrt())
    }

    /// `d ln c / du` near `path`, and the distance to the branch point if `Theta` goes on in a
    /// straight line. The path at the end of the step has to be stable too.
    fn rise(&mut self, path: &HeldPath) -> Result<Option<(f64, f64)>, SiError> {
        let step = DIFFERENCE * path.time;
        let Some(next) = self.stable_at(path.time + step, &path.z)? else {
            return Ok(None);
        };
        let change = next.determinant.log_prefactor_ratio - path.determinant.log_prefactor_ratio;
        let slope = change / step - 0.5 * (path.slope + next.slope);
        let away = 0.5 * step / change;
        let away = if away > 0.0 { away } else { f64::INFINITY };
        Ok(Some((slope, away)))
    }

    /// A path close to the minimum of `c` between zero and `end`, with the distance over which
    /// `c` changes there. `end` is the stationary time.
    fn find_minimum(&mut self, start: &[f64], end: f64) -> Result<(HeldPath, f64), SiError> {
        let first = self.stable_at(DIFFERENCE * end, start)?;
        let mut low = first.ok_or_else(no_minimum)?;
        let mut low_rise = match self.rise(&low)? {
            Some((rise, _)) if rise < 0.0 => rise,
            _ => return Err(no_minimum()),
        };
        // The time and the rise on the other side. The rise is infinite at the branch point.
        let mut high = (f64::INFINITY, f64::INFINITY);
        for _ in 0..MOST_STEPS {
            let width = high.0 - low.time;
            let next = if high.1.is_finite() {
                // The inverse of the rise is close to a straight line next to the branch point,
                // and the rise itself is one far away from it.
                let part = low_rise / (low_rise - high.1);
                low.time + width * part.clamp(0.1, 0.9)
            } else {
                low.time + (0.5 * width).min(REACH * end)
            };
            let Some(path) = self.stable_at(next, &low.z.clone())? else {
                high = (next, f64::INFINITY);
                continue;
            };
            let Some((rise, away)) = self.rise(&path)? else {
                high = (next, f64::INFINITY);
                continue;
            };
            let unit = away.min(path.time);
            let before = if rise < 0.0 {
                let before = (rise - low_rise) / (path.time - low.time);
                (low, low_rise) = (path, rise);
                before
            } else {
                let before = (high.1 - rise) / (high.0 - path.time);
                let known = high.1.is_finite();
                high = (path.time, rise);
                if known {
                    before
                } else {
                    (rise - low_rise) / (path.time - low.time)
                }
            };
            if (rise / before).abs() < NEAR * unit {
                let found = if rise < 0.0 {
                    self.at(low.time, &low.z.clone())?
                } else {
                    self.at(high.0, &low.z.clone())?
                };
                return Ok((found, unit));
            }
        }
        Err(no_minimum())
    }

    /// Whether the zero of `Theta` in front of `path` is one where two paths merge.
    fn paths_merge(&mut self, path: &HeldPath) -> Result<bool, SiError> {
        let mut last = match self.rise(path)? {
            Some((_, away)) => (path.time, away),
            None => return Ok(false),
        };
        let mut start = path.z.clone();
        let mut power = None;
        for _ in 0..APPROACHES {
            if last.1.is_infinite() {
                return Ok(false);
            }
            let Some(next) = self.stable_at(last.0 + APPROACH * last.1, &start)? else {
                break;
            };
            let Some((_, away)) = self.rise(&next)? else {
                break;
            };
            // `Theta / |Theta'|` is the distance over the power.
            power = Some((next.time - last.0) / (last.1 - away));
            last = (next.time, away);
            start = next.z;
        }
        Ok(power.is_none_or(|power| (0.0..MERGE).contains(&power)))
    }

    /// Steepest descent of `c` through its minimum near `path`.
    fn descend(&mut self, path: &HeldPath, unit: f64) -> Result<Minimum, SiError> {
        let mut spacing = SPACING * unit;
        'closer: for _ in 0..=CLOSER {
            let mut values = vec![path.log(); 2 * SIDE + 1];
            let mut factors = vec![path.determinant.log_prefactor_ratio; 2 * SIDE + 1];
            for side in [-1.0, 1.0] {
                let mut start = path.z.clone();
                for k in 1..=SIDE {
                    let time = path.time + side * k as f64 * spacing;
                    let Some(next) = self.stable_at(time, &start)? else {
                        spacing *= 0.5;
                        continue 'closer;
                    };
                    let place = (SIDE as f64 + side * k as f64) as usize;
                    values[place] = next.log();
                    factors[place] = next.determinant.log_prefactor_ratio;
                    start = next.z;
                }
            }
            let (place, derivatives) = minimum(&values)?;
            let (_, fewer) = minimum(&values[1..2 * SIDE])?;
            let from_theta = 2.0 * polynomial(&factors)?[2] / derivatives[2];
            if from_theta > FROM_THETA && self.paths_merge(path)? {
                return Err(SiError::runtime(
                    "two paths merge in front of the stationary time, and the correlation function \
                     has no branch point there",
                ));
            }
            let next_order = next_order_of(&derivatives);
            if !(next_order.abs() <= LARGEST_NEXT_ORDER) {
                return Err(SiError::runtime(format!(
                    "the next order of the integral over real time is {next_order:.2} of the rate"
                )));
            }
            let log = |derivatives: &[f64; 5]| {
                derivatives[0] - 0.5 * derivatives[2].ln() + next_order_of(derivatives).ln_1p()
            };
            let hbar = self.pair.hbar;
            let time = path.time + place * spacing;
            let there = self.at(time, &path.z)?;
            let tau = self.tau(time);
            let hop = there.z[..self.mesh.layout.dim].to_vec();
            let curvature = -hbar * derivatives[2] / spacing.powi(2);
            let leading =
                log_unnormalized_rate(self.pair, &hop, -hbar * derivatives[0], curvature, 0.0)?;
            return Ok(Minimum {
                tau,
                hop,
                log_rate_times_zr: leading + next_order.ln_1p(),
                next_order,
                error: (log(&derivatives) - log(&fewer)).abs(),
                determinant: there.determinant,
                curvature,
                relaxed: there.relaxed,
                hessians: there.hessians,
            });
        }
        Err(no_minimum())
    }
}

/// Whether `Theta` as a straight line that falls like this changes the leading rate.
pub(crate) fn counts(fall: f64) -> Result<bool, SiError> {
    Ok(fall > 0.0 && 1.0 - real_time_average(fall)? > FAR)
}

/// How fast `Theta` falls at a stable inverted path, in the unit of [`counts`]. `None` for a
/// path of the normal regime, and for one with an unstable direction at its fixed time.
pub(crate) fn fall_of_theta<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    orbit: &LobattoGoldenOrbit,
    options: &LobattoGoldenOptions,
) -> Result<Option<f64>, SiError> {
    let Some(mut correlation) = Correlation::new(pair, orbit, options) else {
        return Ok(None);
    };
    let own = correlation.at(correlation.time(orbit), orbit.dofs())?;
    own.stable.then(|| correlation.fall(&own)).transpose()
}

/// `leading` as it is when no branch point is near, or in its place the rate of the integral
/// over real time in front of the branch point.
pub(super) fn with_branch_points<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    orbit: &LobattoGoldenOrbit,
    seed: &LobattoGoldenSeed,
    options: &LobattoGoldenOptions,
    leading: Result<LobattoGoldenRate, SiError>,
) -> Result<LobattoGoldenRate, SiError> {
    let passed = match &leading {
        Ok(_) => false,
        Err(SiError::Golden(GoldenRefusal::OrbitIndex { .. })) => true,
        Err(_) => return leading,
    };
    let Some(mut correlation) = Correlation::new(pair, orbit, options) else {
        return leading;
    };
    let end = correlation.time(orbit);
    let near = passed
        || match correlation.at(end, orbit.dofs()) {
            // A path with an unstable direction that has a rate is one next to a barrier.
            Ok(own) if own.stable => correlation.fall(&own).and_then(counts).unwrap_or(true),
            Ok(_) => false,
            Err(_) => true,
        };
    let mut calls = correlation.calls;
    if !near {
        return leading.map(|rate| LobattoGoldenRate { calls, ..rate });
    }
    match (
        rate_in_front(pair, orbit, seed, options, &mut calls),
        leading,
    ) {
        (Ok(mut rate), leading) => {
            if let Some(BranchPart::Close(crossing)) = &mut rate.branch {
                let leading = leading.ok();
                crossing.log_factor = leading.map(|leading| rate.log_rate - leading.log_rate);
                crossing.passed = passed;
            }
            Ok(rate)
        }
        (Err(SiError::Golden(_) | SiError::Dtn(_) | SiError::Runtime(_)), Ok(rate)) => {
            Ok(LobattoGoldenRate {
                calls,
                branch: Some(BranchPart::Unknown),
                ..rate
            })
        }
        (Err(SiError::Golden(_) | SiError::Dtn(_) | SiError::Runtime(_)), refused) => refused,
        (Err(error), _) => Err(error),
    }
}

/// Rate of the integral over real time in front of the branch point. Its error is the change
/// with [`MORE_DEGREES`] and that with fewer points around the minimum.
fn rate_in_front<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    orbit: &LobattoGoldenOrbit,
    seed: &LobattoGoldenSeed,
    options: &LobattoGoldenOptions,
    calls: &mut SurfaceCalls,
) -> Result<LobattoGoldenRate, SiError> {
    let found = in_front(pair, orbit, seed, options, calls)?;
    let reactant = reactant_factor(pair, seed, options, calls)?;
    if !reactant.has_rigid_modes(found.determinant.rigid_modes) {
        return Err(different_rigid_motions("the hop"));
    }
    let path = match finer(pair, orbit, seed, options, calls) {
        Ok(finer) => (finer.log_rate_times_zr - found.log_rate_times_zr).abs() + found.error,
        Err(_) if options.keep_coarse => f64::INFINITY,
        Err(error) => return Err(error),
    };
    let log_rate_times_zr = found.log_rate_times_zr;
    let log_rate = log_rate_times_zr - reactant.log_partition;
    Ok(LobattoGoldenRate {
        orbit: orbit.clone(),
        rate: log_rate.exp(),
        log_rate,
        rate_times_zr: log_rate_times_zr.exp(),
        log_rate_times_zr,
        tau_curvature: found.curvature,
        log_partition: reactant.log_partition,
        error: LogRateError {
            path,
            // The finer path has a finer determinant too.
            determinant: 0.0,
            rounding: found.determinant.rounding + reactant.rounding,
            hessians: Some(0.0),
            reactant: reactant.offset,
        },
        dtn: found.determinant,
        branch: Some(BranchPart::Close(BranchCrossing {
            passed: false,
            log_factor: None,
            next_order: found.next_order,
            tau: found.tau,
            hop: found.hop,
        })),
        hessian_source: [HessianSource::Surface; 2],
        calls: *calls,
        relaxed_time_curvature: found.relaxed,
        hessians: found.hessians,
    })
}

fn in_front<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    orbit: &LobattoGoldenOrbit,
    seed: &LobattoGoldenSeed,
    options: &LobattoGoldenOptions,
    calls: &mut SurfaceCalls,
) -> Result<Minimum, SiError> {
    let start = orbit.mesh.seed(seed, pair.period, 0.0)?;
    let mut correlation = Correlation::new(pair, orbit, options)
        .ok_or_else(|| SiError::runtime("the path is in the normal regime"))?;
    let before = correlation.calls;
    let end = correlation.time(orbit);
    let found = correlation
        .find_minimum(&start, end)
        .and_then(|(path, unit)| correlation.descend(&path, unit));
    let after = correlation.calls;
    calls.gradients += after.gradients - before.gradients;
    calls.hessians += after.hessians - before.hessians;
    found
}

/// [`in_front`] on elements of a higher degree.
fn finer<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    orbit: &LobattoGoldenOrbit,
    seed: &LobattoGoldenSeed,
    options: &LobattoGoldenOptions,
    calls: &mut SurfaceCalls,
) -> Result<Minimum, SiError> {
    let options = LobattoGoldenOptions {
        degree: options.degree + MORE_DEGREES,
        ..options.clone()
    };
    let start = LobattoGoldenSeed {
        hop: orbit.hop().to_vec(),
        tau: orbit.tau(),
        turning_reactant: Some(orbit.turning_reactant().to_vec()),
        turning_product: Some(orbit.turning_product().to_vec()),
        ..seed.clone()
    };
    let orbit = lobatto_golden_rule_orbit(pair, &start, &options)?;
    *calls += orbit.calls;
    in_front(pair, &orbit, seed, &options, calls)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The expected values are from mpmath, and those of `exp(z) K_(1/4)(z) / (delta sqrt(2 pi))`
    /// with `z = 1 / (4 delta^2)`.
    #[test]
    fn the_average_over_real_time_is_that_of_mpmath() -> Result<(), SiError> {
        for (delta, expected) in [
            (0.1, 0.996_328_838_507_980_2),
            (1.0, 0.838_561_081_209_756),
            (10.0, 0.367_154_613_037_403_6),
            (1000.0, 0.038_443_782_631_046_53),
        ] {
            let got = real_time_average(delta)?;
            assert!((got - expected).abs() < 1e-13, "{delta}: {got}");
        }
        Ok(())
    }

    /// `f = -ln(1 - v) / 2 - v`, as next to a branch point, has its minimum at `v = 1/2` with
    /// the derivatives 2, 8 and 48.
    #[test]
    fn a_minimum_next_to_a_branch_point_has_its_derivatives() -> Result<(), SiError> {
        let spacing = 0.04;
        let values: Vec<f64> = (-4..=4)
            .map(|k| {
                let v = 0.49 + spacing * f64::from(k);
                -0.5 * (1.0 - v).ln() - v
            })
            .collect();
        let (place, derivatives) = minimum(&values)?;
        assert!((place * spacing - 0.01).abs() < 1e-5);
        for (k, expected) in [(0, 0.5 * 2.0_f64.ln() - 0.5), (2, 2.0), (3, 8.0), (4, 48.0)] {
            let got = derivatives[k] / spacing.powi(k as i32);
            assert!((got / expected - 1.0).abs() < 5e-3, "{k}: {got}");
        }
        assert!((next_order_of(&derivatives) + 1.0 / 6.0).abs() < 5e-3);
        Ok(())
    }
}
