//! What a thermal rate of a molecule has beyond its instanton.
//!
//! On quadratic surfaces that do not turn, the rate is the integral of a correlation function in
//! closed form. The surfaces of the files turn with the molecule, which paths at a few times on
//! the product add to it. Engines have no closed form, and there the paths alone give the leading
//! order at the time where the whole integrand is smallest.

use super::super::correlation::{within, Behaviour, Correlation, FreeRotation, Settled};
use super::super::hop_time::{hop_time, next_order_at_the_end, reached, Lifted, Polynomial};
use super::super::miss::USELESS;
use super::super::near_line::axis_of;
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
    /// Whether the paths at other times end so close to the one of the rate that their integral
    /// says nothing about it.
    pub paths_end: bool,
    /// Standard deviation of the logarithm of the rate by the noise of all paths. `None` for
    /// the instanton alone and without noise.
    pub deviation: Option<f64>,
    /// Logarithm of the integral of the quadratic surfaces over the part of it that belongs to the
    /// crossing of the path. From [`LARGE_ERROR`] on the rate does not have this integral.
    pub others: f64,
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

    /// Steepest descent at the time where the whole function is smallest.
    fn log_leading(&self) -> Option<f64> {
        let curvature = self.correlation.curvature(self.time)?;
        let start = self.correlation.log_start(self.time)?;
        Some(start + 0.5 * ln_certified(2.0 * PI / curvature) + self.turning)
    }
}

/// What the integrand of the paths has besides that of the correlation function.
fn beyond_harmonic(points: &[Lifted], correlation: &Correlation) -> Option<Polynomial> {
    Polynomial::of_values(points, |point| {
        Some(point.log_integrand() - correlation.log_start(point.time)?)
    })
}

/// What a factor for the bend of a crossing and the integral over the time have both, and what is
/// open about it, both in `ln k`.
///
/// Close to a line both describe how the bend changes the bond lengths at which the two states are
/// equal in energy, and the moment of inertia about the line. The integral has other vibrations
/// too and does not say which part the bend is. No more can count twice than either of them has.
fn counted_twice(factor: f64, integral: f64) -> [f64; 2] {
    let twice = factor.clamp(integral.min(0.0), integral.max(0.0));
    [twice, twice.abs()]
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

/// Second derivatives without those along `slope`, or `None` where the surface does not bend up
/// along it.
fn without_rise(slope: &[f64], hessian: &[f64]) -> Option<Vec<f64>> {
    let n = slope.len();
    let square = exact_dot_f64(slope, slope);
    let along: Vec<f64> = (hessian.chunks_exact(n))
        .map(|row| exact_dot_f64(row, slope) / square)
        .collect();
    let rise = exact_dot_f64(&along, slope) / square;
    let cell = |(k, value): (usize, &f64)| {
        let (i, j) = (k / n, k % n);
        value - along[i] * slope[j] - slope[i] * along[j] + rise * slope[i] * slope[j]
    };
    (rise > 0.0).then(|| hessian.iter().enumerate().map(cell).collect())
}

impl Channel<'_> {
    /// The function of the quadratic surfaces that do not turn, and the time of their path.
    ///
    /// The rate `has_bend` when it has a factor for the bend of a crossing on a line or close to
    /// it. The factor has what the bend changes in the bond lengths at which the two states are
    /// equal in energy, and the moment of inertia about the line. In the integral over the time
    /// these are changes of the fluctuations with the time, which would count twice. A straight
    /// crossing leaves its bends out here, and one close to a line in [`Self::twice`].
    fn fixed_correlation(&self, beta: f64, has_bend: bool) -> Option<(Correlation, f64)> {
        self.fixed(self.surfaces_of_the_paths(), beta, has_bend)
    }

    /// The paths of files take straight steps, and those of engines the real surfaces.
    fn surfaces_of_the_paths(&self) -> [(f64, &[f64], &[f64]); 2] {
        match self.molecule.engines {
            Some(_) if self.takes_bonds() => self.best_surfaces(),
            _ => self.surfaces(),
        }
    }

    /// Whether the integral has the lengths, angles and torsions as coordinates. With one linear
    /// structure and one bent one the bend is a pair in one of them, which no harmonic angle
    /// describes. A model with a known rate shows that straight steps are closer.
    fn takes_bonds(&self) -> bool {
        self.in_bonds.is_some() && !self.only_one_is_linear()
    }

    /// The same of other surfaces.
    fn fixed(
        &self,
        surfaces: [(f64, &[f64], &[f64]); 2],
        beta: f64,
        has_bend: bool,
    ) -> Option<(Correlation, f64)> {
        let whole = Correlation::new(surfaces, beta).ok()?;
        let time = self.harmonic_path(&whole).ok()?.time;
        if self.split.modes == 5 && has_bend {
            let along = within(surfaces, &self.along_the_line()?);
            let along = along
                .each_ref()
                .map(|(energy, slope, hessian)| (*energy, &slope[..], &hessian[..]));
            return Some((Correlation::new(along, beta).ok()?, time));
        }
        Some((whole, time))
    }

    /// The internal directions of a straight crossing that keep it straight.
    fn along_the_line(&self) -> Option<Vec<Vec<f64>>> {
        let axis = axis_of(&self.molecule.crossing).ok()?;
        let columns = self.split.internal.columns().into_iter();
        let on_line: Vec<Vec<f64>> = columns
            .map(|column| {
                let atoms = column.to_vec();
                (atoms.chunks_exact(3))
                    .map(|atom| exact_dot_f64(atom, &axis))
                    .collect()
            })
            .collect();
        let n = on_line.len();
        let shares: Vec<f64> = (0..n * n)
            .map(|cell| exact_dot_f64(&on_line[cell / n], &on_line[cell % n]))
            .collect();
        let (shares, directions) = linalg::eigh(&shares, n).ok()?;
        let kept = (0..n).filter(|k| shares[*k] > 0.5);
        Some(
            kept.map(|k| (0..n).map(|i| directions[i * n + k]).collect())
                .collect(),
        )
    }

    /// Logarithm of what the integrand of a path has from the bend of a straight crossing that has
    /// a factor of its own. `None` where it is not known.
    fn log_of_bend(&self, path: &LobattoGoldenRate, beta: f64, has_bend: bool) -> Option<f64> {
        if !has_bend || self.split.modes != 5 {
            return Some(0.0);
        }
        let time = beta - path.orbit.tau();
        // The fluctuations of a straight path are those of straight steps across it.
        let whole = Correlation::new(self.surfaces(), beta).ok()?;
        let whole = whole.log_start(time)?;
        Some(whole - self.fixed_correlation(beta, has_bend)?.0.log_start(time)?)
    }

    /// [`counted_twice`] for a crossing close to a line. The function of a straight crossing has no
    /// bend. `ln_bend` is the factor for the bend that the rate has.
    fn twice(&self, ln_bend: Option<f64>, integral: f64) -> [f64; 2] {
        match ln_bend.filter(|_| self.split.modes != 5) {
            Some(factor) => counted_twice(factor, integral),
            None => [0.0; 2],
        }
    }

    /// Logarithm of the integral over the first pass on quadratic surfaces that do not turn over
    /// its leading order.
    pub(super) fn fixed_factor(&self, beta: f64, has_bend: bool) -> Option<f64> {
        let (correlation, time) = self.fixed_correlation(beta, has_bend)?;
        Some(Carried::new(&correlation, time, None)?.log()? - correlation.log_leading(time)?)
    }

    /// What lengths, angles and torsions as coordinates add to the integral of files in straight
    /// steps, in `ln k`.
    ///
    /// `None` where only one kind of steps has an integral that belongs to the path.
    fn by_other_steps(&self, first: &Lifted, beta: f64, has_bend: bool) -> Option<f64> {
        if !self.takes_bonds() {
            return None;
        }
        let of = |surfaces| {
            let (correlation, time) = self.fixed(surfaces, beta, has_bend)?;
            let distance = (first.time - time).abs() * first.curvature.sqrt();
            let still = Carried::new(&correlation, time, None).filter(|_| distance < SAME_PATH)?;
            Some(still.log()? - correlation.log_leading(time)?)
        };
        Some(of(self.best_surfaces())? - of(self.surfaces())?)
    }

    /// Logarithms of the integral over its leading order for files at three temperatures, of which
    /// the second is that of `path`. An integral that belongs to the path at one of them only would
    /// be a jump between them, so the second kind of steps counts at all of them or at none.
    pub(super) fn factors_of_files(
        &self,
        path: &LobattoGoldenRate,
        betas: [f64; 3],
        has_bend: bool,
    ) -> [Option<f64>; 3] {
        // The time of the path on the product is that at its own temperature.
        let first = Lifted::of_path(path, 0.0, betas[1], 0.0);
        let more = |beta: f64| self.by_other_steps(first.as_ref()?, beta, has_bend);
        let more = match betas.map(more) {
            [Some(colder), Some(middle), Some(hotter)] => [colder, middle, hotter],
            _ => [0.0; 3],
        };
        std::array::from_fn(|i| Some(self.fixed_factor(betas[i], has_bend)? + 0.5 * more[i]))
    }

    /// Logarithm of the integral of the quadratic surfaces over the part of it that belongs to the
    /// crossing of the path.
    ///
    /// The integral has every crossing of these surfaces. They are the molecule only near the
    /// crossing point, so another crossing is mostly not one of the molecule, and its part is an
    /// error. Leading orders say how large it is.
    ///
    /// In the cold another path can have a large leading order and no part in the integral, whose
    /// contour does not go through it. The integral is then far smaller than this path alone.
    fn of_other_crossings(&self, beta: f64, has_bend: bool) -> f64 {
        let share = self
            .fixed_correlation(beta, has_bend)
            .and_then(|(correlation, time)| correlation.other_paths(time));
        let whole = self.fixed_factor(beta, has_bend).map(exp_certified);
        share
            .filter(|share| whole.is_none_or(|whole| *share < USELESS * whole))
            .map_or(0.0, |share| ln_certified(1.0 + share))
    }

    /// The rate without paths at other times.
    ///
    /// The integral of the harmonic surfaces has what their own instanton misses, and in models
    /// of bent molecules this is most of what the first pass misses. The whole of it is the error.
    fn beyond_one_path(
        &self,
        first: Option<&Lifted>,
        check: &Check,
        beta: f64,
        ln_bend: Option<f64>,
    ) -> Beyond {
        let has_bend = ln_bend.is_some();
        let others = self.of_other_crossings(beta, has_bend);
        let belongs = others < LARGE_ERROR
            && check
                .quadratic
                .as_ref()
                .map_or(true, |own| matches!(own.integral, Integral::OfPath(_)));
        let log = first.filter(|_| belongs).and_then(|first| {
            let (_, time) = self.fixed_correlation(beta, has_bend)?;
            let distance = (first.time - time).abs() * first.curvature.sqrt();
            self.fixed_factor(beta, has_bend)
                .filter(|_| distance < SAME_PATH)
        });
        // That of files gets what the integral changes in `beyond`.
        let error = log.map(|log| match self.molecule.engines {
            Some(_) => (log - others).abs() + others,
            None => others,
        });
        let log = log.unwrap_or(0.0);
        Beyond {
            log: log - self.twice(ln_bend, log)[0],
            error,
            first_pass: error,
            returned: None,
            settled: false,
            paths_end: false,
            deviation: None,
            others,
            calls: SurfaceCalls::default(),
        }
    }

    /// The part of the correlation function that comes back with the vibrations that the reactant
    /// of an engine has at its minimum.
    ///
    /// The second derivatives at the crossing point do not have the period of a bond that is far
    /// out there: a Morse curve is flat close to it, and the surfaces of the crossing point then
    /// show no return. Here the reactant is quadratic around its minimum and goes through the
    /// crossing point with the energy of the product. A product that falls more and more slowly
    /// has a minimum on its quadratic surface only, so one that takes the molecule apart is
    /// straight along its slope. `None` where this function has no line.
    fn returned_to_minimum(&self, beta: f64, calls: &mut SurfaceCalls) -> Option<f64> {
        let molecule = self.molecule;
        let engines = molecule.engines.as_ref()?;
        let (place, reactant) = self.reduced(&molecule.minimum, &molecule.reactant)?;
        let slope: Vec<f64> = (reactant.hessian.chunks_exact(place.len()))
            .map(|row| -exact_dot_f64(row, &place))
            .collect();
        let [_, (energy, fall, hessian)] = self.best_surfaces();
        let share = |hessian: &[f64]| {
            let surfaces = [
                (energy, &slope[..], &reactant.hessian[..]),
                (energy, fall, hessian),
            ];
            let correlation = Correlation::new(surfaces, beta).ok()?;
            let from = self.stationary_path(&correlation).ok()?.time;
            correlation.returned_to_reactant(correlation.smallest(from, |_| 0.0)?)
        };
        let held = share(hessian);
        let Some(straight) = without_rise(fall, hessian) else {
            return held;
        };
        let open = share(&straight);
        if [held, open].iter().flatten().all(|share| *share < SMALL) {
            return held;
        }
        let mut cost = Cost::default();
        let masses = coordinate_masses(&molecule.masses_amu);
        let apart = engines.product_falls_apart(&molecule.crossing, &masses, &mut cost);
        calls.gradients += cost.gradients;
        calls.hessians += cost.hessians;
        if apart {
            open
        } else {
            held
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
        has_bend: bool,
    ) -> Beyond {
        let unseen = (self.returned_to_minimum(beta, &mut beyond.calls)).unwrap_or(0.0);
        if !check.returns() {
            beyond.error = beyond.error.map(|first| first + unseen);
            return beyond;
        }
        // Where the product bends down, its harmonic surface takes the molecule away for good,
        // and the product itself holds it.
        if check.held.is_some() {
            beyond.error = None;
            return beyond;
        }
        let later = |surfaces| -> Option<f64> {
            let (correlation, time) = self.fixed(surfaces, beta, has_bend)?;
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
            let turning = (points.len() > 1).then(|| beyond_harmonic(points, &correlation));
            match turning.flatten() {
                Some(turning) => Some(fixed.max(change(Some(&turning))?)),
                None => Some(fixed),
            }
        };
        // The phase depends on the steps of the atoms too.
        let other = match self.molecule.engines {
            Some(_) => self.surfaces(),
            None => self.best_surfaces(),
        };
        let other = self.takes_bonds().then(|| later(other)).flatten();
        let unseen = unseen.max(other.unwrap_or(0.0));
        beyond.error = beyond
            .error
            .zip(later(self.surfaces_of_the_paths()))
            .map(|(first, later)| first + later.max(unseen));
        beyond
    }

    /// A path at another time on the product, see [`Self::search`] for `thorough`.
    fn at_another_time(
        &self,
        path: &LobattoGoldenRate,
        lift: f64,
        beta: f64,
        coupling: f64,
        thorough: bool,
    ) -> Option<LobattoGoldenRate> {
        let options = LobattoGoldenOptions {
            element_shares: Some(ElementLengths::of_path(&path.orbit).shares()),
            keep_coarse: true,
            ..self.options(beta)
        };
        let own = Start::of_path(path, beta);
        let shift = self.product_shift(beta).unwrap_or(0.0);
        let raised = self.correlation(beta).and_then(|surfaces| {
            let [still, raised] = [shift, lift].map(|lift| {
                let path = self.lifted_path(&surfaces, lift)?;
                Ok::<_, SiError>(self.placed(Start::of_harmonic(&surfaces, &path)))
            });
            Ok([still?, raised?])
        });
        let starts = match raised {
            Ok([_, raised]) if self.molecule.engines.is_none() => {
                vec![[raised.clone(), raised], [own.clone(), own]]
            }
            // The path of the engines moves about as the one on the quadratic surfaces does.
            Ok([still, raised]) => vec![[own.clone().moved(&still, &raised), own]],
            Err(_) => vec![[own.clone(), own]],
        };
        starts.into_iter().find_map(|starts| {
            self.lifted(lift, starts, beta, coupling, &options, thorough)
                .ok()
        })
    }

    /// The rate beyond the instanton.
    ///
    /// Files do not say which steps the molecule takes. In surfaces of an engine straight ones are
    /// closer, and in surfaces that are harmonic in lengths and angles the others. So the rate has
    /// the mean of both.
    ///
    /// The integral is the next order after the instanton as far as second derivatives have it. The
    /// third and fourth ones, which files do not have, belong to the same order, and nothing says
    /// that they are smaller. So they are taken to change as large a share of the rate as the
    /// integral does with the steps where it changes more. For a small change this is what it does
    /// to the logarithm in the mean, and half of the difference between the two kinds of steps.
    pub(super) fn beyond(
        &self,
        path: &LobattoGoldenRate,
        check: &Check,
        beta: f64,
        coupling: f64,
        ln_bend: Option<f64>,
    ) -> Beyond {
        let mut beyond = self.beyond_by_paths(path, check, beta, coupling, ln_bend);
        if self.molecule.engines.is_some() || beyond.first_pass.is_none() || beyond.paths_end {
            return beyond;
        }
        let first = Lifted::of_path(path, 0.0, beta, ln_certified(coupling.abs()));
        let more = first.and_then(|first| self.by_other_steps(&first, beta, ln_bend.is_some()));
        let straight = beyond.log;
        let other = straight + more.unwrap_or(0.0);
        beyond.log = 0.5 * (straight + other);
        let changed = 1.0 - exp_certified(-straight.abs().max(other.abs()));
        for error in [&mut beyond.error, &mut beyond.first_pass] {
            *error = error.map(|error| error + changed);
        }
        beyond
    }

    /// The rate from paths at other times and the integral of the surfaces that they are on.
    pub(super) fn beyond_by_paths(
        &self,
        path: &LobattoGoldenRate,
        check: &Check,
        beta: f64,
        coupling: f64,
        ln_bend: Option<f64>,
    ) -> Beyond {
        let has_bend = ln_bend.is_some();
        let log_coupling = ln_certified(coupling.abs());
        let mut calls = SurfaceCalls::default();
        // The path of a rate can have a higher product, whose energy its rate does not contain.
        let shift = self.product_shift(beta).unwrap_or(0.0);
        let Some(first) = Lifted::of_path(path, 0.0, beta, log_coupling) else {
            let alone = self.beyond_one_path(None, check, beta, ln_bend);
            return self.with_later_passes(alone, &[], check, beta, has_bend);
        };
        let instanton = first.log;
        let first = first.raised(shift);
        let of_files = self.molecule.engines.is_none();
        let others = if of_files {
            self.of_other_crossings(beta, has_bend)
        } else {
            0.0
        };
        if others >= LARGE_ERROR {
            let alone = self.beyond_one_path(None, check, beta, ln_bend);
            return self.with_later_passes(alone, &[], check, beta, has_bend);
        }
        let of_bend = self.log_of_bend(path, beta, has_bend);
        let fixed = self.fixed_correlation(beta, has_bend);
        // The whole integral of the surfaces themselves, where it belongs to this path.
        let own = fixed
            .as_ref()
            .filter(|(correlation, time)| of_files && correlation.log_start(*time).is_some());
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
                lift: shift + first.curvature * (found.time - first.time),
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
                let more = found.lift - shift;
                shift + more.abs().clamp(0.5 * FIRST_LIFT * unit, unit) * more.signum()
            }
            None => shift - FIRST_LIFT * unit,
        };
        // Where the thorough search finds no path, it seldom finds one at a nearer time.
        let mut thorough = true;
        for _ in 0..MOST_LIFTS {
            let path = self.at_another_time(path, lift, beta, coupling, thorough);
            thorough &= path.is_some();
            let point = path.and_then(|path| {
                calls += path.calls;
                left = left.max(path.error.total()?);
                let mut point = Lifted::of_path(&path, lift, beta, log_coupling)?;
                point.log -= self.log_of_bend(&path, beta, has_bend)? - of_bend?;
                let noise = self.molecule.changes_by_noise(&path, points.len());
                Some((point, noise))
            });
            let Some((point, noise)) = point else {
                lift = another(&points, 0.5 * (shift + lift) / unit) * unit;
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
                    let small = (next.log - instanton).abs() < SMALL && change < SMALL;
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
        if own.is_none() && next_order_at_the_end(&points).is_some_and(|next| next >= LARGE_ERROR) {
            let found = found.filter(|found| reached(&points, found.time));
            let error = found.map(|found| {
                let log = found.log - instanton;
                found.error + change + left + log.abs() + self.twice(ln_bend, 0.0)[1]
            });
            let error = error.filter(|error| *error < ln_certified(USELESS));
            let beyond = Beyond {
                log: 0.0,
                error,
                first_pass: error,
                returned: None,
                settled: false,
                paths_end: true,
                deviation: None,
                others,
                calls,
            };
            return self.with_later_passes(beyond, &points[..1], check, beta, has_bend);
        }
        let mut points = &points[..];
        let far = found;
        let mut found = found.filter(|found| points.len() > 1 && reached(points, found.time));
        // The first path has what the turning adds at its own time. It says more than a polynomial
        // that is used far from the paths, or that still changes with the last one.
        let nearest = estimate(&points[..1]).filter(|_| own.is_some());
        if let Some(nearest) = nearest {
            let moved = (nearest.log - instanton).abs();
            let apart = |other: Estimate| (other.log - nearest.log).abs();
            let wide = match found {
                Some(found) => moved.max(apart(found)),
                None => far
                    .filter(|_| change.is_finite())
                    .map_or(moved, |far| moved.min(apart(far))),
            };
            if found.is_none() || wide < change {
                points = &points[..1];
                found = Some(nearest);
                change = wide;
            }
        }
        let alone = || {
            let alone = Beyond {
                calls,
                ..self.beyond_one_path(Some(&first), check, beta, ln_bend)
            };
            self.with_later_passes(alone, &points[..1], check, beta, has_bend)
        };
        // One estimate alone says nothing about its error.
        let Some(found) = found.filter(|_| own.is_some() || change.is_finite()) else {
            return alone();
        };
        let numerical = found.error + change + left + others;
        let log = found.log - instanton;
        let [twice, open] = self.twice(ln_bend, log);
        if own.is_none() {
            let log = log - twice;
            let error = numerical + open + LEFT * log.abs();
            // Few paths can say less than the harmonic surfaces. The error of these then has the
            // difference to the paths too.
            let harmonic = || self.beyond_one_path(Some(&first), check, beta, ln_bend);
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
                return self.with_later_passes(other, &points[..1], check, beta, has_bend);
            }
            let beyond = Beyond {
                log,
                error: Some(error),
                first_pass: Some(error),
                returned: None,
                settled: false,
                paths_end: false,
                deviation: deviation_by_paths(points, drawn),
                others,
                calls,
            };
            return self.with_later_passes(beyond, points, check, beta, has_bend);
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
        let rigid = log_rigid_factor(self.split.modes, self.split.log_det, beta)
            + of_bend.filter(|_| self.split.modes == 5).unwrap_or(0.0);
        let turned = (found.log - twice - still - rigid).abs() + open;
        let returned = match (carried.behaviour.returned, check.returned()) {
            (Some(own), Some(first)) => Some(own.max(first)),
            (own, _) => own,
        };
        let mut beyond = Beyond {
            log: log - twice,
            error: Some(numerical + turned),
            first_pass: Some(numerical + turned),
            returned,
            settled: false,
            paths_end: false,
            deviation: None,
            others,
            calls,
        };
        let much = check.returns() || returned.is_some_and(|share| share > DOUBTFUL_RETURN);
        let some = returned.is_none_or(|share| share > SMALL);
        if !much && !some {
            beyond.error = returned.map(|share| numerical + turned + share);
            return beyond;
        }
        // Where much comes back the function does not fall far enough for an integral of the first
        // pass alone, and its leading order says more.
        let leading = carried.log_leading().filter(|_| much);
        let one_pass = leading.unwrap_or(found.log);
        let fixed_leading = fixed.log_leading().filter(|_| much);
        // The turning shifts the energy of the product, and with it the phase of every later pass.
        // The files say this shift to first order only, so an integral that settles with or without
        // it is a rate, whose error has what the other one leaves open.
        let all = self.free_rotation().and_then(|rotation| {
            let [own, fixed] =
                [&carried, &fixed].map(|one| one.correlation.log_settled(one.time, &rotation));
            own.zip(fixed)
        });
        let error = all.as_ref().map(|(own, fixed)| {
            let turned = (own.log + carried.turning - fixed.log - rigid - twice).abs() + open;
            // The later passes depend on the energies of the levels, which harmonic surfaces do not
            // have as exactly as the passes ask for. So all that they change is in the error.
            let still = fixed_leading.map_or(one_pass, |leading| leading + rigid);
            let later = [one_pass, still].map(|first| (own.log + carried.turning - first).abs());
            let later = later[0].max(later[1]);
            numerical + turned + own.spread.max(fixed.spread) + later
        });
        match all {
            Some((own, fixed)) if own.is_settled() || fixed.is_settled() => {
                beyond.log = own.log + carried.turning - twice - instanton;
                beyond.settled = true;
                beyond.error = error;
            }
            _ if much => {
                let log = one_pass - instanton;
                beyond.log = log - self.twice(ln_bend, log)[0];
                beyond.error = error;
            }
            _ => beyond.error = returned.map(|share| numerical + turned + share),
        }
        beyond
    }

    /// The rotation with each state at the bottom of its bound vibrations.
    fn free_rotation(&self) -> Option<FreeRotation> {
        let masses: Vec<f64> = self.masses.iter().step_by(3).copied().collect();
        let tensors = self.internal.each_ref().map(|surface| {
            let count = surface.gradient.len();
            let (curvatures, columns) = linalg::eigh(&surface.hessian, count).ok()?;
            let mut bottom = vec![0.0; count];
            for (k, curvature) in curvatures.iter().enumerate().filter(|(_, own)| **own > 0.0) {
                let direction: Vec<f64> = columns.iter().skip(k).step_by(count).copied().collect();
                let step = exact_dot_f64(&direction, &surface.gradient) / curvature;
                for (value, part) in bottom.iter_mut().zip(&direction) {
                    *value -= step * part;
                }
            }
            Some(inertia_tensor(&self.geometry(&bottom), &masses))
        });
        let [Some(reactant), Some(product)] = tensors else {
            return None;
        };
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

/// Standard deviation of the rate by the noise of all its paths. That of one path alone is
/// smaller, because the time and the width of the integrand come from their differences.
fn deviation_by_paths(points: &[Lifted], drawn: Vec<Option<DrawnChanges>>) -> Option<f64> {
    let drawn: Vec<DrawnChanges> = drawn.into_iter().collect::<Option<_>>()?;
    let scale = drawn
        .iter()
        .fold(1.0, |least: f64, one| least.min(one.scale));
    let expected = hop_time(points)?.log;
    let changes: Result<Vec<Vec<HessianChange>>, SiError> =
        drawn.into_iter().map(|one| one.changes).collect();
    let changes = changes.and_then(|changes| {
        let change = |draw: usize| {
            let paths = points.iter().zip(&changes);
            let noisy: Vec<Lifted> = paths
                .map(|(point, all)| point.changed(&all[draw]))
                .collect();
            let found = hop_time(&noisy).ok_or_else(|| {
                SiError::value("the integral over the time has no saddle with this noise")
            })?;
            Ok(found.log - expected)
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
    let own = points[0].lift / unit;
    let wanted = wanted.clamp(own - LARGEST_LIFT, own + LARGEST_LIFT);
    let free = |lift: &f64| {
        points
            .iter()
            .all(|point| (point.lift / unit - lift).abs() > SMALLEST_STEP)
    };
    let side = if wanted < own { -1.0 } else { 1.0 };
    let steps = (0..=2 * MOST_LIFTS).map(|k| wanted + side * 2.0 * SMALLEST_STEP * k as f64);
    let mut steps = steps.filter(free);
    steps.next().unwrap_or(wanted)
}

#[cfg(test)]
mod tests {
    use super::{counted_twice, without_rise};

    #[test]
    fn no_more_counts_twice_than_the_factor_or_the_integral_has() {
        assert_eq!(counted_twice(-0.125, -0.5), [-0.125, 0.125]);
        assert_eq!(counted_twice(-0.5, -0.125), [-0.125, 0.125]);
        assert_eq!(counted_twice(0.25, 0.5), [0.25, 0.25]);
        assert_eq!(counted_twice(0.25, -0.5), [0.0, 0.0]);
        assert_eq!(counted_twice(0.25, 0.0), [0.0, 0.0]);
    }

    #[test]
    fn a_surface_without_its_rise_is_straight_along_its_slope() {
        let slope = [3.0, 4.0];
        let straight = without_rise(&slope, &[2.0, 0.5, 0.5, 1.0]).unwrap();
        for row in straight.chunks_exact(2) {
            assert!((row[0] * slope[0] + row[1] * slope[1]).abs() < 1e-14);
        }
        let across = [-0.8, 0.6];
        let bend = |hessian: &[f64]| -> f64 {
            let cells = hessian.iter().enumerate();
            cells.map(|(k, h)| h * across[k / 2] * across[k % 2]).sum()
        };
        let before = bend(&[2.0, 0.5, 0.5, 1.0]);
        assert!((bend(&straight) - before).abs() < 1e-14);
        assert!(without_rise(&slope, &[-2.0, 0.0, 0.0, -1.0]).is_none());
    }
}
