//! The orbit search on forces that carry noise.
//!
//! An electronic-structure code ends its self-consistent field at a limit, and
//! what is left of the error jumps from one geometry to the next. The residual
//! of an orbit is a weighted sum of forces, so it cannot fall below the same
//! sum of their errors. More cosines do not help: they let in as much noise as
//! they average out.
//!
//! [`Machine::notice_noise`] recognises that where the search is stuck. The
//! target of `ln κ` then becomes the smallest one that the noise allows, and
//! the same search goes on with it: the residual limits rise, and so does the
//! share of the bar that stands for the orbit. A search that is never stuck
//! never asks, and is the same to the last bit.

use super::{
    dot, lift, local_at, mass_scaled, norm, residual_unit, Accuracy, ColdOrbit, ColdSystem, Local,
    Machine, Point, LARGEST_ORBIT_FACTOR,
};
use crate::carried::{path_noise, NOISE_MARGIN};
use crate::chirp::ChirpGrid;
use crate::counter::CallCounter;
use crate::error::SiError;
use crate::pes::Pes;

/// Largest target that a user may set, and so the largest that noise may.
const LARGEST_TARGET: f64 = 0.1;

/// Share of the noise at a node that is left on a grid four times as fine. A
/// jump of the surface leaves 0.5 and noise 1.
const NOISE_LEFT: f64 = 0.7;

/// The same on a grid twice as fine, where only a path that is not resolved
/// leaves less.
const UNRESOLVED_LEFT: f64 = 0.4;

/// Most that a finer grid shows of noise. NWChem ends some of its geometries
/// much closer than others, and showed up to 3.9 with H + H2. A narrow part of
/// the surface that the coarse grid had missed shows 27 and more.
const NOISE_SHOWN: f64 = 5.0;

/// Largest residual, in units of what [`path_noise`] leaves in one, that noise
/// is asked about. The error of a self-consistent field is alike at neighbouring
/// points, so its slow part is larger than the fast one that is measured. With
/// NWChem it moved the residual of H + H2 by up to 21 of these units.
const SLOW_PART: f64 = 50.0;

/// Orders of the two differences that [`scatter`] compares. Noise has the same size
/// in both, and a smooth path far less in the higher one.
const ORDERS: [usize; 2] = [6, 10];

/// Least share of the lower difference that the higher one has where it is noise.
const NOISE_STAYS: f64 = 0.1;

/// Fewest points that show noise.
const FEWEST: usize = 25;

/// Scatter over the largest force that is not taken for noise. The last cosines of
/// a path that ends just beyond a corner leave up to 5e-10 on model barriers.
const ROUNDING: f64 = 2e-9;

/// Least share of the differences between every second point that those between
/// neighbours have where the forces jump. A jump has all of it, and a corner of the
/// curvature at most 0.69, wherever it is between the points.
const JUMP_STAYS: f64 = 0.8;

/// Points beside a turning point that [`jumps`] leaves out. A corner just before it
/// changes the last point alone, and that looks like a jump on every grid.
const TURNING: usize = 2;

/// Median of the size of a normal variable, in standard deviations.
const MEDIAN: f64 = 0.6745;

/// Times that noise is found before it refuses a search, which has no larger
/// target then. The search can still end by itself, but not forever.
const PATIENCE: usize = 4;

/// The force noise that keeps the orbit of a rate from the target that was
/// asked for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForceNoise {
    /// Typical error of one component of a force in hartree/bohr.
    pub size: f64,
    /// The size at which the target that was asked for can be reached.
    pub allowed: f64,
    /// Smallest target of `ln κ` that the noise allows. The rate has it.
    pub target: f64,
}

impl ForceNoise {
    /// The noise in the refusal of a search that could not go on with it.
    pub(crate) fn of(error: &SiError) -> Option<Self> {
        match *error {
            SiError::ForceNoise {
                noise,
                allowed,
                target,
            } => Some(Self {
                size: noise,
                allowed,
                target,
            }),
            _ => None,
        }
    }

    /// The same noise beside another `target` of the rate. A search that was
    /// repeated with the default target measures it against that one.
    pub(crate) fn beside(self, target: f64) -> Self {
        Self {
            allowed: self.size * target / self.target,
            ..self
        }
    }

    /// What two searches for one orbit measured, beside the target of the `first`.
    /// The bar of the orbit has the larger of their targets.
    pub(super) fn of_both(later: Option<Self>, first: Option<Self>) -> Option<Self> {
        match (later, first) {
            (Some(later), Some(first)) if later.target > first.target => {
                Some(later.beside(first.target * first.allowed / first.size))
            }
            (later, first) => first.or(later),
        }
    }

    fn refusal(self) -> SiError {
        SiError::ForceNoise {
            noise: self.size,
            allowed: self.allowed,
            target: self.target,
        }
    }
}

/// What a search knows of the noise of the forces.
#[derive(Default)]
pub(super) struct Known {
    /// The accuracy that was asked for. `None` in a search that cannot take a
    /// larger target.
    asked: Option<Accuracy>,
    found: Option<ForceNoise>,
    /// Largest residual that did not fall because of it.
    residual: f64,
    /// How often it was found.
    times: usize,
}

impl Known {
    pub(super) fn new(asked: Accuracy) -> Self {
        Self {
            asked: (!asked.strict).then_some(asked),
            ..Self::default()
        }
    }

    /// Whether the search can take a larger target.
    pub(super) fn may_lift(&self) -> bool {
        self.asked.is_some()
    }

    /// The noise that has lifted the target.
    pub(super) fn lifted(&self) -> Option<ForceNoise> {
        let asked = self.asked?.target;
        self.found.filter(|found| found.target > asked)
    }

    /// The noise that the search measured, also where the target has room for it.
    pub(super) fn measured(&self) -> Option<ForceNoise> {
        self.asked.and(self.found)
    }

    /// Whether noise is in the targets. It can be below the one that was asked for.
    pub(super) fn found(&self) -> bool {
        self.asked.is_some() && self.found.is_some()
    }

    /// `error` of a search, or the noise where it was found and no larger target
    /// is allowed.
    pub(super) fn reason(&self, error: SiError) -> SiError {
        match (self.asked, self.found) {
            (None, Some(found)) => found.refusal(),
            _ => error,
        }
    }

    /// Residual limit that the noise allows. `n` coefficients share it at a
    /// fixed `β`; a step along the branch has none.
    fn limit(&self, fixed: Option<usize>, unit: f64) -> f64 {
        let (Some(_), Some(found)) = (self.asked, self.found) else {
            return 0.0;
        };
        let accuracy = Accuracy {
            strict: false,
            target: found.target,
        };
        let limit = match fixed {
            Some(n) => unit * accuracy.search() / (n as f64).sqrt(),
            None => unit * accuracy.share(),
        };
        limit.max(self.residual)
    }
}

/// What noise `node` of the mass-weighted gradient leaves in one coefficient of
/// the residual. The residual is the sum over the nodes with the weights of the
/// action, `2 w / φ̇`, times a cosine.
fn in_the_residual(node: f64, grid: &ChirpGrid) -> f64 {
    let weights: f64 = (grid.weights.iter().zip(&grid.rate))
        .map(|(w, rate)| (w / rate).powi(2))
        .sum();
    node * (2.0 * weights).sqrt()
}

/// The noise that the forces on the path of `local` leave in one coefficient of
/// its residual.
pub(super) fn of_the_residual(local: &Local, masses: &[f64]) -> Result<f64, SiError> {
    let node = weighted_noise(&local.eval.gradient, masses)? / (masses.len() as f64).sqrt();
    Ok(in_the_residual(node, &local.grid))
}

fn weighted_noise(gradient: &[f64], masses: &[f64]) -> Result<f64, SiError> {
    path_noise(&mass_scaled(gradient, masses), masses.len())
}

/// The smallest positive one of `curvatures`.
pub(super) fn softest_vibration(curvatures: &[f64]) -> f64 {
    (curvatures.iter().copied())
        .filter(|value| *value > 0.0)
        .fold(f64::INFINITY, f64::min)
}

/// How far errors of the forces on the path of an orbit move its atoms along the
/// softest vibration, such as away from the line of a linear molecule. Without
/// them that is rounding.
#[derive(Clone, Copy, Default)]
pub(super) struct Aside {
    /// Distance of an atom from its place without them, in bohr.
    pub distance: f64,
    /// The mass-weighted curvature that holds the atoms on it.
    pub bend: f64,
    /// Largest moment about the line that comes from it.
    pub moment: f64,
    /// Typical size of a component of the error, in hartree/bohr.
    pub force: f64,
}

impl Aside {
    /// With the forces `gradient` on the path. The softest of the `vibrations` of
    /// the saddle stands for its bends.
    pub(super) fn of_noise(
        gradient: &[f64],
        masses: &[f64],
        vibrations: &[f64],
    ) -> Result<Self, SiError> {
        let bend = softest_vibration(vibrations);
        let moved = weighted_noise(gradient, masses)? / bend;
        let lightest = masses.iter().copied().fold(f64::INFINITY, f64::min);
        Ok(Self {
            distance: moved / lightest.sqrt(),
            bend,
            moment: (NOISE_MARGIN * moved).powi(2),
            force: path_noise(gradient, masses.len())? / (masses.len() as f64).sqrt(),
        })
    }

    /// Takes the forces `across` the line of a path that lies on it for the error where they
    /// are larger, and says whether. An error that is the same at every geometry is smooth
    /// along the path, and [`path_noise`] does not see it.
    pub(super) fn take(&mut self, across: &[f64], masses: &[f64]) -> bool {
        let nodes = (across.len() / masses.len()) as f64;
        let typical = |forces: &[f64]| (dot(forces, forces) / nodes).sqrt();
        let moved = typical(&mass_scaled(across, masses)) / self.bend;
        let lightest = masses.iter().copied().fold(f64::INFINITY, f64::min);
        let distance = moved / lightest.sqrt();
        if distance.partial_cmp(&self.distance) != Some(std::cmp::Ordering::Greater) {
            return false;
        }
        // Two of the three components of every atom point away from the line.
        self.force = typical(across) / (masses.len() as f64 * 2.0 / 3.0).sqrt();
        self.distance = distance;
        self.moment = (NOISE_MARGIN * moved).powi(2);
        true
    }

    /// Whether a straight orbit about to bend can have the moment `found`, however large the
    /// error of the forces is.
    pub(super) fn is_visible(found: f64, saddle: f64, masses: &[f64]) -> bool {
        found <= VISIBLE_BEND * end_of_a_soft_bend(saddle, masses)
    }

    /// The moment that noise makes where the orbit is about to bend. Its curvature
    /// against the bend is zero there. What holds it is the quartic part, which gives
    /// a bend `y` the force `λ y³ / 2L²` when the curvature `λ` ends at the distance
    /// `L`. That is the bend of the saddle, whose moment is `saddle`, and 1 bohr
    /// where the saddle is straight.
    pub(super) fn moment_of_a_soft_bend(&self, saddle: f64, masses: &[f64]) -> f64 {
        let lightest = masses.iter().copied().fold(f64::INFINITY, f64::min);
        let moved = self.distance * lightest.sqrt();
        (2.0 * moved * end_of_a_soft_bend(saddle, masses))
            .cbrt()
            .powi(2)
    }

    /// Whether a straight orbit about to bend can have the moment `found` by noise.
    pub(super) fn can_make(&self, found: f64, saddle: f64, masses: &[f64]) -> bool {
        let by_noise = self.moment_of_a_soft_bend(saddle, masses);
        found <= NOISE_MARGIN.powi(2).cbrt() * by_noise
    }

    /// Error of `ln κ` by what noise does to the bend of a bent orbit with the moment
    /// `found`.
    ///
    /// A force `f` gives a straight orbit about to bend the distance `y₀` with
    /// `λ y₀³ / 2L² = f`. An orbit bent by `y` has the curvature `λ y² / L²` there, so
    /// that `f` moves it by `y₀³ / 2y²`. Its moment goes as `y²`, and `ln κ` as half the
    /// logarithm of it. Three times a typical error of the forces is enough for the bar.
    pub(super) fn error_of_a_bend(&self, found: f64, saddle: f64, masses: &[f64]) -> f64 {
        let by_noise = self.moment_of_a_soft_bend(saddle, masses);
        0.5 * 3.0 * (by_noise / found).powf(1.5)
    }
}

/// Largest [`Aside::error_of_a_bend`] of a rate, as large as that by the noise of the
/// products where a row has no other rate.
pub(super) const LARGEST_BEND_ERROR: f64 = 3.0;

/// Largest moment about its line at which an orbit counts as almost straight, in units of the
/// one at which the softness of its bend ends. The atoms are then a quarter of the way there.
const VISIBLE_BEND: f64 = 1.0 / 16.0;

/// The moment at which the softness of a bend ends: `saddle` for a bent one, and that of
/// 1 bohr beside a straight one.
fn end_of_a_soft_bend(saddle: f64, masses: &[f64]) -> f64 {
    if saddle > 0.0 {
        saddle
    } else {
        masses.iter().copied().fold(f64::INFINITY, f64::min)
    }
}

/// Typical error of one component of the `forces` at evenly spaced phases of an
/// orbit, or `None` where they are smooth but for a few places.
///
/// The last cosines of a path do not tell noise from a corner of the curvature,
/// which leaves some in all of them. Differences along the path do. Noise is in
/// those of every point, and a corner only in those of the points next to it,
/// which do not change the median. The last cosine of a path is a ripple with a
/// period of four points. The higher difference leaves that period out, and a
/// ripple beside it is weaker in one half of the path.
///
/// Noise that is alike at neighbouring points does not show here, see [`jumps`].
pub(super) fn scatter(forces: &[f64], d: usize) -> Option<f64> {
    if forces.len() < FEWEST * d {
        return None;
    }
    // The size of the difference at every point, a list for each component.
    let sizes = |order: usize, ripple: bool| -> Vec<Vec<f64>> {
        let mut weights = difference(order);
        if ripple {
            weights = convolved(&weights, &[1.0, 0.0, 1.0]);
        }
        let gain = norm(&weights);
        (0..d)
            .map(|a| {
                let along: Vec<f64> = forces.iter().skip(a).step_by(d).copied().collect();
                (along.windows(weights.len()))
                    .map(|part| dot(part, &weights).abs() / gain)
                    .collect()
            })
            .collect()
    };
    let level = |sizes: &mut dyn Iterator<Item = &[f64]>| {
        let sum: f64 = sizes.map(|part| median(part).powi(2)).sum();
        (sum / d as f64).sqrt() / MEDIAN
    };
    let low = level(&mut sizes(ORDERS[0], false).iter().map(Vec::as_slice));
    let high = sizes(ORDERS[1], true);
    let half = high.first()?.len() / 2;
    let first = level(&mut high.iter().map(|part| &part[..half]));
    let second = level(&mut high.iter().map(|part| &part[half..]));
    let found = level(&mut high.iter().map(Vec::as_slice));
    (found > ROUNDING * largest(forces) && first.min(second) >= NOISE_STAYS * low).then_some(found)
}

/// Whether the `forces` at evenly spaced phases of half a period, both turning
/// points included, jump between the turning points.
///
/// The error that a self-consistent field leaves is smooth along a path and jumps
/// where the number of iterations changes, so that [`scatter`] does not see it. A
/// jump has the same differences whether the points are close or far apart, and a
/// corner of the curvature has smaller ones between close points. A small jump does
/// not show beside a corner, and a surface whose force jumps itself is not told
/// from noise here.
pub(super) fn jumps(forces: &[f64], d: usize) -> bool {
    let count = forces.len() / d;
    if count < FEWEST {
        return false;
    }
    let weights = difference(ORDERS[1]);
    let gain = norm(&weights);
    let squares = |stride: usize, starts: std::ops::Range<isize>| -> f64 {
        let last = count as isize - 1;
        (starts.flat_map(|start| (0..d).map(move |a| (start, a))))
            .map(|(start, a)| {
                let sum: f64 = (weights.iter().enumerate())
                    .map(|(k, weight)| {
                        // The path runs back from a turning point.
                        let at = (start + (stride * k) as isize).abs();
                        let at = if at > last { 2 * last - at } else { at };
                        weight * forces[at as usize * d + a]
                    })
                    .sum();
                (sum / gain).powi(2)
            })
            .sum()
    };
    let (reach, ends) = (ORDERS[1] as isize, TURNING as isize);
    let near = squares(1, ends..count as isize - ends - reach).sqrt();
    let far = (squares(2, -reach..count as isize - reach) / 2.0).sqrt();
    near > ROUNDING * largest(forces) && near >= JUMP_STAYS * far
}

fn largest(forces: &[f64]) -> f64 {
    (forces.iter()).fold(0.0, |most, value| most.max(value.abs()))
}

/// Weights of the difference of this `order` between evenly spaced points.
fn difference(order: usize) -> Vec<f64> {
    (0..order).fold(vec![1.0], |weights, _| convolved(&weights, &[-1.0, 1.0]))
}

fn convolved(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.len() + b.len() - 1];
    for (i, a) in a.iter().enumerate() {
        for (j, b) in b.iter().enumerate() {
            out[i + j] += a * b;
        }
    }
    out
}

fn median(values: &[f64]) -> f64 {
    let mut values = values.to_vec();
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(0.0)
}

/// Noise that two finer grids show on the path of an orbit.
struct Shown {
    /// Typical error of one component of a force in hartree/bohr.
    size: f64,
    /// How far it keeps the path away from its orbit.
    distance: f64,
}

/// Smallest target of `ln κ` for an orbit that noise keeps `distance` away.
fn smallest_target(distance: f64, unit: f64) -> f64 {
    2.0 * LARGEST_ORBIT_FACTOR * distance / unit
}

/// Two finer grids on the path of `point` tell noise from a path that is not
/// resolved and from a jump of the surface, and [`scatter`] and [`jumps`] on the
/// last of them tell it from a corner. `None` where it is not noise. A path that
/// only the grid of the search does not resolve gets a third one. `first` is what
/// the grid of the search shows, and `explains` says whether as much on another
/// grid is still enough for the question.
fn on_finer_grids<P: Pes>(
    pes: &mut P,
    counter: &mut CallCounter,
    system: &ColdSystem<'_>,
    (rotor, principal_axes): (Option<&super::RotorModel>, bool),
    point: &Point,
    mut first: f64,
    explains: impl Fn(f64, &ChirpGrid) -> bool,
) -> Result<Option<Shown>, SiError> {
    let masses = system.masses;
    let d = masses.len();
    let mut finer: Vec<Local> = Vec::with_capacity(2);
    for refinement in [2, 4, 8] {
        let k_count = refinement * point.k_count;
        if k_count > crate::orbit::COSINE_LIMIT {
            return Ok(None);
        }
        let path = Point {
            coeff: lift(&point.coeff, point.k_count, d, k_count),
            k_count,
            ..*point
        };
        let on_path = local_at(pes, counter, system, rotor, principal_axes, &path)?;
        let shown = weighted_noise(&on_path.eval.gradient, masses)?;
        let alike = (UNRESOLVED_LEFT * first..=NOISE_SHOWN * first).contains(&shown);
        if finer.is_empty() && !alike {
            // The first grid does not resolve the path. The next one can, and
            // what it shows is noise then.
            if refinement > 2 || !(shown < first && explains(shown, &on_path.grid)) {
                return Ok(None);
            }
            first = shown;
            continue;
        }
        finer.push(on_path);
        if finer.len() == 2 {
            break;
        }
    }
    let last = weighted_noise(&finer[1].eval.gradient, masses)?;
    let forces = &finer[1].eval.gradient;
    // Beside a jump of the surface noise leaves less than alone. [`scatter`] does
    // not see the jump, and [`jumps`] cannot tell it from noise.
    let least = if scatter(forces, d).is_some() {
        UNRESOLVED_LEFT
    } else if jumps(forces, d) {
        NOISE_LEFT
    } else {
        return Ok(None);
    };
    if !(least * first..=NOISE_SHOWN * first).contains(&last) {
        return Ok(None);
    }
    // The two grids have the same path, so all that differs in its residual
    // is noise, the slow part included.
    let count = point.coeff.len();
    let apart: Vec<f64> = (finer[0].rq[..count].iter())
        .zip(&finer[1].rq[..count])
        .map(|(a, b)| a - b)
        .collect();
    // Where they disagree about the size of the noise, the larger one counts.
    let level = if last < NOISE_LEFT * first {
        first
    } else {
        last
    };
    let fast = in_the_residual(level, &finer[1].grid) * (point.k_count as f64).sqrt();
    Ok(Some(Shown {
        size: path_noise(&finer[1].eval.gradient, d)? / (d as f64).sqrt(),
        distance: dot(&apart, &apart).sqrt().max(fast),
    }))
}

impl ColdOrbit {
    /// Whether noise of the forces keeps every search for this orbit from
    /// `target`. A search that ended at a larger one was never stuck in it.
    ///
    /// The last coefficients of the gradient tell at no cost whether to ask. The
    /// forces of the question count for the orbit.
    pub(super) fn noise_forbids<P: Pes>(
        &mut self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        principal_axes: bool,
        omega_b: f64,
        target: f64,
    ) -> Result<bool, SiError> {
        let first = weighted_noise(&self.local.eval.gradient, system.masses)?;
        let unit = residual_unit(omega_b);
        let root = (self.point.k_count as f64).sqrt();
        let explains = |level: f64, grid: &ChirpGrid| {
            smallest_target(in_the_residual(level, grid) * root, unit) > target
        };
        if !explains(first, &self.local.grid) {
            return Ok(false);
        }
        let mut counter = CallCounter::default();
        let frame = (self.rotor.as_ref(), principal_axes);
        let point = &self.point;
        let shown = on_finer_grids(pes, &mut counter, system, frame, point, first, explains)?;
        self.forces = self
            .forces
            .checked_add(counter.gradient)
            .ok_or_else(|| SiError::runtime("the surface call count overflowed"))?;
        Ok(shown.is_some_and(|shown| smallest_target(shown.distance, unit) > target))
    }
}

impl<P: Pes> Machine<'_, '_, '_, P> {
    /// `target`, or the residual limit that the noise allows where it is larger.
    pub(super) fn above_noise(&self, target: f64, fixed: Option<usize>) -> f64 {
        target.max(self.linear.noise.limit(fixed, self.residual_unit()))
    }

    /// Whether noise of the forces keeps a residual of size `stuck` at `point`
    /// from a smaller target. The search has then taken it into its targets.
    ///
    /// The last coefficients of the gradient along the path tell at no cost
    /// whether to ask, and [`on_finer_grids`] then answers.
    pub(super) fn notice_noise(
        &mut self,
        point: &Point,
        local: &Local,
        stuck: f64,
    ) -> Result<bool, SiError> {
        let first = weighted_noise(&local.eval.gradient, self.system.masses)?;
        let explains =
            |level: f64, grid: &ChirpGrid| stuck <= SLOW_PART * in_the_residual(level, grid);
        if !explains(first, &local.grid) {
            return Ok(false);
        }
        let frame = (self.rotor.as_ref(), self.principal_axes);
        let counter = &mut self.counter;
        let system = self.system;
        let shown = on_finer_grids(self.pes, counter, system, frame, point, first, explains)?;
        let Some(Shown { size, distance }) = shown else {
            return Ok(false);
        };
        self.take_noise(size, distance, stuck)
    }

    /// Take noise of the forces of the given `size` into the targets, which
    /// keeps the path `distance` away from its orbit.
    fn take_noise(&mut self, size: f64, distance: f64, stuck: f64) -> Result<bool, SiError> {
        let target = smallest_target(distance, self.residual_unit());
        let share = 0.5 * target;
        let known = &mut self.linear.noise;
        let asked = known.asked.map(Accuracy::share);
        let found = ForceNoise {
            size,
            allowed: size * asked.unwrap_or_else(crate::hill::action_tolerance) / share,
            target,
        };
        if asked.is_none() && found.allowed >= size {
            return Ok(false);
        }
        if asked.is_none() || !(target <= LARGEST_TARGET) {
            known.times += 1;
            if known.times == PATIENCE {
                return Err(found.refusal());
            }
            if asked.is_none() {
                known.found = Some(found);
            }
            return Ok(false);
        }
        let more = stuck > known.residual;
        known.residual = known.residual.max(stuck);
        if known.found.is_some_and(|before| target <= before.target) {
            return Ok(more);
        }
        known.found = Some(found);
        Ok(true)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::pes::DirectionalProduct;
    use crate::quantum_rate::Eckart;
    use crate::KB_DEFAULT;
    use crate::{
        cold_ln_kappa_with_options, coupled_masses, CertifyOptions, ColdCurvature, ColdOptions,
        ColdRate, ColdSystem, CoupledWell, PesDeriv,
    };
    use std::f64::consts::PI;

    /// The proton model with an error in its forces that changes from one
    /// geometry to the next, as after a self-consistent field that ends early.
    /// Rounding does not change the error, so that every machine has the same.
    pub(crate) struct NoisyForces {
        pub(crate) well: CoupledWell,
        /// Typical error of one component in hartree/bohr.
        pub(crate) size: f64,
        pub(crate) seed: u32,
        pub(crate) gradients: usize,
    }

    impl NoisyForces {
        pub(crate) fn new(size: f64, seed: u32) -> Self {
            Self {
                well: CoupledWell::new(1.0),
                size,
                seed,
                gradients: 0,
            }
        }
    }

    /// Add an error of the typical `size` to every component of the gradient at `x`.
    pub(crate) fn add_noise(x: &[f64], gradient: &mut [f64], size: f64, seed: u32) {
        let at: f64 = (x.iter().zip(2_u32..))
            .map(|(x, i)| 1.0e6 * x * f64::from(i).sqrt())
            .sum();
        for (g, i) in gradient.iter_mut().zip(1_u32..) {
            let phase = f64::from(seed) * f64::from(i + 2).sqrt();
            *g += size * 2.0_f64.sqrt() * (at * f64::from(i) + phase).sin();
        }
    }

    impl Pes for NoisyForces {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
            let mut made = self.well.evaluate(xs, n, d, deriv);
            if let Some(gradient) = &mut made.gradient {
                self.gradients += n;
                for (x, g) in xs.chunks_exact(d).zip(gradient.chunks_exact_mut(d)) {
                    add_noise(x, g, self.size, self.seed);
                }
            }
            made
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            self.well.directional(x, v)
        }
    }

    fn rate<P: Pes>(
        pes: &mut P,
        kelvin: f64,
        options: ColdOptions<'_>,
    ) -> Result<ColdRate, SiError> {
        let x_ts = [0.0, 0.0];
        let system = ColdSystem {
            masses: &coupled_masses(),
            x_ts: &x_ts,
            e_ts: CoupledWell::new(1.0).evaluate(&x_ts, 1, 2, 0).energy[0],
            molecule: false,
            periodic: false,
        };
        cold_ln_kappa_with_options(pes, &system, 1.0 / (KB_DEFAULT * kelvin), options)
    }

    fn on(curvature: ColdCurvature) -> ColdOptions<'static> {
        ColdOptions {
            curvature,
            ..ColdOptions::default()
        }
    }

    fn secant_rate<P: Pes>(pes: &mut P, kelvin: f64) -> Result<ColdRate, SiError> {
        let x_ts = [0.0, 0.0];
        let system = ColdSystem {
            masses: &coupled_masses(),
            x_ts: &x_ts,
            e_ts: CoupledWell::new(1.0).evaluate(&x_ts, 1, 2, 0).energy[0],
            molecule: false,
            periodic: false,
        };
        Ok(crate::cold_ln_kappa_with_curvature(
            pes,
            &system,
            1.0 / (KB_DEFAULT * kelvin),
            ColdOptions::default(),
            ColdCurvature::Secant(crate::NodalUpdate::Powell),
        )?
        .rate)
    }

    /// The secant schedule uses the same force-noise search as the surface
    /// route. A rate it publishes has to cover the clean rate, and the orbit
    /// share has to be the target the noise lifted, not the one that was asked.
    /// Noise also moves the removed Hill modes, so some draws are refused.
    #[test]
    fn a_secant_search_on_noisy_forces_charges_the_lifted_orbit_share() {
        let kelvin = 150.0;
        let clean = secant_rate(&mut CoupledWell::new(1.0), kelvin).expect("clean secant rate");
        assert_eq!(clean.force_noise, None);
        let mut certified = 0;
        let mut refusals = Vec::new();
        for seed in 1..=24 {
            let mut noisy = NoisyForces::new(1.0e-6, seed);
            let found = match secant_rate(&mut noisy, kelvin) {
                Ok(found) => found,
                Err(error) => {
                    let text = error.to_string();
                    assert!(
                        text.contains("exceeds certification bar")
                            || text.contains("continuation_failure:"),
                        "seed {seed}: unexpected refusal of a noisy secant search: {text}"
                    );
                    refusals.push(text);
                    continue;
                }
            };
            let noise = found
                .force_noise
                .unwrap_or_else(|| panic!("seed {seed}: the secant rate has no force noise"));
            assert!(
                found.measured_noise.is_some(),
                "seed {seed}: the secant rate dropped the measured force noise"
            );
            let error = (found.log_kappa - clean.log_kappa).abs();
            assert!(
                error <= found.bar,
                "seed {seed}: secant ln kappa moved by {error:.6e}, outside the bar {:.6e}",
                found.bar
            );
            let lifted = 0.5 * noise.target;
            assert!(
                found.orbit_bar >= lifted,
                "seed {seed}: secant orbit bar {:.6e} is below the lifted share {lifted:.6e}",
                found.orbit_bar
            );
            certified += 1;
        }
        // 18 of these 24 draws certify. Against the asked target 3 do, and
        // their orbit share is below the lifted one.
        assert!(
            certified >= 12,
            "only {certified} of 24 noisy secant searches certified: {refusals:?}"
        );
    }

    #[test]
    fn a_search_on_noisy_forces_ends_with_a_rate_inside_its_bar() {
        for curvature in [ColdCurvature::Interpolated, ColdCurvature::Surface] {
            for kelvin in [150.0, 100.0] {
                let clean = rate(&mut CoupledWell::new(1.0), kelvin, on(curvature)).expect("rate");
                assert_eq!(clean.force_noise, None);
                for seed in 1..=3 {
                    let what = format!("{curvature:?}, {kelvin} K, seed {seed}");
                    let mut quiet = NoisyForces::new(1.0e-12, seed);
                    let found = rate(&mut quiet, kelvin, on(curvature)).expect("rate");
                    assert_eq!(found.force_noise, None, "{what}");

                    let mut noisy = NoisyForces::new(1.0e-6, seed);
                    let found = rate(&mut noisy, kelvin, on(curvature))
                        .unwrap_or_else(|error| panic!("{what}: {error}"));
                    let error = (found.log_kappa - clean.log_kappa).abs();
                    assert!(error <= found.bar, "{what}: {error:.1e} {:.1e}", found.bar);
                    // Rounding decides which noise a search meets. Over 500 seeds one
                    // took up to 7,900 calls, and a search without end above 20,000.
                    assert!(noisy.gradients < 9000, "{what}: {}", noisy.gradients);
                    let noise = found.force_noise.unwrap_or_else(|| panic!("{what}"));
                    assert!((3.0e-7..=3.0e-6).contains(&noise.size), "{what}: {noise:?}");
                    assert!(noise.allowed < noise.size, "{what}: {noise:?}");
                    assert!(found.orbit_bar <= noise.target, "{what}: {noise:?}");
                }
            }
        }
    }

    /// A barrier with a known rate and an error in its force.
    struct NoisyBarrier {
        barrier: Eckart,
        width: f64,
        size: f64,
        seed: u32,
    }

    impl Pes for NoisyBarrier {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
            let mut made = self.barrier.evaluate(xs, n, d, deriv);
            let seed = f64::from(self.seed);
            for (x, g) in xs.iter().zip(made.gradient.iter_mut().flatten()) {
                let phase = 1.0e6 * x / self.width * (seed + 1.0).sqrt() + seed;
                *g += self.size * 2.0_f64.sqrt() * phase.sin();
            }
            made
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            self.barrier.directional(x, v)
        }
    }

    /// The rate of a noisy Eckart barrier at `ratio` times its crossover
    /// temperature, and the exact one. `share` is the noise in units of the
    /// height over the width.
    fn noisy_barrier(
        (opacity, ratio, share, seed): (f64, f64, f64, u32),
        crossover: f64,
    ) -> Result<(ColdRate, f64), SiError> {
        let exact =
            0.5 * (4.0 * PI * opacity * ratio).ln() + opacity * (1.0 - ratio).powi(2) / ratio;
        let beta_c = 1.0 / (KB_DEFAULT * crossover);
        let height = opacity / beta_c;
        let width = (2.0 * height).sqrt() * beta_c / (2.0 * PI);
        let mut noisy = NoisyBarrier {
            barrier: Eckart::from_opacity(opacity, crossover)?,
            width,
            size: share * height / width,
            seed,
        };
        let system = ColdSystem {
            masses: &[1.0],
            x_ts: &[0.0],
            e_ts: height,
            molecule: false,
            periodic: false,
        };
        let options = on(ColdCurvature::Surface);
        let found = cold_ln_kappa_with_options(&mut noisy, &system, beta_c / ratio, options)?;
        Ok((found, exact))
    }

    /// The colder the crossover, the smaller the forces, and the fewer cosines
    /// meet a limit of the residual. Noise has to be told from what they leave of
    /// the path. A search that knows of noise below the target that was asked for
    /// must not take shorter and shorter steps either.
    #[test]
    fn noise_is_found_alike_at_every_crossover() -> Result<(), SiError> {
        for case in [
            (27.0, 0.92, 3.0e-5, 4),
            (35.0, 0.85, 1.0e-5, 2),
            (35.0, 0.92, 1.0e-5, 1),
            (40.0, 0.85, 1.0e-5, 2),
        ] {
            for crossover in [600.0, 60.0, 6.0] {
                let (found, exact) = noisy_barrier(case, crossover)?;
                let off = (found.log_kappa - exact).abs();
                assert!(off <= found.bar, "{crossover} K: {off:e} {:e}", found.bar);
            }
        }
        Ok(())
    }

    /// A step to a point whose residual and correction both meet the target is
    /// done, and noise that keeps the residual there does not shorten it. One of
    /// the steps here was rejected for that, besides two for other reasons.
    #[test]
    fn a_step_inside_the_target_is_not_shortened_for_noise() -> Result<(), SiError> {
        let (found, exact) = noisy_barrier((15.0, 0.92, 3.0e-5, 6), 600.0)?;
        assert!(found.rejected <= 2, "{}", found.rejected);
        assert!((found.log_kappa - exact).abs() <= found.bar);
        Ok(())
    }

    /// A barrier along `x` that stretches an arm, which lies in the plane of the
    /// other two coordinates and hardly resists a turn. A straight step along the
    /// turn makes the arm longer.
    struct Arm {
        noise: f64,
        seed: u32,
    }

    impl Arm {
        const MASS: f64 = 5000.0;
        const LENGTH: f64 = 2.0;
        const SPRING: f64 = 0.3;
        /// The turn has 8 cm⁻¹ and the barrier 620 cm⁻¹.
        const TURN: f64 = 7.0e-6;

        /// Energy, gradient and Hessian.
        fn at(x: &[f64]) -> (f64, [f64; 3], [f64; 9]) {
            let (height, width, pull) = (0.02, 1.0, 0.1);
            let (s, t) = ((x[0] / width).cosh().recip().powi(2), (x[0] / width).tanh());
            let long = x[1].hypot(x[2]);
            let (a, b) = (x[1] / long, x[2] / long);
            let tension = Self::SPRING * (long - Self::LENGTH - pull * s);
            let ds = -2.0 * s * t / width;
            let dds = (4.0 * s * t * t - 2.0 * s * s) / (width * width);
            let energy = height * s
                + 0.5 * tension * tension / Self::SPRING
                + 0.5 * Self::TURN * x[1] * x[1];
            let gradient = [
                (height - pull * tension) * ds,
                tension * a + Self::TURN * x[1],
                tension * b,
            ];
            let xx = (height - pull * tension) * dds + Self::SPRING * (pull * ds).powi(2);
            let (xa, xb) = (-Self::SPRING * pull * ds * a, -Self::SPRING * pull * ds * b);
            let bend = tension / long;
            let ab = (Self::SPRING - bend) * a * b;
            let aa = Self::SPRING * a * a + bend * b * b + Self::TURN;
            let bb = Self::SPRING * b * b + bend * a * a;
            (energy, gradient, [xx, xa, xb, xa, aa, ab, xb, ab, bb])
        }
    }

    impl Pes for Arm {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
            let mut made = PesDeriv {
                energy: Vec::with_capacity(n),
                gradient: (deriv > 0).then(Vec::new),
                hessian: (deriv > 1).then(Vec::new),
            };
            for x in xs.chunks_exact(d) {
                let (energy, mut gradient, hessian) = Self::at(x);
                made.energy.push(energy);
                if let Some(all) = &mut made.gradient {
                    add_noise(x, &mut gradient, self.noise, self.seed);
                    all.extend(gradient);
                }
                if let Some(all) = &mut made.hessian {
                    all.extend(hessian);
                }
            }
            made
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let (_, _, hessian) = Self::at(x);
            let value = hessian.chunks_exact(3).map(|row| dot(row, v)).collect();
            Ok(DirectionalProduct {
                value,
                cubic: Vec::new(),
                quartic: Vec::new(),
                ops: 1,
                scale: 0.0,
            })
        }
    }

    #[test]
    fn noise_does_not_stretch_what_turns_freely() {
        let rate = |noise: f64, seed: u32| {
            let x_ts = [0.0, 0.0, Arm::LENGTH + 0.1];
            let system = ColdSystem {
                masses: &[1837.0, Arm::MASS, Arm::MASS],
                x_ts: &x_ts,
                e_ts: Arm::at(&x_ts).0,
                molecule: false,
                periodic: false,
            };
            let mut arm = Arm { noise, seed };
            let beta = 1.0 / (KB_DEFAULT * 140.0);
            cold_ln_kappa_with_options(&mut arm, &system, beta, ColdOptions::default())
        };
        let clean = rate(0.0, 0).expect("rate");
        // Rounding decides which draws take which way through the search, so they
        // differ from one machine to the next and only their number means
        // something. The bar is an estimate from one draw of the noise and
        // misses a few. No way may lose the orbit or leave the arm stretched.
        for (noise, draws) in [(1.0e-8, 10), (1.0e-7, 30)] {
            let mut outside = 0;
            let most = clean.bar + 1.0e4 * noise;
            for seed in 0..draws {
                let found = rate(noise, seed)
                    .unwrap_or_else(|error| panic!("{noise:e}, draw {seed}: {error}"));
                let error = (found.log_kappa - clean.log_kappa).abs();
                assert!(error < most, "{noise:e}, draw {seed}: {error:e}");
                outside += u32::from(error > found.bar);
            }
            assert!(
                10 * outside <= draws,
                "{noise:e}: {outside} outside their bar"
            );
        }
    }

    /// A heavy atom on a barrier that is narrower than 0.02 Å, with two bonds of
    /// ordinary stiffness beside it. They are soft only next to the barrier.
    struct NarrowBarrier {
        noise: f64,
        seed: u32,
        gradients: usize,
    }

    impl NarrowBarrier {
        const HEIGHT: f64 = 0.0514;
        const WIDTH: f64 = 0.031;
        const BONDS: [f64; 2] = [0.206, 0.412];

        fn curvature(x: f64) -> f64 {
            let (s, t) = ((x / Self::WIDTH).cosh().recip(), (x / Self::WIDTH).tanh());
            Self::HEIGHT * s * s * (4.0 * t * t - 2.0 * s * s) / Self::WIDTH.powi(2)
        }
    }

    impl Pes for NarrowBarrier {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
            let [a, b] = Self::BONDS;
            let mut made = PesDeriv {
                energy: Vec::with_capacity(n),
                gradient: (deriv > 0).then(Vec::new),
                hessian: (deriv > 1).then(Vec::new),
            };
            for x in xs.chunks_exact(d) {
                let along = x[0] / Self::WIDTH;
                let top = Self::HEIGHT / along.cosh().powi(2);
                made.energy
                    .push(top + 0.5 * (a * x[1] * x[1] + b * x[2] * x[2]));
                if let Some(all) = &mut made.gradient {
                    self.gradients += 1;
                    let slope = -2.0 * top * along.tanh() / Self::WIDTH;
                    let mut gradient = [slope, a * x[1], b * x[2]];
                    add_noise(x, &mut gradient, self.noise, self.seed);
                    all.extend(gradient);
                }
                if let Some(all) = &mut made.hessian {
                    all.extend([Self::curvature(x[0]), 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, b]);
                }
            }
            made
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let [a, b] = Self::BONDS;
            Ok(DirectionalProduct {
                value: vec![Self::curvature(x[0]) * v[0], a * v[1], b * v[2]],
                cubic: Vec::new(),
                quartic: Vec::new(),
                ops: 1,
                scale: 0.0,
            })
        }
    }

    #[test]
    fn noise_is_not_followed_along_the_bonds_beside_a_narrow_barrier() {
        let x_ts = [0.0; 3];
        let system = ColdSystem {
            masses: &[3.65e5; 3],
            x_ts: &x_ts,
            e_ts: NarrowBarrier::HEIGHT,
            molecule: false,
            periodic: false,
        };
        let rate = |noise: f64, seed: u32| {
            let mut barrier = NarrowBarrier {
                noise,
                seed,
                gradients: 0,
            };
            let beta = 1.0 / (KB_DEFAULT * 440.0);
            let found =
                cold_ln_kappa_with_options(&mut barrier, &system, beta, ColdOptions::default())
                    .unwrap_or_else(|error| panic!("{noise:e}, draw {seed}: {error}"));
            (found, barrier.gradients)
        };
        let (clean, _) = rate(0.0, 0);
        for seed in 0..10 {
            let (found, gradients) = rate(2.0e-6, seed);
            let error = (found.log_kappa - clean.log_kappa).abs();
            assert!(found.measured_noise.is_some(), "draw {seed}");
            assert!(
                error <= found.bar,
                "draw {seed}: {error:e}, bar {:e}",
                found.bar
            );
            assert!(gradients < 3000, "draw {seed}: {gradients}");
        }
    }

    #[test]
    fn noise_that_no_target_allows_is_refused() {
        for curvature in [ColdCurvature::Interpolated, ColdCurvature::Surface] {
            let mut noisy = NoisyForces::new(1.0e-3, 1);
            match rate(&mut noisy, 150.0, on(curvature)) {
                Err(SiError::ForceNoise { target, .. }) => assert!(target > LARGEST_TARGET),
                other => panic!("{curvature:?}: {other:?}"),
            }
            assert!(noisy.gradients < 5000, "{curvature:?}: {}", noisy.gradients);
        }
    }

    /// A certified search has no larger target. It ends all the same.
    #[test]
    fn a_strict_search_on_noisy_forces_is_refused_for_the_noise() {
        let strict = ColdOptions {
            certify: CertifyOptions {
                strict: true,
                ..CertifyOptions::default()
            },
            ..ColdOptions::default()
        };
        let mut noisy = NoisyForces::new(1.0e-6, 1);
        match rate(&mut noisy, 150.0, strict) {
            Err(SiError::ForceNoise { noise, allowed, .. }) => assert!(allowed < noise),
            other => panic!("{other:?}"),
        }
        assert!(noisy.gradients < 10_000, "{}", noisy.gradients);
    }

    /// Noise that its own target allows refuses no certified search.
    #[test]
    fn a_strict_search_names_only_noise_above_what_it_allows() {
        let strict = || ColdOptions {
            certify: CertifyOptions {
                strict: true,
                ..CertifyOptions::default()
            },
            ..ColdOptions::default()
        };
        for size in [1.0e-16, 1.0e-14, 1.0e-13, 1.0e-12, 1.0e-11] {
            match rate(&mut NoisyForces::new(size, 1), 150.0, strict()) {
                Err(SiError::ForceNoise { noise, allowed, .. }) => {
                    assert!(allowed < noise, "{size:e}: {allowed:e} {noise:e}");
                }
                Ok(rate) => assert_eq!(rate.force_noise, None, "{size:e}"),
                Err(_) => {}
            }
        }
    }

    /// A bend that noise of the forces leaves in a linear molecule is no
    /// rotation about its line. A bend without noise is.
    #[test]
    fn noise_does_not_bend_a_linear_molecule() {
        let masses = [1.0e4; 9];
        let (nodes, bend) = (25, 1.0e-4_f64);
        let forces = |noise: f64| -> Vec<f64> {
            (0..9 * nodes)
                .map(|at| noise * (at as f64 * at as f64).sin())
                .collect()
        };
        let vibrations = [-1.0e-5, 1.0e-5, 2.0e-5];
        let moment = 1.0e4 * bend * bend;
        let clean = Aside::of_noise(&forces(0.0), &masses, &vibrations)
            .unwrap()
            .moment;
        let noisy = Aside::of_noise(&forces(1.0e-6), &masses, &vibrations)
            .unwrap()
            .moment;
        assert!(clean < 1.0e-9 * moment, "{clean:e}");
        assert!(noisy > moment, "{noisy:e}");
    }

    /// The noise of a search that was repeated with the default target is compared
    /// with the target that the caller asked for.
    #[test]
    fn the_allowed_noise_belongs_to_the_target_that_was_asked_for() {
        struct FailsOnce(NoisyForces, bool);
        impl Pes for FailsOnce {
            fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
                self.0.evaluate(xs, n, d, deriv)
            }

            fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
                if std::mem::replace(&mut self.1, false) {
                    return Err(SiError::runtime("no product"));
                }
                self.0.directional(x, v)
            }
        }
        let asked = 1.0e-2;
        for fails in [false, true] {
            let options = ColdOptions {
                ln_kappa_target: asked,
                ..on(ColdCurvature::Surface)
            };
            let mut pes = FailsOnce(NoisyForces::new(1.0e-6, 1), fails);
            let found = rate(&mut pes, 150.0, options).expect("rate");
            assert_eq!(found.carried_fallback.is_some(), fails);
            // The search with the larger target need not meet the noise.
            let Some(noise) = found.measured_noise else {
                assert!(!fails, "no noise was measured");
                continue;
            };
            let ratio = noise.allowed / noise.size * noise.target / asked;
            assert!((ratio - 1.0).abs() < 1e-12, "{fails}: {noise:?}");
            assert!(noise.size < noise.allowed, "{fails}: {noise:?}");
        }
    }

    #[test]
    fn two_searches_for_one_orbit_leave_the_noise_with_the_larger_target() {
        let noise = |size, allowed, target| ForceNoise {
            size,
            allowed,
            target,
        };
        // Beside a target of 1e-2 that the first search kept, and of 2e-2 that it
        // had to take.
        let kept = noise(1.0e-7, 2.0e-7, 5.0e-3);
        let raised = noise(2.0e-7, 1.0e-7, 2.0e-2);
        for (first, later, size, target) in [
            (kept, noise(0.9e-7, 3.0e-7, 3.0e-3), 1.0e-7, 5.0e-3),
            (kept, noise(1.5e-7, 1.0e-7, 1.5e-2), 1.5e-7, 1.5e-2),
            (raised, noise(0.8e-7, 1.6e-7, 1.0e-2), 2.0e-7, 2.0e-2),
            (raised, noise(3.0e-7, 2.0e-7, 3.0e-2), 3.0e-7, 3.0e-2),
        ] {
            let both = ForceNoise::of_both(Some(later), Some(first)).unwrap();
            assert_eq!((both.size, both.target), (size, target));
            let allowed = size * 1.0e-2 / target;
            assert!((both.allowed / allowed - 1.0).abs() < 1e-12, "{both:?}");
        }
        assert_eq!(ForceNoise::of_both(Some(kept), None), Some(kept));
        assert_eq!(ForceNoise::of_both(None, Some(kept)), Some(kept));
    }

    /// Forces that jump at one place on the path.
    struct Step(CoupledWell);

    impl Pes for Step {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
            let mut made = self.0.evaluate(xs, n, d, deriv);
            if let Some(gradient) = &mut made.gradient {
                for (x, g) in xs.chunks_exact(d).zip(gradient.chunks_exact_mut(d)) {
                    if x[0] > 0.1 {
                        g[0] += 1.0e-6;
                    }
                }
            }
            made
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            self.0.directional(x, v)
        }
    }

    /// A larger target than the default one can hide the noise of the forces from
    /// the search. It is then known before a smaller target is tried in vain.
    #[test]
    fn a_search_that_is_not_stuck_knows_the_noise_that_a_smaller_target_meets() {
        let known = |pes: &mut dyn Pes| {
            let x_ts = [0.0, 0.0];
            let system = ColdSystem {
                masses: &coupled_masses(),
                x_ts: &x_ts,
                e_ts: CoupledWell::new(1.0).evaluate(&x_ts, 1, 2, 0).energy[0],
                molecule: false,
                periodic: false,
            };
            let mut options = ColdOptions {
                ln_kappa_target: LARGEST_TARGET,
                ..on(ColdCurvature::Surface)
            };
            let found = crate::cold::found_leaving_the_options(
                &mut &mut *pes,
                &system,
                1.0 / (KB_DEFAULT * 150.0),
                &mut options,
                crate::sector_det::SectorOptions::default(),
                crate::cold::Missed::Searched,
                |_, _, _| Ok(()),
            )
            .expect("rate");
            assert_eq!(found.force_noise, None);
            options.noisy_forces
        };
        assert!(!known(&mut CoupledWell::new(1.0)));
        assert!(!known(&mut NoisyForces::new(1.0e-12, 1)));
        for seed in 1..=3 {
            let mut noisy = NoisyForces::new(1.0e-7, seed);
            assert!(known(&mut noisy), "{seed}");
            let alone = rate(&mut noisy, 150.0, on(ColdCurvature::Surface)).expect("rate");
            assert!(alone.force_noise.is_some(), "{seed}");
        }
        assert!(!known(&mut Step(CoupledWell::new(1.0))));
    }

    /// Much noise gives a straight orbit about to bend more than a sixteenth of the moment of
    /// its bent saddle.
    #[test]
    fn much_noise_makes_a_large_bend() {
        let masses = [21_874.0, 1_837.0, 21_874.0].map(|mass| [mass; 3]).concat();
        let aside = Aside {
            distance: 5.8e-3,
            ..Aside::default()
        };
        assert!((30.0..40.0).contains(&aside.moment_of_a_soft_bend(433.0, &masses)));
        assert!(aside.can_make(40.0, 433.0, &masses));
        assert!(!aside.can_make(200.0, 433.0, &masses));
    }

    #[test]
    fn a_jump_of_the_surface_is_not_noise() {
        let found = rate(
            &mut Step(CoupledWell::new(1.0)),
            150.0,
            on(ColdCurvature::Surface),
        );
        match found {
            Ok(rate) => assert_eq!(rate.force_noise, None),
            Err(error) => assert!(!matches!(error, SiError::ForceNoise { .. }), "{error}"),
        }
    }

    /// Forces at evenly spaced phases of half a period, with a corner of the
    /// curvature at `corner` and noise of the typical `size` in one of two
    /// components.
    fn along_a_corner(points: usize, corner: f64, size: f64) -> Vec<f64> {
        let mut state = 1_u64;
        (0..=points)
            .flat_map(|at| {
                let x = (PI * at as f64 / points as f64).cos();
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let even = (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5;
                let smooth = x * (-x * x).exp() + (x - corner).max(0.0);
                [smooth + size * 12.0_f64.sqrt() * even, 0.0]
            })
            .collect()
    }

    #[test]
    fn a_corner_is_no_scatter_and_noise_is() {
        for points in [48, 96, 384] {
            for corner in [0.2, 0.7, 0.99, 0.999, 0.9999] {
                let what = format!("{points}, {corner}");
                assert_eq!(
                    scatter(&along_a_corner(points, corner, 0.0), 2),
                    None,
                    "{what}"
                );
                let found = scatter(&along_a_corner(points, corner, 1.0e-6), 2).expect(&what);
                // The mean over both components, of which one has none.
                let share = found / (1.0e-6 / 2.0_f64.sqrt());
                assert!((share - 1.0).abs() < 0.5, "{what}: {found:e}");
            }
        }
        assert_eq!(scatter(&along_a_corner(23, 2.0, 1.0e-6), 2), None);
    }

    #[test]
    fn a_corner_is_no_jump_and_a_step_is() {
        for points in [96, 384] {
            for at in 1..200 {
                let corner = (at as f64 * PI / 200.0).cos();
                let forces = along_a_corner(points, corner, 0.0);
                assert!(!jumps(&forces, 2), "{points}, {corner}");
            }
            for past in 1..60 {
                let phase = past as f64 / 10.0 * PI / points as f64;
                let forces = along_a_corner(points, phase.cos(), 0.0);
                assert!(!jumps(&forces, 2), "{points}, {past}");
            }
            // An error that is the same at a third of the points, in one piece.
            let mut forces = along_a_corner(points, 2.0, 0.0);
            assert!(!jumps(&forces, 2), "{points}");
            for value in &mut forces[2 * points / 3..4 * points / 3] {
                *value += 1.0e-7;
            }
            assert_eq!(scatter(&forces, 2), None, "{points}");
            assert!(jumps(&forces, 2), "{points}");
        }
    }

    /// The barrier `H exp(-q² - c max(q - a, 0)²)` with `q = x / L`. Its forces
    /// have no noise, and its curvature jumps at `a`.
    struct CorneredBarrier {
        height: f64,
        length: f64,
        jump: f64,
        corner: f64,
    }

    impl CorneredBarrier {
        /// Energy, force along `x` with the other sign, and curvature.
        fn at(&self, x: f64) -> [f64; 3] {
            let q = x / self.length;
            let past = (q - self.corner).max(0.0);
            let energy = self.height * (-q * q - self.jump * past * past).exp();
            let slope = -2.0 * (q + self.jump * past) / self.length;
            let bent = if past > 0.0 { 1.0 + self.jump } else { 1.0 };
            let curvature = slope * slope - 2.0 * bent / (self.length * self.length);
            [energy, energy * slope, energy * curvature]
        }
    }

    impl Pes for CorneredBarrier {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, deriv: u8) -> PesDeriv {
            let made: Vec<[f64; 3]> = xs.iter().map(|x| self.at(*x)).collect();
            PesDeriv {
                energy: made.iter().map(|at| at[0]).collect(),
                gradient: (deriv > 0).then(|| made.iter().map(|at| at[1]).collect()),
                hessian: (deriv > 1).then(|| made.iter().map(|at| at[2]).collect()),
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            Ok(DirectionalProduct {
                value: vec![self.at(x[0])[2] * v[0]],
                cubic: Vec::new(),
                quartic: Vec::new(),
                ops: 1,
                scale: 0.0,
            })
        }
    }

    /// The last cosines of the forces do not fall on finer grids where the
    /// turning point is just past a corner. That was taken for noise, which
    /// lifted the target of the search.
    #[test]
    fn a_corner_of_the_curvature_is_not_noise() -> Result<(), SiError> {
        for (height, length, jump, corner, beta) in [
            (
                0.022992055,
                0.597482041,
                1.255170472,
                0.943922070,
                1056.300603,
            ),
            (
                0.017154233,
                0.597562692,
                -0.376603726,
                0.706189062,
                1046.943121,
            ),
        ] {
            let mut barrier = CorneredBarrier {
                height,
                length,
                jump,
                corner,
            };
            let system = ColdSystem {
                masses: &[1837.4716],
                x_ts: &[0.0],
                e_ts: height,
                molecule: false,
                periodic: false,
            };
            let options = ColdOptions::default();
            let found = cold_ln_kappa_with_options(&mut barrier, &system, beta, options)?;
            assert_eq!(found.measured_noise, None, "{jump}");
            assert_eq!(found.force_noise, None, "{jump}");
        }
        Ok(())
    }

    /// A barrier across one bond that is narrower than 0.02 Å, whose force jumps
    /// at `AT` and carries noise.
    struct JumpingBarrier {
        noise: f64,
        seed: u32,
    }

    impl JumpingBarrier {
        const HEIGHT: f64 = 0.051449;
        const WIDTH: f64 = 0.026267;
        const AT: f64 = 0.030992;
        const JUMP: f64 = 1.6e-5;
        const BONDS: [f64; 2] = [0.206, 0.412];

        fn curvature(x: f64) -> f64 {
            let (s, t) = ((x / Self::WIDTH).cosh().recip(), (x / Self::WIDTH).tanh());
            Self::HEIGHT * s * s * (4.0 * t * t - 2.0 * s * s) / Self::WIDTH.powi(2)
        }
    }

    impl Pes for JumpingBarrier {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
            let [a, b] = Self::BONDS;
            let mut made = PesDeriv {
                energy: Vec::with_capacity(n),
                gradient: (deriv > 0).then(Vec::new),
                hessian: (deriv > 1).then(Vec::new),
            };
            for x in xs.chunks_exact(d) {
                let along = x[0] / Self::WIDTH;
                let top = Self::HEIGHT / along.cosh().powi(2);
                let past = x[0] - Self::AT;
                let jump = if past > 0.0 { Self::JUMP } else { 0.0 };
                let bonds = 0.5 * (a * x[1] * x[1] + b * x[2] * x[2]);
                made.energy.push(top + bonds + jump * past);
                if let Some(all) = &mut made.gradient {
                    let slope = -2.0 * top * along.tanh() / Self::WIDTH + jump;
                    let mut gradient = [slope, a * x[1], b * x[2]];
                    add_noise(x, &mut gradient, self.noise, self.seed);
                    all.extend(gradient);
                }
                if let Some(all) = &mut made.hessian {
                    all.extend([Self::curvature(x[0]), 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, b]);
                }
            }
            made
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let [a, b] = Self::BONDS;
            Ok(DirectionalProduct {
                value: vec![Self::curvature(x[0]) * v[0], a * v[1], b * v[2]],
                cubic: Vec::new(),
                quartic: Vec::new(),
                ops: 1,
                scale: 0.0,
            })
        }
    }

    /// The force jumps by 80 times its noise. A finer grid then leaves less of the
    /// last cosines than noise alone does, and the search did not find the noise.
    #[test]
    fn noise_is_found_beside_a_jump_of_the_force() {
        let x_ts = [0.0; 3];
        let system = ColdSystem {
            masses: &[3.645777e5; 3],
            x_ts: &x_ts,
            e_ts: JumpingBarrier::HEIGHT,
            molecule: false,
            periodic: false,
        };
        let rate = |noise: f64, seed: u32| {
            let mut barrier = JumpingBarrier { noise, seed };
            let beta = 1.0 / (KB_DEFAULT * 418.7);
            cold_ln_kappa_with_options(&mut barrier, &system, beta, ColdOptions::default())
        };
        let clean = rate(0.0, 0).expect("rate");
        assert_eq!(clean.measured_noise, None);
        let mut found_noise = 0;
        for seed in 0..20 {
            let found = rate(1.9e-7, seed).unwrap_or_else(|error| panic!("draw {seed}: {error}"));
            let error = (found.log_kappa - clean.log_kappa).abs();
            assert!(
                error <= found.bar,
                "draw {seed}: {error:e}, bar {:e}",
                found.bar
            );
            found_noise += usize::from(found.measured_noise.is_some());
        }
        // Some searches end before noise stops them.
        assert!(found_noise >= 12, "{found_noise} of 20 draws");
    }
}
