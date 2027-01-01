//! Orbits on a path whose forces the points of the search do not resolve.
//!
//! `K` cosines take the forces at `2K + 1` points. On a smooth path the force
//! integral is then as good as the cosines. Beside a corner of the surface its
//! error falls only as a power of the distance of the points, whatever the
//! cosines do: the third where the curvature has a kink, the second where it
//! jumps. It moves the orbit by little, but a vibration across the path that is
//! almost unstable makes much of that in the determinant, and so does an orbit
//! whose turning point has just passed the corner.
//!
//! [`Machine::with_more_force_points`] compares the integral with the one on
//! every second point, which asks for no force. Where the two agree the orbit
//! stays as it is, to the last bit.
//!
//! The path past a corner also has more of the higher cosines than the search
//! sees. Its finest forces give them, and the orbit is corrected for them last.

use super::noise::scatter;
use super::{
    every_second_node, inf_norm, keep_mirrored, lift, mass_scaled, norm, project, saddle_solve,
    LastCorrection, Local, Machine, Point, Precond, HALVING, ORBIT_ERROR_SHARE,
};
use crate::anharmonic::NOISE_DRAWS;
use crate::chirp::{self, ChirpGrid};
use crate::error::SiError;
use crate::golden_workflow::Signs;
use crate::orbit::COSINE_LIMIT;
use crate::pes::Pes;

/// Factor by which twice the points lower the error where the curvature jumps,
/// the slowest fall that a surface without noise has.
const JUMP_FALL: f64 = 4.0;

/// Most that is left after a change, as a share of it. On model paths past a
/// jump of the curvature this share of the largest change, lowered by
/// [`JUMP_FALL`] for each doubling after it, held for all of 3000.
const LEFT_OF_CHANGE: f64 = 0.4;

/// What the first change leaves at a kink of the curvature. Decides whether more
/// points are asked for at all.
const LEFT_AT_A_KINK: f64 = 1.0 / 7.0;

/// About the most that `ln κ` changed for each unit that the orbit moved, on
/// model barriers with a vibration across the path that is almost unstable.
pub(super) const SOFTEST_ORBIT_FACTOR: f64 = 1e4;

/// Times that the points are doubled. What is left after that goes into the bar.
const DOUBLINGS: usize = 4;

/// Corrected orbits on which the forces between the points are taken again.
const PATHS: usize = 2;

/// Share of the step before, below which a step of the orbit changes too little
/// of the integral to take the forces again.
const SHORT: f64 = 0.1;

/// A first change above this share of what the points of the search show has
/// nothing of a corner in it, where noise is found.
const ONLY_NOISE: f64 = 0.5;

/// Relative accuracy of the solves. The last solve of the search is coarser and
/// leaves most of its error in the softest directions.
const SOLVE: f64 = 1e-3;

/// Corrections on the finer force integral.
const CORRECTIONS: usize = 6;

/// Least share of the last half of the cosines that the ones beyond them have. A
/// jump of the curvature leaves about a twelfth.
const LEFT_OF_COSINES: f64 = 1.0 / 8.0;

/// That share where the forces at hand do not show it. Next to a turning point
/// the cosines fall that slowly.
const LEFT_UNSEEN: f64 = 0.35;

/// Cosines beyond those of the orbit that are shorter than this share of what the
/// points leave open go into the bar. An orbit with them follows a corner of the
/// surface more sharply than its points hold, and the determinant can refuse the
/// curvature between them.
const FEW_COSINES: f64 = 0.1;

/// The step that measures the rest, in units of its estimate. Half of the change
/// that it makes goes into the bar.
const MEASURED_STEP: f64 = 4.0;

/// Forces with noise of their own in the integral of a corrected orbit, counted in
/// those on its points: those of the orbit, and the finest ones of an earlier path less
/// the ones on the points there.
const SETS_OF_FORCES: f64 = 2.0;

/// An orbit of the search corrected for the forces between its points.
pub(super) struct Refined {
    pub point: Point,
    pub local: Local,
    pub residual_norm: f64,
    /// Length of the correction that is left.
    pub distance: f64,
    /// Forces that it took after the first doubling of the points.
    pub further: u64,
}

/// What more points change in the force integral on the path of an orbit.
struct Finer {
    /// The change from the points of the orbit to the finest ones.
    added: Vec<f64>,
    /// The part of it that the first doubling makes.
    doubled: Vec<f64>,
    /// What the finest points can still have wrong.
    rest: Vec<f64>,
    /// Whether noise of the forces is what keeps the integrals apart.
    noise: bool,
    /// Whether there is no sign of anything but noise.
    only_noise: bool,
    /// The coefficients of the path on which the finest forces were taken.
    path: Vec<f64>,
}

/// An orbit corrected for the forces between its points.
struct Settled {
    /// The correction that is left.
    correction: Vec<f64>,
    residual: Vec<f64>,
    size: f64,
    /// Whether it is no longer than what the points leave open.
    settled: bool,
}

/// An orbit that the forces between its points have followed.
struct Followed {
    found: Settled,
    /// What the points leave open.
    rest: Vec<f64>,
    /// What the last step can have changed in the force integral.
    more: Option<Vec<f64>>,
    noise: bool,
    /// The coefficients of the path on which the finest forces were taken.
    path: Vec<f64>,
}

/// What the cosines beyond those of an orbit do to it.
enum MoreCosines {
    /// They do not matter.
    Enough,
    /// They are missing in the orbit, and its bar has them.
    Missing(Vec<f64>),
    /// The orbit that has them.
    Found(Refined),
}

/// What the finest forces say beyond the cosines of an orbit.
struct Beyond {
    /// The correction in as many cosines again.
    tail: Vec<f64>,
    /// The share of it that the cosines beyond those can have.
    share: f64,
    /// Those cosines, or `tail` shortened to that share where the forces at hand do
    /// not show them.
    next: Vec<f64>,
}

impl<P: Pes> Machine<'_, '_, '_, P> {
    /// The orbit at `point` with a force integral from more points, or `None`
    /// where the points of the search are enough for `tol` of `ln κ`.
    ///
    /// The integral takes the forces between the points on the path of the orbit.
    /// Its difference from the one of the search follows the place of the corner
    /// between the points. Next to a turning point a short step of the orbit
    /// moves that place by much, so the forces are taken again on the path of the
    /// corrected orbit. What the finest points can still have wrong stays in
    /// [`Local::correction`], and `finish` measures what it does to `ln κ`.
    pub(super) fn with_more_force_points(
        &mut self,
        point: &Point,
        local: &Local,
        tol: f64,
    ) -> Result<Option<Refined>, SiError> {
        self.linear.noise.finest = None;
        let k_count = point.k_count;
        // The target of a search that has found noise in the forces holds it.
        if self.carry || local.grid.m % 2 != 0 || self.linear.noise.found() {
            return Ok(None);
        }
        let pre = self.saddle_precond(local, k_count)?;
        let shown = norm(&pre.apply(&self.shown(local, k_count)?));
        if !matters(LEFT_AT_A_KINK * shown, ORBIT_ERROR_SHARE * tol) {
            return Ok(None);
        }
        let doubled = self.counter.gradient + local.grid.m as u64;
        let finer = self.finer(point, local, &pre, None, tol)?;
        // A reflection that the warmer orbits have is gone behind a corner.
        if !finer.only_noise {
            self.linear.mirror = None;
        }
        // With noise beside a corner the distance to the orbit is all that the bar
        // has, and most of it is along the soft shift of the path. The interpolated
        // Jacobian made it ten times too short there. The search with the one of
        // the surface follows this refusal.
        if finer.noise && !finer.only_noise && self.interpolation.is_some() {
            return Err(unsettled());
        }
        let close = ORBIT_ERROR_SHARE * tol / SOFTEST_ORBIT_FACTOR;
        let (mut point, mut local) = (point.clone(), local.clone());
        let Followed {
            found,
            rest,
            more,
            noise,
            path,
        } = self.follow(&mut point, &mut local, &pre, finer, close, tol, false)?;
        // Noise below what the corner does shows in no change of the integral, and the
        // orbit can settle in spite of it.
        let noisy = noise || self.finest_scatter().is_some();
        let rest = match more {
            Some(more) => longest_with_both(rest, more),
            None => rest,
        };
        let mut missing = None;
        if found.settled || noisy {
            let few = FEW_COSINES * self.correction_norm(&rest, 0.0, k_count);
            match self.with_more_cosines(&point, &local, &path, close, few, tol, noisy)? {
                MoreCosines::Enough => {}
                MoreCosines::Missing(tail) => missing = Some(tail),
                MoreCosines::Found(wider) => {
                    let further = self.counter.gradient - doubled;
                    return Ok(Some(Refined { further, ..wider }));
                }
            }
        }
        let further = self.counter.gradient - doubled;
        let refined = self.with_error(point, local, found, &rest, missing.as_deref(), noisy)?;
        self.with_noise(Refined { further, ..refined }, &pre, tol)
            .map(Some)
    }

    /// Moves the orbit at `point` to where the force integral of `finer` has it. The
    /// forces between the points are taken again where it ends too far from their path.
    ///
    /// The orbit stops where what is left is within what the points leave open, or goes
    /// on `to_the_end`. A corner beside a turning point can make more of that part in
    /// `ln κ` than the bar has for it.
    #[allow(clippy::too_many_arguments)]
    fn follow(
        &mut self,
        point: &mut Point,
        local: &mut Local,
        pre: &Precond,
        mut finer: Finer,
        close: f64,
        tol: f64,
        to_the_end: bool,
    ) -> Result<Followed, SiError> {
        let k_count = point.k_count;
        let mut taken = finer.path.clone();
        // How far the orbit went after the forces were taken before, and what
        // that changed.
        let mut before: Option<(f64, Vec<f64>)> = None;
        let mut paths = 0;
        loop {
            let rest = self.correction_to(local, pre, &finer.rest, k_count)?;
            let beside = self.correction_norm(&rest, 0.0, k_count);
            let open = beside.max(close);
            let aim = if to_the_end { close } else { open };
            let found = self.settle(point, local, pre, &finer, open, aim)?;
            // The interpolated Jacobian can be too far off for this orbit.
            // The search with the one of the surface follows its refusal.
            if !(found.settled || finer.noise) && self.interpolation.is_some() {
                return Err(unsettled());
            }
            // The last step changes the integral as well, by as much less as it is
            // shorter.
            let mut more = None;
            let moved = self.weighted(&difference(&point.coeff, &taken), k_count);
            let moved = self.correction_norm(&moved, 0.0, k_count);
            // Without points between those of the orbit all forces are its own.
            let between = !finer.doubled.is_empty();
            if between && found.settled && !finer.noise && moved > close {
                let share = before.as_ref().map(|(earlier, _)| moved / earlier);
                if paths < PATHS && !share.is_some_and(|share| share <= SHORT) {
                    let again = self.finer(point, local, pre, Some(&finer), tol)?;
                    before = Some((moved, difference(&again.added, &finer.added)));
                    (finer, paths) = (again, paths + 1);
                    taken.clone_from(&point.coeff);
                    continue;
                }
                if let (Some(share), Some((_, change))) = (share, &before) {
                    let change: Vec<f64> = change.iter().map(|value| share * value).collect();
                    more = Some(self.correction_to(local, pre, &change, k_count)?);
                }
            }
            return Ok(Followed {
                found,
                rest,
                more,
                noise: finer.noise,
                path: finer.path,
            });
        }
    }

    /// The orbit at `point` with twice the cosines, unless the ones beyond its own do
    /// not matter for `tol` of `ln κ` or are at most `few`.
    ///
    /// The path beside a corner has more of the higher cosines than the search
    /// sees, and `ln κ` feels them more than a shift of the whole path. The finest
    /// forces give them without a call. They are those on the path with the
    /// coefficients `path`, and those between the points of the corrected orbit are
    /// taken again where it is too far from there.
    #[allow(clippy::too_many_arguments)]
    fn with_more_cosines(
        &mut self,
        point: &Point,
        local: &Local,
        path: &[f64],
        close: f64,
        few: f64,
        tol: f64,
        noisy: bool,
    ) -> Result<MoreCosines, SiError> {
        let d = self.d();
        let k_count = 2 * point.k_count;
        let Some(finest) = self.linear.noise.finest.take() else {
            return Ok(MoreCosines::Enough);
        };
        let beyond = if k_count > COSINE_LIMIT {
            None
        } else {
            self.beyond(point, local, &finest)?
        };
        let Some(Beyond { tail, share, next }) = beyond else {
            self.linear.noise.finest = Some(finest);
            return Ok(MoreCosines::Enough);
        };
        let length = self.correction_norm(&tail, 0.0, k_count);
        if !matters(length, ORBIT_ERROR_SHARE * tol) {
            self.linear.noise.finest = Some(finest);
            return Ok(MoreCosines::Enough);
        }
        if length <= few {
            self.linear.noise.finest = Some(finest);
            let all = tail.iter().map(|value| (1.0 + share) * value).collect();
            return Ok(MoreCosines::Missing(all));
        }
        let lifted = Point {
            coeff: lift(&point.coeff, point.k_count, d, k_count),
            k_count,
            ..*point
        };
        let mut point = self.moved(&lifted, &tail);
        let mut local = self.local(&point)?;
        local.from_half = true;
        self.newton_steps += 1;
        let pre = self.saddle_precond(&local, k_count)?;
        // The forces at hand in the cosines that the orbit has now.
        let length = |change: &[f64]| norm(&pre.apply(change));
        let (mut grid, mut gradient) = (
            ChirpGrid::new(local.grid.map, local.grid.beta, finest.len() / d - 1)?,
            finest.clone(),
        );
        let last = self.force_integral(&gradient, &grid, &local.rigid, k_count)?;
        let (mut integral, mut changes) = (last.clone(), vec![]);
        while grid.m > local.grid.m / 2 {
            gradient = every_second_node(&gradient, d);
            grid = ChirpGrid::new(grid.map, grid.beta, grid.m / 2)?;
            let coarser = self.force_integral(&gradient, &grid, &local.rigid, k_count)?;
            let change = difference(&integral, &coarser);
            // Fewer points than twice the cosines hold the lower ones only.
            changes.push(if grid.m < local.grid.m {
                self.lowest(&change, k_count)
            } else {
                integral = coarser;
                change
            });
        }
        changes.reverse();
        let finer = Finer {
            added: difference(&last, &integral),
            doubled: changes.get(1).cloned().unwrap_or_default(),
            rest: left_of(&changes, length),
            noise: false,
            only_noise: false,
            path: lift(path, point.k_count / 2, d, k_count),
        };
        self.linear.noise.finest = Some(finest);
        let Followed {
            found,
            rest,
            more,
            noise,
            ..
        } = self.follow(&mut point, &mut local, &pre, finer, close, tol, true)?;
        let open = match more {
            Some(more) => longest_with_both(rest, more),
            None => rest,
        };
        let noisy = noisy || noise;
        let refined = self.with_error(point, local, found, &open, Some(&next), noisy)?;
        self.with_noise(refined, &pre, tol).map(MoreCosines::Found)
    }

    /// What `finest`, the forces on the most points of a path, make of the
    /// cosines beyond those of `point`. There the orbit follows the saddle's
    /// Jacobian, because the kinetic part is most of it.
    fn beyond(
        &self,
        point: &Point,
        local: &Local,
        finest: &[f64],
    ) -> Result<Option<Beyond>, SiError> {
        let d = self.d();
        let rigid = self.saddle_has_rigid_root()?;
        let grid = ChirpGrid::new(local.grid.map, local.grid.beta, finest.len() / d - 1)?;
        // The correction in the upper half of `k_count` cosines.
        let upper = |k_count: usize| -> Result<Vec<f64>, SiError> {
            let coeff = lift(&point.coeff, point.k_count, d, k_count);
            let kinetic = chirp::kinetic_gradient(&coeff, k_count, self.system.masses, &grid)?;
            let forces = self.force_integral(finest, &grid, &[], k_count)?;
            let mut residual: Vec<f64> = (mass_scaled(&kinetic, self.system.masses).iter())
                .zip(&forces)
                .map(|(a, b)| -(a + b))
                .collect();
            residual
                .iter_mut()
                .take(k_count / 2 * d)
                .for_each(|v| *v = 0.0);
            keep_mirrored(&mut residual, self.linear.mirror.as_deref());
            saddle_solve(self.saddle, &grid, k_count, rigid, &residual, SOLVE)
        };
        let k_count = 2 * point.k_count;
        if grid.m < 2 * k_count {
            return Ok(None);
        }
        let tail = upper(k_count)?;
        let length = self.correction_norm(&tail, 0.0, k_count);
        let by = |factor: f64, step: &[f64]| step.iter().map(|value| factor * value).collect();
        // The cosines after next can be more than an orbit may have.
        let (share, next) = if grid.m < 4 * k_count || 2 * k_count > COSINE_LIMIT {
            (LEFT_UNSEEN, by(LEFT_UNSEEN, &tail))
        } else {
            let next = upper(2 * k_count)?;
            let share = self.correction_norm(&next, 0.0, 2 * k_count) / length;
            let share = share.max(LEFT_OF_COSINES);
            // Those after them fall as fast.
            (share, by(1.0 + share, &next))
        };
        Ok(Some(Beyond { tail, share, next }))
    }

    /// Moves the orbit at `point` until the correction that is left is no longer
    /// than `open`, with the force integral of `finer`, and further down to `aim`
    /// as long as each step halves it.
    fn settle(
        &mut self,
        point: &mut Point,
        local: &mut Local,
        pre: &Precond,
        finer: &Finer,
        open: f64,
        aim: f64,
    ) -> Result<Settled, SiError> {
        let k_count = point.k_count;
        let mut size_before = f64::INFINITY;
        let mut steps = 0;
        loop {
            let mut residual = mass_scaled(&local.eval.residual, self.system.masses);
            project(&mut residual, &local.rigid);
            for (slot, added) in residual.iter_mut().zip(&finer.added) {
                *slot += added;
            }
            let correction = self.correction_to(local, pre, &residual, k_count)?;
            let size = self.correction_norm(&correction, 0.0, k_count);
            let settled = size <= open;
            let ends = size <= aim || settled && steps == CORRECTIONS;
            // With noise each point has other forces, and no further one is closer.
            if ends || finer.noise || !(size <= HALVING * size_before) {
                return Ok(Settled {
                    correction,
                    residual,
                    size,
                    settled,
                });
            }
            if steps == CORRECTIONS {
                return Err(unsettled());
            }
            (steps, size_before) = (steps + 1, size);
            *point = self.moved(point, &correction);
            let from_half = local.from_half;
            *local = self.local(point)?;
            local.from_half = from_half;
            self.newton_steps += 1;
        }
    }

    /// The orbit at `point` with the step that measures its error. `rest` is what
    /// the points leave open and `beyond` what the cosines do. That can have more
    /// cosines than the orbit.
    fn with_error(
        &self,
        point: Point,
        mut local: Local,
        found: Settled,
        rest: &[f64],
        beyond: Option<&[f64]>,
        noise: bool,
    ) -> Result<Refined, SiError> {
        let k_count = point.k_count;
        // The rest can have either sign, so the two never cancel here.
        let along: f64 = found.correction.iter().zip(rest).map(|(a, b)| a * b).sum();
        let both: Vec<f64> = (found.correction.iter().zip(rest))
            .map(|(a, b)| MEASURED_STEP * (a + if along < 0.0 { -b } else { *b }))
            .collect();
        // One side has `beyond` with it and the other against it. The larger of
        // the two changes is that of both parts together.
        let side = |sign: f64| -> Vec<f64> {
            match beyond {
                Some(beyond) => (both.iter().chain(std::iter::repeat(&0.0)).zip(beyond))
                    .map(|(a, b)| a + sign * MEASURED_STEP * b)
                    .collect(),
                None => both.clone(),
            }
        };
        let step = side(1.0);
        let wide = step.len() / self.d();
        local.correction = Some(LastCorrection {
            size: self.correction_norm(&step, 0.0, wide),
            // The orbit is as likely on the other side, and `ln κ` can change by
            // more there.
            ahead: Some(self.scaled(&side(-1.0), wide)),
            step: self.scaled(&step, wide),
            left: HALVING,
            measure: true,
            noise: noise || !found.settled,
            drawn: vec![],
        });
        let open = beyond.map_or(0.0, |beyond| self.correction_norm(beyond, 0.0, wide));
        Ok(Refined {
            residual_norm: inf_norm(&found.residual)?,
            distance: found.size + self.correction_norm(rest, 0.0, k_count) + open,
            further: 0,
            point,
            local,
        })
    }

    /// `refined` with the steps by which noise of its forces can have moved the orbit.
    ///
    /// The noise is in all cosines of the orbit, and `ln κ` follows some of them more
    /// than the soft shift of the path. The correction that is left is one draw of it
    /// and can be small by chance.
    fn with_noise(
        &mut self,
        mut refined: Refined,
        pre: &Precond,
        tol: f64,
    ) -> Result<Refined, SiError> {
        let Refined { point, local, .. } = &mut refined;
        let (k_count, d) = (point.k_count, self.d());
        let Some(last) = local.correction.take() else {
            return Ok(refined);
        };
        let mut drawn = vec![];
        if let Some(noise) = self.finest_scatter().filter(|_| last.noise) {
            let mut signs = Signs::new(1);
            let mut largest = 0.0_f64;
            for draw in 0..NOISE_DRAWS {
                // One draw can be short by chance.
                if draw == 2 && !matters(largest, ORBIT_ERROR_SHARE * tol) {
                    drawn.clear();
                    break;
                }
                let field: Vec<f64> = (0..local.grid.nodes() * d)
                    .map(|at| SETS_OF_FORCES.sqrt() * noise[at % d] * signs.normal())
                    .collect();
                let change = self.force_integral(&field, &local.grid, &local.rigid, k_count)?;
                let step = self.correction_to(local, pre, &change, k_count)?;
                largest = largest.max(self.correction_norm(&step, 0.0, k_count));
                drawn.push(self.scaled(&step, k_count));
            }
        }
        local.correction = Some(LastCorrection { drawn, ..last });
        Ok(refined)
    }

    /// The noise of each component of the forces on the finest points, or `None` where
    /// none has any.
    fn finest_scatter(&self) -> Option<Vec<f64>> {
        let (finest, d) = (self.linear.noise.finest.as_ref()?, self.d());
        let of = |a: usize| -> f64 {
            let along: Vec<f64> = finest.iter().skip(a).step_by(d).copied().collect();
            scatter(&along, 1).unwrap_or(0.0)
        };
        let noise: Vec<f64> = (0..d).map(of).collect();
        noise.iter().any(|size| *size > 0.0).then_some(noise)
    }

    /// How far the force integral of `local` is from the one on every second
    /// point, in the cosines that both have.
    fn shown(&self, local: &Local, k_count: usize) -> Result<Vec<f64>, SiError> {
        let first =
            self.force_integral(&local.eval.gradient, &local.grid, &local.rigid, k_count)?;
        let half = ChirpGrid::new(local.grid.map, local.grid.beta, local.grid.m / 2)?;
        let coarse = every_second_node(&local.eval.gradient, self.d());
        let coarse = self.force_integral(&coarse, &half, &local.rigid, k_count)?;
        // The higher cosines of the coarse integral hold those of the force
        // beyond the basis.
        Ok(self.lowest(&difference(&first, &coarse), k_count))
    }

    /// `change` in the cosines in which all changes can be compared.
    fn lowest(&self, change: &[f64], k_count: usize) -> Vec<f64> {
        let low = k_count.div_ceil(4) * self.d();
        let mut lowest = change.to_vec();
        lowest.iter_mut().skip(low).for_each(|value| *value = 0.0);
        lowest
    }

    /// The force integral with the points doubled on the path of `point`, as long
    /// as what is left matters for `tol` of `ln κ`.
    ///
    /// `known` is what they changed on the path before the last correction. Where
    /// the first doubling agrees with it to within its rest, the further ones,
    /// which change less, are taken from there.
    fn finer(
        &mut self,
        point: &Point,
        local: &Local,
        pre: &Precond,
        known: Option<&Finer>,
        tol: f64,
    ) -> Result<Finer, SiError> {
        let k_count = point.k_count;
        let length = |change: &[f64]| norm(&pre.apply(change));
        let first =
            self.force_integral(&local.eval.gradient, &local.grid, &local.rigid, k_count)?;
        let mut changes = vec![self.shown(local, k_count)?];
        let mut shown = vec![length(&changes[0])];
        let (mut grid, mut gradient) = (local.grid.clone(), local.eval.gradient.clone());
        let mut finest = first.clone();
        let mut noise = false;
        for _ in 0..DOUBLINGS {
            (grid, gradient) = self.between(point, &grid, &gradient)?;
            let integral = self.force_integral(&gradient, &grid, &local.rigid, k_count)?;
            let change = difference(&integral, &finest);
            finest = integral;
            if let (Some(known), [_]) = (known, &changes[..]) {
                let apart = difference(&change, &known.doubled);
                if length(&apart) <= length(&known.rest) {
                    return Ok(Finer {
                        added: known.added.iter().zip(&apart).map(|(a, b)| a + b).collect(),
                        doubled: change,
                        rest: known.rest.clone(),
                        noise: false,
                        only_noise: false,
                        path: known.path.clone(),
                    });
                }
            }
            shown.push(length(&self.lowest(&change, k_count)));
            changes.push(change);
            noise = noisy(&shown, tol);
            if noise || !matters(length(&left_of(&changes, length)), ORBIT_ERROR_SHARE * tol) {
                break;
            }
        }
        self.linear.noise.finest = Some(gradient);
        let doubled = changes.get(1).cloned().unwrap_or_default();
        let rest = if noise {
            // Noise leaves about as much as the last change.
            changes.pop().unwrap_or_default()
        } else {
            left_of(&changes, length)
        };
        Ok(Finer {
            added: difference(&finest, &first),
            doubled,
            rest,
            noise,
            only_noise: noise && matches!(shown[..], [a, b, ..] if !(b <= ONLY_NOISE * a)),
            path: point.coeff.clone(),
        })
    }

    /// `-J⁻¹ residual` with the Jacobian at `local`.
    fn correction_to(
        &mut self,
        local: &Local,
        pre: &Precond,
        residual: &[f64],
        k_count: usize,
    ) -> Result<Vec<f64>, SiError> {
        let mut rhs: Vec<f64> = residual.iter().map(|value| -value).collect();
        keep_mirrored(&mut rhs, self.linear.mirror.as_deref());
        self.solve_guess = None;
        Ok(self.try_solve(local, pre, k_count, &rhs, SOLVE)?)
    }

    /// The part of the residual that the forces `gradient` on `grid` give.
    fn force_integral(
        &self,
        gradient: &[f64],
        grid: &ChirpGrid,
        rigid: &[Vec<f64>],
        k_count: usize,
    ) -> Result<Vec<f64>, SiError> {
        let integral = chirp::potential_projection(gradient, k_count, self.d(), grid)?;
        let mut integral = mass_scaled(&integral, self.system.masses);
        project(&mut integral, rigid);
        Ok(integral)
    }

    /// Twice the points of `grid`, and the forces there on the path of `point`.
    /// Only those between the points are calculated.
    fn between(
        &mut self,
        point: &Point,
        grid: &ChirpGrid,
        gradient: &[f64],
    ) -> Result<(ChirpGrid, Vec<f64>), SiError> {
        let d = self.d();
        let finer = ChirpGrid::new(grid.map, grid.beta, 2 * grid.m)?;
        let path = chirp::grid_series(&point.coeff, point.k_count, d, &finer, 0)?;
        let new: Vec<f64> = (path.chunks_exact(d).skip(1).step_by(2))
            .flatten()
            .copied()
            .collect();
        self.counter.add(grid.m, 1);
        let found = self.pes.try_evaluate(&new, grid.m, d, 1)?;
        let forces = found
            .gradient
            .filter(|forces| forces.len() == new.len())
            .ok_or_else(|| SiError::runtime("the surface returned no gradient"))?;
        let mut all = Vec::with_capacity(path.len());
        for (at, known) in gradient.chunks_exact(d).enumerate() {
            all.extend_from_slice(known);
            all.extend_from_slice(forces.get(at * d..(at + 1) * d).unwrap_or(&[]));
        }
        Ok((finer, all))
    }
}

/// Whether an error of the orbit of `length` can move `ln κ` by `most`.
fn matters(length: f64, most: f64) -> bool {
    length * SOFTEST_ORBIT_FACTOR > most
}

/// Whether noise of the forces is in the changes `shown`, the first from every
/// second point to the points of the search and one for each doubling after it.
///
/// A corner lowers them by [`JUMP_FALL`] or more for each doubling, but where it
/// lies between two points decides how much of it a change shows, so a single
/// slow fall says nothing: one in seven first ones is above a half. Noise falls
/// by about 1.4. It can lie below a corner that only the first changes show, so
/// the last two are also compared with the two before them. The limits are above
/// all of 12000 model paths past a corner, and above a fall by two each time,
/// which orbits that turn next to a corner have shown.
fn noisy(shown: &[f64], tol: f64) -> bool {
    let seen = match *shown {
        [a, b, c] => !(c <= 0.35 * a.max(b)),
        [_, b, c, d, e] => !(e <= 0.13 * b.max(c) && d.max(e) <= 0.35 * b.max(c)),
        _ => false,
    };
    // Changes of the size of rounding fall no further either.
    seen && shown.last().is_none_or(|last| matters(*last, tol))
}

/// What the force integral can still have wrong after `changes`.
///
/// The last change can be small by chance, so an earlier one counts where the
/// slowest fall leaves more of it.
fn left_of(changes: &[Vec<f64>], length: impl Fn(&[f64]) -> f64) -> Vec<f64> {
    let mut most = (0.0, vec![]);
    let mut share = LEFT_OF_CHANGE;
    for change in changes.iter().rev() {
        let left = share * length(change);
        if most.1.is_empty() || !(left <= most.0) {
            most = (left, change.iter().map(|value| share * value).collect());
        }
        share /= JUMP_FALL;
    }
    most.1
}

/// The longer one of `a` and `b`, as long as both together.
fn longest_with_both(a: Vec<f64>, b: Vec<f64>) -> Vec<f64> {
    let (of_a, of_b) = (norm(&a), norm(&b));
    let (mut longer, scale) = if of_a >= of_b {
        (a, 1.0 + of_b / of_a.max(f64::MIN_POSITIVE))
    } else {
        (b, 1.0 + of_a / of_b)
    };
    longer.iter_mut().for_each(|value| *value *= scale);
    longer
}

fn unsettled() -> SiError {
    SiError::runtime("the orbit does not settle on the forces beside a corner of the surface")
}

fn difference(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

#[cfg(test)]
mod tests {
    use super::super::{CallCounter, ColdPreconditioner, ColdSystem, KrylovTrace, Linear, SaddleModes};
    use super::*;
    use crate::pes::PesDeriv;

    struct Slope;

    impl Pes for Slope {
        fn evaluate(&mut self, _xs: &[f64], count: usize, width: usize, order: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; count],
                gradient: (order > 0).then(|| vec![1.0; count * width]),
                hessian: None,
            }
        }

        fn product(&mut self, _x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            Ok(vec![0.0; v.len()])
        }
    }

    /// Twice the cosines are still within the limit here, and four times are not. The
    /// share that the forces do not show stands in for them.
    #[test]
    fn the_cosines_beyond_the_limit_are_estimated_unseen() -> Result<(), SiError> {
        let system = ColdSystem {
            masses: &[1.0],
            x_ts: &[0.0],
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let saddle = SaddleModes {
            mode: vec![1.0],
            values: vec![-1.0],
            vectors: vec![vec![1.0]],
            products: 0,
            enclosure: None,
        };
        let k_count = COSINE_LIMIT / 4 + 2;
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        let point = Point {
            coeff,
            k_count,
            lam: 0.0,
            map: crate::chirp::ChirpMap::new(0.5 * std::f64::consts::PI, 0.5)?,
            beta_exact: None,
        };
        let mut machine = Machine {
            system: &system,
            saddle: &saddle,
            preconditioner: ColdPreconditioner::Saddle,
            rotor: None,
            pes: &mut Slope,
            counter: CallCounter::default(),
            omega_b: 1.0,
            newton_steps: 0,
            border_guess: None,
            newton: Vec::new(),
            last_krylov: KrylovTrace::exact_zero(),
            last_system_norm: 0.0,
            last_krylov_solver: None,
            solve_guess: None,
            linear: Linear::default(),
            principal_axes: false,
            carry: false,
            reference: None,
            stale: false,
            interpolation: None,
            shorten_overshoot: false,
            trace: None,
            secant: None,
        };
        let local = machine.local(&point)?;
        // A corner of the force in the middle of the path.
        let nodes = 8 * k_count;
        let finest: Vec<f64> = (0..=nodes)
            .map(|node| (node as f64 / nodes as f64 - 0.5).abs())
            .collect();
        let beyond = machine.beyond(&point, &local, &finest)?.expect("a tail");
        assert_eq!(beyond.share, LEFT_UNSEEN);
        assert!(beyond.tail.iter().all(|value| value.is_finite()));
        assert!(norm(&beyond.tail) > 0.0);
        Ok(())
    }
}
