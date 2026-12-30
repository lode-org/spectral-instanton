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

use super::{
    every_second_node, inf_norm, keep_mirrored, mass_scaled, norm, project, LastCorrection, Local,
    Machine, Point, Precond, HALVING, ORBIT_ERROR_SHARE,
};
use crate::chirp::{self, ChirpGrid};
use crate::error::SiError;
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

/// Times that the points are doubled on the path of a corrected orbit, where
/// noise has been looked for already.
const DOUBLINGS_AGAIN: usize = 3;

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

/// The step that measures the rest, in units of its estimate. Half of the change
/// that it makes goes into the bar.
const MEASURED_STEP: f64 = 4.0;

/// An orbit of the search corrected for the forces between its points.
pub(super) struct Refined {
    pub point: Point,
    pub local: Local,
    pub residual_norm: f64,
    /// Length of the correction that is left.
    pub distance: f64,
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
        let mut finer = self.finer(point, local, &pre, None, tol)?;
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
        // How far the orbit went after the forces were taken before, and what
        // that changed.
        let mut before: Option<(f64, Vec<f64>)> = None;
        let mut paths = 0;
        loop {
            let start = point.clone();
            let mut rest = self.correction_to(&local, &pre, &finer.rest, k_count)?;
            let beside = self.correction_norm(&rest, 0.0, k_count);
            let mut size_before = f64::INFINITY;
            let mut steps = 0;
            let (correction, residual, size, settled) = loop {
                let mut residual = mass_scaled(&local.eval.residual, self.system.masses);
                project(&mut residual, &local.rigid);
                for (slot, added) in residual.iter_mut().zip(&finer.added) {
                    *slot += added;
                }
                let correction = self.correction_to(&local, &pre, &residual, k_count)?;
                let size = self.correction_norm(&correction, 0.0, k_count);
                let settled = size <= beside.max(close);
                // With noise each point has other forces, and no further one is closer.
                if settled || finer.noise || !(size <= HALVING * size_before) {
                    break (correction, residual, size, settled);
                }
                if steps == CORRECTIONS {
                    return Err(unsettled());
                }
                (steps, size_before) = (steps + 1, size);
                point = self.moved(&point, &correction);
                let from_half = local.from_half;
                local = self.local(&point)?;
                local.from_half = from_half;
                self.newton_steps += 1;
            };
            // The interpolated Jacobian can be too far off for this orbit.
            // The search with the one of the surface follows its refusal.
            if !(settled || finer.noise) && self.interpolation.is_some() {
                return Err(unsettled());
            }
            let moved = self.weighted(&difference(&point.coeff, &start.coeff), k_count);
            let moved = self.correction_norm(&moved, 0.0, k_count);
            if settled && !finer.noise && moved > close {
                let share = before.as_ref().map(|(earlier, _)| moved / earlier);
                if paths < PATHS && !share.is_some_and(|share| share <= SHORT) {
                    let again = self.finer(&point, &local, &pre, Some(&finer), tol)?;
                    before = Some((moved, difference(&again.added, &finer.added)));
                    (finer, paths) = (again, paths + 1);
                    continue;
                }
                // The last step changes the integral as well, by as much less as
                // it is shorter.
                if let (Some(share), Some((_, change))) = (share, &before) {
                    let more: Vec<f64> = change.iter().map(|value| share * value).collect();
                    let more = self.correction_to(&local, &pre, &more, k_count)?;
                    rest = longest_with_both(rest, more);
                }
            }
            // The rest can have either sign, so the two never cancel here.
            let along: f64 = correction.iter().zip(&rest).map(|(a, b)| a * b).sum();
            let step: Vec<f64> = (correction.iter().zip(&rest))
                .map(|(a, b)| MEASURED_STEP * (a + if along < 0.0 { -b } else { *b }))
                .collect();
            let length = self.correction_norm(&step, 0.0, k_count);
            let step = self.scaled(&step, k_count);
            local.correction = Some(LastCorrection {
                size: length,
                // The orbit is as likely on the other side, and `ln κ` can change by
                // more there.
                ahead: Some(step.clone()),
                step,
                left: HALVING,
                measure: true,
                noise: finer.noise || !settled,
            });
            return Ok(Some(Refined {
                residual_norm: inf_norm(&residual)?,
                distance: size + self.correction_norm(&rest, 0.0, k_count),
                point,
                local,
            }));
        }
    }

    /// How far the force integral of `local` is from the one on every second
    /// point, in the cosines that both have.
    fn shown(&self, local: &Local, k_count: usize) -> Result<Vec<f64>, SiError> {
        let first = self.force_integral(&local.eval.gradient, &local.grid, local, k_count)?;
        let half = ChirpGrid::new(local.grid.map, local.grid.beta, local.grid.m / 2)?;
        let coarse = every_second_node(&local.eval.gradient, self.d());
        let coarse = self.force_integral(&coarse, &half, local, k_count)?;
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
        let first = self.force_integral(&local.eval.gradient, &local.grid, local, k_count)?;
        let mut changes = vec![self.shown(local, k_count)?];
        let mut shown = vec![length(&changes[0])];
        let (mut grid, mut gradient) = (local.grid.clone(), local.eval.gradient.clone());
        let mut finest = first.clone();
        let mut noise = false;
        let doublings = known.map_or(DOUBLINGS, |_| DOUBLINGS_AGAIN);
        for _ in 0..doublings {
            (grid, gradient) = self.between(point, &grid, &gradient)?;
            let integral = self.force_integral(&gradient, &grid, local, k_count)?;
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
        local: &Local,
        k_count: usize,
    ) -> Result<Vec<f64>, SiError> {
        let integral = chirp::potential_projection(gradient, k_count, self.d(), grid)?;
        let mut integral = mass_scaled(&integral, self.system.masses);
        project(&mut integral, &local.rigid);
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
