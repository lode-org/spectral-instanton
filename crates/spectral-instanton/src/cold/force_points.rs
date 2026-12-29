//! Orbits on a path whose forces the points of the search do not resolve.
//!
//! `K` cosines take the forces at `2K + 1` points. On a smooth path the force
//! integral is then as good as the cosines. Beside a corner of the curvature its
//! error falls only as the third power of the distance of the points, whatever
//! the cosines do. It moves the orbit by little, but a vibration across the path
//! that is almost unstable makes much of that in the determinant.
//!
//! [`Machine::with_more_force_points`] compares the integral with the one on
//! every second point, which asks for no force. Where the two agree the orbit
//! stays as it is, to the last bit.

use super::{
    every_second_node, inf_norm, keep_mirrored, mass_scaled, norm, project, LastCorrection, Local,
    Machine, Point, HALVING, ORBIT_ERROR_SHARE,
};
use crate::chirp::{self, ChirpGrid};
use crate::error::SiError;
use crate::pes::Pes;

/// Factor by which twice the points lower the error beside a corner of the
/// curvature.
const CORNER_FALL: f64 = 8.0;

/// About the most that `ln κ` changed for each unit that the orbit moved, on
/// model barriers with a vibration across the path that is almost unstable.
const SOFTEST_ORBIT_FACTOR: f64 = 1e4;

/// Times that the points are doubled. What is left after that goes into the bar.
const DOUBLINGS: usize = 2;

/// Share of the change that the next doubling leaves, at most, where the points
/// are what is missing. Noise of the forces leaves 0.7 and more.
const POINTS_LEFT: f64 = 0.5;

/// Relative accuracy of the solves. The last solve of the search is coarser and
/// leaves most of its error in the softest directions.
const SOLVE: f64 = 1e-3;

/// Corrections on the finer force integral.
const CORRECTIONS: usize = 6;

/// The step that measures the rest, in units of its estimate. Beside a corner
/// the error is up to 1.7 times the estimate, so half of the step covers it.
const MEASURED_STEP: f64 = 4.0;

/// An orbit of the search corrected for the forces between its points.
pub(super) struct Refined {
    pub point: Point,
    pub local: Local,
    pub residual_norm: f64,
    /// Length of the correction that is left.
    pub distance: f64,
}

impl<P: Pes> Machine<'_, '_, '_, P> {
    /// The orbit at `point` with a force integral from more points, or `None`
    /// where the points of the search are enough for `tol` of `ln κ`.
    ///
    /// The integral takes the forces between the points on the path of `point`.
    /// The corrections are so short that its difference from the one of the
    /// search does not change, so each of them needs the forces at the points of
    /// the search only. What the finest points can still have wrong stays in
    /// [`Local::correction`], and `finish` measures what it does to `ln κ`.
    pub(super) fn with_more_force_points(
        &mut self,
        point: &Point,
        local: &Local,
        tol: f64,
    ) -> Result<Option<Refined>, SiError> {
        let k_count = point.k_count;
        // The target of a search that has found noise in the forces holds it.
        if self.carry || local.grid.m % 2 != 0 || self.linear.noise.found() {
            return Ok(None);
        }
        let first = self.force_integral(&local.eval.gradient, &local.grid, local, k_count)?;
        let half = ChirpGrid::new(local.grid.map, local.grid.beta, local.grid.m / 2)?;
        let coarse = every_second_node(&local.eval.gradient, self.d());
        let coarse = self.force_integral(&coarse, &half, local, k_count)?;
        // The higher cosines of the coarse integral hold those of the force
        // beyond the basis.
        let low = k_count.div_ceil(4) * self.d();
        let mut apart = difference(&first, &coarse);
        apart.truncate(low);
        apart.resize(first.len(), 0.0);
        let pre = self.saddle_precond(local, k_count)?;
        let length = |v: &[f64]| norm(&pre.apply(v));
        let shown = length(&apart);
        if !(shown / (CORNER_FALL - 1.0) * SOFTEST_ORBIT_FACTOR > ORBIT_ERROR_SHARE * tol) {
            return Ok(None);
        }
        // Twice the points say little about a jump of the force between two of
        // them. The search takes its place and has the rest in its bar.
        if self.passes_a_jump(point, tol) == Some(true) {
            return Ok(None);
        }

        let (mut grid, mut gradient) = (local.grid.clone(), local.eval.gradient.clone());
        let mut finest = first.clone();
        let (mut last, mut before) = (apart, shown);
        let mut wrong = shown;
        // Whether noise of the forces is what keeps the integrals apart, and
        // whether nothing but noise was seen.
        let (mut noise, mut only_noise) = (false, false);
        for doubling in 0..DOUBLINGS {
            (grid, gradient) = self.between(point, &grid, &gradient)?;
            let finer = self.force_integral(&gradient, &grid, local, k_count)?;
            let apart = difference(&finer, &finest);
            let moved = length(&apart);
            finest = finer;
            let fall = (moved / before).max(1.0 / CORNER_FALL);
            if !(fall <= POINTS_LEFT) {
                (last, wrong) = (apart, moved);
                (noise, only_noise) = (true, doubling == 0);
                break;
            }
            wrong = moved * fall / (1.0 - fall) + before / (CORNER_FALL * (CORNER_FALL - 1.0));
            // A fall by chance has the direction of the change before it.
            if moved * CORNER_FALL > before {
                last = apart;
            }
            before = moved;
        }

        // A reflection that the warmer orbits have is gone behind a corner.
        if !only_noise {
            self.linear.mirror = None;
        }
        let added = difference(&finest, &first);
        let scale = wrong / length(&last).max(f64::MIN_POSITIVE);
        let rest: Vec<f64> = last.iter().map(|value| scale * value).collect();
        let rest = self.correction_to(local, &pre, &rest, k_count)?;
        let beside = self.correction_norm(&rest, 0.0, k_count);
        let (mut point, mut local) = (point.clone(), local.clone());
        let mut size_before = f64::INFINITY;
        for _ in 0..=CORRECTIONS {
            let mut residual = mass_scaled(&local.eval.residual, self.system.masses);
            project(&mut residual, &local.rigid);
            for (slot, added) in residual.iter_mut().zip(&added) {
                *slot += added;
            }
            let correction = self.correction_to(&local, &pre, &residual, k_count)?;
            let size = self.correction_norm(&correction, 0.0, k_count);
            let settled = size <= beside;
            // With noise each point has other forces, and no further one is closer.
            if settled || noise || !(size <= HALVING * size_before) {
                // The interpolated Jacobian can be too far off for this orbit.
                // The search with the one of the surface follows its refusal.
                if !(settled || noise) && self.interpolation.is_some() {
                    break;
                }
                let step: Vec<f64> = (correction.iter().zip(&rest))
                    .map(|(a, b)| MEASURED_STEP * (a + b))
                    .collect();
                local.correction = Some(LastCorrection {
                    size: self.correction_norm(&step, 0.0, k_count),
                    step: self.scaled(&step, k_count),
                    left: HALVING,
                    beyond: 0.0,
                    taken: false,
                    measure: true,
                    noise: noise || !settled,
                    ahead: None,
                });
                return Ok(Some(Refined {
                    residual_norm: inf_norm(&residual)?,
                    distance: size + beside,
                    point,
                    local,
                }));
            }
            size_before = size;
            point = self.moved(&point, &correction);
            let from_half = local.from_half;
            local = self.local(&point)?;
            local.from_half = from_half;
            self.newton_steps += 1;
        }
        Err(SiError::runtime(
            "the orbit does not settle on the forces beside a corner of the surface",
        ))
    }

    /// `-J⁻¹ residual` with the Jacobian at `local`.
    fn correction_to(
        &mut self,
        local: &Local,
        pre: &super::Precond,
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

fn difference(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}
