//! The bend of a linear crossing with the room that the molecule has for it.
//!
//! A harmonic bend with a low wavenumber turns the molecule further than its bonds allow, and
//! the coupling changes on the way. The pair of bends is integrated instead, along the floor
//! of its valley on the crossing. With the length `s` of the way in mass-weighted coordinates
//! the classical integral over the bend and the turning is
//!
//! ```text
//! int ds sqrt(I_a I_b I_c) / I_0  exp(-beta (E(s) - E(0)))  C(s)^2 / C(0)^2  g(0) / g(s)
//!        prod_j sinh(beta w_j(0) / 2) / sinh(beta w_j(s) / 2)
//! ```
//!
//! with the moments of inertia `I`, the coupling `C`, the slope `g` of the difference of the
//! two states, and the other vibrations `w_j` in the crossing. A harmonic bend with the
//! frequency `w` and nothing else gives `1 / (beta w^2)`.
//!
//! The floor is where no stiff vibration has a force along it, and the way goes along the soft
//! vibration of each place. A way that keeps the direction of its last step is a line of
//! steepest descent, which leaves the floor uphill as soon as the bend has a large force.
//!
//! The bend integral of an adiabatic rate has a path with one unstable vibration on one
//! surface and a molecule that is not linear, so it does not serve here. Its rule for the end
//! does: the integral goes on until the integrand has fallen far enough.

use rgsafemath_core::{blue_norm2, exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};
use serde::Serialize;

use super::{add, inside, Local, Vibrations, STIFFER, VALLEY_STEPS};
use crate::error::SiError;
use crate::golden_workflow::INVERSE_CM;
use crate::linalg;
use crate::nonadiabatic_lobatto::row_major;

/// Fall of the integrand from its largest value to the end of the integral, in the exponent. The
/// energy has to rise by as many `k_B T`, because the integrand also falls where the molecule is
/// linear again and where the coupling is zero.
const FALL: f64 = 7.0;
/// Largest way of an atom in one step, in bohr.
const LARGEST_STEP: f64 = 0.25;
const MOST_STEPS: usize = 200;
/// Relative difference of two frequencies that are one pair.
const SAME_FREQUENCY: f64 = 1e-3;

/// The softest bend of a linear crossing.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct FreeBend {
    pub wavenumber_cm1: f64,
    /// Logarithm of the integral over the bend, over that of the harmonic bend.
    pub ln_factor: f64,
    /// Error of the sum over the steps.
    pub ln_error: f64,
}

/// Vibrations of a place in the crossing without the `held` directions, which are orthonormal
/// and come out above all others. The eigenvectors are in columns.
fn vibrations_without(local: &Local, held: &[Vec<f64>]) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    let mut matrix = local.hessian.clone();
    let above = 2.0 * blue_norm2(&row_major(&matrix));
    for unit in held {
        let rows = matrix.rows().into_iter();
        let side: Vec<f64> = rows.map(|row| exact_dot_f64(&row.to_vec(), unit)).collect();
        let both = above + exact_dot_f64(&side, unit);
        for ((i, j), value) in matrix.indexed_iter_mut() {
            *value += both * unit[i] * unit[j] - unit[i] * side[j] - side[i] * unit[j];
        }
    }
    linalg::eigh(&row_major(&matrix), local.gradient.len())
}

/// The vibration in the crossing that is closest to a direction, in the same sense.
fn vibration_along(local: &Local, along: &[f64]) -> Result<Vec<f64>, SiError> {
    let (mut normal, _) = two_states(local)?.clone();
    let size = blue_norm2(&normal);
    normal.iter_mut().for_each(|part| *part /= size);
    let (curvatures, modes) = vibrations_without(local, &[normal])?;
    let along = inside(&local.split, along);
    let n = along.len();
    let best = (0..curvatures.len() - 1)
        .map(|k| {
            let mode: Vec<f64> = modes.iter().skip(k).step_by(n).copied().collect();
            (exact_dot_f64(&mode, &along), mode)
        })
        .max_by(|(a, _), (b, _)| a.abs().total_cmp(&b.abs()));
    let (share, mode) = best.ok_or_else(|| SiError::value("the crossing has no vibration"))?;
    let rows = local.split.internal.rows().into_iter();
    Ok(rows
        .map(|row| share.signum() * exact_dot_f64(&row.to_vec(), &mode))
        .collect())
}

fn two_states(local: &Local) -> Result<&(Vec<f64>, f64), SiError> {
    let gap = local.gap.as_ref();
    gap.ok_or_else(|| SiError::value("a bend in the crossing needs two states"))
}

/// What one place on the way gives to the integrand.
struct Place {
    energy: f64,
    log_gram: f64,
    log_slope: f64,
    log_coupling: f64,
    others: Vec<f64>,
}

impl Place {
    /// `out` are the directions that are not among the other vibrations, beside the one across
    /// the crossing.
    fn new(local: &Local, out: &[&[f64]], coupling: f64) -> Result<Self, SiError> {
        let (slope, _) = two_states(local)?;
        let mut held: Vec<Vec<f64>> = Vec::with_capacity(out.len() + 1);
        for direction in out
            .iter()
            .map(|d| inside(&local.split, d))
            .chain([slope.clone()])
        {
            let mut unit = direction;
            for other in &held {
                let share = exact_dot_f64(&unit, other);
                add(&mut unit, -share, other);
            }
            let size = blue_norm2(&unit);
            unit.iter_mut().for_each(|part| *part /= size);
            held.push(unit);
        }
        let (curvatures, _) = vibrations_without(local, &held)?;
        let others = &curvatures[..slope.len() - held.len()];
        if others.iter().any(|curvature| !(*curvature > 0.0)) {
            return Err(SiError::value(
                "the crossing curves down across the valley of its bend",
            ));
        }
        Ok(Self {
            energy: local.energy,
            log_gram: local.split.log_det,
            log_slope: ln_certified(blue_norm2(slope)),
            log_coupling: ln_certified(coupling.abs()),
            others: others.iter().map(|curvature| curvature.sqrt()).collect(),
        })
    }

    /// Logarithm of the integrand, which is the length of the way close to the `first` place.
    fn log_weight(&self, first: &Self, beta: f64) -> f64 {
        // `ln 2 sinh(x)` without overflow.
        let sinh = |w: &f64| {
            let x = 0.5 * beta * w;
            x + rgsafemath_core::ln1p_certified(-rgsafemath_core::exp_certified(-2.0 * x))
        };
        let mut parts = vec![
            0.5 * (self.log_gram - first.log_gram),
            -beta * (self.energy - first.energy),
            first.log_slope - self.log_slope,
            2.0 * (self.log_coupling - first.log_coupling),
        ];
        parts.extend(first.others.iter().map(sinh));
        parts.extend(self.others.iter().map(|w| -sinh(w)));
        exact_sum_f64(&parts)
    }
}

impl Vibrations<'_> {
    /// The integral over the softest bend of a linear molecule in its crossing. `None` when the
    /// softest vibration is no pair of bends, or when its quantum is above `k_B T`, where a
    /// classical bend is wrong. An integrand that does not fall before the valley
    /// ends has no integral, and is an error.
    pub fn free_bend(
        &self,
        beta: f64,
        coupling: &dyn Fn(&[f64]) -> Result<f64, SiError>,
    ) -> Result<Option<FreeBend>, SiError> {
        let local = Local::new(&self.center, self.masses, self.surfaces)?;
        let [(frequency, direction), (second, other), ..] = self.modes.as_slice() else {
            return Ok(None);
        };
        let linear = local.split.modes == 5;
        let quantum = beta * frequency > 1.0;
        if !linear || quantum || (second - frequency).abs() > SAME_FREQUENCY * second {
            return Ok(None);
        }
        let first = Place::new(&local, &[direction, other], coupling(&self.center)?)?;
        let square = 1.0 / (beta * frequency.powi(2));
        let widest = direction
            .iter()
            .zip(self.masses)
            .map(|(part, mass)| part.abs() / mass.sqrt())
            .fold(0.0, f64::max);
        let step = (square.sqrt() / VALLEY_STEPS as f64).min(LARGEST_STEP / widest);
        let softest = STIFFER * frequency.powi(2);
        let (mut x, mut along) = (self.center.clone(), direction.clone());
        // The place on the way and the logarithm of the integrand.
        let mut way: Vec<(f64, f64)> = Vec::new();
        let mut most = f64::NEG_INFINITY;
        let mut stopped = false;
        while !stopped {
            let valley = |local: &Local| vibration_along(local, &along);
            let change = match way.len() {
                MOST_STEPS.. => None,
                _ => self.valley_step(&x, &along, step, softest, &valley)?,
            };
            let change = change.ok_or_else(|| {
                SiError::value("the valley of the bend ends where the molecule still goes")
            })?;
            x = self.moved(&x, &change);
            let local = Local::new(&x, self.masses, self.surfaces)?;
            along = vibration_along(&local, &along)?;
            let place = Place::new(&local, &[&along], coupling(&x)?)?;
            let log = place.log_weight(&first, beta);
            let before = way.last().map_or(0.0, |(place, _)| *place);
            most = most.max(log);
            stopped = log < most - FALL && beta * (place.energy - first.energy) > FALL;
            way.push((before + blue_norm2(&change), log));
        }
        let sum = |every: usize| {
            let (mut before, mut height) = (0.0, 0.0);
            // The last place counts in every sum, also after an odd number of steps.
            let numbered = way.iter().zip(1..);
            let places = numbered
                .filter(|(_, number)| number % every == 0 || *number == way.len())
                .map(|(place, _)| place);
            let shares: Vec<f64> = places
                .map(|(place, log)| {
                    let next = exp_certified(log - most);
                    let share = 0.5 * (place - before) * (height + next);
                    (before, height) = (*place, next);
                    share
                })
                .collect();
            exact_sum_f64(&shares)
        };
        let (fine, coarse) = (sum(1), sum(2));
        let best = fine + (fine - coarse) / 3.0;
        let ln_factor = ln_certified(best / square) + most;
        if !ln_factor.is_finite() {
            return Err(SiError::value("the integral over the bend is not finite"));
        }
        Ok(Some(FreeBend {
            wavenumber_cm1: frequency / INVERSE_CM,
            ln_factor,
            ln_error: ((fine - coarse) / (3.0 * best)).abs()
                + rgsafemath_core::exp_certified(-FALL),
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::super::tests::{angle_and_bonds, state};
    use super::*;

    const MASSES: [f64; 9] = [3e5, 3e5, 3e5, 4e5, 4e5, 4e5, 2e5, 2e5, 2e5];
    const ROW: [f64; 9] = [0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 5.0];
    const BETA: f64 = 300.0;
    const BEND: f64 = 3e-3;

    /// The crossing is at the first bond length 3, and both states share the energy of the
    /// second bond and of the bend.
    fn factor(quartic: f64, coupling: f64) -> Result<Option<FreeBend>, SiError> {
        factor_at(quartic, &|angle| 1.0 + coupling * angle.powi(2))
    }

    fn factor_at(quartic: f64, coupling: &dyn Fn(f64) -> f64) -> Result<Option<FreeBend>, SiError> {
        let energy = |x: &[f64]| {
            let ([a, b], angle) = angle_and_bonds(x);
            let bend = 0.5 * BEND * angle.powi(2) + quartic * angle.powi(4);
            0.1 * ((a - 3.0).powi(2) + (b - 2.0).powi(2)) + bend
        };
        let product = |x: &[f64]| energy(x) + 0.05 * (3.0 - angle_and_bonds(x).0[0]);
        let surfaces = |x: &[f64]| Ok(vec![state(&energy, x), state(&product, x)]);
        let vibrations = Vibrations::new(&ROW, &MASSES, &surfaces)?;
        let at = |x: &[f64]| Ok(coupling(angle_and_bonds(x).1));
        vibrations.free_bend(BETA, &at)
    }

    /// Classically, the bond lengths and the angle have the volume `a^2 b^2 sin(angle)`, and
    /// nothing else depends on the masses.
    #[test]
    fn heavy_atoms_have_the_integral_over_the_angle() {
        for (quartic, coupling) in [(0.005, 0.0), (0.02, 0.0), (0.02, 0.7)] {
            let found = factor(quartic, coupling).unwrap().unwrap();
            let count = 20_000;
            let width = std::f64::consts::PI / count as f64;
            let terms: Vec<f64> = (0..count)
                .map(|k| {
                    let angle = (k as f64 + 0.5) * width;
                    let energy = 0.5 * BEND * angle.powi(2) + quartic * angle.powi(4);
                    let size = 1.0 + coupling * angle.powi(2);
                    angle.sin() * (-BETA * energy).exp() * size * size
                })
                .collect();
            let expected = (BETA * BEND * width * exact_sum_f64(&terms)).ln();
            assert!(
                (found.ln_factor - expected).abs() < 0.02,
                "{found:?} and {expected}"
            );
            assert!(found.ln_error < 0.02, "{found:?}");
        }
    }

    /// The surfaces need not reach further than the integral, and the number of steps does not
    /// change its error.
    #[test]
    fn the_way_ends_where_the_integrand_has_fallen() {
        let mut odd = 0;
        for quartic in [0.005, 0.008, 0.012, 0.02, 0.03, 0.05] {
            let angles = RefCell::new(Vec::new());
            let found = factor_at(quartic, &|angle| {
                angles.borrow_mut().push(angle);
                1.0
            });
            assert!(found.unwrap().unwrap().ln_error < 0.02);
            let (mut most, mut needed) = (f64::NEG_INFINITY, 0);
            let angles = angles.into_inner();
            for angle in &angles[1..] {
                needed += 1;
                let energy = BETA * (0.5 * BEND * angle.powi(2) + quartic * angle.powi(4));
                let log = angle.sin().ln() - energy;
                most = most.max(log);
                if energy > FALL && log < most - FALL {
                    break;
                }
            }
            assert_eq!(angles.len(), 1 + needed, "{quartic}");
            odd += needed % 2;
        }
        assert!(odd > 0);
    }

    /// The bend turns the molecule round before the energy stops it.
    #[test]
    fn a_bend_that_nothing_stops_has_no_integral() {
        assert!(factor(0.0, 0.0).is_err());
    }
}
