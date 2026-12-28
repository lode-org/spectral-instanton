//! Jumps of the force on the orbit as kicks of its linearized motion.
//!
//! Where the orbit crosses a crease of the surface, the gradient jumps by `J n`
//! and the Hessian has the part `J n nᵀ δ(s)`, which no Hessian on either side
//! shows. Along the orbit it is the kick `J n nᵀ / |n · ẋ|` at the time of the
//! crossing, in both sectors and all modes. The acceleration of the orbit jumps
//! by the same amount, so its velocity stays an exact zero mode.
//!
//! The kick is the first order of a fluctuation that crosses the crease in a
//! straight line. Where the orbit turns round closer to the crease than the
//! fluctuations are wide, that is wrong. On 124 one-dimensional barriers the
//! exact quantum rate was nearer to the one with the kick in all 80 cases where
//! the orbit went at least 0.2 widths past the crease on both sides, and in 2
//! of the 24 where it went less than 0.05. [`NEAREST_TURN`] keeps a distance
//! from that.

use super::{cosine_series, ColdSystem, ForceKick, PI};
use crate::chirp::ChirpMap;
use crate::error::SiError;
use crate::force_jump::{crossings, widths_across, Calls, Crossing, Surface};
use crate::pes::Pes;
use crate::sector_det::Kick;
use crate::step_error::Orbit;

/// Least distance from the crease, in widths of the fluctuations, that the
/// orbit reaches on both sides of a crossing with a kick.
const NEAREST_TURN: f64 = 1.0;
/// Points of the half period whose Hessians give the widths.
const HESSIANS: usize = 8;
/// Share of the tolerance of `ln κ` below which a kick is left out.
const SMALLEST_KICK: f64 = 0.05;
/// Points of the half period at which the distance to the crease is taken.
const DISTANCES: usize = 512;
/// Steps of the search for the crossing on a path beside the orbit.
const PLACE_STEPS: usize = 8;
/// Error of the place of a crossing, in units of `π / K`.
const PLACE_ERROR: f64 = 1.0e-3;

/// A crossing and whether the determinant takes its kick.
struct Found {
    crossing: Crossing,
    taken: bool,
}

/// The crossings of one orbit.
#[derive(Default)]
pub(super) struct Kicks {
    found: Vec<Found>,
    pub calls: Calls,
}

/// Square of the width across `normal` of a free particle in the middle between
/// two crossings of the barrier. No vibration is wider.
fn free_square(masses: &[f64], beta: f64, normal: &[f64]) -> f64 {
    let lightness: f64 = normal.iter().zip(masses).map(|(n, m)| n * n / m).sum();
    beta / 8.0 * lightness
}

/// First order of `|δ ln κ|` for one of the two passes of a crossing at the
/// speed `speed` across the crease, with the square `square` of the width: the
/// kick, or for an orbit that stays at the crease its mean over the whole period.
fn first_order(jump: f64, square: f64, speed: f64, beta: f64) -> f64 {
    let kicked = 0.5 * jump * square / speed;
    let stayed = beta * jump * (square / (2.0 * PI)).sqrt();
    kicked.min(stayed)
}

/// Upper estimate of `|δ ln κ|` from the kick of a crossing, both ways.
fn most(crossing: &Crossing, masses: &[f64], beta: f64) -> f64 {
    let (size, normal) = across(&crossing.jump);
    let speed = dot(&normal, &crossing.velocity).abs();
    2.0 * first_order(size, free_square(masses, beta, &normal), speed, beta)
}

/// Length of `jump` and its unit normal.
fn across(jump: &[f64]) -> (f64, Vec<f64>) {
    let size = dot(jump, jump).sqrt();
    (size, jump.iter().map(|g| g / size).collect())
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Median of the next order in `ħ` of a kick over its change of `ln κ`, times the
/// action `∮p dx` of the orbit in units of `ħ`, and the most that is expected of
/// that ratio. On 75 one-dimensional barriers whose orbit crossed a crease the
/// exact quantum rate, less the error of the barrier without the crease, was off
/// the rate with the kick by 1.0 to 22.7 over the action, at most 1.54 times the
/// kick. The ratio falls with the action also where the orbit turns round at a
/// fixed number of widths from the crease, so it is no error of the crossing.
const NEXT_ORDER: f64 = 6.0;
const MOST_NEXT_ORDER: f64 = 0.5;

impl super::ColdRate {
    /// Expected size of what the jumps of the force that `log_det` holds do to
    /// `ln κ` at the next order in `ħ`, which `log_kappa` leaves out and `bar`
    /// does not hold. `None` where it holds none, and for a rate from a
    /// checkpoint. One case can be four times larger.
    pub fn jump_next_order(&self) -> Option<f64> {
        let taken = || self.kicks.iter().flatten().filter(|kick| kick.taken);
        taken().next()?;
        let change: f64 = taken().map(|kick| kick.change).sum();
        Some(change * (NEXT_ORDER / self.b_int).clamp(0.0, MOST_NEXT_ORDER))
    }
}

impl Kicks {
    /// Look for the crossings of the orbit. A smooth surface is asked nothing.
    pub fn find<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        orbit: &Orbit,
        beta: f64,
        tol: f64,
    ) -> Self {
        // A fitted surface is smooth, and to ask it can cost calls of the true one.
        if pes.gradient_is_smooth() {
            return Self::default();
        }
        let masses = system.masses;
        let small = |phi: f64, jump: &[f64]| {
            let (size, normal) = across(jump);
            let Ok(at) = orbit.map.inverse(phi) else {
                return true;
            };
            let rate = 2.0 * PI / beta / at.g;
            let speed = (rate * dot(&normal, &orbit.derivative_mapped(phi, 1))).abs();
            let square = free_square(masses, beta, &normal);
            !(first_order(size, square, speed, beta) > SMALLEST_KICK * tol)
        };
        let (crossings, mut calls) = crossings(pes, orbit, beta, masses, small);
        // Without an answer the determinant takes no kick, and the search for the
        // error bar says why.
        let crossings = crossings.unwrap_or_default();
        if crossings.is_empty() {
            return Self {
                found: Vec::new(),
                calls,
            };
        }
        let mut surface = Surface::new(pes);
        let widths = Self::widths(&mut surface, system, orbit, beta, &crossings);
        calls.forces += surface.calls.forces;
        calls.products += surface.calls.products;
        let found = crossings
            .into_iter()
            .enumerate()
            .map(|(i, crossing)| {
                let (_, normal) = across(&crossing.jump);
                let side = dot(&normal, &crossing.velocity).signum();
                let origin = dot(&normal, &crossing.at);
                // How far each half gets from the crease, in widths at the place
                // where it turns round.
                let mut reach = [0.0_f64; 2];
                for step in 0..=DISTANCES {
                    let phi = PI * step as f64 / DISTANCES as f64;
                    let past = side * (dot(&normal, &orbit.at_mapped(phi)) - origin);
                    let ahead = usize::from(phi > crossing.phi);
                    reach[ahead] = reach[ahead].max(if ahead == 1 { past } else { -past });
                }
                // A width of zero belongs to fluctuations without a bound.
                let taken = (widths.as_ref()).is_ok_and(|widths| {
                    (reach.iter().zip(&widths[i]))
                        .all(|(reach, width)| *width > 0.0 && *reach >= NEAREST_TURN * width)
                });
                Found { crossing, taken }
            })
            .collect();
        Self { found, calls }
    }

    /// Widths of the fluctuations across the crease of each crossing, at the two
    /// ends of the half period.
    fn widths<P: Pes>(
        surface: &mut Surface<'_, P>,
        system: &ColdSystem<'_>,
        orbit: &Orbit,
        beta: f64,
        crossings: &[Crossing],
    ) -> Result<Vec<Vec<f64>>, SiError> {
        let masses = system.masses;
        let normals: Vec<Vec<f64>> = (crossings.iter())
            .map(|crossing| across(&crossing.jump).1)
            .collect();
        let normals: Vec<&[f64]> = normals.iter().map(Vec::as_slice).collect();
        let hessians = surface.hessians_along(orbit, masses, HESSIANS)?;
        let saddle = surface.hessian(system.x_ts, masses)?;
        widths_across(
            system,
            beta,
            orbit,
            &hessians,
            &saddle,
            &normals,
            &[0.0, PI],
        )
    }

    /// Whether some crossing has its kick, or lacks it.
    pub fn any(&self, taken: bool) -> bool {
        self.found.iter().any(|found| found.taken == taken)
    }

    /// Leave every kick out.
    pub fn take_none(&mut self) {
        for found in &mut self.found {
            found.taken = false;
        }
    }

    pub fn len(&self) -> usize {
        self.found.len()
    }

    /// Every crossing with the change of `ln κ` by its kick, where `changes` has
    /// it, and an upper estimate otherwise.
    pub fn measured(&self, changes: &[Option<f64>], masses: &[f64], beta: f64) -> Vec<ForceKick> {
        (self.found.iter().enumerate())
            .map(|(at, Found { crossing, taken })| ForceKick {
                phi: crossing.phi,
                jump: crossing.jump.clone(),
                taken: *taken,
                change: (changes.get(at).copied().flatten())
                    .unwrap_or_else(|| most(crossing, masses, beta)),
            })
            .collect()
    }

    /// Where the slope of the energy along the orbit jumps, and by how much.
    pub fn steps_of_the_slope(
        &self,
        coeff: &[f64],
        k_count: usize,
        map: ChirpMap,
        d: usize,
    ) -> Vec<(f64, f64)> {
        (self.found.iter())
            .map(|Found { crossing, .. }| {
                let velocity = cosine_series(coeff, k_count, d, map, crossing.phi, 1);
                (crossing.phi, dot(&crossing.jump, &velocity))
            })
            .collect()
    }

    /// Times of all crossings.
    pub fn times(&self, map: ChirpMap, omega: f64) -> Result<Vec<f64>, SiError> {
        (self.found.iter())
            .map(|found| Ok(map.inverse(found.crossing.phi)?.theta / omega))
            .collect()
    }

    /// The kicks on the path of `coeff`, in the order of their times: those that
    /// are taken. The crossing `but` is there if it is not taken, and the other
    /// way round. `to_basis` weights a Cartesian vector with the square roots of
    /// the masses and projects it.
    pub fn on(
        &self,
        coeff: &[f64],
        k_count: usize,
        map: ChirpMap,
        omega: f64,
        masses: &[f64],
        but: Option<usize>,
        to_basis: impl Fn(&[f64]) -> Vec<f64>,
    ) -> Result<Vec<Kick>, SiError> {
        let d = masses.len();
        let mut kicks = Vec::new();
        for (at, found) in self.found.iter().enumerate() {
            if found.taken == (but == Some(at)) {
                continue;
            }
            let Crossing { at, jump, .. } = &found.crossing;
            let mut phi = found.crossing.phi;
            let origin = dot(jump, at);
            for _ in 0..PLACE_STEPS {
                let off = dot(jump, &cosine_series(coeff, k_count, d, map, phi, 0)) - origin;
                let slope = dot(jump, &cosine_series(coeff, k_count, d, map, phi, 1));
                let step = off / slope;
                if !step.is_finite() || !(phi - step > 0.0 && phi - step < PI) {
                    return Err(SiError::runtime(
                        "a path beside the orbit does not cross the jump of the force",
                    ));
                }
                phi -= step;
                if step.abs() <= 4.0 * f64::EPSILON * PI {
                    break;
                }
            }
            let place = map.inverse(phi)?;
            let speed = omega / place.g * dot(jump, &cosine_series(coeff, k_count, d, map, phi, 1));
            let light: Vec<f64> = jump.iter().zip(masses).map(|(g, m)| g / m).collect();
            kicks.push(Kick {
                tau: place.theta / omega,
                vector: to_basis(&light),
                weight: 1.0 / speed,
                beside: PLACE_ERROR * PI / k_count as f64 * place.g / omega,
            });
        }
        kicks.sort_by(|a, b| a.tau.total_cmp(&b.tau));
        Ok(kicks)
    }

    /// Add the kicks that are taken to the mass-weighted second variation
    /// `matrix` in `k_count` cosines. Each is passed twice in a period.
    pub fn add_to_variation(
        &self,
        matrix: &mut [f64],
        k_count: usize,
        map: ChirpMap,
        masses: &[f64],
    ) {
        let d = masses.len();
        let n = k_count * d;
        for found in self.found.iter().filter(|found| found.taken) {
            let Crossing {
                phi,
                jump,
                velocity,
                ..
            } = &found.crossing;
            let weight = 2.0 / dot(jump, velocity);
            let mut row = Vec::with_capacity(n);
            for k in 0..k_count {
                let basis = map.basis(k, *phi, 0);
                row.extend((jump.iter().zip(masses)).map(|(g, m)| basis * g / m.sqrt()));
            }
            for (i, left) in row.iter().enumerate() {
                for (j, right) in row.iter().enumerate() {
                    matrix[i * n + j] += weight * left * right;
                }
            }
        }
    }
}
