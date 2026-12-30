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
use crate::chirp::{potential_projection, AmplitudeMode, ChirpGrid, ChirpMap};
use crate::error::SiError;
use crate::force_jump::{crossings, widths_across, Calls, Crossing, Surface};
use crate::pes::Pes;
use crate::sector_det::Kick;
use crate::step_error::Orbit;
use std::cell::Cell;

/// Least distance from the crease, in widths of the fluctuations, that the
/// orbit reaches on both sides of a crossing with a kick.
const NEAREST_TURN: f64 = 1.0;
/// Points of the half period whose Hessians give the widths.
const HESSIANS: usize = 8;
/// Share of the tolerance of `ln κ` below which a kick is left out.
const SMALLEST_KICK: f64 = 0.05;
/// Share of the tolerance of `ln κ` up to which all the kicks together go into
/// the bar and not into the determinant. A kick divides its grid and moves the
/// place where its halves meet, which costs more there than it is worth.
const SMALL_KICKS: f64 = 0.5;
/// Points of the half period at which the distance to the crease is taken.
const DISTANCES: usize = 512;
/// Steps of the search for the crossing on a path beside the orbit.
const PLACE_STEPS: usize = 8;
/// Part of the half period within which an orbit that goes past a crease and back
/// only grazes it, see [`ForceKick::grazes`].
pub(crate) const GRAZE: f64 = 0.1;
/// Error of the place of a crossing, in units of `π / K`.
const PLACE_ERROR: f64 = 1.0e-3;

/// A crossing and whether the determinant takes its kick.
struct Found {
    crossing: Crossing,
    taken: Cell<bool>,
    /// [`ForceKick::reach`] and [`ForceKick::widths`].
    reach: f64,
    widths: [f64; 2],
    /// Its time, in units of the half period.
    time: f64,
}

/// Where the force jumps on the orbit by enough to matter for `tol` of `ln κ` and
/// by at least `least`, and the calls that it took to find out.
pub fn crossings_that_matter<P: Pes>(
    pes: &mut P,
    masses: &[f64],
    orbit: &Orbit,
    beta: f64,
    tol: f64,
    least: f64,
) -> (Result<Vec<Crossing>, SiError>, Calls) {
    // A fitted surface is smooth, and to ask it can cost calls of the true one.
    if pes.gradient_is_smooth() {
        return (Ok(Vec::new()), Calls::default());
    }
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
    crossings(pes, orbit, beta, masses, small, least)
}

/// Where the path of `coeff`, which is beside the orbit, meets the crease of
/// `crossing`. `None` where it does not.
fn place_on(crossing: &Crossing, coeff: &[f64], k_count: usize, map: ChirpMap) -> Option<f64> {
    let Crossing { phi, at, jump, .. } = crossing;
    let (mut phi, d) = (*phi, jump.len());
    let origin = dot(jump, at);
    for _ in 0..PLACE_STEPS {
        let off = dot(jump, &cosine_series(coeff, k_count, d, map, phi, 0)) - origin;
        let step = off / dot(jump, &cosine_series(coeff, k_count, d, map, phi, 1));
        if !step.is_finite() || !(phi - step > 0.0 && phi - step < PI) {
            return None;
        }
        phi -= step;
        if step.abs() <= 4.0 * f64::EPSILON * PI {
            break;
        }
    }
    Some(phi)
}

/// What the sum over the nodes of `grid` has too much of the potential part of
/// the residual, `2 ∫₀^π cos(kφ) ∇V dτ`, on the path of `coeff`.
///
/// The sum is exact to all orders where the force is smooth. At a jump it is
/// wrong by up to half a step of the grid times the jump, which moves the orbit
/// by as much as the cosines that the basis leaves out, and by an amount that
/// depends on where between two nodes the jump is. The sum of the jump alone and
/// its integral are both known.
pub(super) fn missed_by_the_nodes(
    crossings: &[Crossing],
    coeff: &[f64],
    k_count: usize,
    grid: &ChirpGrid,
) -> Result<Vec<f64>, SiError> {
    let mut missed = vec![0.0; coeff.len()];
    if grid.map.amplitude_mode() == AmplitudeMode::Envelope {
        return Ok(missed);
    }
    for crossing in crossings {
        let Some(place) = place_on(crossing, coeff, k_count, grid.map) else {
            continue;
        };
        let time = grid.beta / (2.0 * PI) * grid.map.inverse(place)?.g;
        let behind: Vec<f64> = (grid.phi.iter().zip(&grid.rate))
            .map(|(phi, rate)| if *phi > place { time * rate } else { 0.0 })
            .collect();
        let sums = potential_projection(&behind, k_count, 1, grid)?;
        for (k, (sum, row)) in (sums
            .iter()
            .zip(missed.chunks_exact_mut(crossing.jump.len())))
        .enumerate()
        {
            let integral = match k {
                0 => PI - place,
                _ => -(k as f64 * place).sin() / k as f64,
            };
            for (missed, jump) in row.iter_mut().zip(&crossing.jump) {
                *missed += jump * (sum - 2.0 * time * integral);
            }
        }
    }
    Ok(missed)
}

/// The crossings of one orbit.
#[derive(Default)]
pub(super) struct Kicks {
    found: Vec<Found>,
    /// Whether the determinant takes the path as one without crossings.
    ignored: bool,
    /// The other choice for `ignored`, where the determinant has one: whether it
    /// takes the kicks then.
    pub other: Option<bool>,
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

/// The next order in `ħ` of a kick as a share of its change of `ln κ`: this over
/// the action `B = ∮p dx` of the orbit in units of `ħ`, the median on 75
/// one-dimensional barriers whose orbit crossed a crease. There the exact quantum
/// rate, less the error of the barrier without the crease, was off the rate with
/// the kick by 1.0 to 22.7 over `B`, at most 1.54 times the kick.
const NEXT_ORDER: f64 = 6.0;
/// The same over the square of the smaller [`ForceKick::reach`]. Where the orbit
/// turns round close to the crease, the share stops falling with `B`: at a reach
/// of 1.2 to 1.4 it was 0.117, 0.117 and 0.107 for `B` of 61, 87 and 124. The
/// number puts the median of 15 barriers with a reach of 1 to 1.5 at the
/// expected size. For `B` of 120 the share was up to twice as large.
const NEXT_ORDER_OF_THE_TURN: f64 = 0.15;
/// The most that is expected of the share.
const MOST_NEXT_ORDER: f64 = 0.5;

/// Raise the sum of the changes by the kicks that are left out by `more`, each
/// by its share.
pub(super) fn raise(kicks: &mut [ForceKick], more: f64) {
    let sum: f64 = (kicks.iter().filter(|kick| !kick.taken))
        .map(|kick| kick.change)
        .sum();
    let factor = 1.0 + more / sum;
    if factor > 1.0 && factor.is_finite() {
        for kick in kicks.iter_mut().filter(|kick| !kick.taken) {
            kick.change *= factor;
        }
    }
}

impl super::ColdRate {
    /// Expected size of what the jumps of the force that `log_det` holds do to
    /// `ln κ` at the next order in `ħ`, which `log_kappa` leaves out and `bar`
    /// does not hold. `None` where it holds none, and for a rate from a
    /// checkpoint. One case can be four times larger.
    pub fn jump_next_order(&self) -> Option<f64> {
        let taken = || self.kicks.iter().flatten().filter(|kick| kick.taken);
        taken().next()?;
        let share = |kick: &ForceKick| {
            let turn = NEXT_ORDER_OF_THE_TURN / kick.reach.powi(2);
            (NEXT_ORDER / self.b_int)
                .max(turn)
                .clamp(0.0, MOST_NEXT_ORDER)
        };
        Some(taken().map(|kick| share(kick) * kick.change).sum())
    }

    /// Why the change by a kick that `log_det` leaves out is only estimated,
    /// where the determinant with it was refused.
    pub fn kicks_refusal(&self) -> Option<String> {
        (self.kicks.iter().flatten())
            .filter(|kick| !kick.taken)
            .find_map(|kick| kick.refused.clone())
    }
}

impl Kicks {
    /// Look for the crossings of the orbit. A smooth surface is asked nothing.
    /// `kicked` says whether the determinant takes them, also small or large ones.
    pub fn find<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        orbit: &Orbit,
        beta: f64,
        tol: f64,
        kicked: Option<bool>,
    ) -> Self {
        let masses = system.masses;
        let (crossings, mut calls) = crossings_that_matter(pes, masses, orbit, beta, tol, 0.0);
        // Without an answer the determinant takes no kick, and the search for the
        // error bar says why.
        let crossings = crossings.unwrap_or_default();
        if crossings.is_empty() {
            return Self {
                calls,
                ..Self::default()
            };
        }
        let all: f64 = (crossings.iter())
            .map(|crossing| most(crossing, masses, beta))
            .sum();
        // Where the path is furthest from the crease before and behind the
        // crossing, and how far.
        let furthest: Vec<[(f64, f64); 2]> = (crossings.iter())
            .map(|crossing| {
                let (_, normal) = across(&crossing.jump);
                let side = dot(&normal, &crossing.velocity).signum();
                let origin = dot(&normal, &crossing.at);
                let mut furthest = [(0.0, 0.0), (PI, 0.0)];
                for step in 0..=DISTANCES {
                    let phi = PI * step as f64 / DISTANCES as f64;
                    let past = side * (dot(&normal, &orbit.at_mapped(phi)) - origin);
                    let ahead = usize::from(phi > crossing.phi);
                    let past = if ahead == 1 { past } else { -past };
                    if past > furthest[ahead].1 {
                        furthest[ahead] = (phi, past);
                    }
                }
                furthest
            })
            .collect();
        let mut surface = Surface::new(pes);
        let widths = Self::widths(&mut surface, system, orbit, beta, &crossings, &furthest);
        calls.forces += surface.calls.forces;
        calls.products += surface.calls.products;
        let found = crossings
            .into_iter()
            .enumerate()
            .map(|(i, crossing)| {
                let time = (orbit.map.inverse(crossing.phi)).map_or(f64::NAN, |at| at.theta / PI);
                let mut found = Found {
                    crossing,
                    taken: Cell::new(false),
                    reach: 0.0,
                    widths: [0.0; 2],
                    time,
                };
                // A width of zero belongs to fluctuations without a bound.
                let known =
                    (widths.as_ref().ok()).filter(|widths| widths[i].iter().all(|w| *w > 0.0));
                if let Some(widths) = known {
                    let [before, behind, here] = widths[i];
                    let [first, second] = [0, 1].map(|end| furthest[i][end].1);
                    found.reach = (first / before).min(second / behind);
                    found.widths = [before.max(here), behind.max(here)];
                    found.taken.set(found.reach >= NEAREST_TURN);
                }
                found
            })
            .collect();
        let ignored = !kicked.unwrap_or(all > SMALL_KICKS * tol);
        let mut kicks = Self {
            found,
            ignored,
            other: None,
            calls,
        };
        kicks.other = kicks.any(true).then_some(ignored);
        if kicks.ignored {
            kicks.take_none();
        }
        kicks
    }

    /// Widths of the fluctuations across the crease of each crossing: at the two
    /// places of `furthest` and at the crossing.
    fn widths<P: Pes>(
        surface: &mut Surface<'_, P>,
        system: &ColdSystem<'_>,
        orbit: &Orbit,
        beta: f64,
        crossings: &[Crossing],
        furthest: &[[(f64, f64); 2]],
    ) -> Result<Vec<[f64; 3]>, SiError> {
        let masses = system.masses;
        let normals: Vec<Vec<f64>> = (crossings.iter())
            .map(|crossing| across(&crossing.jump).1)
            .collect();
        let normals: Vec<&[f64]> = normals.iter().map(Vec::as_slice).collect();
        let phis: Vec<f64> = (crossings.iter().zip(furthest))
            .flat_map(|(crossing, [before, behind])| [before.0, behind.0, crossing.phi])
            .collect();
        let hessians = surface.hessians_along(orbit, masses, HESSIANS)?;
        let saddle = surface.hessian(system.x_ts, masses)?;
        let widths = widths_across(system, beta, orbit, &hessians, &saddle, &normals, &phis)?;
        Ok((widths.iter().enumerate())
            .map(|(i, row)| [0, 1, 2].map(|at| row[3 * i + at]))
            .collect())
    }

    /// Whether some crossing has its kick, or lacks it.
    pub fn any(&self, taken: bool) -> bool {
        self.found.iter().any(|found| found.taken.get() == taken)
    }

    /// Leave every kick out.
    pub fn take_none(&self) {
        for found in &self.found {
            found.taken.set(false);
        }
    }

    /// Upper estimate of what all the kicks together do to `ln κ`.
    pub fn most(&self, masses: &[f64], beta: f64) -> f64 {
        (self.found.iter())
            .map(|found| most(&found.crossing, masses, beta))
            .sum()
    }

    pub fn len(&self) -> usize {
        self.found.len()
    }

    /// The crossings whose kicks are left out.
    pub fn left_out(&self) -> Vec<usize> {
        (self.found.iter().enumerate())
            .filter(|(_, found)| !found.taken.get())
            .map(|(at, _)| at)
            .collect()
    }

    /// The crossings of the pairs with which the orbit grazes a crease, the closest
    /// pair first.
    fn grazing(&self) -> Vec<usize> {
        let mut order = self.left_out();
        order.sort_by(|a, b| self.found[*a].time.total_cmp(&self.found[*b].time));
        let gap = |pair: &[usize; 2]| self.found[pair[1]].time - self.found[pair[0]].time;
        let mut pairs: Vec<[usize; 2]> = (order.windows(2))
            .map(|pair| [pair[0], pair[1]])
            .filter(|pair| {
                let [there, back] = pair.map(|at| across(&self.found[at].crossing.jump).1);
                gap(pair) < GRAZE && dot(&there, &back) < -0.9
            })
            .collect();
        pairs.sort_by(|a, b| gap(a).total_cmp(&gap(b)));
        let mut grazing = Vec::new();
        for pair in pairs {
            if !pair.iter().any(|at| grazing.contains(at)) {
                grazing.extend(pair);
            }
        }
        grazing
    }

    /// Every crossing with the change of `ln κ` by its kick, where `changes` has
    /// it, and an estimate otherwise. Those that are left out share the change
    /// `together` by all of them where that is larger than their sum.
    pub fn measured(
        &self,
        changes: &[Result<f64, SiError>],
        together: Option<Result<f64, SiError>>,
        masses: &[f64],
        beta: f64,
    ) -> Vec<ForceKick> {
        let grazing = self.grazing();
        let mut kicks: Vec<ForceKick> = (self.found.iter().enumerate())
            .map(|(at, found)| ForceKick {
                phi: found.crossing.phi,
                jump: found.crossing.jump.clone(),
                taken: found.taken.get(),
                change: match changes.get(at) {
                    Some(Ok(change)) => *change,
                    _ => most(&found.crossing, masses, beta),
                },
                refused: (changes.get(at))
                    .and_then(|change| change.as_ref().err())
                    .map(SiError::to_string),
                reach: found.reach,
                widths: found.widths,
                grazes: grazing.contains(&at),
            })
            .collect();
        let sum: f64 = (kicks.iter().filter(|kick| !kick.taken))
            .map(|kick| kick.change)
            .sum();
        match together {
            Some(Ok(together)) => raise(&mut kicks, together - sum),
            Some(Err(error)) => {
                for kick in kicks.iter_mut().filter(|kick| !kick.taken) {
                    kick.refused.get_or_insert_with(|| error.to_string());
                }
            }
            None => {}
        }
        kicks
    }

    /// Upper estimate of what the kicks that are left out do to `ln κ`, for an
    /// orbit that turns round right at the crease.
    pub fn most_of_those_left_out(&self, masses: &[f64], beta: f64) -> f64 {
        (self.found.iter().filter(|found| !found.taken.get()))
            .map(|found| {
                let (size, normal) = across(&found.crossing.jump);
                2.0 * first_order(size, free_square(masses, beta, &normal), 0.0, beta)
            })
            .sum()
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

    /// What the sum over the nodes of `grid` has too much of
    /// `∫₀^{β/2} cos(2πτ/β) ∇V · direction dτ`, as in [`missed_by_the_nodes`].
    pub fn missed_along(&self, direction: &[f64], grid: &ChirpGrid) -> Result<f64, SiError> {
        let mut missed = 0.0;
        if grid.map.amplitude_mode() == AmplitudeMode::Envelope {
            return Ok(missed);
        }
        let omega = 2.0 * PI / grid.beta;
        for Found { crossing, .. } in &self.found {
            let theta = grid.map.inverse(crossing.phi)?.theta;
            let sum: f64 = (0..grid.nodes())
                .filter(|t| grid.phi[*t] > crossing.phi)
                .map(|t| grid.weights[t] / grid.rate[t] * (omega * grid.tau[t]).cos())
                .sum();
            missed += dot(&crossing.jump, direction) * (sum + theta.sin() / omega);
        }
        Ok(missed)
    }

    /// Times of the crossings that the grid of the determinant has to see.
    pub fn times(&self, map: ChirpMap, omega: f64) -> Result<Vec<f64>, SiError> {
        (self.found.iter().filter(|_| !self.ignored))
            .map(|found| Ok(map.inverse(found.crossing.phi)?.theta / omega))
            .collect()
    }

    /// The kicks on the path of `coeff`, in the order of their times. Those that
    /// are not taken have no weight, and a crossing of `but` has one if it is not
    /// taken, and the other way round. The path has a kink at each of them, so
    /// the grid of the determinant is divided there in any case. `to_basis`
    /// weights a Cartesian vector with the square roots of the masses and
    /// projects it.
    pub fn on(
        &self,
        coeff: &[f64],
        k_count: usize,
        map: ChirpMap,
        omega: f64,
        masses: &[f64],
        but: &[usize],
        to_basis: impl Fn(&[f64]) -> Vec<f64>,
    ) -> Result<Vec<Kick>, SiError> {
        let d = masses.len();
        let mut kicks = Vec::new();
        if self.ignored {
            return Ok(kicks);
        }
        for (at, found) in self.found.iter().enumerate() {
            let counts = found.taken.get() != but.contains(&at);
            let jump = &found.crossing.jump;
            let Some(phi) = place_on(&found.crossing, coeff, k_count, map) else {
                if !counts {
                    continue;
                }
                return Err(SiError::runtime(
                    "a path beside the orbit does not cross the jump of the force",
                ));
            };
            let place = map.inverse(phi)?;
            let speed = omega / place.g * dot(jump, &cosine_series(coeff, k_count, d, map, phi, 1));
            let light: Vec<f64> = jump.iter().zip(masses).map(|(g, m)| g / m).collect();
            kicks.push(Kick {
                tau: place.theta / omega,
                vector: to_basis(&light),
                weight: if counts { 1.0 / speed } else { 0.0 },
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
        for found in self.found.iter().filter(|found| found.taken.get()) {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Two close creases at which the force falls change `ln κ` together by more
    /// than the sum of the two.
    #[test]
    fn kicks_that_are_left_out_count_together_where_that_is_more() {
        let found = |phi: f64, taken: bool| Found {
            crossing: Crossing {
                phi,
                at: vec![0.0],
                jump: vec![1.0e-3],
                velocity: vec![1.0],
            },
            taken: Cell::new(taken),
            reach: if taken { 2.0 } else { 0.5 },
            widths: [0.1; 2],
            time: phi / PI,
        };
        let kicks = Kicks {
            found: vec![found(0.1, false), found(1.0, true), found(0.2, false)],
            ..Kicks::default()
        };
        assert_eq!(kicks.left_out(), [0, 2]);
        let changes = [Ok(0.4), Ok(0.3), Ok(0.2)];
        for (together, sum) in [
            (Some(Ok(0.9)), 0.9),
            (Some(Ok(0.5)), 0.6),
            (Some(Err(SiError::runtime("no value"))), 0.6),
            (None, 0.6),
        ] {
            let refused = matches!(together, Some(Err(_)));
            let kicks = kicks.measured(&changes, together, &[1.0], 1.0);
            let named = [0, 1, 2].map(|at| kicks[at].refused.is_some());
            assert_eq!(named, [refused, false, refused]);
            assert_eq!(kicks[1].change, 0.3);
            let left_out = kicks[0].change + kicks[2].change;
            assert!((left_out - sum).abs() < 1.0e-15, "{left_out}");
        }
    }

    /// The orbit goes past a crease and back in five hundredths of its half period,
    /// and past it again soon after that. Only the closest two are one pair.
    #[test]
    fn a_grazed_crease_is_crossed_there_and_back_in_a_short_time() {
        let pairs = |crossings: &[(f64, f64, bool)]| {
            let found = (crossings.iter()).map(|(time, jump, taken)| Found {
                crossing: Crossing {
                    phi: PI * time,
                    at: vec![0.0],
                    jump: vec![*jump],
                    velocity: vec![1.0],
                },
                taken: Cell::new(*taken),
                reach: 0.1,
                widths: [0.1; 2],
                time: *time,
            });
            let kicks = Kicks {
                found: found.collect(),
                ..Kicks::default()
            };
            let kicks = kicks.measured(&[], None, &[1.0], 1.0);
            kicks.iter().map(|kick| kick.grazes).collect::<Vec<_>>()
        };
        let there = (0.50, 1.0e-3, false);
        let back = (0.55, -1.0e-3, false);
        let again = (0.62, 1.0e-3, false);
        assert_eq!(pairs(&[there, back]), [true, true]);
        assert_eq!(pairs(&[again, there, back]), [false, true, true]);
        assert_eq!(pairs(&[there, again]), [false, false]);
        assert_eq!(pairs(&[there, (0.61, -1.0e-3, false)]), [false, false]);
        assert_eq!(pairs(&[there, (0.55, -1.0e-3, true)]), [false, false]);
    }

    /// The force `x` with a jump at `x = 0.4` along `x = cos φ`. On a map that is
    /// not even the slope of the map at the jump is left, which is one order of
    /// the step smaller.
    #[test]
    fn a_jump_between_two_nodes_is_whole_in_the_residual() {
        let (beta, k_count, jump) = (700.0, 12, 0.3);
        let mut coeff = vec![0.0; k_count];
        coeff[1] = 1.0;
        for (map, left) in [
            (ChirpMap::plain(1.0).unwrap(), 1.0e-9),
            (ChirpMap::new(1.3, 0.6).unwrap(), 0.2),
        ] {
            let crossing = Crossing {
                phi: 1.2,
                at: vec![0.4],
                jump: vec![-jump],
                velocity: vec![-1.0],
            };
            let projected = |m: usize| {
                let grid = ChirpGrid::new(map, beta, m).unwrap();
                let force: Vec<f64> = (grid.phi.iter().map(|phi| phi.cos()))
                    .map(|x| x + if x > 0.4 { jump } else { 0.0 })
                    .collect();
                let sum = potential_projection(&force, k_count, 1, &grid).unwrap();
                let missed = missed_by_the_nodes(&[crossing.clone()], &coeff, k_count, &grid);
                (sum, missed.unwrap())
            };
            let (whole, rest) = projected(1 << 20);
            let whole: Vec<f64> = whole
                .iter()
                .zip(rest)
                .map(|(sum, rest)| sum - rest)
                .collect();
            for m in [36, 41, 48] {
                let (sum, missed) = projected(m);
                let largest = |off: Vec<f64>| off.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
                let before = largest(sum.iter().zip(&whole).map(|(a, b)| a - b).collect());
                let after = largest(
                    (sum.iter().zip(&whole).zip(&missed))
                        .map(|((a, b), missed)| a - b - missed)
                        .collect(),
                );
                assert!(
                    before > 0.1 && after < left * before,
                    "{m} {before} {after}"
                );
            }
        }
    }

    /// The same for the force along one direction.
    #[test]
    fn a_jump_between_two_nodes_is_whole_along_a_mode() {
        let (beta, jump) = (700.0, 0.3);
        for (map, left) in [
            (ChirpMap::plain(1.0).unwrap(), 1.0e-9),
            (ChirpMap::new(1.3, 0.6).unwrap(), 0.2),
        ] {
            let kicks = Kicks {
                found: vec![Found {
                    crossing: Crossing {
                        phi: 1.2,
                        at: vec![0.4, 0.0],
                        jump: vec![jump, 0.0],
                        velocity: vec![-1.0, 0.0],
                    },
                    taken: Cell::new(false),
                    reach: 0.0,
                    widths: [0.0; 2],
                    time: 0.5,
                }],
                ..Kicks::default()
            };
            let summed = |m: usize| {
                let grid = ChirpGrid::new(map, beta, m).unwrap();
                let sum: f64 = (0..grid.nodes())
                    .map(|t| {
                        let force = grid.phi[t].cos() + if grid.phi[t] > 1.2 { jump } else { 0.0 };
                        let angle = 2.0 * PI / beta * grid.tau[t];
                        force * grid.weights[t] / grid.rate[t] * angle.cos()
                    })
                    .sum();
                (sum, kicks.missed_along(&[1.0, 0.0], &grid).unwrap())
            };
            let (whole, rest) = summed(1 << 20);
            let whole = whole - rest;
            for m in [36, 41, 48] {
                let (sum, missed) = summed(m);
                let (before, after) = ((sum - whole).abs(), (sum - whole - missed).abs());
                assert!(
                    before > 0.02 && after < left * before,
                    "{m} {before} {after}"
                );
            }
        }
    }
}
