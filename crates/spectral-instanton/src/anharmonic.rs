//! First-order anharmonic correction of an instanton rate.
//!
//! The instanton rate keeps the fluctuations about the orbit harmonic. The
//! next order in `ħ` multiplies it by `1 + Γ`, where `Γ` is the difference of
//! one sum for the orbit and one for each reactant (Lawrence, Dušek and
//! Richardson, doi:10.1063/5.0155579; Dušek, Lawrence and Richardson,
//! doi:10.1063/5.0300435). With `S` the action of a closed path `y` in
//! mass-weighted coordinates and `G` the inverse of its Hessian outside the
//! zero modes,
//!
//! ```text
//! Γ[S] = −⅛ S⁗ G G + ⅛ (S‴G) G (S‴G) + 1⁄12 S‴ S‴ G G G
//!        − ½ p G (S‴G) + ½ [ p G p − Σ_ab x_ab G x_ba ].
//! ```
//!
//! The negative mode of the orbit stays in `G`. The second line is the
//! Jacobian of the zero modes. A path is written as a symmetry motion of
//! `ȳ + η` with `η` orthogonal to the generators `W_a` at `ȳ`, and the
//! Jacobian is `det ⟨W_a, L_b (ȳ + η)⟩`, with `L_b` the shift in imaginary
//! time or the rotation about axis `b`. Its first order in `η` is
//! `x_ab = Σ_c ⟨W, W⟩⁻¹_ac L_bᵀ W_c`, and `p = Σ_a x_aa`. A translation has a
//! constant Jacobian. The same sum about a resting reactant holds the quantum
//! correction of its rotation, `βB/3` for a stiff diatomic.
//!
//! A linear molecule has two rotations. Its own axis turns nothing, so the
//! Jacobian of the other two is the measure of the sphere.
//!
//! The paths are ring polymers that are even in imaginary time, and `Γ` is
//! extrapolated in `1/N²` over doubled beads. The beads lie on the orbit, at the times
//! that are closest to the stationary ring ([`crate::bead_times`]). The derivatives of
//! the surface are those of [`crate::path_derivatives`], so neither the number of beads
//! nor their times cost a call.
//!
//! Next to the crossover temperature the motion along the path is too soft for
//! this sum, and [`crate::orbit_energy`] integrates over the energy of the orbit
//! with it.

use rgsafemath_core::Neumaier;

use crate::bead_times::BeadTimes;
use crate::bend::{beside, combine, dot, gram, is_pair, orthonormal, softest, Pair, Ring};
use crate::cbe_ring::{Factor, Sector};
use crate::error::SiError;
use crate::path_derivatives::{blend, cosine_weights, PathDerivatives, FROM_HESSIANS, LONGER, REDRAWN};
use crate::pes::Pes;
use crate::rotation::Turn;
use crate::spectral::{self, ExternalMotion};
use crate::step_error::Orbit;
use crate::{linalg, ColdSystem};
use std::f64::consts::SQRT_2;

/// The largest error of the difference step, in units of [`PathSettings::settled`],
/// that ends the search for enough times. A larger one can itself come from too few.
const MOST_OF_STEP: f64 = 5.0;
/// Largest change of an angle `2πτ/β` of a bead that ends the search for the times of
/// the beads, and the rounds that it may take.
const STILL: f64 = 1e-7;
const ROUNDS: usize = 12;
/// Step in `ln T` of [`coupling_with_temperature`]. The diagrams of a cold orbit can be a
/// hundred times their sum. The orbit is moved along a straight line, and with a step of
/// 0.03 what that leaves out is larger than the change that is asked for.
const HOTTER: f64 = 1e-3;
/// The change of `ln T` to both sides where the noise of the forces would be more than
/// [`MOST_OF_NOISE`] of the change with [`HOTTER`].
const FAR_HOTTER: f64 = 0.03;
const MOST_OF_NOISE: f64 = 0.1;
/// Times of the path that a coupling takes at least where noise limits it. More of them
/// average the noise.
const TIMES_IN_NOISE: usize = 64;
/// Orders at which the cosines of the Hessians can have faded out in noise.
const KEPT: [usize; 13] = [4, 6, 8, 11, 16, 23, 32, 45, 64, 91, 128, 181, 256];
const TOO_FEW_TIMES: &str =
    "the derivatives along the path need more times than the anharmonic correction takes";
/// Displacement in bohr for the third derivative of a held angle.
const ANGLE_STEP: f64 = 1e-3;
/// Draws of the noise of the products, and how many times their typical effect the
/// bar takes. With so few, one normal error in 250 is larger.
pub(crate) const NOISE_DRAWS: usize = 8;
const NOISE_ROOM: f64 = 4.0;

/// The bar for what each draw of the noise changes a value by.
pub(crate) fn noise_bar(changes: &[f64; NOISE_DRAWS]) -> f64 {
    let squares: f64 = changes.iter().map(|change| change * change).sum();
    NOISE_ROOM * (squares / NOISE_DRAWS as f64).sqrt()
}

/// A motion of the whole system, `y ↦ y + ε (shift + turn y)` for every bead in
/// mass-weighted coordinates.
#[derive(Clone, Debug)]
pub(crate) struct Generator {
    pub(crate) shift: Vec<f64>,
    /// Row-major `d × d`, antisymmetric.
    pub(crate) turn: Option<Vec<f64>>,
}

impl Generator {
    pub(crate) fn translation(shift: Vec<f64>) -> Self {
        Self { shift, turn: None }
    }

    pub(crate) fn at(&self, y: &[f64]) -> Vec<f64> {
        let mut out = self.shift.clone();
        if let Some(turned) = self.turned(y, 1.0) {
            out.iter_mut().zip(turned).for_each(|(a, b)| *a += b);
        }
        out
    }

    /// `sign · turn · v`.
    fn turned(&self, v: &[f64], sign: f64) -> Option<Vec<f64>> {
        let d = v.len();
        self.turn.as_ref().map(|turn| {
            turn.chunks_exact(d)
                .map(|row| sign * dot(row, v))
                .collect::<Vec<f64>>()
        })
    }
}

/// The motions of a free system with three coordinates for each atom.
pub(crate) fn generators(
    x: &[f64],
    masses: &[f64],
    motion: ExternalMotion,
) -> Result<Vec<Generator>, SiError> {
    let d = masses.len();
    if motion == ExternalMotion::None {
        return Ok(Vec::new());
    }
    let root: Vec<f64> = masses.iter().map(|m| m.sqrt()).collect();
    let mut out: Vec<Generator> = (0..3)
        .map(|axis| {
            Generator::translation(
                (0..d)
                    .map(|i| if i % 3 == axis { root[i] } else { 0.0 })
                    .collect(),
            )
        })
        .collect();
    let rotations = match motion {
        ExternalMotion::Molecule { .. } if d == 3 => 0,
        ExternalMotion::Molecule { linear: true } => 2,
        ExternalMotion::Molecule { linear: false } => 3,
        _ => 0,
    };
    if rotations == 0 {
        return Ok(out);
    }
    let total: f64 = masses.iter().step_by(3).sum();
    let mut centre = vec![0.0; d];
    for axis in 0..3 {
        let along = (axis..d).step_by(3).map(|i| masses[i] * x[i]).sum::<f64>() / total;
        for i in (axis..d).step_by(3) {
            centre[i] = root[i] * along;
        }
    }
    for axis in spectral::rotation_axes(x, masses, rotations)? {
        let mut turn = vec![0.0; d * d];
        for atom in 0..d / 3 {
            for i in 0..3 {
                let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                // Component `i` of `n × r` is `n_j r_k − n_k r_j`.
                turn[(3 * atom + i) * d + 3 * atom + k] = axis[j];
                turn[(3 * atom + i) * d + 3 * atom + j] = -axis[k];
            }
        }
        let mut generator = Generator {
            shift: vec![0.0; d],
            turn: Some(turn),
        };
        generator.shift = generator.at(&centre).iter().map(|v| -v).collect();
        out.push(generator);
    }
    Ok(out)
}

/// What `Γ` is made of, in the order of the formula above.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Diagrams {
    pub quartic: f64,
    pub tadpoles: f64,
    pub sunset: f64,
    pub jacobian: f64,
}

impl Diagrams {
    pub(crate) fn total(&self) -> f64 {
        let mut sum = Neumaier::new();
        for part in [self.quartic, self.tadpoles, self.sunset, self.jacobian] {
            sum.add(part);
        }
        sum.total()
    }

    /// The changes of the four parts from `other`, added by their size.
    fn moved_from(&self, other: &Self) -> f64 {
        (self.quartic - other.quartic).abs()
            + (self.tadpoles - other.tadpoles).abs()
            + (self.sunset - other.sunset).abs()
            + (self.jacobian - other.jacobian).abs()
    }
}

/// `Γ` of one closed path.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PathSum {
    pub gamma: f64,
    /// Change of the extrapolated value at the last doubling of the beads, and of
    /// the sum at the last doubling of the times at which the surface is
    /// differentiated.
    pub beads_bar: f64,
    /// Change of `gamma` when the shorter difference step is taken alone, or when the
    /// change of the Hessians gives the third derivatives along the path, whichever is
    /// larger. Both steps can be too long for the surface and still agree. Zero for a
    /// surface that gives its third and fourth derivatives itself.
    pub step: f64,
    /// Changes of `gamma` with twice and with four times both difference steps, for a
    /// point at rest on a surface that gives products only. Where the fourth derivatives
    /// do not exist, `gamma` grows without limit as the step gets shorter.
    pub longer: Option<[f64; 2]>,
    /// See [`PathDerivatives::width`].
    pub width: Option<f64>,
    /// Change of `gamma` by each draw of the noise of the products, through the
    /// third and fourth derivatives. Zero for a surface that gives those itself.
    pub noise: [f64; NOISE_DRAWS],
    /// Error of a coupling by the noise of the Hessians. It is in `beads_bar`.
    pub of_noise: f64,
    /// Whether a coupling has its error from noise or from too few times, so that more
    /// calls do not help.
    pub limited: bool,
    pub beads: usize,
    pub diagrams: Diagrams,
    /// The part of `Γ` with the largest size that comes from the propagators
    /// of one soft mode, or of one degenerate pair, of an orbit. Two such
    /// parts can cancel in `Γ` where the expansion holds for neither. The
    /// change of the orbit with its energy is held and not one of them.
    pub largest_mode: f64,
    /// See [`Loop::push`]. `None` for a point at rest and for a held turn.
    pub push: Option<f64>,
    /// The same at a fixed energy of the orbit.
    pub push_at_energy: Option<f64>,
    /// The part of `gamma` that is the change of the frequency over the barrier.
    pub flux: f64,
    pub hvps: u64,
    pub forces: u64,
}

/// Stops the doubling of the beads.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PathSettings {
    /// Largest `β_N ω` of the stiffest vibration on the first ring.
    pub stiffest_step: f64,
    /// Smallest number of distinct beads.
    pub minimum_beads: usize,
    /// Largest number of distinct beads times coordinates.
    pub largest: usize,
    /// Accepted change of the extrapolated value at a doubling.
    pub settled: f64,
    /// Accepted change at the finest ring, for a sum of which only the size counts.
    /// The value is then taken with that error, and an orbit whose first ring has a
    /// wrong number of negative modes gets more beads. `None` refuses both.
    pub at_finest: Option<f64>,
}

impl PathSum {
    /// `gamma` with the difference steps times `2^estimate`, where it has them.
    pub(crate) fn with_steps(&self, estimate: usize) -> f64 {
        let change = estimate.checked_sub(1).zip(self.longer);
        self.gamma + change.map_or(0.0, |(at, longer)| longer[at])
    }

    /// `step`, where it is the one of [`Self::with_steps`].
    pub(crate) fn step_of(&self, estimate: usize) -> f64 {
        if estimate > 0 && self.longer.is_some() {
            0.0
        } else {
            self.step
        }
    }
}

impl PathSettings {
    pub(crate) const USUAL: Self = Self {
        stiffest_step: 0.9,
        minimum_beads: 16,
        largest: 4700,
        settled: 2e-3,
        at_finest: None,
    };
}

impl Default for PathSettings {
    fn default() -> Self {
        Self::USUAL
    }
}

/// The direction of an orbit that another integral treats beyond the harmonic
/// order. No propagator of it is left in `Γ`.
#[derive(Clone, Copy)]
pub(crate) enum Held<'a> {
    Nothing,
    /// The pair of modes that [`crate::bend`] integrated over.
    Bend(&'a Pair),
    /// The angle of [`crate::rotation`], averaged over the beads. It is not
    /// linear in the coordinates, and its second and third derivatives enter
    /// `Γ` as vertices with the multiplier that fixes it.
    Turn(&'a Turn),
}

/// The closed path about which the action is expanded.
pub(crate) enum Path<'a> {
    /// A point at rest, which has no phase in imaginary time.
    Rest(&'a [f64]),
    /// The barrier top at rest, with its number of negative modes. `Γ` is that
    /// of the flux over it, `½ω/sin(½βω)` at the lowest order. The sum over the
    /// ring is that of `1/sin(½βω)`, and the frequency `ω` changes as well.
    Saddle(&'a [f64], usize),
    Orbit {
        orbit: &'a Orbit,
        held: Held<'a>,
    },
}

/// `Γ` of `path`, with the beads doubled until it settles.
pub(crate) fn path_sum<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    stiffest: f64,
    motions: &[Generator],
    path: &Path<'_>,
    settings: &PathSettings,
) -> Result<PathSum, SiError> {
    let root = system.masses.iter().map(|m| m.sqrt()).collect();
    let mut along = match path {
        Path::Rest(x) | Path::Saddle(x, _) => PathDerivatives::at_rest(x, root, motions),
        Path::Orbit { orbit, .. } => PathDerivatives::along(orbit, root, motions),
    };
    path_sum_with(
        pes, system, beta, stiffest, motions, path, settings, &mut along,
    )
}

/// The part of `Γ` of an orbit by the motion along it: of the third and fourth
/// derivatives it has only those with a leg along the path. What the vibrations
/// across the path have by themselves is not in it, and reactants have much the same
/// of that. It has no `largest_mode` and no `push`, and takes no more than Hessians
/// on the path. They stay in the second value, for [`coupling_with_temperature`].
pub(crate) fn coupling_sum<'m, P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    stiffest: f64,
    motions: &'m [Generator],
    orbit: &'m Orbit,
    settings: &PathSettings,
) -> Result<(PathSum, PathDerivatives<'m>), SiError> {
    let root = system.masses.iter().map(|m| m.sqrt()).collect();
    let mut along = PathDerivatives::along(orbit, root, motions).coupling_only();
    let path = Path::Orbit {
        orbit,
        held: Held::Nothing,
    };
    let sum = path_sum_with(
        pes, system, beta, stiffest, motions, &path, settings, &mut along,
    )?;
    Ok((sum, along))
}

/// `dΓ/d ln T` of [`coupling_sum`], from a temperature that is higher by [`HOTTER`]. Both
/// values are taken on its last ring with the same number of times, so most of their
/// errors cancel. The second value is the error by noise, and where that or too few times
/// limit the sum, by the cosines that it leaves out.
///
/// At a fixed `2πτ/β` the orbit obeys `(2π/β)² y'' = ∇V`, so `H ∂y/∂ln β = −2 ÿ`. The
/// orbit at the other temperature needs no solve of its own, only its Hessians.
#[allow(clippy::too_many_arguments)]
pub(crate) fn coupling_with_temperature<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    motions: &[Generator],
    orbit: &Orbit,
    sum: &PathSum,
    along: &mut PathDerivatives<'_>,
) -> Result<(f64, f64), SiError> {
    let n = sum.beads / 2;
    let path = Path::Orbit {
        orbit,
        held: Held::Nothing,
    };
    let ring = Loop::new(&mut *pes, system, beta, n, motions, &path, along)?;
    let (own, times) = (along.kept(), along.times());
    let near = SQRT_2 * sum.of_noise / HOTTER;
    let (shifts, error) = if near <= MOST_OF_NOISE {
        ([HOTTER, 0.0], near)
    } else {
        (
            [FAR_HOTTER, -FAR_HOTTER],
            sum.of_noise / (SQRT_2 * FAR_HOTTER),
        )
    };
    let moved = [
        ring.when_hotter(orbit, shifts[0])?,
        ring.when_hotter(orbit, shifts[1])?,
    ];
    let mut others = Vec::new();
    for (orbit, shift) in moved.iter().zip(shifts) {
        if shift != 0.0 {
            let root = system.masses.iter().map(|m| m.sqrt()).collect();
            let along_it = PathDerivatives::along(orbit, root, motions)
                .coupling_only()
                .with_the_steps_of(along);
            others.push((orbit, shift, along_it));
        }
    }
    let mut change = |order: Option<usize>| {
        let mut value = |orbit: &Orbit, shift: f64, along: &mut PathDerivatives<'_>| {
            if let Some(order) = order {
                along.keep(order);
            }
            let path = Path::Orbit {
                orbit,
                held: Held::Nothing,
            };
            let beta = beta * (-shift).exp();
            let mut ring = Loop::new(&mut *pes, system, beta, n, motions, &path, along)?;
            Ok::<f64, SiError>(ring.sum(along)?.0.total())
        };
        let mut difference = 0.0;
        if others.len() == 1 {
            difference -= value(orbit, 0.0, along)?;
        }
        for (orbit, shift, along) in &mut others {
            difference += shift.signum() * value(orbit, *shift, along)?;
        }
        Ok::<f64, SiError>(difference / (shifts[0] - shifts[1]))
    };
    let found = change(None)?;
    if !sum.limited {
        return Ok((found, error));
    }
    // What the kept cosines leave out changes with temperature too. As for the sum itself,
    // the closer of the neighbouring orders measures it.
    let below = KEPT.into_iter().rev().find(|order| *order < own);
    let above = KEPT
        .into_iter()
        .find(|order| *order > own && *order <= times);
    let mut left_out = f64::INFINITY;
    for order in [below, above].into_iter().flatten() {
        match change(Some(order)) {
            Ok(other) => left_out = left_out.min((other - found).abs()),
            Err(SiError::Index { .. }) => {}
            Err(error) => return Err(error),
        }
    }
    Ok((found, error + left_out))
}

/// [`path_sum`] with the derivatives in `along`, which takes those that are
/// missing. At rest they are the same at every temperature.
#[allow(clippy::too_many_arguments)]
pub(crate) fn path_sum_with<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    stiffest: f64,
    motions: &[Generator],
    path: &Path<'_>,
    settings: &PathSettings,
    along: &mut PathDerivatives<'_>,
) -> Result<PathSum, SiError> {
    let d = system.masses.len();
    let mut n = settings.minimum_beads;
    while beta * stiffest / (2 * n) as f64 > settings.stiffest_step {
        n *= 2;
    }
    let mut last: Option<(Diagrams, f64, bool)> = None;
    let mut previous: Option<f64> = None;
    // `out.beads_bar` where two extrapolated values are there to compare.
    let mut compared: Option<f64> = None;
    let (mut of_times, mut of_beads) = (0.0, 0.0);
    let mut out = PathSum::default();
    let mut step_of_flux = 0.0;
    let mut longer_of_flux = [0.0; 2];
    let mut last_longer: Option<[f64; 2]> = None;
    // Change of the sum with the derivatives along the path from the Hessians.
    let mut along_the_path = 0.0_f64;
    let extrapolated = |a: f64, b: f64| b + (b - a) / 3.0;
    let saddle = matches!(path, Path::Saddle(..));
    loop {
        if n * d > settings.largest {
            if out.limited && out.of_noise <= settings.settled && compared.is_some() {
                let of_times =
                    error_of_times(pes, system, beta, n / 4, motions, path, along, out.of_noise)?;
                out.beads_bar = of_beads + of_times;
                compared = Some(out.beads_bar);
            }
            let rough = settings.at_finest.zip(compared);
            if rough.is_some_and(|(most, change)| change <= most) {
                return Ok(out);
            }
            return Err(SiError::coarse(match compared {
                None => format!("the anharmonic correction needs more than {} beads", n / 2),
                _ => format!(
                    "the anharmonic correction still changes by {:.1e} at {n} beads",
                    out.beads_bar
                ),
            }));
        }
        let (mut ring, (now, coarse, tensors)) = if last.is_none() && along.has_coupling_only() {
            let errors = (&mut of_times, &mut out.of_noise, &mut out.limited);
            resolved_coupling(
                pes,
                system,
                beta,
                &mut n,
                motions,
                path,
                along,
                settings,
                &mut out.hvps,
                errors,
            )?
        } else if last.is_none() {
            resolved(
                pes,
                system,
                beta,
                &mut n,
                motions,
                path,
                along,
                settings,
                &mut out.hvps,
                &mut of_times,
            )?
        } else {
            let mut ring = Loop::new(pes, system, beta, n, motions, path, along)?;
            let sums = ring.sum(along)?;
            (ring, sums)
        };
        // These have to belong to the beads of the result. Only a ring whose beads are
        // placed in another way than those before it takes them again.
        if last.is_none_or(|(.., at_rest)| at_rest != ring.at_rest) {
            if saddle {
                let modes = ring.modes_at_rest(along)?;
                out.flux = ring.frequency_shift(beta, along, &modes, 0)?;
                if along.has_shorter() {
                    step_of_flux = ring.frequency_shift(beta, along, &modes, 1)? - out.flux;
                }
                if along.has_longer() {
                    for (change, which) in longer_of_flux.iter_mut().zip(LONGER) {
                        *change = ring.frequency_shift(beta, along, &modes, which)? - out.flux;
                    }
                }
                out.noise = ring.noise(along, now.total() + out.flux, |along| {
                    ring.frequency_shift(beta, along, &modes, REDRAWN)
                })?;
            } else if !along.has_coupling_only() {
                // Every ring takes the same derivatives, so their noise is not in
                // the change with the beads.
                out.noise = ring.noise(along, now.total(), |_| Ok(0.0))?;
                if along.has_shorter() {
                    along_the_path = ring.with_hessians_along(along)? - now.total();
                }
                out.largest_mode = ring.largest_mode(along, &tensors, now.total())?;
                (out.push, out.push_at_energy) = ring.push(&tensors)?.unzip();
            }
        }
        let longer = (along.has_longer())
            .then(|| ring.with_longer_steps(along))
            .transpose()?;
        out.hvps += ring.ring.hvps;
        out.forces += ring.ring.forces;
        out.beads = 2 * n;
        out.width = along.width();
        // Rings with beads at equal times and at others have no common limit law.
        previous = previous.filter(|_| last.is_some_and(|(.., at_rest)| at_rest == ring.at_rest));
        if let Some((before, whole, _)) = last.filter(|(.., at_rest)| *at_rest == ring.at_rest) {
            out.diagrams = Diagrams {
                quartic: extrapolated(before.quartic, now.quartic),
                tadpoles: extrapolated(before.tadpoles, now.tadpoles),
                sunset: extrapolated(before.sunset, now.sunset),
                jacobian: extrapolated(before.jacobian, now.jacobian),
            };
            out.step = coarse.map_or(0.0, |coarse| coarse - now.total() + step_of_flux);
            if along_the_path.abs() > out.step.abs() {
                out.step = along_the_path;
            }
            let value = extrapolated(whole, now.total());
            out.gamma = value + out.flux;
            out.longer = last_longer.zip(longer).map(|(before, now)| {
                std::array::from_fn(|at| {
                    extrapolated(before[at], now[at]) - value + longer_of_flux[at]
                })
            });
            if let Some(previous) = previous {
                let change = (value - previous).abs();
                of_beads = change;
                out.beads_bar = change + of_times;
                compared = Some(out.beads_bar);
                if change <= settings.settled {
                    if out.limited && out.of_noise <= settings.settled {
                        let of_times = error_of_times(
                            pes,
                            system,
                            beta,
                            n / 2,
                            motions,
                            path,
                            along,
                            out.of_noise,
                        )?;
                        out.beads_bar = change + of_times;
                    }
                    return Ok(out);
                }
            }
            previous = Some(value);
        }
        last = Some((now, now.total(), ring.at_rest));
        last_longer = longer;
        n *= 2;
    }
}

/// The distinct beads of the ring at rest along `path`, and the products for them.
pub(crate) fn placed_beads<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    n: usize,
    motions: &[Generator],
    path: &Path<'_>,
    along: &mut PathDerivatives<'_>,
) -> Result<(Vec<f64>, u64), SiError> {
    let ring = Loop::new(pes, system, beta, n, motions, path, along)?;
    Ok((ring.placed.y, ring.ring.hvps))
}

/// The diagrams, `Γ` with the shorter difference step alone, and the derivatives.
type Sums = (Diagrams, Option<f64>, Vec<Tensors>);

/// The first ring with enough times of the path in `along`: the last doubling of
/// them changes `Γ` by no more than the beads may. That change goes to `of_times`.
/// It is more than what is left where the surface is smooth, and shows the noise
/// where it is not. More times do not help where the difference step leaves more
/// than that, up to [`MOST_OF_STEP`]. The times hold for the finer rings too.
#[allow(clippy::too_many_arguments)]
fn resolved<'m, 'p, P: Pes>(
    pes: &'p mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    beads: &mut usize,
    motions: &'m [Generator],
    path: &'m Path<'_>,
    along: &mut PathDerivatives<'_>,
    settings: &PathSettings,
    hvps: &mut u64,
    of_times: &mut f64,
) -> Result<(Loop<'m, 'p, P>, Sums), SiError> {
    let mut last: Option<Diagrams> = None;
    let finer = settings.at_finest.is_some() && matches!(path, Path::Orbit { .. });
    loop {
        let n = *beads;
        let mut ring = Loop::new(&mut *pes, system, beta, n, motions, path, along)?;
        let sums = ring.sum(along);
        *hvps += ring.ring.hvps;
        // An error needs three rings, this one and the next two.
        let room = 8 * n * system.masses.len() <= settings.largest;
        if finer && room && matches!(sums, Err(SiError::Index { .. })) {
            *beads *= 2;
            last = None;
            continue;
        }
        let settled = match sums {
            Ok((ref now, shorter, _)) => {
                let before = last.replace(*now);
                let of_step = shorter.map_or(0.0, |shorter| (now.total() - shorter).abs());
                let enough = of_step.min(MOST_OF_STEP * settings.settled);
                let settled;
                (settled, *of_times) = unchanged(before, now, settings.settled.max(enough), None);
                settled
            }
            // Too few times can give the path a wrong number of negative modes.
            Err(SiError::Index { .. }) => false,
            Err(error) => return Err(error),
        };
        if settled || !along.refine() {
            let sums = sums?;
            if !settled && matches!(path, Path::Orbit { .. }) {
                return Err(SiError::coarse(TOO_FEW_TIMES));
            }
            let ring = Loop::new(pes, system, beta, n, motions, path, along)?;
            return Ok((ring, sums));
        }
    }
}

/// [`resolved`] for a coupling. Noise of the Hessians grows by about the fourth power of the
/// number of times. Where it is larger than the change with them, more times only average it,
/// and the order at which the cosines fade out is that with the smallest error.
///
/// On the coarsest grids the sum can change little by chance while its parts still change a
/// lot, so all of them have to settle.
///
/// Where the third derivatives of the surface jump, twice the times can change the sum by
/// little while it is wrong, see [`PathDerivatives::keep`]. So it has to be the same with
/// cosines that fade out, and those count where it is not. On the finest grid the change is
/// the error. `errors` are all of it and the part of the noise.
#[allow(clippy::too_many_arguments)]
fn resolved_coupling<'m, 'p, P: Pes>(
    pes: &'p mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    beads: &mut usize,
    motions: &'m [Generator],
    path: &'m Path<'_>,
    along: &mut PathDerivatives<'_>,
    settings: &PathSettings,
    hvps: &mut u64,
    errors: (&mut f64, &mut f64, &mut bool),
) -> Result<(Loop<'m, 'p, P>, Sums), SiError> {
    let (of_times, of_noise, no_better) = errors;
    let mut last: Option<Diagrams> = None;
    loop {
        let n = *beads;
        let mut ring = Loop::new(&mut *pes, system, beta, n, motions, path, along)?;
        let sums = ring.sum(along);
        *hvps += ring.ring.hvps;
        // An error needs three rings, this one and the next two.
        let room = 8 * n * system.masses.len() <= settings.largest;
        if settings.at_finest.is_some() && room && matches!(sums, Err(SiError::Index { .. })) {
            *beads *= 2;
            last = None;
            continue;
        }
        let finest = !along.can_refine();
        let now = match sums {
            Ok((now, ..)) => Some(now),
            // Too few times can give the path a wrong number of negative modes.
            Err(SiError::Index { .. }) if !finest => None,
            Err(error) => return Err(error),
        };
        let compared = now.zip(last);
        last = now;
        if let Some((now, earlier)) = compared {
            let (settled, change) = unchanged(Some(earlier), &now, settings.settled, Some(finest));
            let noise = of_draws(pes, system, beta, n, motions, path, along, settings)?;
            // With few times the step of the products can pass as noise, so only the last
            // grid says it.
            let noisy = noise > settings.settled && (settled || finest || noise > change);
            let mut found = None;
            if noisy && along.times() >= TIMES_IN_NOISE {
                *no_better = true;
                found = Some(keep_the_best(
                    pes, system, beta, n, motions, path, along, settings,
                )?);
            } else if !noisy && (settled || finest) {
                let times = along.times();
                let coarser = faded_sum(pes, system, beta, n, motions, path, along, times / 2)?;
                let faded = faded_sum(pes, system, beta, n, motions, path, along, times)?;
                let jump = faded.map_or(f64::INFINITY, |faded| faded.moved_from(&now));
                if settled && jump <= settings.settled {
                    along.keep_all();
                    found = Some((change.max(jump) + noise, noise));
                } else if let Some(faded) = faded {
                    let (settled, change) =
                        unchanged(coarser, &faded, settings.settled, Some(finest));
                    if coarser.is_some() && settled || finest {
                        *no_better = !settled;
                        found = Some((change + noise, noise));
                    }
                }
            }
            if let Some(found) = found {
                (*of_times, *of_noise) = found;
                let mut ring = Loop::new(pes, system, beta, n, motions, path, along)?;
                let sums = ring.sum(along)?;
                return Ok((ring, sums));
            }
            along.keep_all();
        }
        if !along.refine() {
            return Err(SiError::coarse(TOO_FEW_TIMES));
        }
    }
}

/// A coupling with cosines that have faded out at `order`. `None` where the path then has
/// another number of negative modes.
#[allow(clippy::too_many_arguments)]
fn faded_sum<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    n: usize,
    motions: &[Generator],
    path: &Path<'_>,
    along: &mut PathDerivatives<'_>,
    order: usize,
) -> Result<Option<Diagrams>, SiError> {
    along.keep(order);
    let sum =
        Loop::new(pes, system, beta, n, motions, path, along).and_then(|mut ring| ring.sum(along));
    match sum {
        Ok((sum, ..)) => Ok(Some(sum)),
        Err(SiError::Index { .. }) => Ok(None),
        Err(error) => Err(error),
    }
}

/// Error by the times of a coupling that has too few of them, on a ring of `n` beads:
/// what fewer cosines change it by, and `of_noise` on top. The first ring can be too coarse for
/// that. Two orders are compared, as one change can be small by chance.
#[allow(clippy::too_many_arguments)]
fn error_of_times<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    n: usize,
    motions: &[Generator],
    path: &Path<'_>,
    along: &mut PathDerivatives<'_>,
    of_noise: f64,
) -> Result<f64, SiError> {
    let kept = along.kept();
    let mut values = [None; 3];
    // The last one leaves the cosines as they were.
    for (value, order) in values.iter_mut().zip([kept / 2, 3 * kept / 4, kept]) {
        let sum = faded_sum(pes, system, beta, n, motions, path, along, order)?;
        *value = sum.map(|sum| sum.total());
    }
    let [half, most, all] = values;
    let change = |fewer: Option<f64>| Some((fewer? - all?).abs());
    match change(half)
        .into_iter()
        .chain(change(most))
        .reduce(f64::max)
    {
        Some(error) if error.is_finite() => Ok(error + of_noise),
        _ => Err(SiError::coarse(TOO_FEW_TIMES)),
    }
}

/// What the noise of the Hessians changes a coupling by. Two draws are enough where that is
/// little. Without a limit where one of them gives the path another number of negative modes.
#[allow(clippy::too_many_arguments)]
fn of_draws<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    n: usize,
    motions: &[Generator],
    path: &Path<'_>,
    along: &mut PathDerivatives<'_>,
    settings: &PathSettings,
) -> Result<f64, SiError> {
    if along.error_of_hessians() == 0.0 {
        return Ok(0.0);
    }
    let mut sum = |along: &mut PathDerivatives<'_>| {
        let found = Loop::new(&mut *pes, system, beta, n, motions, path, along)
            .and_then(|mut ring| ring.sum(along));
        match found {
            Ok((sum, ..)) => Ok(sum.total()),
            Err(SiError::Index { .. }) => Ok(f64::INFINITY),
            Err(error) => Err(error),
        }
    };
    let own = sum(along)?;
    let (mut squares, mut draws) = (0.0, 0);
    while draws < NOISE_DRAWS {
        along.redraw_hessians(draws as u64);
        squares += (sum(along)? - own).powi(2);
        draws += 1;
        let little = NOISE_ROOM * (squares / draws as f64).sqrt() < 0.1 * settings.settled;
        if draws == 2 && little || squares == f64::INFINITY {
            break;
        }
    }
    along.as_measured();
    let noise = NOISE_ROOM * (squares / draws as f64).sqrt();
    Ok(if noise.is_nan() { f64::INFINITY } else { noise })
}

/// Let the cosines of the Hessians fade out at the order with which the noise and the change from
/// the order before are smallest together. Returns that and the noise.
#[allow(clippy::too_many_arguments)]
fn keep_the_best<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    n: usize,
    motions: &[Generator],
    path: &Path<'_>,
    along: &mut PathDerivatives<'_>,
    settings: &PathSettings,
) -> Result<(f64, f64), SiError> {
    let mut last: Option<Diagrams> = None;
    // Order, change from the order before and noise.
    let mut found: Vec<(usize, f64, f64)> = Vec::new();
    let mut best = (0, f64::INFINITY, 0.0);
    let times = along.times();
    for order in KEPT.into_iter().filter(|order| *order <= times) {
        let sum = faded_sum(pes, system, beta, n, motions, path, along, order)?;
        let Some(now) = sum else {
            last = None;
            continue;
        };
        let change = last
            .replace(now)
            .map_or(f64::INFINITY, |last| now.moved_from(&last));
        let noise = of_draws(pes, system, beta, n, motions, path, along, settings)?;
        // The change to the next order is a measure of what an order leaves out as well.
        if let Some((before, of_before, noise)) = found.last() {
            let error = noise + change.min(*of_before);
            if error < best.1 {
                best = (*before, error, *noise);
            }
        }
        if noise + change < best.1 {
            best = (order, noise + change, noise);
        }
        if noise > best.1 {
            break;
        }
        found.push((order, change, noise));
    }
    let (order, error, noise) = best;
    if !error.is_finite() {
        return Err(SiError::coarse(
            "the noise of the forces hides the derivatives along the path",
        ));
    }
    along.keep(order);
    Ok((error, noise))
}

/// Whether twice the times change the sum by no more than `accepted`, and by how much.
/// `every_part` asks the same of each of its parts, and has whether this is the finest
/// grid.
fn unchanged(
    before: Option<Diagrams>,
    now: &Diagrams,
    accepted: f64,
    every_part: Option<bool>,
) -> (bool, f64) {
    let Some(before) = before else {
        return (false, 0.0);
    };
    let change = (now.total() - before.total()).abs();
    let of_parts = now.moved_from(&before);
    match every_part {
        Some(finest) if change <= accepted && of_parts > accepted => (finest, of_parts),
        _ => (change <= accepted, change),
    }
}

/// Modes of the Hessian at a point at rest, the rigid motions last.
struct RestModes {
    values: Vec<f64>,
    vectors: Vec<f64>,
    vibrations: usize,
}

impl RestModes {
    fn column(&self, a: usize) -> Vec<f64> {
        (self.vectors.iter().skip(a).step_by(self.values.len()))
            .copied()
            .collect()
    }
}

/// Third derivatives and one contraction of the fourth ones at a bead, in
/// mass-weighted coordinates.
#[derive(Clone)]
struct Tensors {
    third: Vec<f64>,
    /// `V⁗` contracted with `G ⊗ G` of the bead, as the mean over imaginary time.
    /// Only its sum over the beads enters.
    fourth: f64,
}

/// The angle of a held turn at one bead, in mass-weighted coordinates and over
/// the number of beads.
struct Angle {
    gradient: Vec<f64>,
    hessian: Vec<f64>,
}

/// Propagators between beads. The rows and columns have the coordinates of a
/// bead and, for a held turn, the multiplier after them.
struct Green {
    width: usize,
    /// `near[k]` joins bead `k` to every bead, and `far[k]` to its mirror image.
    near: Vec<Vec<f64>>,
    far: Vec<Vec<f64>>,
}

impl Green {
    fn block<'a>(&self, rows: &'a [f64], j: usize) -> &'a [f64] {
        &rows[j * self.width * self.width..(j + 1) * self.width * self.width]
    }

    fn own(&self, k: usize) -> &[f64] {
        self.block(&self.near[k], k)
    }

    /// The coordinates of [`Self::own`].
    fn own_coordinates(&self, k: usize, d: usize) -> Vec<f64> {
        (self.own(k).chunks_exact(self.width).take(d))
            .flat_map(|row| row[..d].iter().copied())
            .collect()
    }
}

struct Loop<'m, 'p, P: Pes> {
    ring: Ring<'p, P>,
    motions: &'m [Generator],
    rest: bool,
    /// Whether the beads of an orbit have the times at which the ring is at rest
    /// along the path, and not equal steps of time.
    at_rest: bool,
    /// Negative modes that the path must have.
    expected: usize,
    placed: Placed<'m>,
}

/// The beads at their times on the path, and the Hessian of the ring there.
struct Placed<'m> {
    /// Times of the beads of [`Loop::sources`].
    times: BeadTimes,
    /// Weights of the times of the derivatives at those beads.
    to_beads: Vec<f64>,
    /// Mass-weighted positions of the distinct beads.
    y: Vec<f64>,
    even: Sector,
    odd: Sector,
    /// The held turn, whose gradient is the first column of the even border.
    turn: Option<(&'m Turn, Vec<Angle>)>,
}

impl<'m> Placed<'m> {
    fn at<P: Pes>(
        ring: &mut Ring<'_, P>,
        times: BeadTimes,
        motions: &[Generator],
        path: &'m Path<'_>,
        along: &mut PathDerivatives<'_>,
    ) -> Result<Self, SiError> {
        let (n, d) = (ring.n, ring.d);
        let (rest, held) = match path {
            Path::Orbit { held, .. } => (false, *held),
            Path::Rest(_) | Path::Saddle(..) => (true, Held::Nothing),
        };
        let mut y = along.beads(&times)?;
        let to_beads = along.to_beads(&times)?;
        let mut blocks = blend(&to_beads, &along.hessians(ring)?);
        for block in &mut blocks {
            for a in 0..d {
                block[a * d + a] += 2.0 * ring.spring;
            }
        }
        if rest {
            blocks = vec![blocks.remove(0); n];
            y = y.repeat(n);
        }
        let (mut border, mut k) = rigid_border(&y, d, motions)?;
        let mut turn = None;
        match held {
            Held::Nothing => {}
            Held::Bend(pair) => {
                let (_, plane) = pair.on(&ring.sector(&blocks, -1.0, &border, k), &ring.root)?;
                border = orthonormal(&joined(&border, k, &plane, 2), k + 2)?;
                k += 2;
            }
            Held::Turn(angle) => {
                let beads = (2 * n) as f64;
                let jets: Vec<Angle> = (ring.cartesian(&y).chunks_exact(d))
                    .map(|x| {
                        let (_, gradient, hessian) = angle.jet(x, 0.0);
                        let root = &ring.root;
                        Angle {
                            gradient: (gradient.iter().zip(root))
                                .map(|(g, r)| g / (r * beads))
                                .collect(),
                            hessian: (hessian.iter().enumerate())
                                .map(|(i, h)| h / (root[i / d] * root[i % d] * beads))
                                .collect(),
                        }
                    })
                    .collect();
                let turned: Vec<f64> = jets.iter().flat_map(|jet| jet.gradient.clone()).collect();
                border = joined(&turned, 1, &border, k);
                k += 1;
                turn = Some((angle, jets));
            }
        }
        let odd_border = if rest { Vec::new() } else { ring.velocity(&y) };
        let even = ring.sector(&blocks, -1.0, &border, k);
        let odd = ring.sector(&blocks, 1.0, &odd_border, usize::from(!rest));
        Ok(Self {
            times,
            to_beads,
            y,
            even,
            odd,
            turn,
        })
    }

    /// Times that bring the beads closer to the stationary ring, and the largest
    /// change of an angle. `None` where one Newton step does not lead there.
    ///
    /// On the orbit the force is the acceleration, so that no call is needed. The
    /// step is that of the whole ring, and only its part along the path is kept: on a
    /// curved path the displacement across it pulls the beads along it.
    fn closer<P: Pes>(
        &self,
        ring: &Ring<'_, P>,
        along: &PathDerivatives<'_>,
    ) -> Result<Option<(BeadTimes, f64)>, SiError> {
        let Some([velocity, acceleration]) = along.motion(&self.times)? else {
            return Ok(None);
        };
        // `dθ/dτ` is `2π/β`.
        let rate = std::f64::consts::PI / (ring.n as f64 * ring.step);
        let pull = ring.tension(&self.y);
        let force: Vec<f64> = (pull.iter().zip(&acceleration))
            .map(|(pull, a)| -(pull + rate * rate * a))
            .collect();
        let Ok(factor) = self.even.factor() else {
            return Ok(None);
        };
        let (offset, _) = self.even.solve(&factor, &force, &vec![0.0; self.even.k]);
        Ok(self.times.moved(&velocity, &offset))
    }
}

impl<'m, 'p, P: Pes> Loop<'m, 'p, P> {
    fn new(
        pes: &'p mut P,
        system: &ColdSystem<'_>,
        beta: f64,
        n: usize,
        motions: &'m [Generator],
        path: &'m Path<'_>,
        along: &mut PathDerivatives<'_>,
    ) -> Result<Self, SiError> {
        let mut ring = Ring::new(pes, system, beta, n);
        let (rest, expected) = match path {
            Path::Rest(_) => (true, 0),
            Path::Saddle(_, expected) => (true, *expected),
            Path::Orbit { .. } => (false, 1),
        };
        let start = BeadTimes::uniform(if rest { 1 } else { n });
        let mut placed = Placed::at(&mut ring, start, motions, path, along)?;
        let mut at_rest = false;
        if !rest {
            for _ in 0..ROUNDS {
                let Some((times, change)) = placed.closer(&ring, along)? else {
                    break;
                };
                placed = Placed::at(&mut ring, times, motions, path, along)?;
                at_rest = change <= STILL;
                if at_rest {
                    break;
                }
            }
            if !at_rest {
                let equal = BeadTimes::uniform(n);
                placed = Placed::at(&mut ring, equal, motions, path, along)?;
            }
        }
        Ok(Self {
            at_rest,
            ring,
            motions,
            rest,
            expected,
            placed,
        })
    }

    fn check_index(&self, even: &Factor, odd: &Factor) -> Result<(), SiError> {
        let negative =
            (even.negative + odd.negative).checked_sub(self.placed.even.k + self.placed.odd.k);
        let expected = self.expected;
        match negative {
            Some(found) if found == expected => Ok(()),
            Some(found) => Err(SiError::index(expected, found)),
            None => Err(SiError::runtime("a bordered sector lost its border")),
        }
    }

    /// Beads from which a propagator starts. All beads of a point at rest are
    /// alike.
    fn sources(&self) -> usize {
        if self.rest {
            1
        } else {
            self.ring.n
        }
    }

    fn green(&self, even: &Factor, odd: &Factor) -> Green {
        let (n, d, step) = (self.ring.n, self.ring.d, self.ring.step);
        let held = usize::from(self.placed.turn.is_some());
        let width = d + held;
        let zeros = (vec![0.0; self.placed.even.k], vec![0.0; self.placed.odd.k]);
        // The sector is the Hessian of half the action over `β_N`.
        let mut fixed = zeros.0.clone();
        let (multiplier, own) = if held == 1 {
            fixed[0] = 0.5;
            let (z, lambda) = self.placed.even.solve(even, &vec![0.0; n * d], &fixed);
            (z, step * lambda[0])
        } else {
            (Vec::new(), 0.0)
        };
        let mut near = vec![vec![0.0; n * width * width]; self.sources()];
        let mut far = near.clone();
        for (k, (near, far)) in near.iter_mut().zip(&mut far).enumerate() {
            for b in 0..d {
                let mut unit = vec![0.0; n * d];
                unit[k * d + b] = 1.0;
                let (e, _) = self.placed.even.solve(even, &unit, &zeros.0);
                let (o, _) = self.placed.odd.solve(odd, &unit, &zeros.1);
                for (i, (e, o)) in e.iter().zip(&o).enumerate() {
                    let at = ((i / d) * width + i % d) * width + b;
                    near[at] = (e + o) / (2.0 * step);
                    far[at] = (e - o) / (2.0 * step);
                }
            }
            if held == 1 {
                for rows in [near, far] {
                    for j in 0..n {
                        let start = j * width * width;
                        for a in 0..d {
                            rows[start + a * width + d] = multiplier[j * d + a];
                            rows[start + d * width + a] = multiplier[k * d + a];
                        }
                        rows[start + d * width + d] = own;
                    }
                }
            }
        }
        Green { width, near, far }
    }

    /// Propagators of the times of `along` to themselves.
    fn own_at_times(
        &self,
        along: &PathDerivatives<'_>,
        green: &Green,
    ) -> Result<Vec<Vec<f64>>, SiError> {
        let own: Vec<Vec<f64>> = (0..self.sources())
            .map(|k| green.own_coordinates(k, self.ring.d))
            .collect();
        let own: Vec<&[f64]> = own.iter().map(|own| &own[..]).collect();
        Ok(blend(&along.beads_to_times(&self.placed.times)?, &own))
    }

    fn sum(&mut self, along: &mut PathDerivatives<'_>) -> Result<Sums, SiError> {
        let (even, odd) = (self.placed.even.factor()?, self.placed.odd.factor()?);
        self.check_index(&even, &odd)?;
        let green = self.green(&even, &odd);
        let own = self.own_at_times(along, &green)?;
        along.measure(&mut self.ring, &own)?;
        let best = self.tensors(along, 0, &own, &green)?;
        let result = self.evaluate(&best, &green)?;
        let shorter = (along.has_shorter())
            .then(|| self.total(along, 1, &own, &green))
            .transpose()?;
        Ok((result, shorter, best))
    }

    fn tensors(
        &self,
        along: &PathDerivatives<'_>,
        which: usize,
        own: &[Vec<f64>],
        green: &Green,
    ) -> Result<Vec<Tensors>, SiError> {
        let third = blend(&self.placed.to_beads, &along.third(which));
        let fourth = dot(
            &along.mean_over_beads(&self.placed.times)?,
            &along.fourth(which, own, own),
        );
        Ok((third.into_iter().enumerate())
            .map(|(k, third)| {
                let mut out = Tensors { third, fourth };
                self.add_turn(&mut out, green, k);
                out
            })
            .collect())
    }

    fn total(
        &self,
        along: &PathDerivatives<'_>,
        which: usize,
        own: &[Vec<f64>],
        green: &Green,
    ) -> Result<f64, SiError> {
        let tensors = self.tensors(along, which, own, green)?;
        Ok(self.evaluate(&tensors, green)?.total())
    }

    /// The sum with the third derivatives along the path from the Hessians on it.
    fn with_hessians_along(&self, along: &PathDerivatives<'_>) -> Result<f64, SiError> {
        let green = self.green(&self.placed.even.factor()?, &self.placed.odd.factor()?);
        let own = self.own_at_times(along, &green)?;
        self.total(along, FROM_HESSIANS, &own, &green)
    }

    /// The sums with the derivatives at [`LONGER`].
    fn with_longer_steps(&self, along: &PathDerivatives<'_>) -> Result<[f64; 2], SiError> {
        let green = self.green(&self.placed.even.factor()?, &self.placed.odd.factor()?);
        let own = self.own_at_times(along, &green)?;
        let mut sums = [0.0; 2];
        for (sum, which) in sums.iter_mut().zip(LONGER) {
            *sum = self.total(along, which, &own, &green)?;
        }
        Ok(sums)
    }

    /// What each draw of the noise changes the sum by. `more` is added to it, and
    /// `all` is the whole sum as measured.
    fn noise(
        &self,
        along: &mut PathDerivatives<'_>,
        all: f64,
        more: impl Fn(&PathDerivatives<'_>) -> Result<f64, SiError>,
    ) -> Result<[f64; NOISE_DRAWS], SiError> {
        let green = self.green(&self.placed.even.factor()?, &self.placed.odd.factor()?);
        let own = self.own_at_times(along, &green)?;
        let mut changes = [0.0; NOISE_DRAWS];
        for (draw, change) in changes.iter_mut().enumerate() {
            if !along.redraw(draw as u64) {
                break;
            }
            *change = self.total(along, REDRAWN, &own, &green)? + more(along)? - all;
        }
        Ok(changes)
    }

    /// Put the derivatives of the held angle beside those of the surface, with
    /// the multiplier as the last coordinate.
    fn add_turn(&self, tensors: &mut Tensors, green: &Green, k: usize) {
        let Some((turn, angles)) = &self.placed.turn else {
            return;
        };
        let (d, step) = (self.ring.d, self.ring.step);
        let w = green.width;
        let mut third = vec![0.0; w * w * w];
        for a in 0..d {
            for b in 0..d {
                let row = (a * w + b) * w;
                third[row..row + d]
                    .copy_from_slice(&tensors.third[(a * d + b) * d..(a * d + b + 1) * d]);
                let curved = angles[k].hessian[a * d + b] / step;
                third[row + d] = curved;
                third[(a * w + d) * w + b] = curved;
                third[(d * w + a) * w + b] = curved;
            }
        }
        tensors.third = third;
        // The third derivative of the angle along its propagator.
        let own = green.own(k);
        let root = &self.ring.root;
        let x = self.ring.cartesian(&self.placed.y[k * d..(k + 1) * d]);
        let along: Vec<f64> = (0..d).map(|a| own[a * w + d] / root[a]).collect();
        let size = dot(&along, &along).sqrt();
        if size > 0.0 {
            let at = |sign: f64| {
                let moved: Vec<f64> = (x.iter().zip(&along))
                    .map(|(x, v)| x + sign * ANGLE_STEP * v / size)
                    .collect();
                turn.jet(&moved, 0.0).2
            };
            let (plus, minus) = (at(1.0), at(-1.0));
            let mut sum = 0.0;
            for a in 0..d {
                for b in 0..d {
                    let slope = (plus[a * d + b] - minus[a * d + b]) / (2.0 * ANGLE_STEP);
                    sum += slope * own[a * w + b] / (root[a] * root[b]);
                }
            }
            tensors.fourth += 4.0 * sum * size / ((2 * self.ring.n) as f64 * step);
        }
    }

    fn evaluate(&self, tensors: &[Tensors], green: &Green) -> Result<Diagrams, SiError> {
        let (n, d, step) = (self.ring.n, self.ring.d, self.ring.step);
        let w = green.width;
        let copies = if self.rest { n } else { 1 };
        let mut fourth = Neumaier::new();
        let mut loops = Vec::with_capacity(n * d);
        let mut multiplier = Neumaier::new();
        for (k, tensor) in tensors.iter().enumerate() {
            fourth.add(tensor.fourth);
            for (a, slab) in tensor.third.chunks_exact(w * w).enumerate() {
                let value = step * dot(slab, green.own(k));
                if a < d {
                    loops.push(value);
                } else {
                    multiplier.add(2.0 * value);
                }
            }
        }
        let loops = loops.repeat(copies);
        let multiplier = multiplier.total();
        // An even vector of the full ring has every entry twice.
        let even = self.placed.even.factor()?;
        let force: Vec<f64> = loops.iter().map(|v| v / step).collect();
        let mut target = vec![0.0; self.placed.even.k];
        if self.placed.turn.is_some() {
            target[0] = 0.5 * multiplier;
        }
        let (moved, lambda) = self.placed.even.solve(&even, &force, &target);
        let mut tadpoles = 0.25 * dot(&loops, &moved);
        if self.placed.turn.is_some() {
            tadpoles += 0.125 * multiplier * step * lambda[0];
        }
        let mut sunset = Neumaier::new();
        let weight = 2.0 * copies as f64 * step * step / 12.0;
        for (k, from) in tensors.iter().enumerate() {
            let last = if self.rest { n } else { k + 1 };
            for j in 0..last {
                let to = if self.rest { from } else { &tensors[j] };
                let twice = if self.rest || j == k { 1.0 } else { 2.0 };
                for rows in [&green.near[k], &green.far[k]] {
                    let lines = three_lines(&to.third, green.block(rows, j), &from.third, w);
                    sunset.add(weight * twice * lines);
                }
            }
        }
        let jacobian = self.jacobian()?;
        Ok(Diagrams {
            quartic: -0.25 * step * copies as f64 * fourth.total(),
            tadpoles,
            sunset: sunset.total(),
            jacobian: jacobian.0 - dot(&jacobian.1, &moved),
        })
    }

    /// `½ f G f` with `f` the force along the path from the zero-point motion
    /// across it, `½ S‴ G` of the propagators without that direction.
    ///
    /// It is the part of `Γ` by which vibrations that change along the path
    /// push the orbit to another energy. One such push is all that the first
    /// order holds. The second value leaves the energy where it is, for a sum
    /// that integrates over it.
    fn push(&mut self, tensors: &[Tensors]) -> Result<Option<(f64, f64)>, SiError> {
        if self.rest || self.placed.turn.is_some() {
            return Ok(None);
        }
        let (n, d, step) = (self.ring.n, self.ring.d, self.ring.step);
        let tangent: Vec<f64> = (self.ring.velocity(&self.placed.y).chunks_exact(d))
            .flat_map(|v| {
                let size = dot(v, v).sqrt().max(f64::MIN_POSITIVE);
                v.iter().map(move |v| v / size)
            })
            .collect();
        let kept = (self.placed.even.clone(), self.placed.odd.clone());
        let largest = |sector: &Sector| {
            (sector.diag.iter().flatten()).fold(0.0_f64, |most, v| most.max(v.abs()))
        };
        let stiff = 1e8 * largest(&kept.0);
        for sector in [&mut self.placed.even, &mut self.placed.odd] {
            for (block, t) in sector.diag.iter_mut().zip(tangent.chunks_exact(d)) {
                for (i, cell) in block.iter_mut().enumerate() {
                    *cell += stiff * t[i / d] * t[i % d];
                }
            }
        }
        let across = (self.placed.even.factor())
            .and_then(|even| Ok(self.green(&even, &self.placed.odd.factor()?)));
        (self.placed.even, self.placed.odd) = kept;
        let across = across?;
        let mut force = Vec::with_capacity(n * d);
        for (k, (tensor, t)) in tensors.iter().zip(tangent.chunks_exact(d)).enumerate() {
            let along: f64 = (tensor.third.chunks_exact(d * d).zip(t))
                .map(|(slab, t)| -0.5 * t * dot(slab, across.own(k)))
                .sum();
            force.extend(t.iter().map(|t| along * t));
        }
        let zeros = vec![0.0; self.placed.even.k];
        let factor = self.placed.even.factor()?;
        let (shift, _) = self.placed.even.solve(&factor, &force, &zeros);
        let whole = step * dot(&force, &shift);
        let change = self.change_with_energy(&factor);
        let (answer, _) = self.placed.even.solve(&factor, &change, &zeros);
        let by_energy = step * dot(&change, &shift).powi(2) / dot(&change, &answer);
        Ok(Some((whole, whole - by_energy)))
    }

    /// The orbit at a temperature that is higher by the factor `exp(shift)`, to first
    /// order in `shift`. See [`coupling_with_temperature`].
    fn when_hotter(&self, orbit: &Orbit, shift: f64) -> Result<Orbit, SiError> {
        let Placed { times, y, even, .. } = &self.placed;
        let (n, d, k) = (self.ring.n, self.ring.d, orbit.k_count);
        // `−ÿ` of the ring, times `−2` and the change `−shift` of `ln β`.
        let force: Vec<f64> = (self.ring.tension(y).iter())
            .map(|pull| -2.0 * shift * pull)
            .collect();
        let (change, _) = even.solve(&even.factor()?, &force, &vec![0.0; even.k]);
        let mut basis = Vec::with_capacity(k * k);
        let mut moved = Vec::with_capacity(k * d);
        for node in 0..k {
            let phi = std::f64::consts::PI * (node as f64 + 0.5) / k as f64;
            basis.extend((0..k).map(|k| orbit.map.basis(k, phi, 0)));
            let (label, _) = times.label_at(orbit.map.inverse(phi)?.theta);
            let mut x = vec![0.0; d];
            for (w, bead) in (cosine_weights(label, n).iter()).zip(change.chunks_exact(d)) {
                for ((x, v), root) in x.iter_mut().zip(bead).zip(&self.ring.root) {
                    *x += w * v / root;
                }
            }
            moved.extend(x);
        }
        let mut coeff = linalg::solve_columns(&basis, k, &moved, d)?;
        coeff
            .iter_mut()
            .zip(&orbit.coeff)
            .for_each(|(c, own)| *c += own);
        Ok(Orbit::new(&coeff, k, orbit.map))
    }

    /// Direction in which the orbit changes with its energy, `H⁻¹ y''`. It is
    /// the softest mode next to the crossover.
    fn change_with_energy(&self, factor: &Factor) -> Vec<f64> {
        let bend = self.shifted(&self.ring.velocity(&self.placed.y), -1.0);
        (self
            .placed
            .even
            .solve(factor, &bend, &vec![0.0; self.placed.even.k]))
        .0
    }

    /// See [`PathSum::largest_mode`]. `all` is the sum over every mode.
    fn largest_mode(
        &mut self,
        along: &mut PathDerivatives<'_>,
        tensors: &[Tensors],
        all: f64,
    ) -> Result<f64, SiError> {
        if self.rest {
            return Ok(0.0);
        }
        let factor = self.placed.even.factor()?;
        let odd = self.placed.odd.factor()?;
        let green = self.green(&factor, &odd);
        let (values, vectors) = softest(&self.placed.even, &factor)?;
        let columns = values.len();
        // Direction of the path at every bead. A cold orbit rests near its ends,
        // where motion along it is almost free. Such modes have large parts of
        // both signs that cancel, also on a barrier of one dimension, where the
        // sum is exact to this order.
        let d = self.ring.d;
        let tangent: Vec<f64> = (self.ring.velocity(&self.placed.y).chunks_exact(d))
            .flat_map(|v| {
                let size = dot(v, v).sqrt().max(f64::MIN_POSITIVE);
                v.iter().map(move |v| v / size)
            })
            .collect();
        let change = self.change_with_energy(&factor);
        let length = dot(&change, &change).max(f64::MIN_POSITIVE);
        let mode_of = |modes: std::ops::Range<usize>| -> Vec<f64> {
            (vectors.chunks_exact(columns))
                .flat_map(|row| row[modes.clone()].iter().copied())
                .collect()
        };
        // A vibration that couples to the mode of this change shifts its small
        // eigenvalue. The integral over the energy holds the mode and the shift.
        // So the mode is held while the others are taken
        // out one by one. What it does to the path is in `push`.
        let turning = (0..columns)
            .find(|&i| values[i] > 0.0 && dot(&mode_of(i..i + 1), &change).powi(2) > 0.5 * length);
        let whole = (self.placed.even.border.clone(), self.placed.even.k);
        let held = match turning {
            Some(i) => {
                let mode = mode_of(i..i + 1);
                self.without_mode(along, tensors, &mode, &values[i..i + 1], &green, &odd)
            }
            None => Ok((tensors.to_vec(), green, all)),
        };
        let largest = held.and_then(|(tensors, green, all)| {
            let own = (self.placed.even.border.clone(), self.placed.even.k);
            let mut largest = 0.0_f64;
            let mut first = 0;
            while first < columns {
                let size = if is_pair(&values, first) { 2 } else { 1 };
                let modes = first..first + size;
                first += size;
                if values[modes.start] <= 0.0 || turning == Some(modes.start) {
                    continue;
                }
                let mode = mode_of(modes.clone());
                let on_path: f64 = (mode.chunks_exact(d).zip(tangent.chunks_exact(d)))
                    .map(|(v, t)| dot(v, t).powi(2))
                    .sum();
                if size == 1 && on_path > 0.5 {
                    continue;
                }
                let rest = self.without_mode(along, &tensors, &mode, &values[modes], &green, &odd);
                (self.placed.even.border, self.placed.even.k) = own.clone();
                let share = all - rest?.2;
                if share.abs() > largest.abs() {
                    largest = share;
                }
            }
            Ok(largest)
        });
        (self.placed.even.border, self.placed.even.k) = whole;
        largest
    }

    /// The tensors, the propagator and the sum without `mode`, a column for each
    /// of `values`. It stays in the border of the even sector.
    fn without_mode(
        &mut self,
        along: &mut PathDerivatives<'_>,
        tensors: &[Tensors],
        mode: &[f64],
        values: &[f64],
        green: &Green,
        odd: &Factor,
    ) -> Result<(Vec<Tensors>, Green, f64), SiError> {
        let taken = self.fourth_of_mode(along, mode, values, green)?;
        let less: Vec<Tensors> = (tensors.iter())
            .map(|tensor| Tensors {
                third: tensor.third.clone(),
                fourth: tensor.fourth - taken,
            })
            .collect();
        self.placed.even.border = joined(
            &self.placed.even.border,
            self.placed.even.k,
            mode,
            values.len(),
        );
        self.placed.even.k += values.len();
        let green = self.green(&self.placed.even.factor()?, odd);
        let sum = self.evaluate(&less, &green)?.total();
        Ok((less, green, sum))
    }

    /// What the mean of `V⁗ G G` over the beads loses without the propagators of `mode`.
    fn fourth_of_mode(
        &mut self,
        along: &mut PathDerivatives<'_>,
        mode: &[f64],
        values: &[f64],
        green: &Green,
    ) -> Result<f64, SiError> {
        let (n, d, step) = (self.ring.n, self.ring.d, self.ring.step);
        let size = values.len();
        let from_beads = along.beads_to_times(&self.placed.times)?;
        // One vector of `d` for each time and each mode.
        let vectors: Vec<Vec<Vec<f64>>> = (from_beads.chunks_exact(n))
            .map(|row| {
                let mut out = vec![vec![0.0; d]; size];
                for (w, bead) in row.iter().zip(mode.chunks_exact(d * size)) {
                    for (i, v) in bead.iter().enumerate() {
                        out[i % size][i / size] += w * v;
                    }
                }
                out
            })
            .collect();
        let weight: Vec<f64> = values.iter().map(|v| 1.0 / (2.0 * step * v)).collect();
        let part: Vec<Vec<f64>> = (vectors.iter())
            .map(|vectors| {
                let mut out = vec![0.0; d * d];
                for (v, w) in vectors.iter().zip(&weight) {
                    for (i, o) in out.iter_mut().enumerate() {
                        *o += w * v[i / d] * v[i % d];
                    }
                }
                out
            })
            .collect();
        let own = self.own_at_times(along, green)?;
        let with_all = along.fourth(0, &part, &own);
        let with_itself = along.fourth_of_vectors(&mut self.ring, &vectors)?;
        let taken: Vec<f64> = (with_all.iter().zip(&with_itself))
            .map(|(all, itself)| {
                let twice: f64 = (itself.iter().enumerate())
                    .map(|(i, v)| weight[i / size] * weight[i % size] * v)
                    .sum();
                2.0 * all - twice
            })
            .collect();
        Ok(dot(&along.mean_over_beads(&self.placed.times)?, &taken))
    }

    /// `½ [p G p − Σ x_ab G x_ba]` and `p` on the distinct beads.
    fn jacobian(&self) -> Result<(f64, Vec<f64>), SiError> {
        let (n, d, step) = (self.ring.n, self.ring.d, self.ring.step);
        let turning: Vec<&Generator> =
            (self.motions.iter().filter(|motion| motion.turn.is_some())).collect();
        let phase = usize::from(!self.rest);
        let count = turning.len() + phase;
        if count == 0 {
            return Ok((0.0, vec![0.0; n * d]));
        }
        // Generators at the path: the rotations, even in time, then the phase,
        // which is odd.
        let on = |y: &[f64]| -> Vec<Vec<f64>> {
            let mut out: Vec<Vec<f64>> = (turning.iter())
                .map(|motion| y.chunks_exact(d).flat_map(|y| motion.at(y)).collect())
                .collect();
            if phase == 1 {
                out.push(self.shifted(y, 1.0));
            }
            out
        };
        let at = on(&self.placed.y);
        let is_phase = |a: usize| a == turning.len();
        // `L_bᵀ W_c`. Both kinds of `L` are antisymmetric.
        let moved = |b: usize, c: usize| -> Vec<f64> {
            if is_phase(b) {
                let parity = if is_phase(c) { -1.0 } else { 1.0 };
                let mut out = self.shifted(&at[c], parity);
                out.iter_mut().for_each(|v| *v = -*v);
                out
            } else {
                at[c]
                    .chunks_exact(d)
                    .flat_map(|w| turning[b].turned(w, -1.0).unwrap_or_default())
                    .collect()
            }
        };
        let mut metric = vec![0.0; count * count];
        for a in 0..count {
            for b in 0..count {
                if is_phase(a) == is_phase(b) {
                    metric[a * count + b] = 2.0 * dot(&at[a], &at[b]);
                }
            }
        }
        let inverse = linalg::solve_columns(&metric, count, &linalg::eye(count), count)?;
        let lines: Vec<Vec<Vec<f64>>> = (0..count)
            .map(|a| {
                (0..count)
                    .map(|b| {
                        let mut line = vec![0.0; n * d];
                        for c in 0..count {
                            let weight = inverse[a * count + c];
                            if weight != 0.0 && is_phase(a) == is_phase(c) {
                                for (l, v) in line.iter_mut().zip(moved(b, c)) {
                                    *l += weight * v;
                                }
                            }
                        }
                        line
                    })
                    .collect()
            })
            .collect();
        let (even, odd) = (self.placed.even.factor()?, self.placed.odd.factor()?);
        let pair = |u: &[f64], v: &[f64], parity_even: bool| -> f64 {
            let (sector, factor) = if parity_even {
                (&self.placed.even, &even)
            } else {
                (&self.placed.odd, &odd)
            };
            let (solved, _) = sector.solve(factor, v, &vec![0.0; sector.k]);
            2.0 * dot(u, &solved) / step
        };
        let mut trace = vec![0.0; n * d];
        for (a, row) in lines.iter().enumerate() {
            for (t, v) in trace.iter_mut().zip(&row[a]) {
                *t += v;
            }
        }
        let mut sum = Neumaier::new();
        sum.add(0.5 * pair(&trace, &trace, true));
        for a in 0..count {
            for b in 0..count {
                let same = is_phase(a) == is_phase(b);
                sum.add(-0.5 * pair(&lines[a][b], &lines[b][a], same));
            }
        }
        Ok((sum.total(), trace))
    }

    /// Central difference in imaginary time of a path that is even (`parity`
    /// 1) or odd (−1) under its reversal.
    fn shifted(&self, v: &[f64], parity: f64) -> Vec<f64> {
        let (n, d, step) = (self.ring.n, self.ring.d, self.ring.step);
        let mut out = Vec::with_capacity(n * d);
        for j in 0..n {
            for a in 0..d {
                let before = if j == 0 {
                    parity * v[a]
                } else {
                    v[(j - 1) * d + a]
                };
                let after = if j + 1 == n {
                    parity * v[j * d + a]
                } else {
                    v[(j + 1) * d + a]
                };
                out.push((after - before) / (2.0 * step));
            }
        }
        out
    }

    fn modes_at_rest(&mut self, along: &mut PathDerivatives<'_>) -> Result<RestModes, SiError> {
        let d = self.ring.d;
        let y = self.placed.y[..d].to_vec();
        let mut hessian = along.hessians(&mut self.ring)?[0].to_vec();
        let (rigid, k) = rigid_border(&y, d, self.motions)?;
        let stiff = hessian.iter().fold(0.0_f64, |most, v| most.max(v.abs())) * d as f64;
        // The rigid motions go to the end of the spectrum.
        let moved: Vec<f64> = combine(&hessian, d, &rigid, k);
        for a in 0..d {
            for b in 0..d {
                let mut change = 0.0;
                for c in 0..k {
                    change -=
                        moved[a * k + c] * rigid[b * k + c] + rigid[a * k + c] * moved[b * k + c];
                    change += 2.0 * stiff * rigid[a * k + c] * rigid[b * k + c];
                }
                hessian[a * d + b] += change;
            }
        }
        let (mut values, vectors) = linalg::eigh(&hessian, d)?;
        let vibrations = d - k;
        values[vibrations..].fill(0.0);
        Ok(RestModes {
            values,
            vectors,
            vibrations,
        })
    }

    /// Relative change of the frequency of the lowest mode of a resting path to
    /// first order in `ħ`, averaged over the temperature.
    ///
    /// With `g_a` the propagator of mode `a` at equal times, it is `Σ/2λ` with
    /// the self-energy `Σ` at the pole of the mode, where `ν² = -λ`,
    ///
    /// ```text
    /// Σ = ½ V⁗ g + V‴ η - ½ Σ_ab V‴_ab² B_ab,   η = (p/β - ½ V‴ g)/λ,
    /// B_ab = g_a s/(s² + 4ν²λ_a) + g_b t/(t² + 4ν²λ_b),
    /// s = ν² - λ_a + λ_b,   t = ν² - λ_b + λ_a.
    /// ```
    ///
    /// An energy `x I²` of the action `I` has the frequency `2xI`, and the
    /// self-energy counts the exchange of the mode with itself as well, so its
    /// own `g` enters by half. A rigid motion leaves out `ν = 0`, `g = β/12`.
    fn frequency_shift(
        &self,
        beta: f64,
        along: &PathDerivatives<'_>,
        modes: &RestModes,
        which: usize,
    ) -> Result<f64, SiError> {
        let d = self.ring.d;
        let third = along.third(which)[0];
        let y = self.placed.y[..d].to_vec();
        let (lambda, vectors, vibrations) = (&modes.values, &modes.vectors, modes.vibrations);
        let column = |a: usize| modes.column(a);
        let equal: Vec<f64> = (0..d)
            .map(|a| {
                let own = if a == 0 { 0.5 } else { 1.0 };
                if a >= vibrations {
                    beta / 12.0
                } else if lambda[a] > 0.0 {
                    let w = lambda[a].sqrt();
                    own * 0.5 / (w * (0.5 * beta * w).tanh())
                } else {
                    let w = (-lambda[a]).sqrt();
                    -own * 0.5 / (w * (0.5 * beta * w).tan())
                }
            })
            .collect();
        let mode = column(0);
        // `V‴` with one leg on the mode, between modes.
        let mut leg = vec![0.0; d * d];
        for (slab, v) in third.chunks_exact(d * d).zip(&mode) {
            leg.iter_mut().zip(slab).for_each(|(l, t)| *l += v * t);
        }
        let half = combine(&leg, d, vectors, d);
        let leg = gram(vectors, d, &half, d);

        let mut green = vec![0.0; d * d];
        for a in 0..d {
            for b in 0..d {
                green[a * d + b] = (0..d)
                    .map(|c| vectors[a * d + c] * vectors[b * d + c] * equal[c])
                    .sum();
            }
        }
        let mut force: Vec<f64> = (third.chunks_exact(d * d))
            .map(|slab| -0.5 * dot(slab, &green))
            .collect();
        for (f, p) in force.iter_mut().zip(self.volume_force(&y)?) {
            *f += p / beta;
        }

        let mut sum = Neumaier::new();
        for c in 0..vibrations {
            // `leg` is symmetric in its three modes: `V‴(mode, mode, c)`.
            sum.add(leg[c] * dot(&force, &column(c)) / lambda[c]);
        }
        let nu = -lambda[0];
        let line = |a: usize, b: usize| -> f64 {
            let s = nu - lambda[a] + lambda[b];
            if a < vibrations {
                equal[a] * s / (s * s + 4.0 * nu * lambda[a])
            } else {
                equal[a] / s + (s - 4.0 * nu) / (beta * s.powi(3))
            }
        };
        for a in 0..d {
            for b in 0..d {
                // A rigid motion does not change the curvature of the mode.
                if (a == 0 && b >= vibrations) || (b == 0 && a >= vibrations) {
                    continue;
                }
                sum.add(-0.5 * leg[a * d + b].powi(2) * (line(a, b) + line(b, a)));
            }
        }
        let own: Vec<f64> = (0..d * d).map(|i| mode[i / d] * mode[i % d]).collect();
        sum.add(0.5 * along.fourth(which, &[own], &[green])[0]);
        Ok(sum.total() / (2.0 * lambda[0]))
    }

    /// `½ ∇ ln det ⟨L_a y, L_b y⟩` of the rotations at the bead `y`.
    fn volume_force(&self, y: &[f64]) -> Result<Vec<f64>, SiError> {
        let turning: Vec<&Generator> =
            (self.motions.iter().filter(|motion| motion.turn.is_some())).collect();
        let count = turning.len();
        let mut out = vec![0.0; y.len()];
        if count == 0 {
            return Ok(out);
        }
        let at: Vec<Vec<f64>> = turning.iter().map(|motion| motion.at(y)).collect();
        let metric: Vec<f64> = (0..count * count)
            .map(|i| dot(&at[i / count], &at[i % count]))
            .collect();
        let inverse = linalg::solve_columns(&metric, count, &linalg::eye(count), count)?;
        for a in 0..count {
            for b in 0..count {
                let moved = turning[a].turned(&at[b], -1.0).unwrap_or_default();
                for (o, v) in out.iter_mut().zip(moved) {
                    *o += inverse[a * count + b] * v;
                }
            }
        }
        Ok(out)
    }
}

/// `A_abc B_def g_ad g_be g_cf` with `g` of `d × d`.
fn three_lines(a: &[f64], g: &[f64], b: &[f64], d: usize) -> f64 {
    // Each pass turns the first index of `t` and puts it last.
    let turn = |t: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; d * d * d];
        for (first, slab) in t.chunks_exact(d * d).enumerate() {
            let row = &g[first * d..(first + 1) * d];
            for (cell, value) in out.chunks_exact_mut(d).zip(slab) {
                for (o, r) in cell.iter_mut().zip(row) {
                    *o += value * r;
                }
            }
        }
        out
    };
    dot(&turn(&turn(&turn(a))), b)
}

/// [`beside`] where one side can have no columns.
fn joined(a: &[f64], p: usize, b: &[f64], q: usize) -> Vec<f64> {
    match (p, q) {
        (0, _) => b.to_vec(),
        (_, 0) => a.to_vec(),
        _ => beside(a, p, b, q),
    }
}

/// Orthonormal generators of the rigid motions at the path `y`, `n d × k`.
fn rigid_border(y: &[f64], d: usize, motions: &[Generator]) -> Result<(Vec<f64>, usize), SiError> {
    let k = motions.len();
    if k == 0 {
        return Ok((Vec::new(), 0));
    }
    let mut border = vec![0.0; y.len() * k];
    for (c, motion) in motions.iter().enumerate() {
        for (j, bead) in y.chunks_exact(d).enumerate() {
            for (i, v) in motion.at(bead).into_iter().enumerate() {
                border[(j * d + i) * k + c] = v;
            }
        }
    }
    Ok((orthonormal(&border, k)?, k))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::node_hessians::random_sign;
    use crate::path_derivatives::STEP;
    use crate::pes::{DirectionalProduct, PesDeriv};
    use crate::AsymmetricEckart;

    /// A spring between every two atoms.
    #[derive(Default)]
    struct Springs {
        stiffness: f64,
        rest: Vec<f64>,
        /// Error of every component of a product, with a random sign.
        noise: f64,
        random: u64,
    }

    impl Springs {
        fn pairs(atoms: usize) -> impl Iterator<Item = (usize, usize)> {
            (0..atoms).flat_map(move |i| (0..i).map(move |j| (i, j)))
        }
    }

    impl Pes for Springs {
        fn evaluate(&mut self, xs: &[f64], _: usize, d: usize, _: u8) -> PesDeriv {
            let mut energy = Vec::new();
            let mut gradient = vec![0.0; xs.len()];
            for (x, g) in xs.chunks_exact(d).zip(gradient.chunks_exact_mut(d)) {
                let mut sum = 0.0;
                for ((i, j), rest) in Self::pairs(d / 3).zip(&self.rest) {
                    let r: Vec<f64> = (0..3).map(|k| x[3 * i + k] - x[3 * j + k]).collect();
                    let length = dot(&r, &r).sqrt();
                    sum += 0.5 * self.stiffness * (length - rest).powi(2);
                    for k in 0..3 {
                        let pull = self.stiffness * (length - rest) * r[k] / length;
                        g[3 * i + k] += pull;
                        g[3 * j + k] -= pull;
                    }
                }
                energy.push(sum);
            }
            PesDeriv {
                energy,
                gradient: Some(gradient),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let mut out = vec![0.0; x.len()];
            for ((i, j), rest) in Self::pairs(x.len() / 3).zip(&self.rest) {
                let [r, w] = [x, v].map(|x| [0, 1, 2].map(|k| x[3 * i + k] - x[3 * j + k]));
                let length = dot(&r, &r).sqrt();
                let along = dot(&r, &w) / length;
                for k in 0..3 {
                    let radial = along * r[k] / length;
                    let pull = self.stiffness * (radial + (1.0 - rest / length) * (w[k] - radial));
                    out[3 * i + k] += pull;
                    out[3 * j + k] -= pull;
                }
            }
            for o in &mut out {
                *o += random_sign(&mut self.random, self.noise);
            }
            Ok(out)
        }
    }

    /// The sums of a cold atom with two stiff vibrations across its path, on 8, 16 and 32
    /// steps. The first two agree by chance, and the third shows that both are wrong.
    #[test]
    fn a_sum_whose_parts_still_move_is_not_settled() {
        let of = |quartic, tadpoles, sunset, jacobian| Diagrams {
            quartic,
            tadpoles,
            sunset,
            jacobian,
        };
        let steps = [
            of(-0.08885, -0.00803, 0.11190, -0.01233),
            of(-0.09454, -0.00425, 0.11736, -0.01183),
            of(-0.03796, -0.00426, 0.11722, -0.01174),
        ];
        let accepted = 5e-3;
        let [first, second, third] = steps;
        assert!((second.total() - first.total()).abs() < accepted);
        assert!((third.total() - second.total()).abs() > 0.05);
        assert!(unchanged(Some(first), &second, accepted, None).0);
        assert!(!unchanged(Some(first), &second, accepted, Some(false)).0);
        // On the finest grid it is taken, with the change of the parts as its error.
        let (settled, error) = unchanged(Some(first), &second, accepted, Some(true));
        assert!(settled && error > 2.0 * accepted, "{error}");
        assert!(!unchanged(Some(second), &third, accepted, Some(true)).0);
        assert!(!unchanged(None, &third, accepted, Some(true)).0);
        assert_eq!(
            unchanged(Some(third), &third, accepted, Some(false)),
            (true, 0.0)
        );
    }

    /// The orbit moved to the other temperature gives what a second orbit gives.
    #[test]
    fn the_change_with_temperature_is_that_between_two_orbits() {
        let mut tube = BentTube {
            barrier: 0.02,
            width: 0.9,
            radius: 1.7,
            spring: 0.05,
            swell: 0.6,
        };
        let masses = [20.0 * 1_822.888_486_209; 3];
        let x_ts = tube.top();
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: tube.barrier,
            molecule: false,
            periodic: false,
        };
        let stiffest = (tube.spring * 1.6 / masses[0]).sqrt();
        let settings = PathSettings {
            settled: 1e-4,
            ..PathSettings::default()
        };
        for kelvin in [42.0, 30.0] {
            let mut gamma = Vec::new();
            let mut change = None;
            for shift in [0.0, -0.01, 0.01_f64] {
                let beta = 1.0 / (crate::KB_DEFAULT * kelvin * shift.exp());
                let orbit = orbit_of(&mut tube, &system, beta).1;
                let (sum, mut along) =
                    coupling_sum(&mut tube, &system, beta, stiffest, &[], &orbit, &settings)
                        .expect("a sum");
                gamma.push(sum.gamma);
                change = change.or_else(|| {
                    coupling_with_temperature(
                        &mut tube,
                        &system,
                        beta,
                        &[],
                        &orbit,
                        &sum,
                        &mut along,
                    )
                    .ok()
                });
            }
            let (change, orbits) = (change.expect("a change").0, (gamma[2] - gamma[1]) / 0.02);
            assert!(orbits.abs() > 0.01);
            assert!((change - orbits).abs() < 0.05 * orbits.abs());
        }
    }

    /// One atom in a tube of constant bend, `V = U(s) + ½ k(s) (across)²`. The spring
    /// is the only force across the path, and it is harmonic.
    pub(crate) struct BentTube {
        pub barrier: f64,
        pub width: f64,
        pub radius: f64,
        pub spring: f64,
        /// Relative change of the spring at the top.
        pub swell: f64,
    }

    impl BentTube {
        pub(crate) fn top(&self) -> [f64; 3] {
            [self.radius, 0.0, 0.0]
        }

        /// The unit vectors out of the bend and along it, and what the derivatives of
        /// the energy by `r`, `s` and `z` are made of.
        fn at(&self, x: &[f64]) -> Place {
            let r = x[0].hypot(x[1]);
            let u = self.radius * x[1].atan2(x[0]) / self.width;
            let top = u.cosh().powi(-2);
            let across = [r - self.radius, x[2]];
            let square = 0.5 * (across[0].powi(2) + across[1].powi(2));
            let swell = self.spring * self.swell;
            Place {
                r,
                turn: self.radius / r,
                out: [x[0] / r, x[1] / r],
                across,
                spring: self.spring + swell * top,
                change: -2.0 * swell * top * u.tanh() / self.width,
                height: self.barrier * top + (self.spring + swell * top) * square,
                slope: -2.0 * (self.barrier + swell * square) * top * u.tanh() / self.width,
                bend: (self.barrier + swell * square) * top * (4.0 - 6.0 * top)
                    / self.width.powi(2),
            }
        }
    }

    struct Place {
        r: f64,
        /// `∂s` over the step along the bend.
        turn: f64,
        out: [f64; 2],
        across: [f64; 2],
        spring: f64,
        /// Of the spring with `s`.
        change: f64,
        height: f64,
        slope: f64,
        bend: f64,
    }

    impl Place {
        fn split(&self, v: &[f64]) -> [f64; 3] {
            let [c, s] = self.out;
            [c * v[0] + s * v[1], c * v[1] - s * v[0], v[2]]
        }

        fn joined(&self, [out, along, up]: [f64; 3]) -> Vec<f64> {
            let [c, s] = self.out;
            vec![c * out - s * along, s * out + c * along, up]
        }
    }

    impl Pes for BentTube {
        fn evaluate(&mut self, xs: &[f64], _: usize, d: usize, _: u8) -> PesDeriv {
            let places: Vec<Place> = xs.chunks_exact(d).map(|x| self.at(x)).collect();
            let gradient = |p: &Place| {
                let [out, up] = p.across.map(|q| p.spring * q);
                p.joined([out, p.slope * p.turn, up])
            };
            PesDeriv {
                energy: places.iter().map(|p| p.height).collect(),
                gradient: Some(places.iter().flat_map(gradient).collect()),
                hessian: None,
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let p = self.at(x);
            let [out, along, up] = p.split(v);
            let mixed = p.turn * (p.change * p.across[0] - p.slope / p.r);
            let lifted = p.turn * p.change * p.across[1];
            let own = p.bend * p.turn.powi(2) + p.spring * p.across[0] / p.r;
            Ok(DirectionalProduct {
                value: p.joined([
                    p.spring * out + mixed * along,
                    mixed * out + own * along + lifted * up,
                    lifted * along + p.spring * up,
                ]),
                cubic: Vec::new(),
                quartic: Vec::new(),
                ops: 64,
                scale: 1.0,
            })
        }
    }

    pub(crate) fn orbit_of<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
    ) -> (f64, Orbit) {
        let mut orbit = None;
        let rate = crate::cold::cold_ln_kappa_with_orbit(
            pes,
            system,
            beta,
            crate::ColdOptions::default(),
            |coeff, k_count, map| {
                orbit = Some(Orbit::new(coeff, k_count, map));
                Ok(())
            },
        )
        .expect("rate");
        (rate.log_kappa, orbit.expect("orbit"))
    }

    /// The tube is as good as straight, and its spring changes along it. Nothing
    /// across the path is anharmonic by itself, so the part with a leg along the path
    /// is all of `Γ`.
    #[test]
    fn the_hessians_along_a_straight_tube_give_its_whole_first_order() {
        let mut tube = BentTube {
            barrier: 0.02,
            width: 0.9,
            radius: 1e5,
            spring: 0.05,
            swell: 0.6,
        };
        let masses = [20.0 * 1_822.888_486_209; 3];
        let x_ts = tube.top();
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: tube.barrier,
            molecule: false,
            periodic: false,
        };
        let stiffest = (tube.spring * 1.6 / masses[0]).sqrt();
        let settings = PathSettings::default();
        for kelvin in [42.0, 30.0] {
            let beta = 1.0 / (crate::KB_DEFAULT * kelvin);
            let orbit = orbit_of(&mut tube, &system, beta).1;
            let path = Path::Orbit {
                orbit: &orbit,
                held: Held::Nothing,
            };
            let all = path_sum(&mut tube, &system, beta, stiffest, &[], &path, &settings)
                .expect("the whole sum");
            let (part, _) =
                coupling_sum(&mut tube, &system, beta, stiffest, &[], &orbit, &settings)
                    .expect("the part along the path");
            println!("{kelvin} {} {}", all.gamma, part.gamma);
            assert!((all.gamma - part.gamma).abs() < 2e-3);
            assert!(part.gamma.abs() > 0.02);
            assert!(4 * part.hvps < all.hvps);
        }
    }

    /// A barrier that gives products only, or as its own third and fourth
    /// derivatives the differences of these with the shorter step alone.
    struct Differenced {
        barrier: AsymmetricEckart,
        shorter: bool,
    }

    impl Pes for Differenced {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
            self.barrier.evaluate(xs, n, d, deriv)
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let mut along = |shift: f64| self.barrier.directional(&[x[0] + shift], &[1.0]);
            let mut out = along(0.0)?;
            let [here, plus, minus] = [out.value[0], along(STEP)?.value[0], along(-STEP)?.value[0]];
            out.value = vec![here * v[0]];
            (out.cubic, out.quartic) = (Vec::new(), Vec::new());
            if self.shorter {
                let quartic = (plus - 2.0 * here + minus) / STEP.powi(2);
                out.cubic = vec![(plus - minus) / (2.0 * STEP) * v[0].powi(2)];
                out.quartic = vec![quartic * v[0].powi(3)];
            }
            Ok(out)
        }
    }

    /// `Γ` of a barrier top has the change of the frequency besides the diagrams,
    /// and both come from the same derivatives.
    #[test]
    fn the_step_error_of_a_barrier_top_has_the_change_of_its_frequency() {
        let barrier = AsymmetricEckart {
            barrier: 0.02,
            asymptote: -0.02,
            width: 0.25,
            mass: 20.0 * 1837.0,
        };
        let (x, energy) = barrier.top().expect("top");
        let masses = [barrier.mass];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &[x],
            e_ts: energy,
            molecule: false,
            periodic: false,
        };
        let motion = crate::cold::system_motion(&system).expect("motion");
        let motions = generators(&[x], &masses, motion).expect("motions");
        let curvature = (barrier.clone().directional(&[x], &[1.0]))
            .expect("curvature")
            .value[0];
        let omega = (-curvature / barrier.mass).sqrt();
        // At 0.5 the frequency does not change, since `tan ½βω` has its pole there.
        for ratio in [0.3, 0.8] {
            let beta = ratio * std::f64::consts::TAU / omega;
            let [products, shorter] = [false, true].map(|shorter| {
                let mut surface = Differenced {
                    barrier: barrier.clone(),
                    shorter,
                };
                path_sum(
                    &mut surface,
                    &system,
                    beta,
                    omega,
                    &motions,
                    &Path::Saddle(&[x], 1),
                    &PathSettings::default(),
                )
                .expect("sum")
            });
            let change = shorter.gamma - products.gamma;
            let of_flux = shorter.flux - products.flux;
            println!("{ratio} {of_flux:.3e} {:.6e} {change:.6e}", products.step);
            assert!(of_flux.abs() > 0.1 * change.abs(), "{of_flux} {change}");
            assert!(
                (products.step / change - 1.0).abs() < 0.02,
                "{} {change}",
                products.step
            );
            assert_eq!(shorter.step, 0.0);
        }
    }

    /// `½ c x² + quartic x⁴ + kink |x|³`, which gives products only.
    struct AtRest {
        curvature: f64,
        quartic: f64,
        kink: f64,
    }

    impl Pes for AtRest {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, deriv: u8) -> PesDeriv {
            let of = |f: &dyn Fn(f64) -> f64| -> Vec<f64> { xs.iter().map(|x| f(*x)).collect() };
            let Self {
                curvature: c,
                quartic: q,
                kink: k,
            } = *self;
            PesDeriv {
                energy: of(&|x| 0.5 * c * x * x + q * x.powi(4) + k * x.abs().powi(3)),
                gradient: (deriv > 0)
                    .then(|| of(&|x| c * x + 4.0 * q * x.powi(3) + 3.0 * k * x * x.abs())),
                hessian: (deriv > 1).then(|| of(&|x| c + 12.0 * q * x * x + 6.0 * k * x.abs())),
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let hessian = self.evaluate(x, 1, 1, 2).hessian.expect("asked for");
            Ok(DirectionalProduct {
                value: vec![hessian[0] * v[0]],
                cubic: Vec::new(),
                quartic: Vec::new(),
                ops: 1,
                scale: 1.0,
            })
        }
    }

    /// The fourth derivative of `|x|³` is as large as the step is short. What it adds to
    /// `Γ` halves with twice the steps, and the shorter step alone shows a seventh of it.
    #[test]
    fn a_jump_of_the_third_derivative_at_rest_shows_in_the_longer_steps() {
        let (mass, omega) = (1837.0, 0.01);
        let masses = [mass];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &[0.0],
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let motion = crate::cold::system_motion(&system).expect("motion");
        let motions = generators(&[0.0], &masses, motion).expect("motions");
        for (sign, path) in [(1.0, Path::Rest(&[0.0])), (-1.0, Path::Saddle(&[0.0], 1))] {
            let curvature = sign * mass * omega * omega;
            let sum = |kink: f64| {
                let mut surface = AtRest {
                    curvature,
                    quartic: 0.01 * curvature.abs(),
                    kink: kink * curvature.abs(),
                };
                let beta = 2.0 / omega;
                let settings = PathSettings::default();
                path_sum(
                    &mut surface,
                    &system,
                    beta,
                    omega,
                    &motions,
                    &path,
                    &settings,
                )
                .expect("sum")
            };
            let (smooth, kinked) = (sum(0.0), sum(0.01));
            // The difference for a fourth derivative of fourth order is exact.
            for longer in smooth.longer.expect("products only") {
                assert!(longer.abs() < 1e-8, "{longer}");
            }
            let added = [0, 1, 2].map(|at| kinked.with_steps(at) - smooth.gamma);
            println!("{sign} {smooth:?} {added:?} {}", kinked.step);
            assert!(added[0].abs() > 0.004);
            for pair in added.windows(2) {
                assert!((pair[1] / pair[0] - 0.5).abs() < 1e-3, "{added:?}");
            }
            assert!((kinked.step / added[0] + 1.0 / 7.0).abs() < 1e-3);
        }
    }

    fn at_rest(stiffness: f64, x: &[f64], masses: &[f64], beta: f64) -> PathSum {
        at_rest_with(stiffness, x, masses, beta, 0.0, 0)
    }

    fn at_rest_with(
        stiffness: f64,
        x: &[f64],
        masses: &[f64],
        beta: f64,
        noise: f64,
        random: u64,
    ) -> PathSum {
        let masses: Vec<f64> = masses.iter().flat_map(|m| [*m; 3]).collect();
        let rest = Springs::pairs(x.len() / 3)
            .map(|(i, j)| {
                (0..3)
                    .map(|k| (x[3 * i + k] - x[3 * j + k]).powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        let linear = spectral::molecule_is_linear(x, &masses).expect("shape");
        let motions = generators(x, &masses, ExternalMotion::Molecule { linear }).expect("motions");
        let system = ColdSystem {
            masses: &masses,
            x_ts: x,
            e_ts: 0.0,
            molecule: true,
            periodic: false,
        };
        let lightest = masses.iter().copied().fold(f64::INFINITY, f64::min);
        path_sum(
            &mut Springs {
                stiffness,
                rest,
                noise,
                random,
            },
            &system,
            beta,
            (3.0 * stiffness / lightest).sqrt(),
            &motions,
            &Path::Rest(x),
            &PathSettings::default(),
        )
        .expect("sum")
    }

    #[test]
    fn noise_in_the_products_is_in_the_bar() {
        let bent = [0.0, 0.0, 0.0, 1.8, 0.0, 0.0, -0.4, 1.7, 0.0];
        let straight = [0.0, 0.0, 0.0, 1.4, 0.0, 0.0];
        for (x, masses) in [
            (&bent[..], &[29000.0, 1837.0, 1837.0][..]),
            (&straight[..], &[1837.0, 1837.0][..]),
        ] {
            let sum = |noise, random| at_rest_with(0.3, x, masses, 2000.0, noise, random);
            let quiet = sum(0.0, 0);
            assert!(
                noise_bar(&quiet.noise) < 1e-3 * quiet.gamma.abs(),
                "{quiet:?}"
            );
            let (mut squares, mut bars) = (0.0, 0.0);
            let count = 40;
            for draw in 0..count {
                let noisy = sum(1e-5, 1000 + draw);
                let error = noisy.gamma - quiet.gamma;
                let of_noise = noise_bar(&noisy.noise);
                let bar = of_noise + noisy.step.abs() + noisy.beads_bar;
                assert!(error.abs() < bar, "{noisy:?} {quiet:?}");
                squares += error * error;
                bars += of_noise;
            }
            let ratio = bars / count as f64 / (squares / count as f64).sqrt();
            assert!((2.0..6.0).contains(&ratio), "{ratio}");
        }
    }

    /// `V‴` and `V⁗ : G ⊗ G` at the bead `y` with `own = G`, from the Hessians at
    /// four displacements along every eigenvector of `G`.
    fn at_one_bead<P: Pes>(ring: &mut Ring<'_, P>, y: &[f64], own: &[f64]) -> Tensors {
        const STEP: f64 = 0.01;
        let d = y.len();
        let (values, vectors) = linalg::eigh(own, d).unwrap();
        let x = ring.cartesian(y);
        let mut points = x.clone();
        let mut sizes = Vec::new();
        for s in 0..d {
            let along: Vec<f64> = (0..d).map(|i| vectors[i * d + s] / ring.root[i]).collect();
            let size = dot(&along, &along).sqrt();
            sizes.push(size);
            for step in [STEP, -STEP, 2.0 * STEP, -2.0 * STEP] {
                points.extend(x.iter().zip(&along).map(|(x, v)| x + step * v / size));
            }
        }
        let blocks = ring.hessians(&points, 4 * d + 1).unwrap();
        let mut third = vec![0.0; d * d * d];
        let mut fourth = 0.0;
        for s in 0..d {
            for i in 0..d * d {
                let at = |which: usize| blocks[1 + 4 * s + which][i];
                let slope = |k: usize, h: f64| sizes[s] * (at(k) - at(k + 1)) / (2.0 * h);
                let bend = |k: usize, h: f64| {
                    (sizes[s] / h).powi(2) * (at(k) - 2.0 * blocks[0][i] + at(k + 1))
                };
                let slope = (4.0 * slope(0, STEP) - slope(2, 2.0 * STEP)) / 3.0;
                let bend = (4.0 * bend(0, STEP) - bend(2, 2.0 * STEP)) / 3.0;
                for a in 0..d {
                    third[a * d * d + i] += vectors[a * d + s] * slope;
                }
                fourth += values[s] * bend * own[i];
            }
        }
        Tensors { third, fourth }
    }

    /// The sum about the even ring `y` with the derivatives at a few times, and with
    /// those of every bead.
    fn both_ways<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
        y: Vec<f64>,
        doublings: usize,
    ) -> [Diagrams; 2] {
        let d = system.masses.len();
        let n = y.len() / d;
        let motion = ExternalMotion::Molecule { linear: false };
        let motions = generators(system.x_ts, system.masses, motion).unwrap();
        let mut ring = Ring::new(pes, system, beta, n);
        let mut along = PathDerivatives::through(y.clone(), ring.root.clone(), &motions);
        for _ in 0..doublings {
            assert!(along.refine());
        }
        let times = BeadTimes::uniform(n);
        assert_eq!(along.beads(&times).unwrap().len(), y.len());
        let (border, k) = rigid_border(&y, d, &motions).unwrap();
        let blocks = ring.blocks(&y).unwrap();
        let velocity = ring.velocity(&y);
        let mut ring = Loop {
            motions: &motions,
            rest: false,
            at_rest: false,
            expected: 0,
            placed: Placed {
                to_beads: along.to_beads(&times).unwrap(),
                times,
                even: ring.sector(&blocks, -1.0, &border, k),
                odd: ring.sector(&blocks, 1.0, &velocity, 1),
                turn: None,
                y,
            },
            ring,
        };
        let (even, odd) = (
            ring.placed.even.factor().unwrap(),
            ring.placed.odd.factor().unwrap(),
        );
        ring.expected = even.negative + odd.negative - k - 1;
        let few = ring.sum(&mut along).unwrap().0;
        let green = ring.green(&even, &odd);
        let every: Vec<Tensors> = (0..n)
            .map(|k| {
                let y = ring.placed.y[k * d..(k + 1) * d].to_vec();
                at_one_bead(&mut ring.ring, &y, &green.own_coordinates(k, d))
            })
            .collect();
        [few, ring.evaluate(&every, &green).unwrap()]
    }

    fn assert_close([few, every]: [Diagrams; 2], limit: f64) {
        println!("{few:?}\n{every:?}");
        for (a, b) in [
            (few.quartic, every.quartic),
            (few.tadpoles, every.tadpoles),
            (few.sunset, every.sunset),
            (few.jacobian, every.jacobian),
        ] {
            assert!((a - b).abs() < limit, "{few:?} {every:?}");
        }
    }

    /// A barrier in two coordinates whose valley `y = bend · sech²(x)` leaves the line
    /// and comes back.
    struct CurvedValley {
        height: f64,
        stiffness: f64,
        bend: f64,
    }

    impl CurvedValley {
        /// `sech²` with its first four derivatives.
        fn hump(x: f64) -> [f64; 5] {
            let s = x.cosh().powi(-2);
            let first = -2.0 * s * x.tanh();
            let second = (4.0 - 6.0 * s) * s;
            let fourth = (4.0 - 12.0 * s) * second - 12.0 * first * first;
            [s, first, second, (4.0 - 12.0 * s) * first, fourth]
        }
    }

    impl Pes for CurvedValley {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            let mut energy = Vec::new();
            let mut gradient = Vec::new();
            for x in xs.chunks_exact(2) {
                let [s, slope, ..] = Self::hump(x[0]);
                let off = x[1] - self.bend * s;
                energy.push(self.height * s + 0.5 * self.stiffness * off * off);
                gradient.push((self.height - self.stiffness * off * self.bend) * slope);
                gradient.push(self.stiffness * off);
            }
            PesDeriv {
                energy,
                gradient: Some(gradient),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            Ok(self.directional(x, v)?.value)
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let [s, s1, s2, s3, s4] = Self::hump(x[0]);
            let (k, c) = (self.stiffness, self.bend);
            let pull = self.height - k * (x[1] - c * s) * c;
            let kcc = k * c * c;
            let (xx, xy) = (pull * s2 + kcc * s1 * s1, -k * c * s1);
            let (xxx, xxy) = (pull * s3 + 3.0 * kcc * s1 * s2, -k * c * s2);
            let xxxx = pull * s4 + kcc * (4.0 * s1 * s3 + 3.0 * s2 * s2);
            let xxxy = -k * c * s3;
            let [a, b] = [v[0], v[1]];
            Ok(DirectionalProduct {
                value: vec![xx * a + xy * b, xy * a + k * b],
                cubic: vec![xxx * a * a + 2.0 * xxy * a * b, xxy * a * a],
                quartic: vec![xxxx * a.powi(3) + 3.0 * xxxy * a * a * b, xxxy * a.powi(3)],
                ops: 40,
                scale: k * a.hypot(b),
            })
        }
    }

    /// Beads at equal times and at those of the stationary ring have the same limit,
    /// and the second ones are closer to it.
    #[test]
    fn beads_that_follow_the_stationary_ring_settle_earlier() {
        let mut valley = CurvedValley {
            height: 0.02,
            stiffness: 0.12,
            bend: 0.6,
        };
        let system = ColdSystem {
            masses: &[1837.0, 1837.0],
            x_ts: &[0.0, 0.6],
            e_ts: 0.02,
            molecule: false,
            periodic: false,
        };
        let crossover = 2.0 * std::f64::consts::PI / (2.0 * 0.02 / 1837.0_f64).sqrt();
        let beta = 2.5 * crossover;
        let mut orbit = None;
        crate::cold::cold_ln_kappa_with_orbit(
            &mut valley,
            &system,
            beta,
            crate::ColdOptions::default(),
            |coeff, k_count, map| {
                orbit = Some(Orbit::new(coeff, k_count, map));
                Ok(())
            },
        )
        .expect("rate");
        let orbit = orbit.expect("orbit");
        let path = Path::Orbit {
            orbit: &orbit,
            held: Held::Nothing,
        };
        let root = vec![1837.0_f64.sqrt(); 2];
        let mut along = PathDerivatives::along(&orbit, root, &[]);
        for _ in 0..4 {
            assert!(along.refine());
        }
        let [coarse, fine] = [128, 256].map(|n| {
            let mut ring =
                Loop::new(&mut valley, &system, beta, n, &[], &path, &mut along).expect("ring");
            assert!(ring.at_rest);
            let moved = ring.sum(&mut along).expect("sum").0.total();
            let equal = BeadTimes::uniform(n);
            ring.placed = Placed::at(&mut ring.ring, equal, &[], &path, &mut along).expect("beads");
            [moved, ring.sum(&mut along).expect("sum").0.total()]
        });
        let [limit, of_equal] = [0, 1].map(|i| fine[i] + (fine[i] - coarse[i]) / 3.0);
        println!("{coarse:?} {fine:?} {limit} {of_equal}");
        assert!((limit - of_equal).abs() < 1e-4);
        assert!((fine[0] - limit).abs() < 0.5 * (fine[1] - limit).abs());
        let stiffest = (0.12 / 1837.0_f64).sqrt();
        let settings = PathSettings::default();
        let sum = path_sum(&mut valley, &system, beta, stiffest, &[], &path, &settings);
        assert!((sum.expect("sum").gamma - limit).abs() < 1e-3);

        // Rings that end too early give a value only where its size is all that counts.
        let mut at_most = |largest, at_finest| {
            let settings = PathSettings {
                largest,
                at_finest,
                settled: 1e-7,
                ..PathSettings::default()
            };
            path_sum(&mut valley, &system, beta, stiffest, &[], &path, &settings)
        };
        let refusal = at_most(512, None).expect_err("not settled").to_string();
        assert!(refusal.contains("still changes by"), "{refusal}");
        assert!(at_most(512, Some(1e-7)).is_err());
        let rough = at_most(512, Some(0.1)).expect("a rough sum");
        println!("{} {:.1e}", rough.gamma, rough.beads_bar);
        assert!(rough.beads_bar > 1e-7 && rough.beads_bar < 0.1);
        assert!((rough.gamma - limit).abs() < rough.beads_bar);

        // Four beads do not have the one negative mode of the path.
        let mut from_four = |at_finest| {
            let settings = PathSettings {
                minimum_beads: 4,
                stiffest_step: 1e3,
                at_finest,
                ..PathSettings::default()
            };
            path_sum(&mut valley, &system, beta, stiffest, &[], &path, &settings)
        };
        assert!(matches!(from_four(None), Err(SiError::Index { .. })));
        let more = from_four(Some(0.1)).expect("a sum");
        println!("{} {:.1e} {}", more.gamma, more.beads_bar, more.beads);
        assert!((more.gamma - limit).abs() < 1e-3 + more.beads_bar);
    }

    /// A ring that is no orbit: every atom of a chain goes its own way and back.
    #[test]
    fn a_few_times_of_a_bent_ring_give_the_sum_of_all_its_beads() {
        let rest = [
            0.0, 0.0, 0.0, 1.9, 0.0, 0.0, 0.4, 1.7, 0.5, -0.9, 0.6, 1.6_f64,
        ];
        let masses: Vec<f64> = [2000.0, 1837.0, 3000.0, 2500.0_f64]
            .iter()
            .flat_map(|m| [*m; 3])
            .collect();
        let lengths = Springs::pairs(4)
            .map(|(i, j)| {
                let square = |k: usize| (rest[3 * i + k] - rest[3 * j + k]).powi(2);
                (0..3).map(square).sum::<f64>().sqrt()
            })
            .collect();
        let system = ColdSystem {
            masses: &masses,
            x_ts: &rest,
            e_ts: 0.0,
            molecule: true,
            periodic: false,
        };
        let n = 24;
        let y = (0..n * 12)
            .map(|at| {
                let (k, i) = (at / 12, at % 12);
                let angle = std::f64::consts::PI * (k as f64 + 0.5) / n as f64;
                let far = 0.12 * (1.3 * i as f64 + 0.4).sin();
                let twice = 0.03 * (2.1 * i as f64).cos();
                let x = rest[i] + far * angle.cos() + twice * (2.0 * angle).cos();
                x * masses[i].sqrt()
            })
            .collect();
        let mut springs = Springs {
            stiffness: 0.2,
            rest: lengths,
            ..Default::default()
        };
        assert_close(both_ways(&mut springs, &system, 900.0, y, 1), 2e-4);
    }

    /// The orbit of H + CH4 at 300 K, bent out of its line, on a surface with third
    /// and fourth derivatives of its own.
    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn a_few_times_of_the_bent_ring_of_methane_give_the_sum_of_all_its_beads() {
        let _serial = crate::cbe::CBE_TEST_LOCK.lock().expect("CBE test lock");
        let mut pes = crate::cbe::CbePes::open_located().expect("libcbe");
        let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let x_ts: Vec<f64> = std::fs::read(file.join("testdata/cbe_saddle_x.f64"))
            .expect("saddle")
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().expect("eight bytes")))
            .collect();
        let masses = crate::cbe::masses();
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: pes.evaluate(&x_ts, 1, 18, 0).energy[0],
            molecule: true,
            periodic: false,
        };
        let beta = 1.0 / (crate::KB_DEFAULT * 300.0);
        let mut orbit = None;
        crate::cold::cold_ln_kappa_with_orbit(
            &mut pes,
            &system,
            beta,
            crate::ColdOptions::default(),
            |coeff, k_count, map| {
                orbit = Some(Orbit::new(coeff, k_count, map));
                Ok(())
            },
        )
        .expect("rate");
        let orbit = orbit.expect("orbit");
        let n = 32;
        let mut y = Vec::new();
        for k in 0..n {
            let mut x = orbit
                .at(std::f64::consts::PI * (k as f64 + 0.5) / n as f64)
                .expect("orbit");
            // The free hydrogen leaves the axis from its neighbour to the carbon.
            let axis: Vec<f64> = (0..3).map(|i| x[15 + i] - x[3 + i]).collect();
            let least = (0..3).min_by(|&a, &b| axis[a].abs().total_cmp(&axis[b].abs()));
            let least = least.expect("three axes");
            let length = dot(&axis, &axis);
            for i in 0..3 {
                let unit = if i == least { 1.0 } else { 0.0 };
                x[15 + i] += 0.25 * (unit - axis[i] * axis[least] / length);
            }
            y.extend(x.iter().zip(&masses).map(|(x, m)| x * m.sqrt()));
        }
        assert_close(both_ways(&mut pes, &system, beta, y, 1), 2e-3);
    }

    /// The levels of `½k(r−r₀)²` in three dimensions give
    /// `βB/3 − 3B/ω coth(βω/2) + 8B/(βω²)` to first order in `ħ`.
    #[test]
    fn a_diatomic_has_the_quantum_correction_of_its_rotation() {
        let (m1, m2, r, k): (f64, f64, f64, f64) = (1837.0, 2500.0, 1.4, 0.37);
        let mu = m1 * m2 / (m1 + m2);
        let (b, w) = (0.5 / (mu * r * r), (k / mu).sqrt());
        let turned = [0.3, -0.2, 0.1];
        let axis = [0.6, 0.0, 0.8].map(|v| v * r);
        let x = [turned, [0, 1, 2].map(|i| turned[i] + axis[i])].concat();
        for beta in [200.0, 1500.0] {
            let sum = at_rest(k, &x, &[m1, m2], beta);
            let exact =
                beta * b / 3.0 - 3.0 * b / w / (0.5 * beta * w).tanh() + 8.0 * b / (beta * w * w);
            println!("{beta} {sum:?} {exact}");
            assert!((sum.gamma - exact).abs() < 2e-5, "{} {exact}", sum.gamma);
        }
    }

    /// The vibration of `½k(r−r₀)²` has the frequency `ω + 6B²J²/ω`, and `BJ²`
    /// is `1/β` on average.
    #[test]
    fn a_diatomic_vibrates_faster_when_it_rotates() {
        let (m1, m2, r, k): (f64, f64, f64, f64) = (1837.0, 2500.0, 1.4, 0.37);
        let mu = m1 * m2 / (m1 + m2);
        let (b, w) = (0.5 / (mu * r * r), (k / mu).sqrt());
        let x = [0.3, -0.2, 0.1, 0.3 + 0.6 * r, -0.2, 0.1 + 0.8 * r];
        let masses: Vec<f64> = [m1, m2].iter().flat_map(|m| [*m; 3]).collect();
        let motion = ExternalMotion::Molecule { linear: true };
        let motions = generators(&x, &masses, motion).expect("motions");
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x,
            e_ts: 0.0,
            molecule: true,
            periodic: false,
        };
        let mut springs = Springs {
            stiffness: k,
            rest: vec![r],
            ..Default::default()
        };
        for beta in [200.0, 1500.0] {
            let path = Path::Rest(&x);
            let root = masses.iter().map(|m| m.sqrt()).collect();
            let mut along = PathDerivatives::at_rest(&x, root, &motions);
            let mut ring =
                Loop::new(&mut springs, &system, beta, 16, &motions, &path, &mut along).unwrap();
            along.measure(&mut ring.ring, &[linalg::eye(6)]).unwrap();
            let found = ring
                .modes_at_rest(&mut along)
                .and_then(|modes| ring.frequency_shift(beta, &along, &modes, 0))
                .unwrap();
            let exact = 6.0 * b / (beta * w * w);
            println!("{beta} {found} {exact}");
            assert!((found / exact - 1.0).abs() < 1e-4, "{found} {exact}");
        }
    }

    /// In the three distances the volume is `r₁r₂r₃ dr₁dr₂dr₃`. With it the
    /// classical integral over the springs and Wigner's term of order `ħ²` are
    /// those of the harmonic molecule, so `Γ` vanishes at high temperature
    /// although its parts, such as `β/12 (2ΣB − …)` of the asymmetric top, do not.
    #[test]
    fn a_triatomic_of_springs_has_no_correction_at_high_temperature() {
        let x = [0.0, 0.0, 0.0, 1.9, 0.0, 0.0, 0.4, 1.3, 0.5];
        let m = [2000.0, 1837.0, 3000.0];
        let masses: Vec<f64> = m.iter().flat_map(|m| [*m; 3]).collect();
        let moments = spectral::principal_inertia(&x, &masses)
            .expect("moments")
            .moments;
        let b = [0, 1, 2].map(|i| 0.5 / moments[i]);
        let beta = 40.0;
        let top = beta / 12.0
            * (2.0 * (b[0] + b[1] + b[2])
                - b[0] * b[1] / b[2]
                - b[1] * b[2] / b[0]
                - b[2] * b[0] / b[1]);
        // `βω` of the stiffest vibration is below 0.4.
        let sum = at_rest(0.05, &x, &m, beta);
        assert!(sum.gamma.abs() < 0.02 * top, "{} {top}", sum.gamma);
        assert!(sum.diagrams.jacobian.abs() > top, "{sum:?}");
    }
}
