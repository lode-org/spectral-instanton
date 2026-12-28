//! The stationary point behind the geometry of a file.
//!
//! `ln κ` compares the orbit with the saddle, and the orbit does not know the
//! geometry of the file. A distance `d` between that geometry and the saddle
//! changes the vibrations in first order and the energy in second order, so a
//! file with three decimals is off by far more than any error bar of the rate.
//! A golden-rule rate needs the minimum of the reactant in the same
//! way.

use serde::Serialize;

use crate::cbe::{saddle_modes, SaddleModes};
use crate::held::FreeCoordinates;
use crate::line::straighten;
use crate::surrogate::Point;
use crate::spectral::{self, ExternalMotion};
use crate::units::BOHR_TO_ANGSTROM;
use crate::{surrogate, Pes, PesDeriv, Phase, SiError};

/// Largest component of the gradient, in hartree per bohr, of a geometry that
/// is taken as it is, if it is also [`NEGLIGIBLE`].
const STATIONARY_GRADIENT: f64 = 3.0e-11;
/// Distance from the stationary point along a mode, in widths of the ground
/// state of the mode, that changes no rate.
const NEGLIGIBLE: f64 = 1.0e-6;
/// The lengths below hold for a barrier along which the ground state is at most
/// this wide, in bohr. They grow with the width of a softer one.
const ORDINARY_WIDTH: f64 = 1.0;
/// Newton step of an atom, in bohr, that is the last one.
const FOUND: f64 = 1.0e-9;
/// Distance in bohr that an atom may move with the same modes.
const SAME_MODES: f64 = 1.0e-2;
/// Longest step of an atom in bohr. The harmonic surface holds no further.
const LONGEST_STEP: f64 = 0.1;
/// Distance in bohr from the file at which an atom belongs to another structure.
pub(crate) const FARTHEST: f64 = 0.5;
/// Steps in a row that come no closer before the noise of the forces has the
/// last word.
const STALLS: usize = 6;
/// The error of `ln κ` by the largest change that one of these steps makes. Few
/// steps show the noise, and all of them can be small by chance.
const NOISE_FACTOR: f64 = 2.0;
/// Largest error of `ln κ` from a saddle that noisy forces leave uncertain.
const LARGEST_LEFT: f64 = 0.05;
/// Largest component of the gradient, in hartree per bohr, with which a
/// curvature that is not that of a saddle is left to the solver to refuse.
const NEARLY_STATIONARY: f64 = 1.0e-4;
const STEPS: usize = 100;
/// Slope along a mode, in standard deviations of a known noise, that is no
/// slope. One of the modes of a small molecule has a larger one in 20 cases.
const AT_REST: f64 = 3.0;
/// Way of an atom in bohr along a mode, for the change of the curvatures.
const ALONG: f64 = 0.05;

/// What a search looks for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Target {
    Saddle,
    Minimum,
}

impl Target {
    /// Number of its unstable modes.
    fn unstable(self) -> usize {
        usize::from(self == Self::Saddle)
    }

    fn name(self) -> &'static str {
        match self {
            Self::Saddle => "saddle",
            Self::Minimum => "minimum",
        }
    }

    /// The key of the configuration that names the file.
    fn key(self) -> &'static str {
        match self {
            Self::Saddle => "system.geometry",
            Self::Minimum => "model.surfaces.minimum",
        }
    }
}

/// The stationary point that the rates refer to, where it is not the geometry of the file.
#[derive(Clone, Debug, Serialize)]
pub struct StationaryPoint {
    /// Largest distance of an atom from its place in the file.
    pub moved_angstrom: f64,
    /// Its energy minus that of the file.
    pub energy_change_hartree: f64,
    /// Largest component of the gradient at the geometry of the file, with a
    /// linear molecule put on its axis.
    pub gradient_hartree_per_bohr: f64,
    pub coordinates_angstrom: Vec<[f64; 3]>,
    /// Surface calls of the search, which the rows do not count. The products
    /// that an engine makes from forces are in both, as in a row.
    pub forces: u64,
    pub hvps: u64,
}

pub(crate) struct Found {
    pub x: Vec<f64>,
    pub energy: f64,
    gradient: f64,
    forces: u64,
    hvps: u64,
}

impl Found {
    fn unless_at(self, start: &[f64]) -> Option<Self> {
        (self.x != start).then_some(self)
    }

    pub fn shift(&self, coordinates: &[f64], from: &[f64], energy: f64) -> StationaryPoint {
        StationaryPoint {
            moved_angstrom: longest(&difference(coordinates, from)) * BOHR_TO_ANGSTROM,
            energy_change_hartree: self.energy - energy,
            gradient_hartree_per_bohr: self.gradient,
            coordinates_angstrom: coordinates
                .chunks_exact(3)
                .map(|atom| [0, 1, 2].map(|i| atom[i] * BOHR_TO_ANGSTROM))
                .collect(),
            forces: self.forces,
            hvps: self.hvps,
        }
    }
}

/// What a search leaves of the distance to the stationary point where the noise of the
/// forces ends it. Nothing on a smooth surface.
#[derive(Default)]
pub(crate) struct Left {
    remainder: Option<Remainder>,
    /// The saddle with its Hessian, where the search measured one there.
    pub known: Option<Point>,
    /// Products of a search that found no other geometry.
    pub products: u64,
}

struct Remainder {
    target: Target,
    /// Mass-weighted curvatures at the stationary point.
    here: Vec<f64>,
    beyond: Beyond,
    /// Largest distance in energy from the stationary point, in hartree.
    offset: f64,
}

/// How the curvatures change on the way that is left.
enum Beyond {
    /// The curvatures a longer way along each step that came no closer, and the
    /// length of the step by that way.
    Steps(Vec<(Vec<f64>, f64)>),
    /// Their gradients where the slopes are no larger than a known noise.
    Slopes(Slopes),
}

/// `known` and `noise` are ways to the stationary point, in bohr along each
/// coordinate: the one that the last gradient names, and for each component of
/// a gradient the one of its standard deviation.
struct Slopes {
    curvatures: Vec<Vec<f64>>,
    known: Vec<f64>,
    noise: Vec<Vec<f64>>,
}

impl Slopes {
    /// The change of `Σ_k f(λ_k)` on the way that is left, by the derivatives
    /// of `f` at each curvature.
    fn change(&self, derivatives: &[f64]) -> f64 {
        let mut gradient = vec![0.0; self.known.len()];
        for (weight, slope) in derivatives.iter().zip(&self.curvatures) {
            for (sum, value) in gradient.iter_mut().zip(slope) {
                *sum += weight * value;
            }
        }
        let along = |way: &[f64]| -> f64 { gradient.iter().zip(way).map(|(g, x)| g * x).sum() };
        let random: f64 = self.noise.iter().map(|way| along(way).powi(2)).sum();
        along(&self.known).abs() + NOISE_FACTOR * random.sqrt()
    }
}

impl Left {
    /// Error of the logarithm of the rate at `beta`: the changes of the energy
    /// and of the vibrations of the stationary point along the steps that are
    /// left.
    pub fn error(&self, beta: f64) -> Result<f64, SiError> {
        let Some(left) = &self.remainder else {
            return Ok(0.0);
        };
        let sum = |curvatures: &[f64]| -> Result<f64, SiError> {
            curvatures.iter().try_fold(0.0, |sum, curvature| {
                let half = 0.5 * beta * curvature.abs().sqrt();
                let term = if *curvature > 0.0 {
                    spectral::log_two_sinh(half)?
                } else {
                    half
                };
                Ok(sum + term)
            })
        };
        let error = match &left.beyond {
            Beyond::Steps(steps) => {
                let here = sum(&left.here)?;
                let mut vibrations = 0.0_f64;
                for (there, share) in steps {
                    vibrations = vibrations.max((sum(there)? - here).abs() * share);
                }
                NOISE_FACTOR * (vibrations + beta * left.offset)
            }
            Beyond::Slopes(slopes) => {
                let derivatives: Vec<f64> = (left.here.iter())
                    .map(|curvature| {
                        let frequency = curvature.abs().sqrt();
                        let half = 0.5 * beta * frequency;
                        let by_frequency = 0.5 * beta * curvature.signum();
                        let bound = if *curvature > 0.0 { half.tanh() } else { 1.0 };
                        by_frequency / (bound * 2.0 * frequency)
                    })
                    .collect();
                slopes.change(&derivatives) + beta * left.offset
            }
        };
        if error <= LARGEST_LEFT {
            return Ok(error);
        }
        Err(SiError::runtime(format!(
            "the forces of this surface are too noisy to find the {}: the logarithm of the rate \
             stays uncertain by {error:.2}, and at most {LARGEST_LEFT} is accepted. Tighter \
             convergence of the engine can help",
            left.target.name()
        )))
    }
}

/// The stationary point next to the geometry of a file, where it is another
/// geometry.
pub(crate) struct Search {
    pub found: Option<Found>,
    pub left: Left,
}

impl Search {
    /// The geometry of the file as it stands, after `products` at it.
    fn as_given(products: u64) -> Self {
        Self {
            found: None,
            left: Left {
                products,
                ..Left::default()
            },
        }
    }
}

/// Slope along each mode in mass-weighted coordinates.
fn slopes(vectors: &[Vec<f64>], gradient: &[f64], masses: &[f64]) -> Vec<f64> {
    (vectors.iter())
        .map(|mode| {
            (mode.iter().zip(gradient).zip(masses))
                .map(|((component, slope), mass)| component * slope / mass.sqrt())
                .sum()
        })
        .collect()
}

/// `½ gᵀ|H|⁻¹g`, the distance in energy from the stationary point of the
/// harmonic surface with the mass-weighted curvatures `values` along `vectors`.
pub(super) fn strain(
    values: &[f64],
    vectors: &[Vec<f64>],
    gradient: &[f64],
    masses: &[f64],
) -> f64 {
    offset(values, &slopes(vectors, gradient, masses))
}

fn offset(values: &[f64], slopes: &[f64]) -> f64 {
    (slopes.iter().zip(values))
        .filter(|(slope, _)| **slope != 0.0)
        .map(|(slope, curvature)| 0.5 * slope * slope / curvature.abs())
        .sum()
}

/// The Newton step to the stationary point of the harmonic surface, and the
/// distance in energy `½ gᵀ|H|⁻¹g` from it.
pub(super) fn newton_step(
    modes: &SaddleModes,
    gradient: &[f64],
    masses: &[f64],
) -> (Vec<f64>, f64) {
    let slopes = slopes(&modes.vectors, gradient, masses);
    let mut step = vec![0.0; masses.len()];
    for ((slope, curvature), mode) in slopes.iter().zip(&modes.values).zip(&modes.vectors) {
        for ((moved, component), mass) in step.iter_mut().zip(mode).zip(masses) {
            *moved -= component * slope / (curvature * mass.sqrt());
        }
    }
    (step, offset(&modes.values, &slopes))
}

/// Largest slope along a mode, in standard deviations of the `noise` of each
/// component of the gradient.
fn above_noise(modes: &SaddleModes, gradient: &[f64], masses: &[f64], noise: f64) -> f64 {
    (slopes(&modes.vectors, gradient, masses)
        .iter()
        .zip(&modes.vectors))
    .map(|(slope, mode)| {
        let spread: f64 = (mode.iter().zip(masses)).map(|(v, m)| v * v / m).sum();
        slope.abs() / (noise * spread.sqrt())
    })
    .fold(0.0, f64::max)
}

/// The gradients of the curvatures at `x`, from two forces along each mode.
fn change_of_curvatures<P: Pes>(
    pes: &mut P,
    x: &[f64],
    gradient: &[f64],
    modes: &SaddleModes,
    masses: &[f64],
) -> Result<Vec<Vec<f64>>, SiError> {
    let along = |mode: &Vec<f64>| -> Result<Vec<f64>, SiError> {
        let way: Vec<f64> = (mode.iter().zip(masses))
            .map(|(v, m)| v / m.sqrt())
            .collect();
        let far = ALONG / longest(&way);
        let mut change: Vec<f64> = gradient.iter().map(|value| -2.0 * value).collect();
        for side in [-far, far] {
            let there: Vec<f64> = x.iter().zip(&way).map(|(x, way)| x + side * way).collect();
            for (sum, value) in change.iter_mut().zip(pes.settled(&there)?.1) {
                *sum += value;
            }
        }
        change.iter_mut().for_each(|value| *value /= far * far);
        Ok(change)
    };
    modes.vectors.iter().map(along).collect()
}

/// A surface that has only a Hessian.
struct Curved<'a>(&'a [f64]);

impl Pes for Curved<'_> {
    fn evaluate(&mut self, _: &[f64], n_geom: usize, _: usize, _: u8) -> PesDeriv {
        PesDeriv {
            energy: vec![f64::NAN; n_geom],
            gradient: None,
            hessian: None,
        }
    }

    fn product(&mut self, _: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let row = |row: &[f64]| row.iter().zip(v).map(|(h, v)| h * v).sum();
        Ok(self.0.chunks_exact(v.len()).map(row).collect())
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }
}

/// A step of the search.
struct Step {
    moved: Vec<f64>,
    offset: f64,
    /// It is the step of Newton's method at full length.
    newton: bool,
}

/// [`newton_step`] down along all modes, or up along one of them for a saddle,
/// so that it leads there also from where the curvature is another one. No atom
/// moves further than [`LONGEST_STEP`].
fn step_to(
    target: Target,
    modes: &SaddleModes,
    gradient: &[f64],
    masses: &[f64],
    longest: impl Fn(&[f64]) -> f64,
) -> Step {
    let values = &modes.values;
    let slopes = slopes(&modes.vectors, gradient, masses);
    // Of several unstable modes the one with the largest force leads along the
    // reaction. The bends across a line of atoms can be unstable too, and
    // their force is zero by symmetry.
    let up = (0..values.len())
        .filter(|k| values[*k] < 0.0)
        .max_by(|a, b| slopes[*a].abs().total_cmp(&slopes[*b].abs()))
        .or_else(|| (0..values.len()).min_by(|a, b| values[*a].total_cmp(&values[*b])))
        .filter(|_| target == Target::Saddle);
    let mut moved = vec![0.0; masses.len()];
    let mut newton = unstable(modes) == target.unstable();
    // A soft mode far from its minimum must not use up the length of the others.
    let mut shorten = |step: &mut [f64]| {
        let length = longest(step);
        if length > LONGEST_STEP {
            newton = false;
            step.iter_mut()
                .for_each(|value| *value *= LONGEST_STEP / length);
        }
    };
    for (k, mode) in modes.vectors.iter().enumerate() {
        if slopes[k] == 0.0 {
            continue;
        }
        let size = values[k].abs();
        let along = slopes[k] / if Some(k) == up { size } else { -size };
        let mut part: Vec<f64> = (mode.iter().zip(masses))
            .map(|(component, mass)| along * component / mass.sqrt())
            .collect();
        shorten(&mut part);
        for (moved, part) in moved.iter_mut().zip(part) {
            *moved += part;
        }
    }
    shorten(&mut moved);
    Step {
        moved,
        offset: offset(&modes.values, &slopes),
        newton,
    }
}

/// Distance from the stationary point along a mode with this slope and frequency
/// in mass-weighted coordinates, in widths `(2ω)^-½` of its ground state.
fn widths(slope: f64, frequency: f64) -> f64 {
    slope.abs() * std::f64::consts::SQRT_2 / frequency.powf(1.5)
}

/// Whether the harmonic surface has its stationary point here, as far as a rate
/// can tell.
fn is_negligible(modes: &SaddleModes, gradient: &[f64], masses: &[f64]) -> bool {
    let slopes = slopes(&modes.vectors, gradient, masses);
    (slopes.iter().zip(&modes.values)).all(|(slope, curvature)| {
        *slope == 0.0 || widths(*slope, curvature.abs().sqrt()) <= NEGLIGIBLE
    })
}

/// How much longer the lengths of the search are for this barrier.
fn room(modes: &SaddleModes, masses: &[f64], longest: impl Fn(&[f64]) -> f64) -> f64 {
    let along = (0..modes.values.len())
        .filter(|k| modes.values[*k] < 0.0)
        .min_by(|a, b| modes.values[*a].total_cmp(&modes.values[*b]));
    let Some(along) = along else {
        return 1.0;
    };
    let width = (2.0 * modes.values[along].abs().sqrt()).sqrt().recip();
    let state: Vec<f64> = (modes.vectors[along].iter().zip(masses))
        .map(|(component, mass)| width * component / mass.sqrt())
        .collect();
    (longest(&state) / ORDINARY_WIDTH).max(1.0)
}

fn difference(x: &[f64], y: &[f64]) -> Vec<f64> {
    x.iter().zip(y).map(|(x, y)| x - y).collect()
}

/// Longest displacement of an atom.
fn longest(step: &[f64]) -> f64 {
    let length = |atom: &[f64]| atom.iter().map(|value| value * value).sum::<f64>().sqrt();
    step.chunks(3).map(length).fold(0.0, f64::max)
}

fn unstable(modes: &SaddleModes) -> usize {
    modes.values.iter().filter(|value| **value < 0.0).count()
}

/// The last steps of a search that come no closer.
#[derive(Default)]
struct Stall {
    /// The modes were made again for it.
    fresh: bool,
    steps: Vec<Vec<f64>>,
    offset: f64,
}

/// The stationary point next to `start`. That is `start` itself where it is
/// stationary, or where its curvature is that of another one and the solver
/// says so. With `free`, the coordinates are those that are kept beside fixed
/// ones, and three of them need not belong to one atom. `slowest` is the
/// frequency `2π k T` at the lowest temperature: a barrier with its crossover
/// there is the softest that has an orbit. Without a limit a small gradient is
/// enough.
///
/// `noise` is the known standard deviation of each component of a gradient, or
/// zero. The search then ends where the slopes are no larger, and hands out the
/// whole Hessian if it has the one there. A surface with more noise than that is
/// searched like one whose noise is not known.
#[allow(clippy::too_many_arguments)]
pub(crate) fn locate<P: Pes>(
    target: Target,
    pes: &mut P,
    start: &[f64],
    masses: &[f64],
    molecule: bool,
    periodic: bool,
    free: Option<&FreeCoordinates>,
    slowest: f64,
    noise: f64,
) -> Result<Search, SiError> {
    locate_within(
        FARTHEST, target, pes, start, masses, molecule, periodic, free, slowest, noise,
    )
}

/// [`locate`] for a start from which an atom can be up to `most` bohr away.
pub(crate) fn locate_within<P: Pes>(
    most: f64,
    target: Target,
    pes: &mut P,
    start: &[f64],
    masses: &[f64],
    molecule: bool,
    periodic: bool,
    free: Option<&FreeCoordinates>,
    slowest: f64,
    noise: f64,
) -> Result<Search, SiError> {
    pes.set_phase(Phase::Saddle);
    let longest = |step: &[f64]| match free {
        Some(free) => longest(&free.direction(step)),
        None => longest(step),
    };
    let motion = |x: &mut [f64]| -> Result<ExternalMotion, SiError> {
        if !molecule || periodic {
            return Ok(spectral::external_motion(molecule, periodic, false));
        }
        straighten(x)?;
        let linear = spectral::molecule_is_linear(x, masses)?;
        Ok(ExternalMotion::Molecule { linear })
    };
    let mut x = start.to_vec();
    let mut frame = motion(&mut x)?;
    let mut forces = 1;
    let answer = |pes: &mut P, x: &[f64]| -> Result<(f64, Vec<f64>), SiError> {
        let (energy, gradient) = pes.settled(x)?;
        Ok(if noise > 0.0 {
            (energy, surrogate::allowed(x, gradient))
        } else {
            (energy, gradient)
        })
    };
    let (mut energy, mut gradient) = answer(pes, &x)?;
    let given = gradient.iter().fold(0.0_f64, |a, g| a.max(g.abs()));
    let small = given <= STATIONARY_GRADIENT && x == start;
    let lightest = masses.iter().copied().fold(f64::INFINITY, f64::min);
    // This needs no curvature, and it is so at all but the lowest temperatures.
    if small && widths(given / lightest.sqrt(), slowest) <= NEGLIGIBLE {
        return Ok(Search::as_given(0));
    }
    let (key, name) = (target.key(), target.name());
    let missed = |why: String| {
        SiError::value(format!(
            "{key} is no {name} of this surface: the largest component of its gradient is \
             {given:.1e} hartree/bohr. {why}. Optimise the {name} on this surface first"
        ))
    };
    let mut whole = None;
    let mut modes_at = |pes: &mut P, x: &[f64], gradient: &[f64], frame| {
        if noise == 0.0 {
            return saddle_modes(pes, x, masses, frame);
        }
        let mut products = 0;
        let hessian = surrogate::hessian_of(pes, x, gradient, &mut products)?;
        let mut modes = saddle_modes(&mut Curved(&hessian), x, masses, frame)?;
        modes.products = products;
        whole = Some(hessian);
        Ok(modes)
    };
    let mut modes = modes_at(pes, &x, &gradient, frame)?;
    let mut hvps = modes.products;
    if small && is_negligible(&modes, &gradient, masses) {
        return Ok(Search::as_given(hvps));
    }
    let room = match target {
        Target::Saddle => room(&modes, masses, longest),
        Target::Minimum => 1.0,
    };
    let longest = |step: &[f64]| longest(step) / room;
    let farthest = |x: &[f64], y: &[f64]| longest(&difference(x, y));
    let accepted = FARTHEST * room * BOHR_TO_ANGSTROM;
    if unstable(&modes) != target.unstable() && given <= NEARLY_STATIONARY {
        // Off its axis a linear molecule with two unstable bends has one, for
        // the other one counts as a rotation there.
        let on_axis = Found {
            x,
            energy,
            gradient: given,
            forces,
            hvps,
        };
        return Ok(Search {
            found: on_axis.unless_at(start),
            left: Left {
                products: hvps,
                ..Left::default()
            },
        });
    }
    if target == Target::Saddle && unstable(&modes) == 0 {
        return Err(missed("It curves up in every direction there".into()));
    }
    let mut of_modes = x.clone();
    let mut best = (f64::INFINITY, x.clone(), energy);
    let mut stall = Stall::default();
    let mut again = false;
    let mut converged = false;
    let mut at_rest = false;
    for _ in 0..STEPS {
        // A step can put a molecule on its axis, and its bend is no rotation from there on.
        let onto_axis = frame == ExternalMotion::Molecule { linear: false }
            && spectral::molecule_is_linear(&x, masses)?;
        if again || onto_axis || farthest(&x, &of_modes) > SAME_MODES {
            again = false;
            frame = motion(&mut x)?;
            modes = modes_at(pes, &x, &gradient, frame)?;
            hvps += modes.products;
            of_modes.clone_from(&x);
        }
        let Step {
            moved: step,
            offset,
            newton,
        } = step_to(target, &modes, &gradient, masses, longest);
        let length = longest(&step);
        if !length.is_finite() {
            return Err(missed("The search for one met a flat direction".into()));
        }
        let flat = noise > 0.0 && above_noise(&modes, &gradient, masses, noise) <= AT_REST;
        let from_modes = farthest(&x, &of_modes);
        if !newton && (from_modes > 2.0 * length || flat && from_modes > 0.0) {
            // What is left is shorter than the way from the place of these modes. A soft
            // mode can curve the other way here, and the step then leads away.
            again = true;
            continue;
        }
        if !newton && (flat || length <= FOUND) {
            return Err(missed(format!(
                "The search for one ended where the surface curves down in {} directions",
                unstable(&modes)
            )));
        }
        if newton && flat {
            best = (offset, x.clone(), energy);
            at_rest = true;
            break;
        }
        if newton {
            if offset < 0.5 * best.0 {
                best = (offset, x.clone(), energy);
                stall = Stall::default();
            } else if !stall.fresh && x != of_modes {
                // The modes of another geometry can be the reason.
                again = true;
                stall.fresh = true;
                continue;
            } else {
                stall.steps.push(step.clone());
                stall.offset = stall.offset.max(offset);
                if stall.steps.len() == STALLS {
                    break;
                }
            }
            if length <= FOUND {
                // This step changes no digit of the energy.
                converged = true;
            }
        }
        for (value, moved) in x.iter_mut().zip(&step) {
            *value += moved;
        }
        if converged {
            best = (offset, x.clone(), energy);
            break;
        }
        if farthest(&x, start) > 2.0 * most {
            return Err(missed(format!(
                "The search for one went {:.2} angstrom away from it",
                2.0 * accepted
            )));
        }
        forces += 1;
        (energy, gradient) = answer(pes, &x)?;
    }
    let stalled = !at_rest && stall.steps.len() == STALLS;
    if !converged && !at_rest && !stalled {
        return Err(missed(format!(
            "The search for one had no end after {STEPS} steps"
        )));
    }
    let (offset, mut x, energy) = best;
    let distance = farthest(&x, start);
    if distance > most {
        return Err(missed(format!(
            "The search for one ended {:.2} angstrom away from it, and at most {accepted:.2} is \
             accepted",
            distance * room * BOHR_TO_ANGSTROM
        )));
    }
    let mut left = Left::default();
    if stalled {
        let mut curvatures = |x: &[f64]| -> Result<Vec<f64>, SiError> {
            let modes = saddle_modes(pes, x, masses, frame)?;
            hvps += modes.products;
            Ok(modes.values)
        };
        let here = curvatures(&x)?;
        let mut beyond = Vec::with_capacity(STALLS);
        for step in &stall.steps {
            let share = longest(step) / SAME_MODES;
            let there: Vec<f64> = (x.iter().zip(step))
                .map(|(x, step)| x + step / share)
                .collect();
            beyond.push((curvatures(&there)?, share));
        }
        left.remainder = Some(Remainder {
            target,
            here,
            beyond: Beyond::Steps(beyond),
            offset: stall.offset,
        });
    }
    if at_rest {
        let curvatures = change_of_curvatures(pes, &x, &gradient, &modes, masses)?;
        forces += 2 * curvatures.len() as u64;
        let mut one = vec![0.0; x.len()];
        let noise = (0..x.len())
            .map(|i| {
                one.fill(0.0);
                one[i] = noise;
                newton_step(&modes, &one, masses).0
            })
            .collect();
        left.remainder = Some(Remainder {
            target,
            here: modes.values.clone(),
            beyond: Beyond::Slopes(Slopes {
                curvatures,
                known: newton_step(&modes, &gradient, masses).0,
                noise,
            }),
            offset,
        });
        left.known = whole.filter(|_| x == of_modes).map(|hessian| Point {
            x: x.clone(),
            energy,
            gradient,
            hessian: Some(hessian),
        });
    }
    left.products = hvps;
    motion(&mut x)?;
    let found = Found {
        x,
        energy,
        gradient: given,
        forces,
        hvps,
    };
    Ok(Search {
        found: found.unless_at(start),
        left,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cbe::AMU;
    use crate::held::FreeSurface;
    use crate::{PesDeriv, KB_DEFAULT};

    /// Barrier of an atom along x with a stiff and a soft mode across it. The
    /// soft one gets stiffer along x, and every gradient has an error of up to
    /// `noise` that jumps with the geometry.
    struct Rough {
        noise: f64,
    }

    const HEIGHT: f64 = 0.015;
    const WIDTH: f64 = 0.7;
    const ACROSS: [f64; 2] = [0.2, 0.05];
    const STIFFER: f64 = 0.04;
    /// `2π k T` at 100 K.
    const WARM: f64 = 2.0e-3;

    impl Rough {
        fn curvatures(x: &[f64]) -> [f64; 4] {
            let t = (x[0] / WIDTH).tanh();
            let top = HEIGHT * (1.0 - t * t);
            [
                2.0 * top * (3.0 * t * t - 1.0) / (WIDTH * WIDTH),
                ACROSS[0],
                ACROSS[1] + STIFFER * x[0],
                STIFFER * x[2],
            ]
        }

        fn error(&self, x: &[f64], component: u64) -> f64 {
            let mut bits = x.iter().fold(component, |hash, x| {
                (hash ^ x.to_bits())
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .rotate_left(29)
            });
            bits ^= bits >> 31;
            bits = bits.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            self.noise * (2.0 * (bits >> 11) as f64 / (1_u64 << 53) as f64 - 1.0)
        }
    }

    impl Pes for Rough {
        fn evaluate(&mut self, x: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            let t = (x[0] / WIDTH).tanh();
            let top = HEIGHT * (1.0 - t * t);
            let soft = ACROSS[1] + STIFFER * x[0];
            let mut gradient = vec![
                -2.0 * top * t / WIDTH + 0.5 * STIFFER * x[2] * x[2],
                ACROSS[0] * x[1],
                soft * x[2],
            ];
            for (i, value) in gradient.iter_mut().enumerate() {
                *value += self.error(x, i as u64);
            }
            PesDeriv {
                energy: vec![top + 0.5 * (ACROSS[0] * x[1] * x[1] + soft * x[2] * x[2])],
                gradient: Some(gradient),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let [xx, yy, zz, xz] = Self::curvatures(x);
            Ok(vec![
                xx * v[0] + xz * v[2],
                yy * v[1],
                zz * v[2] + xz * v[0],
            ])
        }

        fn whole_hessian(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
            let [xx, yy, zz, xz] = Self::curvatures(x);
            Ok(Some(vec![xx, 0.0, xz, 0.0, yy, 0.0, xz, 0.0, zz]))
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// The top of a wide barrier, with noise in the gradient along it.
    struct Wide {
        curvature: f64,
        noise: f64,
    }

    impl Pes for Wide {
        fn evaluate(&mut self, x: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            let c = [-self.curvature, 4.0 * self.curvature, 25.0 * self.curvature];
            let mut gradient: Vec<f64> = c.iter().zip(x).map(|(c, x)| c * x).collect();
            gradient[0] += Rough { noise: self.noise }.error(x, 0);
            PesDeriv {
                energy: vec![0.5 * c.iter().zip(x).map(|(c, x)| c * x * x).sum::<f64>()],
                gradient: Some(gradient),
                hessian: None,
            }
        }

        fn product(&mut self, _: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            Ok(vec![
                -self.curvature * v[0],
                4.0 * self.curvature * v[1],
                25.0 * self.curvature * v[2],
            ])
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// The surface with all energies divided by `soft`.
    struct Softer {
        surface: Rough,
        soft: f64,
    }

    impl Pes for Softer {
        fn evaluate(&mut self, x: &[f64], n: usize, d: usize, order: u8) -> PesDeriv {
            let mut point = self.surface.evaluate(x, n, d, order);
            let values = point.energy.iter_mut();
            for value in values.chain(point.gradient.iter_mut().flatten()) {
                *value /= self.soft;
            }
            point
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let product = self.surface.product(x, v)?;
            Ok(product.iter().map(|value| value / self.soft).collect())
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// Barrier or well along x with a soft mode across it that is stable there
    /// and not at `x > 2e-4`.
    struct Turning(Target);

    impl Turning {
        fn curvatures(&self, x: &[f64]) -> [f64; 3] {
            let along = match self.0 {
                Target::Saddle => -0.06,
                Target::Minimum => 0.06,
            };
            [along, 0.2, 1.0e-5 - 0.05 * x[0]]
        }
    }

    impl Pes for Turning {
        fn evaluate(&mut self, x: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            let c = self.curvatures(x);
            let energy = 0.5 * (0..3).map(|i| c[i] * x[i] * x[i]).sum::<f64>();
            PesDeriv {
                energy: vec![energy],
                gradient: Some(vec![
                    c[0] * x[0] - 0.025 * x[2] * x[2],
                    c[1] * x[1],
                    c[2] * x[2],
                ]),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let c = self.curvatures(x);
            let mixed = -0.05 * x[2];
            Ok(vec![
                c[0] * v[0] + mixed * v[2],
                c[1] * v[1],
                c[2] * v[2] + mixed * v[0],
            ])
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    #[test]
    fn a_mode_that_is_unstable_only_at_the_file_does_not_refuse_it() {
        for target in [Target::Saddle, Target::Minimum] {
            // The first file has no force along the soft mode, the second a small one.
            for off in [0.0, 1.0e-5] {
                let start = [0.008, 0.0, off];
                let surface = &mut Turning(target);
                let search = locate(
                    target, surface, &start, &[AMU; 3], false, false, None, WARM, 0.0,
                );
                let found = search.expect("search").found.expect("another geometry");
                assert!(found.x.iter().all(|x| x.abs() < 1.0e-8), "{:?}", found.x);
                assert!(found.forces < 10, "{} forces", found.forces);
            }
        }
    }

    fn search(noise: f64, start: [f64; 3]) -> Result<Search, SiError> {
        let masses = [AMU; 3];
        let surface = &mut Rough { noise };
        locate(
            Target::Saddle,
            surface,
            &start,
            &masses,
            false,
            false,
            None,
            WARM,
            0.0,
        )
    }

    /// [`search`] with the standard deviation of the noise given.
    fn search_in(noise: f64, given: f64, start: [f64; 3]) -> Result<Search, SiError> {
        let masses = [AMU; 3];
        let surface = &mut Rough { noise };
        locate(
            Target::Saddle,
            surface,
            &start,
            &masses,
            false,
            false,
            None,
            WARM,
            given,
        )
    }

    /// With `soft` the masses are larger and the energies and temperatures smaller,
    /// and every part of `ln κ` stays. The gradient of the last one is 4e-15.
    #[test]
    fn a_softer_surface_has_the_same_saddle() {
        let start = [0.01, 0.0, 0.02];
        let beta = 1.0 / (KB_DEFAULT * 200.0);
        for noise in [0.0, 1.0e-6] {
            let search = |soft: f64| {
                let surface = &mut Softer {
                    surface: Rough { noise },
                    soft,
                };
                let (masses, slowest) = ([AMU * soft; 3], WARM / soft);
                let target = Target::Saddle;
                locate(
                    target, surface, &start, &masses, false, false, None, slowest, 0.0,
                )
                .expect("search")
            };
            let known = search(1.0);
            let error = known.left.error(beta).expect("error");
            let known = known.found.expect("another geometry");
            for soft in [1.0e6, 1.0e9, 1.0e12] {
                let now = search(soft);
                let left = now.left.error(beta * soft).expect("error");
                // The noise is another one with each last digit of the geometry.
                assert!(
                    left <= 10.0 * error && error <= 10.0 * left,
                    "{soft:e}: {left}"
                );
                let now = now.found.expect("another geometry");
                assert!(now.forces <= 30, "{soft:e}: {}", now.forces);
                for (now, known) in now.x.iter().zip(&known.x) {
                    assert!((now - known).abs() <= 1.0e-8 + 1.0e2 * noise, "{soft:e}");
                }
            }
        }
    }

    /// A light atom on a barrier where its ground state is 52 bohr wide. The file
    /// is one bohr beside the saddle, and then less than a millionth of the width.
    #[test]
    fn a_wide_barrier_has_a_wide_search() {
        let omega = 1.0e-7_f64;
        let surface = |noise: f64| Wide {
            curvature: AMU * omega * omega,
            noise,
        };
        let search = |noise: f64, x: f64| {
            let start = [x, 0.0, 0.0];
            let (target, pes) = (Target::Saddle, &mut surface(noise));
            locate(
                target, pes, &start, &[AMU; 3], false, false, None, omega, 0.0,
            )
            .expect("search")
        };
        let found = search(0.0, 1.0).found.expect("another geometry");
        assert!(found.x[0].abs() < 1.0e-6, "{}", found.x[0]);
        assert!(found.forces < 10, "{} forces", found.forces);
        assert!(search(0.0, 1.0e-6).found.is_none());
        let slope = AMU * omega * omega;
        let left = search(1.0e-3 * slope, 1.0).left;
        let error = left.error(std::f64::consts::TAU / omega).expect("error");
        assert!(error > 0.0 && error < 1.0e-3, "{error}");
    }

    /// Points in all directions at up to `farthest` bohr.
    fn starts(farthest: f64) -> impl Iterator<Item = [f64; 3]> {
        (0..200).map(move |i| {
            let i = f64::from(i);
            let cosine = 1.0 - 2.0 * (i * 0.618_034).fract();
            let sine = (1.0 - cosine * cosine).sqrt();
            let turn = i * 2.4;
            let far = farthest * (i * 0.754_878).fract();
            [
                far * cosine,
                far * sine * turn.cos(),
                far * sine * turn.sin(),
            ]
        })
    }

    #[test]
    fn a_file_within_the_stated_distance_leads_to_the_saddle() {
        for start in starts(FARTHEST) {
            let along = Rough::curvatures(&start)[0];
            match search(0.0, start) {
                Ok(found) => {
                    let x = found.found.map_or(start.to_vec(), |saddle| saddle.x);
                    assert!(longest(&x) < 1.0e-9, "{start:?} {x:?}");
                    assert_eq!(found.left.error(1.0e3).expect("error"), 0.0);
                }
                Err(error) => {
                    let reason = error.to_string();
                    assert!(along > -1.0e-3, "{start:?} {reason}");
                    assert!(reason.contains("curves up in every direction"), "{reason}");
                }
            }
        }
    }

    /// Two bends across a line of atoms can be the softest modes, without a
    /// force.
    #[test]
    fn the_search_goes_up_along_the_unstable_mode_with_a_force() {
        let unit = |k: usize| (0..3).map(|i| f64::from(u8::from(i == k))).collect();
        let modes = SaddleModes {
            mode: unit(0),
            values: vec![-0.3, -0.2, 0.5],
            vectors: vec![unit(0), unit(1), unit(2)],
            products: 0,
            enclosure: None,
        };
        let step = step_to(
            Target::Saddle,
            &modes,
            &[0.0, 0.01, 0.02],
            &[1.0; 3],
            longest,
        );
        assert!(!step.newton);
        let expected = [0.0, 0.05, -0.04];
        for (moved, expected) in step.moved.iter().zip(expected) {
            assert!((moved - expected).abs() < 1.0e-15, "{:?}", step.moved);
        }
        let far = step_to(
            Target::Saddle,
            &modes,
            &[0.0, 0.01, 4.0],
            &[1.0; 3],
            longest,
        )
        .moved;
        assert!((longest(&far) - LONGEST_STEP).abs() < 1.0e-15);
        assert!(
            far[1] > 0.04,
            "the long step along the other mode is cut alone"
        );
    }

    #[test]
    fn a_refusal_says_where_the_search_ended() {
        let start = [0.3, 0.45, 0.0];
        let reason = search(0.0, start).err().expect("too far").to_string();
        assert!(reason.contains("ended 0.29 angstrom away"), "{reason}");
        assert!(reason.contains("at most 0.26"), "{reason}");
    }

    const BETA: f64 = 1.0 / (KB_DEFAULT * 200.0);

    /// `ln κ` changes with the saddle by the energy and the vibrations there.
    fn reference(x: &[f64]) -> f64 {
        let [xx, yy, zz, _] = Rough::curvatures(x).map(|c| 0.5 * BETA * (c.abs() / AMU).sqrt());
        let energy = Rough { noise: 0.0 }.evaluate(x, 1, 3, 0).energy[0];
        xx + (2.0 * yy.sinh()).ln() + (2.0 * zz.sinh()).ln() + BETA * (energy - HEIGHT).abs()
    }

    #[test]
    fn a_known_noise_ends_the_search_early_with_an_error_that_holds() {
        for noise in [1.0e-7, 1.0e-6, 1.0e-5] {
            let given = noise / 3.0_f64.sqrt();
            let (mut outside, mut calls, mut largest) = (0, 0, 0.0_f64);
            for start in starts(0.01) {
                let search = search_in(noise, given, start).expect("saddle");
                assert!(matches!(
                    search.left.remainder.as_ref().map(|left| &left.beyond),
                    Some(Beyond::Slopes(_))
                ));
                let error = search.left.error(BETA).expect("error");
                let (x, forces) =
                    (search.found).map_or((start.to_vec(), 0), |found| (found.x, found.forces));
                let missed = (reference(&x) - reference(&[0.0; 3])).abs();
                assert!(missed <= 2.0 * error, "{noise} {start:?}: {missed} {error}");
                outside += usize::from(missed > error);
                calls = calls.max(forces);
                largest = largest.max(error);
            }
            assert!(outside <= 10, "{noise}: {outside} of 200");
            assert!(calls <= 14, "{noise}: {calls} forces");
            assert!(largest < 3.0e3 * noise, "{noise}: {largest}");
        }
    }

    #[test]
    fn a_file_at_the_saddle_hands_out_the_hessian_of_the_search() {
        let search = search_in(1.0e-7, 1.0e-6, [0.0; 3]).expect("saddle");
        assert!(search.found.is_none());
        let saddle = search.left.known.expect("Hessian");
        assert_eq!(saddle.x, [0.0; 3]);
        assert!(saddle.hessian.is_some());
        // More noise than was said ends the search as if none had been.
        let search = search_in(1.0e-4, 1.0e-8, [0.0; 3]).expect("saddle");
        assert!(search.left.known.is_none());
        assert!(matches!(
            search.left.remainder.map(|left| left.beyond),
            Some(Beyond::Steps(_))
        ));
    }

    #[test]
    fn the_error_holds_the_distance_that_noise_leaves() {
        for noise in [1.0e-7, 1.0e-6, 1.0e-5] {
            let mut largest = 0.0_f64;
            let mut outside = 0;
            for start in starts(0.1) {
                let found = search(noise, start).expect("saddle");
                let x = found.found.map_or(start.to_vec(), |saddle| saddle.x);
                let missed = (reference(&x) - reference(&[0.0; 3])).abs();
                let error = found.left.error(BETA).expect("error");
                assert!(missed <= 2.0 * error, "{noise} {start:?}: {missed} {error}");
                outside += usize::from(missed > error);
                largest = largest.max(error);
            }
            // The error is estimated from a few samples of the noise.
            assert!(outside <= 2, "{noise}: {outside} of 200");
            assert!(largest < 3.0e3 * noise, "{noise}: {largest}");
        }
        let found = search(1.0e-3, [0.02, 0.0, 0.01]).expect("a stationary region");
        let reason = found.left.error(BETA).expect_err("too noisy").to_string();
        assert!(reason.contains("too noisy"), "{reason}");
    }

    /// `Σ ½ k (c·(x − saddle))²` over pairs of `c` and `k`.
    struct Quadratic {
        saddle: Vec<f64>,
        terms: Vec<(Vec<f64>, f64)>,
    }

    impl Quadratic {
        fn along(&self, step: &[f64]) -> Vec<f64> {
            let mut out = vec![0.0; step.len()];
            for (c, k) in &self.terms {
                let u: f64 = c.iter().zip(step).map(|(c, x)| c * x).sum();
                out.iter_mut().zip(c).for_each(|(out, c)| *out += k * u * c);
            }
            out
        }
    }

    impl Pes for Quadratic {
        fn evaluate(&mut self, x: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            let step = difference(x, &self.saddle);
            let gradient = self.along(&step);
            let energy = 0.5 * gradient.iter().zip(&step).map(|(g, x)| g * x).sum::<f64>();
            PesDeriv {
                energy: vec![energy],
                gradient: Some(gradient),
                hessian: None,
            }
        }

        fn product(&mut self, _: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            Ok(self.along(v))
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    fn search_beside_fixed(
        mut surface: Quadratic,
        step: &[f64],
        masses: &[f64],
        fixed: &[bool],
        centred: [bool; 3],
    ) -> Result<Search, SiError> {
        let given: Vec<f64> = (surface.saddle.iter().zip(step))
            .map(|(x, step)| x + step)
            .collect();
        let free = FreeCoordinates::new(&given, masses, fixed, centred);
        let mut kept = FreeSurface {
            surface: &mut surface,
            free: &free,
        };
        locate(
            Target::Saddle,
            &mut kept,
            free.start(),
            free.masses(),
            false,
            false,
            Some(&free),
            WARM,
            0.0,
        )
    }

    /// A light atom and two heavy ones that move along x only. The kept
    /// coordinate of a heavy atom is much longer than its displacement.
    #[test]
    fn heavy_atoms_count_with_their_own_distance() {
        let pair = |c: [f64; 3]| -> Vec<f64> {
            (0..9)
                .map(|i| if i % 3 == 0 { c[i / 3] } else { 0.0 })
                .collect()
        };
        let surface = Quadratic {
            saddle: vec![5.0, 5.0, 5.0, 8.0, 5.0, 5.0, 14.0, 5.0, 5.0],
            terms: vec![
                (pair([0.0, 1.0, -1.0]), -0.01),
                (pair([1.0, -0.5, -0.5]), 0.05),
            ],
        };
        let masses: Vec<f64> = (0..9)
            .map(|i| if i < 3 { AMU } else { 197.0 * AMU })
            .collect();
        let fixed: Vec<bool> = (0..9).map(|i| i % 3 != 0).collect();
        let step = pair([0.0, -0.2, 0.2]);
        let found = search_beside_fixed(surface, &step, &masses, &fixed, [true, false, false]);
        assert!(found.expect("saddle").found.is_some());
    }

    /// The x of one atom and all of the next: the first three kept coordinates
    /// belong to two atoms.
    #[test]
    fn coordinates_of_one_atom_are_measured_together() {
        let unit = |k: usize| (0..6).map(|i| f64::from(u8::from(i == k))).collect();
        let surface = Quadratic {
            saddle: vec![0.0, 0.0, 0.0, 4.0, 1.0, 2.0],
            terms: (0..6)
                .map(|k| (unit(k), if k == 0 { -0.02 } else { 0.1 }))
                .collect(),
        };
        let fixed = [false, true, true, false, false, false];
        let step = [0.0, 0.0, 0.0, 0.35, 0.35, 0.35];
        let reason = search_beside_fixed(surface, &step, &[AMU; 6], &fixed, [false; 3])
            .err()
            .expect("too far")
            .to_string();
        assert!(reason.contains("ended 0.32 angstrom away"), "{reason}");
    }

    /// Two springs along a line of three atoms that the outer ones press
    /// against, so that both bends are unstable.
    struct Buckling;

    const BOND: f64 = 2.2;

    impl Pes for Buckling {
        fn evaluate(&mut self, x: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            let mut energy = 0.0;
            let mut gradient = vec![0.0; 9];
            let (pull, stiff, soft) = (0.03, 0.4, 0.02);
            for (i, j, k, rest) in [
                (0, 1, stiff, BOND + pull / stiff),
                (1, 2, stiff, BOND + pull / stiff),
                (0, 2, soft, 2.0 * BOND - pull / soft),
            ] {
                let apart = difference(&x[3 * i..3 * i + 3], &x[3 * j..3 * j + 3]);
                let distance = longest(&apart);
                energy += 0.5 * k * (distance - rest).powi(2);
                for (axis, value) in apart.iter().enumerate() {
                    let force = k * (distance - rest) * value / distance;
                    gradient[3 * i + axis] += force;
                    gradient[3 * j + axis] -= force;
                }
            }
            PesDeriv {
                energy: vec![energy],
                gradient: Some(gradient),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let mut at = |step: f64| {
                let x: Vec<f64> = x.iter().zip(v).map(|(x, v)| x + step * v).collect();
                self.evaluate(&x, 1, 9, 1).gradient.expect("gradient")
            };
            let (plus, minus) = (at(1.0e-4), at(-1.0e-4));
            Ok(difference(&plus, &minus)
                .iter()
                .map(|change| change / 2.0e-4)
                .collect())
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// Off its axis one of the two unstable bends counts as a rotation, and it would have a
    /// rate as a bent saddle. The search goes to the axis and finds both.
    #[test]
    fn an_almost_linear_molecule_with_two_unstable_bends_is_no_saddle() {
        let masses: Vec<f64> = [1.0, 12.0, 1.0]
            .iter()
            .flat_map(|mass| [mass * AMU; 3])
            .collect();
        for target in [Target::Saddle, Target::Minimum] {
            for off_axis in [1.0e-6, 1.0e-5, 1.0e-4, 1.2e-3, 9.0e-3] {
                let start = [-BOND, 0.0, 0.0, 0.0, off_axis, 0.0, BOND, 0.0, 0.0];
                let found = locate(
                    target,
                    &mut Buckling,
                    &start,
                    &masses,
                    true,
                    false,
                    None,
                    WARM,
                    0.0,
                );
                let linear = |x: &[f64]| spectral::molecule_is_linear(x, &masses).expect("rank");
                match found {
                    Err(refusal) if matches!(target, Target::Saddle) => assert!(
                        refusal.to_string().contains("curves down in 2 directions"),
                        "{off_axis}: {refusal}"
                    ),
                    Err(refusal) => panic!("{off_axis}: {refusal}"),
                    Ok(search) => {
                        let x = search.found.map_or(start.to_vec(), |found| found.x);
                        assert!(linear(&x), "{off_axis}: {x:?}");
                    }
                }
            }
        }
    }
}
