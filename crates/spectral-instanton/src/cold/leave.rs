//! The orbit of index one where the continuation from the crossover loses it.
//!
//! The continuation follows one branch of stationary paths. Where a symmetric
//! path gains or loses a stable mode, two branches meet: a bent one and the
//! symmetric one, or the symmetric one and two bent ones. A continuation in the
//! arclength cannot choose between them. It can go back to the crossover on the
//! mirror image of the branch it came on, stop at the point where the branches
//! meet, or go on along the symmetric path, which has more than one negative
//! mode from there on.
//!
//! The search here does not follow a branch in the arclength. It goes from one
//! temperature to the next, and at each:
//!
//! 1. Newton steps go to the stationary path near the one that is expected
//!    there. A step that does not contract is refused, because it would lead to
//!    some other path.
//!    Then the shift of the two jumps of the path against each other, which is
//!    almost free in the cold, is solved by itself, see [`shift`].
//! 2. The Hessians of the surface along the path give all its modes. With one
//!    negative mode the path is the orbit.
//! 3. A further negative mode is the way to an orbit with a smaller action. The
//!    path is moved along it, to the side where the action falls. The amplitude
//!    along the mode is given and the path is stationary in all else, up to the
//!    amplitude at which the force along the mode vanishes. Where several modes
//!    are negative, the direction among them is the one in which the action
//!    falls most.
//!
//! On a symmetric path the force along a mode that breaks the symmetry vanishes,
//! so no search that follows the force leaves it. Step 3 needs no knowledge of
//! the symmetry, and it is the same for a bend, a twist or a pair of equal
//! modes.
//!
//! The result is a start for [`super::correct_seeded_orbit`]. The index and the
//! residual of the orbit are judged there and in [`super::finish_with_hill`], as
//! for every other orbit.

mod shift;

use std::f64::consts::PI;

use super::{
    action_jacobian_with_curvatures, correct_seeded_orbit, crossover, dealias_m, dense_order, dot,
    native_cosines, noise, norm, finish, null_direction, opening_map, project_symmetric,
    sector_det, symmetry_of, system_motion, system_rotor_for, with_known_shape, BorderedSolver,
    ColdCurvature, ColdGridMap, ColdOptions, ColdPreconditioner, ColdRate, FinishParams,
    KrylovTrace, Linear, Local, Machine, Point, QuarterSymmetry, RotorModel, SaddleModes,
    DEPENDENT_GENERATORS, SEEDED_RETRIES,
};
use crate::bend::is_pair;
use crate::carried::{NodalCurvature, NOISE_MARGIN};
use crate::chirp::{self, ChirpGrid, ChirpMap};
use crate::counter::CallCounter;
use crate::error::SiError;
use crate::pes::{Pes, Phase};
use crate::spectral::ExternalMotion;
use crate::step_error::Orbit;
use crate::{linalg, ColdSystem};

mod same_shape;
mod straighten;
pub(crate) use same_shape::{is_near_a_line, soft_bend_shift};
pub(crate) use straighten::{may_have_another_shape, straightening_shift};

/// Smallest cosine basis of the search. The corrector doubles it where the
/// orbit needs more.
const COSINES: usize = 12;

/// The basis is doubled where its last quarter carries more than this length, in
/// the units of [`FIRST_STEP`]. The curvature of a cold orbit along the
/// tunnelling mode is exponentially small, and a short basis gives it the wrong
/// sign.
const TAIL: f64 = 3e-3;
const MOST_COSINES: usize = 96;

/// Most cosines at the temperature asked for, where the basis is doubled until
/// the orbit no longer depends on it, see [`Search::resolved`].
const MOST_COSINES_OF_ORBIT: usize = 192;

/// Largest step in `ln β`.
const COOLING: f64 = 0.25;

/// A step in `ln β` that has failed below this one ends the search.
const LEAST_COOLING: f64 = 1e-2;

/// How far the stationary path may be from its prediction at the next
/// temperature, in the units of [`FIRST_STEP`].
const REACH: f64 = 1.0;

/// First amplitude along the unstable mode of the saddle, and largest first
/// step, in units of the zero-point length `ω_b^{-1/2}`.
const FIRST_STEP: f64 = 1.0;
const LONGEST_STEP: f64 = 4.0;

/// Length of a step below which a path counts as stationary: on the way to the
/// temperature asked for, and there.
const PASSING: f64 = 0.1;
const STATIONARY: f64 = 1e-5;

/// The same for the path at a given amplitude along one mode.
const AMPLITUDE: f64 = 1e-4;

/// Largest ratio of the lengths of two Newton steps in a row.
const CONTRACTION: f64 = 0.5;

/// Most paths of one search.
const PATHS: usize = 2000;

/// Steps at one temperature.
const STEPS: usize = 80;

/// Times that the path is moved off a stationary one. Each time it loses at
/// least one negative mode.
const DEPARTURES: usize = 6;

/// How far it is moved first, in the units of [`FIRST_STEP`].
const DEPARTURE: f64 = 0.1;

/// Parts of one way, with those taken back. An orbit is a few parts away, and a
/// longer way goes down past it.
const PARTS: usize = 20;

/// How far the path is moved to compare the directions of several further
/// negative modes, and the turns between those directions in radians.
const PROBE: f64 = 0.5;
const LARGEST_TURN: f64 = 0.4;
const SMALLEST_TURN: f64 = 0.02;
const TURNS: usize = 12;

/// The same where the walk along the mode has failed.
const JUMP: f64 = 0.5;

/// A part of the way that has failed below this one ends the search.
const LEAST_DEPARTURE: f64 = 1e-2;

/// A mode is negative when its eigenvalue is below this part of the lowest one.
const NEGATIVE: f64 = 1e-5;

/// Error of the predicted force as the length of the step that it causes, over
/// the length of the step taken: below the first the step may grow, above the
/// second it shrinks, and above the third it is taken back. In a curved valley
/// the force itself says nothing: a step along the soft direction makes a large
/// force along a stiff one, which the next step removes.
const GOOD: f64 = 0.25;
const POOR: f64 = 0.5;
const WRONG: f64 = 1.0;

/// A path next to the orbit of index one, as chirped cosine coefficients.
#[derive(Debug, Clone)]
pub(crate) struct NearOrbit {
    pub coeff: Vec<f64>,
    pub k_count: usize,
    pub map: ChirpMap,
}

impl From<&Orbit> for NearOrbit {
    fn from(orbit: &Orbit) -> Self {
        Self {
            coeff: orbit.coeff.clone(),
            k_count: orbit.k_count,
            map: orbit.map,
        }
    }
}

/// Whether the refusal of an orbit search leaves open that an orbit of index one
/// exists: the search ended on a path with further negative modes, did not come
/// to the temperature, fell back to the saddle, or stopped on a path that is all
/// but straight.
pub(crate) fn may_have_missed(error: &SiError) -> bool {
    match error {
        SiError::Index {
            expected: 1, found, ..
        } => *found > 1,
        SiError::ColdContinuation(_) | SiError::Continuation(_) => true,
        SiError::Runtime(reason) => reason == DEPENDENT_GENERATORS || reason == chirp::PATH_AT_REST,
        _ => false,
    }
}

/// The second variation at one path, without rigid motions.
struct Variation {
    n: usize,
    matrix: Vec<f64>,
}

impl Variation {
    fn of<P: Pes>(
        pes: &mut P,
        masses: &[f64],
        (grid, path, rigid): (&ChirpGrid, &[f64], &[Vec<f64>]),
        curvature: Option<&NodalCurvature>,
        k_count: usize,
    ) -> Result<Self, SiError> {
        let d = masses.len();
        let n = dense_order(k_count, d)?;
        let curvature =
            curvature.ok_or_else(|| SiError::runtime("the path has no Hessians to follow"))?;
        let (jacobian, _, _) = action_jacobian_with_curvatures(
            pes,
            masses,
            k_count,
            grid,
            path,
            Some(curvature),
            false,
        )?;
        let roots: Vec<f64> = masses.iter().map(|mass| mass.sqrt()).collect();
        let mut weighted = vec![0.0; n * n];
        for row in 0..n {
            for column in 0..n {
                let mean = jacobian[row * n + column].midpoint(jacobian[column * n + row]);
                weighted[row * n + column] = mean / (roots[row % d] * roots[column % d]);
            }
        }
        let mut matrix = project_symmetric(&weighted, n, rigid);
        raise(&mut matrix, rigid);
        Ok(Self { n, matrix })
    }

    fn times(&self, vector: &[f64]) -> Vec<f64> {
        self.matrix
            .chunks_exact(self.n)
            .map(|row| dot(row, vector))
            .collect()
    }

    fn modes(&self) -> Result<Modes, SiError> {
        let (values, vectors) = linalg::eigh(&self.matrix, self.n)?;
        Ok(Modes { values, vectors })
    }

    /// The same with no change along `direction`.
    fn held(&self, direction: &[f64]) -> Self {
        let held = [direction.to_vec()];
        let mut matrix = project_symmetric(&self.matrix, self.n, &held);
        raise(&mut matrix, &held);
        Self { n: self.n, matrix }
    }

    fn saddle_along(&self, up: Vec<f64>) -> Result<SaddleStep, SiError> {
        let coupled = self.times(&up);
        let mut rest = project_symmetric(&self.matrix, self.n, std::slice::from_ref(&up));
        let top = raise(&mut rest, std::slice::from_ref(&up));
        let (values, vectors) = linalg::eigh(&rest, self.n)?;
        let modes = Modes { values, vectors };
        Ok(SaddleStep {
            curvature: dot(&up, &coupled),
            coupling: modes.along(&coupled),
            up,
            rest: modes,
            top,
        })
    }
}

/// Adds the largest diagonal element of `matrix` to its curvature along each of
/// the orthonormal `directions`. They go to the top of the spectrum, where they
/// are not taken for soft modes.
fn raise(matrix: &mut [f64], directions: &[Vec<f64>]) -> f64 {
    let n = directions.first().map_or(1, Vec::len);
    let top = matrix
        .iter()
        .step_by(n + 1)
        .fold(0.0, |top: f64, value| top.max(value.abs()));
    for direction in directions {
        for (row, a) in matrix.chunks_exact_mut(n).zip(direction) {
            for (slot, b) in row.iter_mut().zip(direction) {
                *slot += top * a * b;
            }
        }
    }
    top
}

struct Modes {
    values: Vec<f64>,
    /// Row-major, one eigenvector a column.
    vectors: Vec<f64>,
}

impl Modes {
    fn vector(&self, mode: usize) -> Vec<f64> {
        let n = self.values.len();
        (0..n).map(|row| self.vectors[row * n + mode]).collect()
    }

    /// The components of `f`.
    fn along(&self, f: &[f64]) -> Vec<f64> {
        let mut parts = vec![0.0; f.len()];
        for (row, value) in self.vectors.chunks_exact(f.len()).zip(f) {
            for (part, entry) in parts.iter_mut().zip(row) {
                *part += entry * value;
            }
        }
        parts
    }

    fn combined(&self, parts: &[f64]) -> Vec<f64> {
        self.vectors
            .chunks_exact(parts.len())
            .map(|row| dot(row, parts))
            .collect()
    }

    fn negative(&self) -> Vec<usize> {
        let least = NEGATIVE * self.values[0].abs();
        (0..self.values.len())
            .filter(|&mode| self.values[mode] < -least)
            .collect()
    }

    /// The negative modes other than the one most like `shift`, lowest first.
    fn further_negative(&self, shift: &[f64]) -> Vec<usize> {
        let mut negative = self.negative();
        let like = self.along(shift);
        let tunnelling = (0..negative.len())
            .max_by(|&a, &b| like[negative[a]].abs().total_cmp(&like[negative[b]].abs()));
        if let Some(at) = tunnelling {
            negative.remove(at);
        }
        negative
    }

    /// The softest mode of positive curvature.
    fn softest(&self) -> Option<usize> {
        (0..self.values.len()).find(|&mode| self.values[mode] > 0.0)
    }

    /// The change of the stationary path that takes away the change `by` of the
    /// force on it.
    fn answer(&self, by: &[f64]) -> Vec<f64> {
        let mut parts = self.along(by);
        for (part, value) in parts.iter_mut().zip(&self.values) {
            *part /= -value;
        }
        self.combined(&parts)
    }
}

/// The step to the path that is a maximum of the action along one direction,
/// when everything across it is at its minimum. With one negative mode it is
/// the Newton step. The direction does not change with the path. An eigenvector
/// would: next to a symmetric path the tunnelling mode and the one that breaks
/// the symmetry are close in curvature, and the eigenvectors are mixtures.
struct SaddleStep {
    up: Vec<f64>,
    curvature: f64,
    /// Between `up` and each mode across it.
    coupling: Vec<f64>,
    /// Across `up`, which is at the top itself.
    rest: Modes,
    top: f64,
}

impl SaddleStep {
    /// The step for the force `f`, with `shift` added to each curvature.
    fn shifted(&self, f: &[f64], shift: f64) -> Vec<f64> {
        let softest = f64::EPSILON * self.top;
        let give: Vec<f64> = self
            .rest
            .values
            .iter()
            .map(|value| {
                if value.abs() > softest {
                    1.0 / (value.abs() + shift)
                } else {
                    0.0
                }
            })
            .collect();
        let force = self.rest.along(f);
        let (mut along, mut curvature) = (dot(&self.up, f), self.curvature);
        for ((c, g), f) in self.coupling.iter().zip(&give).zip(&force) {
            along -= c * g * f;
            curvature -= c * c * g;
        }
        let along = along / (curvature.abs() + shift).max(softest);
        let across: Vec<f64> = self
            .coupling
            .iter()
            .zip(&give)
            .zip(&force)
            .map(|((c, g), f)| -g * (f + c * along))
            .collect();
        let mut step = self.rest.combined(&across);
        for (slot, up) in step.iter_mut().zip(&self.up) {
            *slot += along * up;
        }
        step
    }

    /// The step no longer than `longest`, and its shift.
    fn no_longer_than(&self, f: &[f64], longest: f64) -> (Vec<f64>, f64) {
        let step = self.shifted(f, 0.0);
        if norm(&step) <= longest {
            return (step, 0.0);
        }
        let (mut low, mut high) = (0.0, norm(f) / longest);
        while norm(&self.shifted(f, high)) > longest {
            (low, high) = (high, 2.0 * high);
        }
        for _ in 0..30 {
            let middle = 0.5 * (low + high);
            if norm(&self.shifted(f, middle)) > longest {
                low = middle;
            } else {
                high = middle;
            }
        }
        (self.shifted(f, high), high)
    }
}

/// Takes the part along the unit vector `direction` out of `vector`.
fn remove(vector: &mut [f64], direction: &[f64]) {
    let along = dot(direction, vector);
    for (slot, value) in vector.iter_mut().zip(direction) {
        *slot -= along * value;
    }
}

fn scaled(vector: &[f64], by: f64) -> Vec<f64> {
    vector.iter().map(|value| by * value).collect()
}

fn scale_to_one(vector: &mut [f64]) {
    let length = norm(vector);
    vector.iter_mut().for_each(|value| *value /= length);
}

/// How the action changes with the amplitude along one direction, where the path
/// is stationary in all others.
struct Amplitude {
    /// Change of the path for one unit of the amplitude.
    tangent: Vec<f64>,
    slope: f64,
    curvature: f64,
}

/// A path of the search.
struct Search<'m, 's, 'l, 't, P> {
    machine: &'m mut Machine<'s, 'l, 't, P>,
    point: Point,
    local: Local,
    /// Length of one unit of [`FIRST_STEP`] in mass-weighted coefficients.
    unit: f64,
    /// Whether the saddle is a molecule with a doubly degenerate vibration.
    bend: bool,
    /// Paths whose gradients have been asked for.
    paths: usize,
}

impl<P: Pes> Search<'_, '_, '_, '_, P> {
    fn path_at(&mut self, point: &Point) -> Result<Local, SiError> {
        self.paths += 1;
        if self.paths > PATHS {
            return Err(SiError::runtime(
                "the search for the orbit of index one took too many paths",
            ));
        }
        self.machine.local(point)
    }

    fn go_to(&mut self, point: Point) -> Result<(), SiError> {
        self.local = self.path_at(&point)?;
        self.point = point;
        Ok(())
    }

    fn moved(&self, step: &[f64]) -> Point {
        let mut point = self.point.clone();
        for (slot, change) in point
            .coeff
            .iter_mut()
            .zip(self.machine.scaled(step, point.k_count))
        {
            *slot += change;
        }
        point
    }

    /// `direction` without its part along the rigid motions of the path.
    fn across_rigid(&self, direction: &[f64]) -> Vec<f64> {
        let mut across = direction.to_vec();
        for rigid in &self.local.rigid {
            remove(&mut across, rigid);
        }
        scale_to_one(&mut across);
        across
    }

    /// The change of the path when its jump comes later. It is the tunnelling mode
    /// up to small terms, has the symmetry of the path, and is known without the
    /// spectrum.
    fn shift(&self) -> Result<Vec<f64>, SiError> {
        let (k, masses, grid) = (
            self.point.k_count,
            self.machine.system.masses,
            &self.local.grid,
        );
        let d = masses.len();
        let mut velocity = chirp::grid_series(&self.point.coeff, k, d, grid, 1)?;
        for (at, value) in velocity.iter_mut().enumerate() {
            *value *= masses[at % d].sqrt() * grid.rate[at / d];
        }
        let shift = crate::dct::cc_project(&velocity, grid.m, k, d, PI)?;
        Ok(self.across_rigid(&shift))
    }

    /// Moves to a stationary path, until a step is shorter than `shortest`. Each
    /// step goes up along [`Self::shift`] and down along all else.
    fn climb(&mut self, shortest: f64) -> Result<(), SiError> {
        let mut longest = FIRST_STEP;
        let mut measured = false;
        for _ in 0..STEPS {
            let variation = self.variation()?;
            let saddle = variation.saddle_along(self.shift()?)?;
            let (step, shift) = saddle.no_longer_than(&self.local.rq, longest * self.unit);
            let length = norm(&step) / self.unit;
            if length <= shortest {
                return Ok(());
            }
            let trial = self.moved(&step);
            let local = self.path_at(&trial)?;
            let missed: Vec<f64> = variation
                .times(&step)
                .iter()
                .zip(self.local.rq.iter().zip(&local.rq))
                .map(|(change, (from, to))| to - from - change)
                .collect();
            let wrong = norm(&saddle.shifted(&missed, shift)) / norm(&step);
            if wrong.is_nan() || wrong > WRONG {
                if measured {
                    longest = 0.25 * length;
                    self.machine.reference.clone_from(&self.local.curvature);
                } else {
                    longest = 0.5 * length;
                    self.measure()?;
                    measured = true;
                }
                continue;
            }
            if wrong > POOR {
                longest = 0.5 * length;
            } else if wrong < GOOD {
                longest = (2.0 * length).clamp(longest, LONGEST_STEP);
            }
            self.point = trial;
            self.local = local;
            measured = wrong > POOR;
            if measured {
                self.measure()?;
            }
        }
        Err(SiError::runtime(
            "the search for the orbit of index one did not come to a stationary path",
        ))
    }

    /// Moves by `size` along `swing`, and from there to a stationary path.
    fn start(&mut self, swing: &[f64], size: f64) -> Result<(), SiError> {
        self.go_to(self.moved(&scaled(swing, size * self.unit / norm(swing))))?;
        self.climb(PASSING)
    }

    /// Length of the part of the path that is not at rest.
    fn swing(&self) -> f64 {
        let d = self.machine.system.masses.len();
        let path = self.machine.weighted(&self.point.coeff, self.point.k_count);
        norm(&path[d..]) / self.unit
    }

    fn variation(&mut self) -> Result<Variation, SiError> {
        Variation::of(
            self.machine.pes,
            self.machine.system.masses,
            (&self.local.grid, &self.local.eval.path, &self.local.rigid),
            self.local.curvature.as_ref(),
            self.point.k_count,
        )
    }

    /// Whether noise of the forces alone makes steps of this `length` on a path
    /// with these `modes`. No step then leads closer to the stationary path. The
    /// rate judges the orbit that starts here.
    fn is_noise(&self, modes: &Modes, length: f64) -> Result<bool, SiError> {
        if length > PASSING {
            return Ok(false);
        }
        let noise = noise::of_the_residual(&self.local, self.machine.system.masses)?;
        let give = norm(
            &modes
                .values
                .iter()
                .map(|value| 1.0 / value)
                .collect::<Vec<_>>(),
        );
        Ok(length <= NOISE_MARGIN * noise * give / self.unit)
    }

    /// Goes with Newton steps to the stationary path next to this one, until a
    /// step is shorter than `shortest` or [no more than noise](Self::is_noise).
    /// With `held` the path does not move along that direction, and the force
    /// along it stays. Steps that do not contract are refused: they would lead to
    /// some other path.
    fn correct(&mut self, shortest: f64, held: Option<&[f64]>) -> Result<Modes, SiError> {
        let mut measured = false;
        for _ in 0..STEPS {
            let mut variation = self.variation()?;
            let held = held.map(|direction| self.across_rigid(direction));
            let free = |force: &[f64]| {
                let mut force = force.to_vec();
                if let Some(held) = &held {
                    remove(&mut force, held);
                }
                force
            };
            if let Some(held) = &held {
                variation = variation.held(held);
            }
            let modes = variation.modes()?;
            let step = modes.answer(&free(&self.local.rq));
            let length = norm(&step) / self.unit;
            if length <= shortest {
                return Ok(modes);
            }
            if length <= REACH {
                let trial = self.moved(&step);
                let local = self.path_at(&trial)?;
                let next = norm(&modes.answer(&free(&local.rq))) / self.unit;
                if next <= CONTRACTION * length {
                    self.point = trial;
                    self.local = local;
                    measured = false;
                    continue;
                }
            }
            if self.is_noise(&modes, length)? {
                return Ok(modes);
            }
            if measured {
                break;
            }
            self.measure()?;
            measured = true;
        }
        Err(SiError::runtime(
            "no stationary path is near the one that the search expected",
        ))
    }

    /// Fits the time map to the path.
    fn refit(&mut self, options: &ColdOptions<'_>) -> Result<(), SiError> {
        let (k, masses) = (self.point.k_count, self.machine.system.masses);
        let (coeff, grid) = (&self.point.coeff, &self.local.grid);
        let map = match options.grid_map {
            ColdGridMap::KineticMoments => chirp::fitted_map(coeff, k, masses, grid)?,
            ColdGridMap::CosineDecay => chirp::decay_fitted_map(coeff, k, masses, grid)?,
            ColdGridMap::NearestPole => {
                let allowance = chirp::OrbitAllowance::new(options.accuracy()?.share())?;
                chirp::pole_fitted_map(coeff, k, masses, grid, allowance)?
            }
        };
        let grid = ChirpGrid::new(map, self.point.beta(), dealias_m(k))?;
        let d = masses.len();
        self.point.coeff = chirp::reproject(&self.point.coeff, k, d, &self.point.map, &grid)?;
        self.point.map = map;
        let tail = &self.machine.weighted(&self.point.coeff, k)[(k - k / 4) * d..];
        if norm(tail) > TAIL * self.unit && 2 * k <= MOST_COSINES {
            self.point.coeff = super::lift(&self.point.coeff, k, d, 2 * k);
            self.point.k_count = 2 * k;
        }
        Ok(())
    }

    /// The Hessians of the surface at every node. A soft mode of the path is
    /// the small difference of large curvatures, so an interpolation between a
    /// few nodes would hide it.
    fn measure(&mut self) -> Result<(), SiError> {
        let eval = &self.local.eval;
        let measured = Some(NodalCurvature::measured(
            self.machine.pes,
            self.machine.system.masses,
            self.machine.system.molecule,
            &eval.path,
            &eval.gradient,
            &mut self.machine.counter,
        )?);
        self.machine.reference.clone_from(&measured);
        self.local.curvature = measured;
        Ok(())
    }

    /// Takes `hessians` as those of the surface at the nodes of this path.
    fn know(&mut self, hessians: &NodalCurvature) {
        self.machine.reference = Some(hessians.clone());
        self.local.curvature = Some(hessians.clone());
    }

    fn at(&self) -> (Point, Option<NodalCurvature>) {
        (self.point.clone(), self.local.curvature.clone())
    }

    fn back_to(
        &mut self,
        (point, curvature): &(Point, Option<NodalCurvature>),
    ) -> Result<(), SiError> {
        self.machine.reference.clone_from(curvature);
        self.go_to(point.clone())?;
        Ok(())
    }

    /// Goes to the path that is stationary in all directions but `along`, from a
    /// point no further than `reach` from it. That path has the tunnelling mode
    /// and no other negative one: elsewhere is another valley.
    fn along_the_way(&mut self, along: &[f64], reach: f64) -> Result<Amplitude, SiError> {
        let from = self.point.coeff.clone();
        self.correct(AMPLITUDE, Some(along))?;
        self.measure()?;
        let (amplitude, modes) = self.amplitude(along)?;
        let away: Vec<f64> = self
            .point
            .coeff
            .iter()
            .zip(&from)
            .map(|(to, from)| to - from)
            .collect();
        let away = norm(&self.machine.weighted(&away, self.point.k_count)) / self.unit;
        if away > reach || modes.negative().len() != 1 {
            return Err(SiError::runtime("the way led into another valley"));
        }
        Ok(amplitude)
    }

    /// [`Self::of_index_one`] in up to `most` cosines, as many as the stiffness of
    /// the shift asks for. They are doubled while twice as many add a force that
    /// could shift the jumps by one unit of [`FIRST_STEP`]. In fewer cosines the
    /// next Newton steps start too far from the orbit, or the jumps slide to
    /// where the basis holds them.
    fn resolved(&mut self, options: &ColdOptions<'_>, most: usize) -> Result<Modes, SiError> {
        loop {
            let modes = self.of_index_one(options)?;
            let fine = self.doubled();
            if fine.k_count > most
                || self.doubling_pulls(&fine)? <= modes.values[0].abs() * self.unit
            {
                return Ok(modes);
            }
            self.go_to(fine)?;
        }
    }

    /// The same path in twice the cosines.
    fn doubled(&self) -> Point {
        let (k, d) = (self.point.k_count, self.machine.system.masses.len());
        Point {
            coeff: super::lift(&self.point.coeff, k, d, 2 * k),
            k_count: 2 * k,
            ..self.point.clone()
        }
    }

    /// The length of the force on this path that only the basis of `fine`, twice
    /// as large, shows.
    fn doubling_pulls(&mut self, fine: &Point) -> Result<f64, SiError> {
        let (k, d) = (self.point.k_count, self.machine.system.masses.len());
        let coarse = super::lift(&self.local.rq, k, d, fine.k_count);
        let mut pull = self.path_at(fine)?.rq;
        // The Hessians stay those of this path, where the search may go on.
        self.machine.reference.clone_from(&self.local.curvature);
        for (value, coarse) in pull.iter_mut().zip(&coarse) {
            *value -= coarse;
        }
        Ok(norm(&pull))
    }

    /// How the action changes along `along` with the path stationary in all
    /// else, and the modes of all else.
    fn amplitude(&mut self, along: &[f64]) -> Result<(Amplitude, Modes), SiError> {
        let held = self.across_rigid(along);
        let variation = self.variation()?;
        let mut coupled = variation.times(&held);
        remove(&mut coupled, &held);
        let modes = variation.held(&held).modes()?;
        let mut tangent = modes.answer(&coupled);
        for (slot, value) in tangent.iter_mut().zip(&held) {
            *slot += value;
        }
        let amplitude = Amplitude {
            slope: dot(&tangent, &self.local.rq),
            curvature: dot(&held, &variation.times(&tangent)),
            tangent,
        };
        Ok((amplitude, modes))
    }

    /// Moves the path along `along` to where the action is smallest in that
    /// direction, first by `change`.
    ///
    /// The amplitude along the direction is given, and the path is stationary in
    /// all others. That path changes smoothly with the amplitude also where two
    /// branches meet, and it cannot pass the orbit unseen: the force along the
    /// direction changes its sign there.
    fn descend(&mut self, along: &[f64], mut change: f64) -> Result<(), SiError> {
        let mut tangent = along.to_vec();
        let mut longest = change.abs().max(DEPARTURE);
        for _ in 0..PARTS {
            let before = self.at();
            self.go_to(self.moved(&scaled(&tangent, change * self.unit)))?;
            let reach = PASSING + POOR * change.abs() * norm(&tangent);
            let there = match self.along_the_way(along, reach) {
                Ok(there) => there,
                Err(error) if change.abs() < LEAST_DEPARTURE => return Err(error),
                Err(_) => {
                    change *= 0.5;
                    longest = change.abs();
                    self.back_to(&before)?;
                    continue;
                }
            };
            let Amplitude {
                tangent: next,
                slope,
                curvature,
            } = there;
            tangent = next;
            let to_rest = if curvature > 0.0 {
                -slope / (curvature * self.unit)
            } else {
                -slope.signum() * f64::INFINITY
            };
            if to_rest.abs() <= PASSING {
                // Next to where branches meet, free steps reach the orbit only
                // from very near.
                let near = self.at();
                match self.correct(STATIONARY, None) {
                    Ok(_) => return Ok(()),
                    Err(error) if to_rest.abs() < STATIONARY => return Err(error),
                    Err(_) => self.back_to(&near)?,
                }
            }
            longest = longest.min(FIRST_STEP / norm(&tangent));
            change = to_rest.clamp(-longest, longest);
            longest *= 2.0;
        }
        Err(SiError::runtime(
            "the action has no minimum along a further negative mode of the path",
        ))
    }

    /// The direction in the space of the further negative modes along which the
    /// action falls most. Modes of one symmetry have equal curvatures, and any
    /// mixture of them is a mode. Most mixtures lead to an orbit that has a
    /// further negative mode again, or to none.
    fn way_down(&mut self, modes: &Modes, further: &[usize]) -> Result<Vec<f64>, SiError> {
        let basis: Vec<Vec<f64>> = further.iter().map(|&mode| modes.vector(mode)).collect();
        let start = self.at();
        let mut mixture: Vec<f64> = (0..basis.len()).map(|at| 0.5_f64.powi(at as i32)).collect();
        scale_to_one(&mut mixture);
        let mixed = |mixture: &[f64]| {
            let mut along = vec![0.0; basis[0].len()];
            for (part, mode) in mixture.iter().zip(&basis) {
                for (slot, value) in along.iter_mut().zip(mode) {
                    *slot += part * value;
                }
            }
            along
        };
        // The action on the sphere of this radius, and its gradient there.
        let mut on_sphere = |mixture: &[f64]| -> Result<(f64, Vec<f64>), SiError> {
            let there = self.moved(&scaled(&mixed(mixture), PROBE * self.unit));
            let local = self.path_at(&there)?;
            self.machine.reference.clone_from(&start.1);
            let mut turn: Vec<f64> = basis.iter().map(|mode| dot(mode, &local.rq)).collect();
            remove(&mut turn, mixture);
            Ok((local.eval.action, turn))
        };
        if basis.len() > 1 {
            let (mut action, mut turn) = on_sphere(&mixture)?;
            let mut angle = LARGEST_TURN;
            for _ in 0..TURNS {
                if angle < SMALLEST_TURN {
                    break;
                }
                let length = norm(&turn);
                if length == 0.0 {
                    break;
                }
                let mut trial = mixture.clone();
                for (slot, value) in trial.iter_mut().zip(&turn) {
                    *slot -= rgsafemath_core::tan_certified(angle) * value / length;
                }
                scale_to_one(&mut trial);
                let (lower, next) = on_sphere(&trial)?;
                let still = -dot(&next, &turn) / length;
                // The angle at which the slope along the turn vanishes.
                let to_rest = angle * length / (length + still);
                if lower < action {
                    (mixture, action, turn) = (trial, lower, next);
                    angle = if to_rest > angle {
                        (to_rest - angle).min(LARGEST_TURN)
                    } else if to_rest > 0.0 {
                        angle - to_rest
                    } else {
                        LARGEST_TURN
                    };
                } else {
                    angle = if to_rest > 0.0 {
                        to_rest.min(0.5 * angle)
                    } else {
                        0.5 * angle
                    };
                }
            }
        }
        Ok(mixed(&mixture))
    }

    /// Leaves a stationary path along `along` for one with fewer negative modes,
    /// first to the side with the smaller action. The walk at a given amplitude
    /// cannot pass the orbit, but its valley may fold back. Free steps then go
    /// on from a path next to the start.
    fn depart(&mut self, along: &[f64], before: usize) -> Result<Modes, SiError> {
        let start = self.at();
        let highest = self.local.eval.action;
        let mut action = [0.0; 2];
        for (slot, side) in action.iter_mut().zip([DEPARTURE, -DEPARTURE]) {
            let there = self.moved(&scaled(along, side * self.unit));
            *slot = self.path_at(&there)?.eval.action;
            self.machine.reference.clone_from(&start.1);
        }
        let side = if action[1] < action[0] { -1.0 } else { 1.0 };
        let ways: [(f64, bool); 4] = [(side, true), (side, false), (-side, true), (-side, false)];
        for (side, walk) in ways {
            let moved = if walk {
                self.descend(along, side * DEPARTURE)
            } else {
                self.go_to(self.moved(&scaled(along, side * JUMP * self.unit)))
                    .and_then(|()| self.measure())
                    .and_then(|()| self.climb(STATIONARY))
            };
            let left = moved.and_then(|()| {
                self.correct(STATIONARY, None)?;
                self.measure()?;
                self.variation()?.modes()
            });
            if let Ok(modes) = left {
                let negative = modes.negative().len();
                if (1..before).contains(&negative) && self.local.eval.action < highest {
                    return Ok(modes);
                }
            }
            self.back_to(&start)?;
        }
        Err(SiError::runtime(
            "no orbit with fewer negative modes lies beside a stationary path",
        ))
    }

    /// Goes on from a stationary path to one with no further negative mode, at
    /// the same temperature and with the Hessians of the surface.
    fn of_index_one(&mut self, options: &ColdOptions<'_>) -> Result<Modes, SiError> {
        self.refit(options)?;
        self.go_to(self.point.clone())?;
        self.measure()?;
        if self.correct(STATIONARY, None).is_err() {
            let near = self.at();
            if self.settle_shift(STATIONARY).is_err() {
                self.back_to(&near)?;
                self.climb(STATIONARY)?;
                self.correct(STATIONARY, None)?;
            }
        }
        self.measure()?;
        let mut modes = self.variation()?.modes()?;
        for _ in 0..DEPARTURES {
            let negative = modes.negative().len();
            if negative == 1 {
                return Ok(modes);
            }
            if negative == 0 {
                break;
            }
            let further = modes.further_negative(&self.shift()?);
            // Three equivalent bent orbits lie around such a path, too close for
            // a Gaussian factor of one of them. Around a straight path all
            // directions of the bend lead to one orbit, turned about the line.
            let straight = self.local.rotor.is_some();
            if self.bend && !straight && further.len() == 2 && is_pair(&modes.values, further[0]) {
                return Err(SiError::runtime(
                    "the further negative modes are one soft bend, over which the rate has to be \
                     integrated",
                ));
            }
            let down = self.way_down(&modes, &further)?;
            let mut left = self.depart(&down, negative);
            if further.len() > 1 {
                for mode in further {
                    if left.is_ok() {
                        break;
                    }
                    left = self.depart(&modes.vector(mode), negative);
                }
            }
            modes = left?;
        }
        Err(SiError::runtime(
            "the search came to no stationary path with one negative mode",
        ))
    }

    /// Goes to the stationary path near this one after a change of the
    /// temperature, along the softest mode `soft` where Newton steps do not find
    /// it.
    fn follow(&mut self, soft: Option<&[f64]>) -> Result<(), SiError> {
        let start = self.at();
        let near = self.correct(PASSING, None).map(|_| ());
        match (near, soft) {
            (Err(_), Some(soft)) => {
                self.back_to(&start)?;
                self.descend(soft, 0.0)
            }
            (near, _) => near,
        }
    }
}

/// The machine of a search, which knows the Hessians of its paths.
fn machine<'s, P: Pes>(
    pes: &'s mut P,
    system: &'s ColdSystem<'s>,
    saddle: &'s SaddleModes,
    rotor: Option<RotorModel>,
    omega_b: f64,
) -> Machine<'s, 's, 's, P> {
    Machine {
        system,
        saddle,
        preconditioner: ColdPreconditioner::Saddle,
        rotor,
        pes,
        counter: CallCounter::default(),
        omega_b,
        newton_steps: 0,
        border_guess: None,
        newton: Vec::new(),
        last_krylov: KrylovTrace::exact_zero(),
        last_system_norm: 0.0,
        last_krylov_solver: None,
        solve_guess: None,
        secant: None,
        linear: Linear {
            solver: BorderedSolver::default(),
            ..Linear::default()
        },
        principal_axes: false,
        carry: true,
        reference: NodalCurvature::at_saddle(saddle, system.x_ts, system.masses, system.molecule),
        stale: false,
        interpolation: None,
        shorten_overshoot: false,
        trace: None,
    }
}

/// A path next to an orbit of index one at `beta`, found without a branch to
/// follow.
pub(crate) fn near_orbit<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    options: &ColdOptions<'_>,
) -> Result<NearOrbit, SiError> {
    let rotor = system_rotor_for(pes, system)?;
    let found = crossover(pes, system)?;
    let (saddle, omega_b) = (&found.saddle, found.omega_b);
    let rotor = rotor.map(|rotor| rotor.allowing(options.rotors, saddle));
    if !(rgsafemath_core::ln_certified(beta) > found.lam_c) {
        return Err(SiError::value("the target beta is not below the crossover"));
    }
    pes.set_phase(Phase::Orbit);
    let k = native_cosines(options.minimum_cosines.max(COSINES), system.masses.len())?;
    let map = opening_map(options)?;
    let mut machine = machine(&mut *pes, system, saddle, rotor, omega_b);
    let bend = matches!(
        system_motion(system),
        Ok(ExternalMotion::Molecule { linear: false })
    ) && {
        let stable: Vec<f64> = saddle
            .values
            .iter()
            .copied()
            .filter(|&value| value > 0.0)
            .collect();
        (0..stable.len()).any(|mode| is_pair(&stable, mode))
    };
    let mode: Vec<f64> = saddle.vectors[found.at]
        .iter()
        .zip(system.masses)
        .map(|(value, mass)| value / mass.sqrt())
        .collect();
    let swing = machine.weighted(&null_direction(map, k, &mode)?, k);
    let unit = norm(&swing) / machine.metric_dot(&swing, &swing, k).sqrt();
    let point = Point {
        coeff: super::lift(system.x_ts, 1, mode.len(), k),
        k_count: k,
        lam: rgsafemath_core::ln_certified(beta).min(found.lam_c + COOLING),
        map,
        beta_exact: None,
    };
    let local = machine.local(&point)?;
    let rest = (point.clone(), local.curvature.clone());
    let mut search = Search {
        machine: &mut machine,
        point,
        local,
        unit,
        bend,
        paths: 0,
    };
    // The saddle at rest is a stationary path too, and a short swing can fall
    // back to it.
    let mut size = FIRST_STEP;
    search.start(&swing, size)?;
    while search.swing() < DEPARTURE {
        size *= 2.0;
        if size > LONGEST_STEP {
            return Err(SiError::runtime(
                "every path that the search starts from falls back to the saddle",
            ));
        }
        search.back_to(&rest)?;
        search.start(&swing, size)?;
    }
    let mut modes = search.resolved(options, MOST_COSINES)?;
    let mut cooling = COOLING;
    while search.point.lam < rgsafemath_core::ln_certified(beta) {
        let before = search.at();
        let tangent = modes.answer(&search.local.rq_lam);
        let soft = modes.softest().map(|mode| modes.vector(mode));
        cooling = cooling.min(LONGEST_STEP * unit / norm(&tangent));
        let mut point = search.moved(&scaled(&tangent, cooling));
        // The last step ends at the temperature itself.
        let lam = before.0.lam;
        point.lam = if lam + 1.5 * cooling < rgsafemath_core::ln_certified(beta) {
            lam + cooling
        } else {
            rgsafemath_core::ln_certified(beta)
        };
        search.go_to(point)?;
        match search
            .follow(soft.as_deref())
            .and_then(|()| search.resolved(options, MOST_COSINES))
        {
            Ok(found) => {
                modes = found;
                cooling = (2.0 * cooling).min(COOLING);
            }
            Err(error) if cooling < LEAST_COOLING || search.paths > PATHS => return Err(error),
            Err(_) => {
                cooling *= 0.5;
                search.back_to(&before)?;
            }
        }
    }
    // A mode close to zero can have the wrong sign in the basis of the search.
    search.point = search.doubled();
    search.resolved(options, MOST_COSINES_OF_ORBIT)?;
    Ok(NearOrbit {
        coeff: search.point.coeff,
        k_count: search.point.k_count,
        map: search.point.map,
    })
}

/// The rate of the orbit next to `start`, as [`super::orbit_rate`] gives it for
/// the orbit of the continuation.
pub(crate) fn rate_from<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    options: &mut ColdOptions<'_>,
    start: &NearOrbit,
    sector_options: sector_det::SectorOptions,
    observe: impl FnOnce(&[f64], usize, ChirpMap) -> Result<(), SiError>,
) -> Result<ColdRate, SiError> {
    let symmetry = QuarterSymmetry::HalfPeriod;
    rate_beside(
        pes,
        system,
        beta,
        options,
        start,
        sector_options,
        symmetry,
        observe,
    )
}

/// [`rate_from`] an orbit that [`super::orbit_rate`] has found already. The
/// forces are the same, so this only measures its determinant again.
pub(crate) fn rate_again<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    options: &mut ColdOptions<'_>,
    orbit: &NearOrbit,
    sector_options: sector_det::SectorOptions,
    observe: impl FnOnce(&[f64], usize, ChirpMap) -> Result<(), SiError>,
) -> Result<ColdRate, SiError> {
    let symmetry = symmetry_of(system, options);
    rate_beside(
        pes,
        system,
        beta,
        options,
        orbit,
        sector_options,
        symmetry,
        observe,
    )
}

#[allow(clippy::too_many_arguments)]
fn rate_beside<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    options: &mut ColdOptions<'_>,
    start: &NearOrbit,
    sector_options: sector_det::SectorOptions,
    symmetry: QuarterSymmetry,
    observe: impl FnOnce(&[f64], usize, ChirpMap) -> Result<(), SiError>,
) -> Result<ColdRate, SiError> {
    options.curvature = ColdCurvature::Surface;
    let accuracy = options.accuracy()?;
    let orbit = correct_seeded_orbit(
        pes,
        system,
        beta,
        &start.coeff,
        start.k_count,
        start.map,
        beta,
        accuracy,
        SEEDED_RETRIES,
        options.rotors,
        None,
    )?;
    let orbit = with_known_shape(pes, system, beta, options, orbit)?;
    let accuracy = accuracy.beside(orbit.force_noise);
    options.noisy_forces |= orbit.force_noise.is_some();
    observe(&orbit.point.coeff, orbit.point.k_count, orbit.point.map)?;
    finish(
        pes,
        FinishParams {
            system,
            orbit: &orbit,
            beta,
            tol: accuracy.share(),
            strict: options.certify.strict,
            limit: accuracy.target,
            principal_axes: options.principal_axes,
            sector_options: sector_det::SectorOptions {
                fairgrieve_jepson: options.estimate.fairgrieve_jepson,
                noisy_forces: sector_options.noisy_forces || options.noisy_forces,
                ..sector_options
            },
            symmetry,
            determinant: options.determinant,
            fluctuation: options.fluctuation,
            curvature: options.curvature,
            flow_gate: options.certify.jacobi_flow,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::super::{found_or_on_the_surface, CertifyOptions};
    use super::*;
    use crate::error::ContinuationFailure;
    use crate::orbit_hessians::Missed;
    use crate::pes::{DirectionalProduct, PesDeriv};

    /// A barrier along `x` with one or two equal modes `y` that soften away from
    /// it: `v (1 − x²/a²)² + Σ (k y²/2 − c x² y² + d y⁴) + e y₁² y₂²`. A path
    /// with `y = 0` is symmetric, and the force along `y` vanishes on it.
    struct Softening {
        modes: usize,
        v: f64,
        a: f64,
        k: f64,
        c: f64,
        d: f64,
        e: f64,
    }

    const PROTON: f64 = 1837.15;

    impl Softening {
        const ONE: Self = Self {
            modes: 1,
            v: 0.018968,
            a: 0.91544,
            k: 0.018497,
            c: 0.057392,
            d: 0.107294,
            e: 0.0,
        };
        const TWO: Self = Self {
            modes: 2,
            v: 0.012411,
            a: 1.07853,
            k: 0.02358,
            c: 0.04412,
            d: 0.107857,
            e: 0.07021,
        };

        fn at(&self, r: &[f64]) -> (f64, Vec<f64>) {
            let (x, a2) = (r[0], self.a * self.a);
            let well = 1.0 - x * x / a2;
            let mut energy = self.v * well * well;
            let mut gradient = vec![0.0; r.len()];
            gradient[0] = -4.0 * self.v * well * x / a2;
            for (slot, y) in gradient[1..].iter_mut().zip(&r[1..]) {
                energy += y * y * (0.5 * self.k - self.c * x * x + self.d * y * y);
                *slot = y * (self.k - 2.0 * self.c * x * x + 4.0 * self.d * y * y);
            }
            for y in &r[1..] {
                gradient[0] -= 2.0 * self.c * x * y * y;
            }
            if let &[_, y, z] = r {
                energy += self.e * y * y * z * z;
                gradient[1] += 2.0 * self.e * y * z * z;
                gradient[2] += 2.0 * self.e * y * y * z;
            }
            (energy, gradient)
        }

        /// The gradient along `v` is a cubic polynomial, so four differences give
        /// its derivatives without an error of their own.
        fn along(&self, x: &[f64], v: &[f64]) -> DirectionalProduct {
            const STEP: f64 = 0.25;
            let gradient = |steps: f64| {
                let there: Vec<f64> = x.iter().zip(v).map(|(x, v)| x + steps * STEP * v).collect();
                self.at(&there).1
            };
            let [rest, up, down, far_up, far_down] = [0.0, 1.0, -1.0, 2.0, -2.0].map(gradient);
            let largest = [&up, &down, &far_up, &far_down]
                .into_iter()
                .flatten()
                .fold(0.0, |most: f64, value| most.max(value.abs()));
            let mut out = DirectionalProduct {
                value: Vec::new(),
                cubic: Vec::new(),
                quartic: Vec::new(),
                ops: 40,
                scale: largest / STEP,
            };
            for i in 0..x.len() {
                let (near, far) = (0.5 * (up[i] - down[i]), 0.5 * (far_up[i] - far_down[i]));
                out.value.push((8.0 * near - far) / (6.0 * STEP));
                out.cubic
                    .push((up[i] + down[i] - 2.0 * rest[i]) / (STEP * STEP));
                out.quartic.push((far - 2.0 * near) / STEP.powi(3));
            }
            out
        }

        /// The rate at `ratio` times the crossover `β`.
        fn rate(&self, ratio: f64, missed: Missed) -> Result<ColdRate, SiError> {
            self.rate_with(ratio, missed, ColdOptions::default())
        }

        fn rate_with(
            &self,
            ratio: f64,
            missed: Missed,
            options: ColdOptions<'_>,
        ) -> Result<ColdRate, SiError> {
            let d = 1 + self.modes;
            let omega_b = (4.0 * self.v / (self.a * self.a * PROTON)).sqrt();
            let system = ColdSystem {
                masses: &vec![PROTON; d],
                x_ts: &vec![0.0; d],
                e_ts: self.v,
                molecule: false,
                periodic: false,
            };
            found_or_on_the_surface(
                &mut Self { ..*self },
                &system,
                ratio * 2.0 * PI / omega_b,
                options,
                Default::default(),
                missed,
                |_, _, _| Ok(()),
            )
        }
    }

    impl Pes for Softening {
        fn evaluate(&mut self, xs: &[f64], n: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let geometries = || xs[..n * n_dof].chunks_exact(n_dof);
            let points: Vec<_> = geometries().map(|r| self.at(r)).collect();
            let hessian = (deriv >= 2).then(|| {
                let mut all = Vec::with_capacity(n * n_dof * n_dof);
                for r in geometries() {
                    let mut rows = Vec::with_capacity(n_dof);
                    for row in 0..n_dof {
                        let mut unit = vec![0.0; n_dof];
                        unit[row] = 1.0;
                        rows.push(self.along(r, &unit).value);
                    }
                    for row in 0..n_dof {
                        all.extend((0..n_dof).map(|col| 0.5 * (rows[row][col] + rows[col][row])));
                    }
                }
                all
            });
            PesDeriv {
                energy: points.iter().map(|point| point.0).collect(),
                gradient: (deriv >= 1).then(|| points.into_iter().flat_map(|p| p.1).collect()),
                hessian,
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            Ok(self.along(x, v))
        }

        fn has_directional_second_derivative(&self) -> bool {
            true
        }
    }

    /// The actions are those of the paths with one negative mode that a ring of
    /// beads of another program has on these surfaces.
    #[test]
    fn a_symmetric_path_is_left_for_an_orbit_of_index_one() {
        for (surface, ratio, orbits) in [
            (Softening::ONE, 1.3838, &[-3.8809][..]),
            (Softening::ONE, 2.0296, &[-16.4474, -15.2507]),
            (Softening::TWO, 1.9149, &[-23.6697, -22.3445, -20.9356]),
        ] {
            let refused = surface
                .rate(ratio, Missed::Refused)
                .expect_err("symmetric path");
            assert!(may_have_missed(&refused), "{ratio}: {refused}");
            let rate = surface.rate(ratio, Missed::Searched).expect("orbit");
            assert_eq!(rate.index_one_count, 1, "{ratio}");
            assert!(
                orbits
                    .iter()
                    .any(|action| (rate.action - action).abs() < 3e-4),
                "{ratio}: {}",
                rate.action
            );
            let given_up = rate.carried_fallback.expect("the search is counted");
            assert_eq!(given_up.reason, refused.to_string());
            assert!(given_up.forces > 0 && given_up.hvps > 0);
        }
    }

    #[test]
    fn a_strict_run_leaves_a_symmetric_path_too() {
        let strict = || ColdOptions {
            certify: CertifyOptions {
                strict: true,
                ..CertifyOptions::default()
            },
            ..ColdOptions::default()
        };
        let run = |missed| Softening::ONE.rate_with(1.3838, missed, strict());
        let refused = run(Missed::Refused).expect_err("symmetric path");
        assert!(may_have_missed(&refused), "{refused}");
        let rate = run(Missed::Searched).expect("orbit");
        assert_eq!(rate.index_one_count, 1);
        assert!((rate.action + 3.8809).abs() < 3e-4, "{}", rate.action);
    }

    /// Runs `judge` on a search at a bent path in few cosines, whose force has
    /// parts in several of the cosines that it leaves out.
    fn beside_a_doubled_basis(judge: impl FnOnce(&mut Search<'_, '_, '_, '_, Softening>)) {
        let mut surface = Softening::ONE;
        let system = ColdSystem {
            masses: &[PROTON; 2],
            x_ts: &[0.0; 2],
            e_ts: surface.v,
            molecule: false,
            periodic: false,
        };
        let found = crossover(&mut surface, &system).expect("crossover");
        let map = opening_map(&ColdOptions::default()).expect("map");
        let mut machine = machine(&mut surface, &system, &found.saddle, None, found.omega_b);
        let mut coeff = vec![0.0; 2 * COSINES];
        coeff[2..4].copy_from_slice(&[0.6, 0.2]);
        coeff[20..22].copy_from_slice(&[0.1, 0.1]);
        let point = Point {
            coeff,
            k_count: COSINES,
            lam: found.lam_c + COOLING,
            map,
            beta_exact: None,
        };
        let local = machine.local(&point).expect("path");
        judge(&mut Search {
            machine: &mut machine,
            point,
            local,
            unit: 1.0,
            bend: false,
            paths: 0,
        });
    }

    /// The stiffness of the shift turns the length of a force into the length of
    /// a step. The largest entry alone lets a force through that is spread over
    /// several cosines.
    #[test]
    fn the_force_that_a_basis_leaves_out_counts_with_its_whole_length() {
        beside_a_doubled_basis(|search| {
            let fine = search.doubled();
            let pull = search.doubling_pulls(&fine).expect("force");
            let mut left_out = search.path_at(&fine).expect("path").rq;
            for (value, seen) in left_out.iter_mut().zip(&search.local.rq) {
                *value -= seen;
            }
            let largest = left_out
                .iter()
                .fold(0.0, |most: f64, value| most.max(value.abs()));
            assert!(norm(&left_out) > 1.1 * largest, "{largest:e}");
            assert!((pull / norm(&left_out) - 1.0).abs() < 1e-12, "{pull:e}");
        });
    }

    #[test]
    fn a_look_at_twice_the_cosines_leaves_the_hessians_of_the_next_path() {
        beside_a_doubled_basis(|search| {
            search.measure().expect("Hessians");
            let start = search.at();
            let mut next = search.point.clone();
            next.coeff[2] += 0.05;
            let hessians = |search: &mut Search<'_, '_, '_, '_, Softening>| {
                let local = search.path_at(&next).expect("path");
                local.curvature.expect("Hessians").hessians
            };
            let expected = hessians(search);
            search.back_to(&start).expect("path");
            search.measure().expect("Hessians");
            let fine = search.doubled();
            search.doubling_pulls(&fine).expect("force");
            assert_eq!(hessians(search), expected);
        });
    }

    #[test]
    fn an_orbit_that_the_continuation_finds_starts_no_search() {
        let [with, without] = [Missed::Searched, Missed::Refused]
            .map(|missed| Softening::ONE.rate(1.1, missed).expect("orbit"));
        assert_eq!(with.log_kappa.to_bits(), without.log_kappa.to_bits());
        assert_eq!((with.forces, with.hvps), (without.forces, without.hvps));
        assert!(with.carried_fallback.is_none());
    }

    /// Two passes at `x = 0`, one behind the other along `y`, with a ridge
    /// between them. The barrier is narrower towards the second pass, which is
    /// also lower:
    /// `-(w + s y) x²/2 + q x⁴/4 + f (y⁴/4 - (b + c) y³/3 + b c y²/2)`.
    struct TwoPasses;

    impl TwoPasses {
        const W: f64 = 0.038;
        const S: f64 = 0.042;
        const Q: f64 = 0.02;
        const F: f64 = 0.1;
        /// The second pass and the ridge.
        const B: f64 = 1.0;
        const C: f64 = 0.45;

        fn at(r: &[f64]) -> (f64, [f64; 2], [f64; 4]) {
            let (x, y) = (r[0], r[1]);
            let (both, product) = (Self::B + Self::C, Self::B * Self::C);
            let w = Self::W + Self::S * y;
            let floor = Self::F * y * y * (y * y / 4.0 - both * y / 3.0 + product / 2.0);
            let slope = Self::F * y * (y - Self::B) * (y - Self::C);
            let bend = Self::F * (3.0 * y * y - 2.0 * both * y + product);
            (
                x * x * (0.25 * Self::Q * x * x - 0.5 * w) + floor,
                [x * (Self::Q * x * x - w), slope - 0.5 * Self::S * x * x],
                [3.0 * Self::Q * x * x - w, -Self::S * x, -Self::S * x, bend],
            )
        }

        fn crossover() -> f64 {
            2.0 * PI * (PROTON / Self::W).sqrt()
        }

        fn rate(ratio: f64, missed: Missed) -> Result<ColdRate, SiError> {
            let system = ColdSystem {
                masses: &[PROTON; 2],
                x_ts: &[0.0; 2],
                e_ts: 0.0,
                molecule: false,
                periodic: false,
            };
            found_or_on_the_surface(
                &mut Self,
                &system,
                ratio * Self::crossover(),
                ColdOptions::default(),
                Default::default(),
                missed,
                |_, _, _| Ok(()),
            )
        }
    }

    impl Pes for TwoPasses {
        fn evaluate(&mut self, xs: &[f64], n: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let points: Vec<_> = (xs[..n * n_dof].chunks_exact(n_dof))
                .map(Self::at)
                .collect();
            PesDeriv {
                energy: points.iter().map(|point| point.0).collect(),
                gradient: (deriv >= 1).then(|| points.iter().flat_map(|p| p.1).collect()),
                hessian: (deriv >= 2).then(|| points.iter().flat_map(|p| p.2).collect()),
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let (_, _, h) = Self::at(x);
            Ok(vec![h[0] * v[0] + h[1] * v[1], h[2] * v[0] + h[3] * v[1]])
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// The orbits of the first pass come to rest on the ridge, at a higher
    /// temperature than they start from. The colder ones belong to the second
    /// pass. Their actions are those of a ring of beads of another program.
    #[test]
    fn a_branch_that_ends_on_the_ridge_is_left_for_the_orbit_of_the_other_pass() {
        for (ratio, action) in [(1.15, -55.1863), (1.3, -78.4863), (1.5, -110.0060)] {
            let refused = TwoPasses::rate(ratio, Missed::Refused).expect_err("closed branch");
            let SiError::ColdContinuation(ContinuationFailure::AtRestAgain { beta }) = refused
            else {
                panic!("{ratio}: {refused}");
            };
            assert!(beta < TwoPasses::crossover(), "{ratio}: {beta}");
            assert!(may_have_missed(&refused));
            let rate = TwoPasses::rate(ratio, Missed::Searched).expect("orbit");
            assert_eq!(rate.index_one_count, 1, "{ratio}");
            assert!(
                (rate.action - action).abs() < 3e-3,
                "{ratio}: {}",
                rate.action
            );
        }
    }
}
