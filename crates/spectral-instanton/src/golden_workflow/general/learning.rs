//! Surfaces that are learned where the paths of the rate go.
//!
//! The first calls of the engine are at the two structures and close to them. Each round then
//! sends walkers over the surfaces as they are, and calls the engine at some of the places that
//! they reach: half of these are the least known ones, and half are drawn as the walkers go.
//! The rounds end when the engine agrees with the surfaces and `ln k` stands still. A few calls
//! more are for the places from which a molecule comes back to the crossing.

use faer::{c64, Col, ColRef, Mat, Side};

use super::quadratic::{failed, Coordinate, Expansion, Frame, Surfaces};
use super::rate::{none, WINDOW};
use super::reference::{Effort, Pairs, Reference, Start};
use super::returns::{later, low_places, SPACING};
use super::ring::Paths;
use super::sampler::{seeded, Sampler, Share, Walkers};
use super::surface::{rise, LearnedSurface};
use crate::error::SiError;
use crate::golden_workflow::noise::Signs;

/// First step from a structure along each direction, as the largest way of an atom in bohr.
const FIRST_STEP: f64 = 0.12;
/// Longest way of an atom to a place of the thermal motion around a structure, in bohr.
const THERMAL_REACH: f64 = 0.4;
/// Error of the surface over the temperature, and of the coupling over its size, where the
/// engine agrees with it.
const AGREES: f64 = 0.1;
/// Move of `ln k` in one round where it stands still. It is also the least part of the error
/// of `ln k` that the learned surfaces have.
const STILL: f64 = 0.04;
/// Move of `ln k` after which the references of a round count no more.
const FAR_OFF: f64 = 1.0;
const MOST_ROUNDS: usize = 20;
/// Rounds without any paths before the search ends.
const MOST_LOST: usize = 4;
/// Largest distance of a candidate from the known places, in bohr over all distances.
const CANDIDATES_WITHIN: f64 = 0.7;
/// Candidates that are taken at least, even if they are farther away.
const LEAST_CANDIDATES: usize = 100;
/// Rise of the surface over the temperature from which a place is unknown, and the share of
/// such places that the walkers may have in the last round.
const UNKNOWN: f64 = 0.1;
const MOST_UNKNOWN: f64 = 0.05;
/// Times of the walkers over the width of the decay.
const NODES: [f64; 4] = [0.0, 1.0, 2.0, 3.0];
/// Places that are kept of the walkers at each time.
const KEPT: usize = 233;
/// Rounds for the way back to the crossing, calls of each state in one of them, and the
/// candidates for these.
const RETURN_ROUNDS: usize = 6;
const RETURN_CALLS: usize = 8;
const RETURN_CANDIDATES: usize = 900;
/// How well the references are fitted in a round. Those of the rate are better.
const EFFORT: Effort = Effort {
    rounds: 3,
    groups: 4,
    size: 100,
};
const WALKERS: Walkers = Walkers {
    groups: 4,
    size: 64,
    moves: 4,
    last: 0,
};

/// The program or library that gives an energy in hartree and its gradient at places of the
/// atoms. State 0 is the reactant, 1 the product and 2 the coupling.
pub(super) type Engine<'a> = dyn FnMut(usize, &[f64]) -> Result<(f64, Vec<f64>), SiError> + 'a;

/// The two states and the coupling as far as they are known. The energies count from the
/// reactant at its first structure, and the coupling is over one size.
struct Known(Vec<LearnedSurface>);

impl Surfaces for Known {
    fn energies(&self, state: usize, places: &[f64]) -> Vec<f64> {
        self.0[state].energies(places)
    }

    fn complex_energies(&self, state: usize, places: &[c64]) -> Vec<c64> {
        self.0[state].complex_energies(places)
    }

    fn couplings(&self, places: &[f64]) -> Option<Vec<f64>> {
        self.0.get(2).map(|coupling| coupling.energies(places))
    }

    fn complex_couplings(&self, places: &[c64]) -> Option<Vec<c64>> {
        let coupling = self.0.get(2);
        coupling.map(|coupling| coupling.complex_energies(places))
    }
}

/// What a molecule starts with.
pub(super) struct Given {
    /// Of the atoms, in atomic units.
    pub masses: Vec<f64>,
    /// Places of the atoms in bohr, near the minimum of the reactant and near the lowest
    /// crossing.
    pub minimum: Vec<f64>,
    pub crossing: Vec<f64>,
    /// Standard deviation of the energies and of the forces of the two states.
    pub noise: [[f64; 2]; 2],
    /// Whether the coupling depends on the places.
    pub has_coupling: bool,
    /// Calls of the engine that were made for the noise.
    pub calls: usize,
}

/// Surfaces that a rate can be taken from.
pub(super) struct Settled {
    /// Part of the error of `ln k` that the surfaces have.
    pub error: f64,
    /// References of the last two rounds whose paths were good, the last one first.
    pub pairs: Vec<Pairs>,
}

pub(super) struct Learning<'a> {
    engine: Box<Engine<'a>>,
    known: Known,
    pub frame: Frame,
    pub wells: Vec<Vec<f64>>,
    pub crossings: Vec<Vec<f64>>,
    zero: f64,
    /// Size that the coupling is given over, in hartree.
    pub coupling: f64,
    /// Highest energy that a surface learns. No path goes to higher ones.
    high: f64,
    /// Whether no temperature has been learned for yet.
    is_new: bool,
    calls: usize,
    most_calls: usize,
    signs: Signs,
    seed: u64,
}

/// Walkers on one set of surfaces, on which another set is compared with it.
struct Walk {
    crosses: bool,
    /// Places of the closed paths, `length` numbers each.
    places: Vec<f64>,
    beads: [usize; 2],
    weights: [Vec<f64>; 2],
}

/// What the walkers of one round have seen.
struct Seen {
    candidates: Vec<Vec<f64>>,
    walks: Vec<Walk>,
    pairs: Option<Pairs>,
}

impl<'a> Learning<'a> {
    /// Calls the engine at the two structures of `given` and close to them. `least_beta` is that
    /// of the highest temperature.
    pub fn new(
        engine: Box<Engine<'a>>,
        given: Given,
        least_beta: f64,
        most_calls: usize,
        seed: u64,
    ) -> Result<Self, SiError> {
        let atoms = given.masses.len();
        let states = given.noise.map(|noise| LearnedSurface::new(atoms, noise));
        let mut known = Vec::from(states);
        if given.has_coupling {
            known.push(LearnedSurface::unbounded(atoms, [0.0; 2]));
        }
        let mut learning = Self {
            engine,
            known: Known(known),
            frame: Frame::of_molecule(&given.masses),
            wells: vec![given.minimum],
            crossings: vec![given.crossing],
            zero: 0.0,
            coupling: 1.0,
            high: f64::INFINITY,
            is_new: true,
            calls: given.calls,
            most_calls,
            signs: seeded(&[seed, 77]),
            seed,
        };
        learning.start()?;
        let states = learning.known.0[..2].iter();
        let highest = states.map(LearnedSurface::highest).fold(0.0, f64::max);
        learning.high = highest + 16.0 / least_beta + 0.15;
        Ok(learning)
    }

    pub fn surfaces(&self) -> &impl Surfaces {
        &self.known
    }

    /// Energies with gradients since the last time this was asked.
    pub fn take_calls(&mut self) -> usize {
        std::mem::take(&mut self.calls)
    }

    /// Whether both states stay the same when these two atoms trade places. The engine says it next
    /// to the crossing, at a place that has no symmetry itself.
    pub fn is_same_after_swap(&mut self, [one, other]: [usize; 2]) -> Result<bool, SiError> {
        /// Way of each coordinate in bohr, and the change of an energy in hartree that no swap of
        /// equal atoms makes.
        const WAY: f64 = 0.1;
        const OTHER: f64 = 1e-4;
        let mut signs = seeded(&[self.seed, 78]);
        let place = self.crossings[0].iter();
        let place: Vec<f64> = place.map(|x| x + WAY * (signs.share() - 0.5)).collect();
        let mut swapped = place.clone();
        for axis in 0..3 {
            swapped.swap(3 * one + axis, 3 * other + axis);
        }
        for state in [0, 1] {
            let (here, _) = self.call(state, &place)?;
            let (there, _) = self.call(state, &swapped)?;
            if (here - there).abs() > OTHER {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn call(&mut self, state: usize, place: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        if self.calls >= self.most_calls {
            return Err(none(&format!(
                "the surfaces are not settled after {} calls of the engine, and a larger engine_calls \
                 in general_method allows more",
                self.most_calls
            )));
        }
        self.calls += 1;
        (self.engine)(state, place)
    }

    /// The places whose learned energy counts. A place of the coupling always does.
    fn low(&self, state: usize, places: &[f64]) -> Vec<f64> {
        if state == 2 {
            return places.to_vec();
        }
        let energies = self.known.0[state].energies(places);
        let low = places.chunks_exact(3 * self.atoms()).zip(energies);
        let low = low.filter(|(_, energy)| *energy < self.high);
        low.flat_map(|(place, _)| place).copied().collect()
    }

    /// New places of one state. Returns by how much the surface missed each of them.
    fn take(&mut self, state: usize, places: &[f64]) -> Result<Vec<f64>, SiError> {
        let mut misses = Vec::new();
        let length = 3 * self.atoms();
        let ready = self.known.0[state].is_ready();
        let mut found = Vec::with_capacity(places.len() / length);
        for place in places.chunks_exact(length) {
            let (energy, mut gradient) = self.call(state, place)?;
            let energy = if state == 2 {
                gradient.iter_mut().for_each(|part| *part /= self.coupling);
                energy / self.coupling
            } else {
                energy - self.zero
            };
            found.push((place, energy, gradient));
        }
        if ready {
            let before = self.known.0[state].energies(places);
            misses.extend(before.iter().zip(&found).map(|(a, (_, b, _))| a - b));
        }
        for (place, energy, gradient) in found {
            if state == 2 || energy < self.high {
                self.known.0[state].add(place, energy, &gradient)?;
            }
        }
        Ok(misses)
    }

    fn atoms(&self) -> usize {
        self.wells[0].len() / 3
    }

    fn learn_all(&mut self) -> Result<(), SiError> {
        self.known.0.iter_mut().try_for_each(LearnedSurface::learn)
    }

    /// The structures with the states that count there.
    fn structures(&self) -> Vec<(Vec<f64>, Vec<usize>)> {
        let wells = self.wells.iter().map(|well| (well.clone(), vec![0]));
        let all: Vec<usize> = (0..self.known.0.len()).collect();
        let crossings = self.crossings.iter().map(|at| (at.clone(), all.clone()));
        wells.chain(crossings).collect()
    }

    /// Directions that change the shape of the molecule at a point, one in each column.
    fn inner(&self, point: ColRef<f64>) -> Result<Mat<f64>, SiError> {
        let size = point.nrows();
        let turns = self.frame.turns(point).ok_or_else(|| failed("the turns"))?;
        let across =
            Mat::<f64>::identity(size, size) - turns.directions.transpose() * &turns.directions;
        let eigen = across
            .self_adjoint_eigen(Side::Lower)
            .map_err(|_| failed("the directions of a structure"))?;
        Ok(eigen
            .U()
            .subcols(turns.count(), size - turns.count())
            .to_owned())
    }

    fn start(&mut self) -> Result<(), SiError> {
        let (well, crossing) = (self.wells[0].clone(), self.crossings[0].clone());
        let (energy, gradient) = self.call(0, &well)?;
        self.zero = energy;
        self.known.0[0].add(&well, 0.0, &gradient)?;
        let steps = |learning: &mut Self, structure: &[f64]| -> Result<Vec<f64>, SiError> {
            let point = learning.frame.coordinates(structure);
            let inner = learning.inner(point.as_ref())?;
            let count = inner.ncols();
            let numbers = Mat::from_fn(count, count, |_, _| learning.signs.normal());
            let turned = inner * numbers.qr().compute_thin_Q();
            let mut points = Vec::with_capacity(count * point.nrows());
            for direction in turned.col_iter() {
                let step = learning.signs.next() * FIRST_STEP / learning.frame.farthest(direction);
                points.extend(
                    point
                        .iter()
                        .zip(direction.iter())
                        .map(|(x, d)| x + step * d),
                );
            }
            Ok(learning.frame.places(&points))
        };
        let around = steps(self, &well)?;
        self.take(0, &around)?;
        let mut around = crossing.clone();
        around.extend(steps(self, &crossing)?);
        self.take(0, &around)?;
        self.take(1, &around)?;
        if self.known.0.len() > 2 {
            self.start_coupling(&around)?;
        }
        self.learn_all()
    }

    /// The first values of the coupling, which also show how large it is.
    fn start_coupling(&mut self, places: &[f64]) -> Result<(), SiError> {
        /// Way in bohr over which a slope of the coupling counts.
        const WAY: f64 = 0.3;
        let length = 3 * self.atoms();
        let mut found = Vec::new();
        for place in places.chunks_exact(length) {
            found.push((place, self.call(2, place)?));
        }
        let size = found.iter().map(|(_, (value, gradient))| {
            let slope = gradient.iter().map(|part| part * part).sum::<f64>().sqrt();
            value.hypot(WAY * slope)
        });
        let size = size.fold(0.0, f64::max);
        if !(size > 0.0 && size.is_finite()) {
            return Err(none("the coupling is zero next to the crossing"));
        }
        self.coupling = size;
        for (place, (value, gradient)) in found {
            let gradient: Vec<f64> = gradient.iter().map(|part| part / size).collect();
            self.known.0[2].add(place, value / size, &gradient)?;
        }
        Ok(())
    }

    /// Places as wide as the zero-point and the thermal motion around each structure.
    fn thermal(&mut self, beta: f64, count: usize, scale: f64) -> Result<(), SiError> {
        for (structure, states) in self.structures() {
            let point = self.frame.coordinates(&structure);
            let inner = self.inner(point.as_ref())?;
            let energies: Vec<usize> = states.iter().copied().filter(|state| *state < 2).collect();
            let mut curvature = Mat::<f64>::zeros(point.nrows(), point.nrows());
            for state in &energies {
                let found = Expansion::at(&self.frame, &self.known, *state, point.as_ref())?;
                curvature += found.curvature * faer::Scale(1.0 / energies.len() as f64);
            }
            let (squares, modes) = eigen(&inner, &curvature)?;
            let widths: Vec<f64> = squares
                .iter()
                .map(|square| {
                    let frequency = square.abs().max(1e-8).sqrt();
                    (2.0 * frequency * (0.5 * beta * frequency).tanh())
                        .sqrt()
                        .recip()
                })
                .collect();
            let mut points = Vec::with_capacity(count * point.nrows());
            for _ in 0..count {
                let parts = widths
                    .iter()
                    .map(|width| scale * width * self.signs.normal());
                let parts: Vec<f64> = parts.collect();
                let step = &modes * ColRef::from_slice(&parts);
                let share = (THERMAL_REACH / self.frame.farthest(step.as_ref())).min(1.0);
                points.extend(point.iter().zip(step.iter()).map(|(x, d)| x + share * d));
            }
            let places = self.frame.places(&points);
            for state in states {
                self.take(state, &places)?;
            }
        }
        self.learn_all()
    }

    /// The minimum or the lowest crossing of the surfaces next to `structure`.
    fn stationary(&self, structure: &[f64], crosses: bool) -> Result<Vec<f64>, SiError> {
        const STEPS: usize = 80;
        const LONGEST: f64 = 0.15;
        const DONE: f64 = 1e-4;
        let mut point = self.frame.coordinates(structure);
        for _ in 0..STEPS {
            let inner = self.inner(point.as_ref())?;
            let at = |state| Expansion::at(&self.frame, &self.known, state, point.as_ref());
            let reactant = at(0)?;
            let step = if crosses {
                to_crossing(&inner, &reactant, &at(1)?)?
            } else {
                let (squares, modes) = eigen(&inner, &reactant.curvature)?;
                let slopes = modes.transpose() * &reactant.gradient;
                let parts = Col::from_fn(squares.len(), |k| -slopes[k] / stiff(squares[k]));
                modes * parts
            };
            let way = self.frame.farthest(step.as_ref());
            if !way.is_finite() {
                return Err(failed("a minimum or a crossing of the learned surfaces"));
            }
            point += step * faer::Scale((LONGEST / way.max(1e-9)).min(1.0));
            if way < DONE {
                break;
            }
        }
        let point: Vec<f64> = point.iter().copied().collect();
        Ok(self.frame.places(&point))
    }

    /// Moves the structures to the minimum and the crossing of the surfaces, with a call at each
    /// new one.
    fn move_structures(&mut self, beta: f64) -> Result<(), SiError> {
        /// Ways of an atom in bohr that are worth a call and that a surface is known over.
        const WAYS: [f64; 2] = [0.01, 0.5];
        /// Change of the energy over the temperature that is worth a call.
        const GAIN: f64 = 0.03;
        for _ in 0..4 {
            let mut has_moved = false;
            for crosses in [false, true] {
                let states = if crosses { 2 } else { 1 };
                let all = if crosses {
                    &self.crossings
                } else {
                    &self.wells
                };
                for (k, structure) in all.clone().iter().enumerate() {
                    let new = self.stationary(structure, crosses)?;
                    let step = self.frame.coordinates(&new) - self.frame.coordinates(structure);
                    let way = self.frame.farthest(step.as_ref());
                    let gain = (0..states).map(|state| {
                        let both = [&structure[..], &new[..]].concat();
                        let energies = self.known.energies(state, &both);
                        (energies[0] - energies[1]).abs()
                    });
                    let gain = beta * gain.fold(0.0, f64::max);
                    if way <= WAYS[0] || way >= WAYS[1] || gain <= GAIN {
                        continue;
                    }
                    for state in 0..states {
                        self.take(state, &new)?;
                        self.known.0[state].learn()?;
                    }
                    let own = if crosses {
                        &mut self.crossings
                    } else {
                        &mut self.wells
                    };
                    own[k] = new;
                    has_moved = true;
                }
            }
            if !has_moved {
                break;
            }
        }
        Ok(())
    }

    /// The surfaces with the crossings, or with the minima.
    fn from(&self, pair: bool, beta: f64) -> Start<'_, Known> {
        Start {
            surfaces: &self.known,
            frame: &self.frame,
            structures: if pair { &self.crossings } else { &self.wells },
            images: &[],
            pair,
            beta,
            known: None,
        }
    }

    /// References of the surfaces as they are, or the last good ones where a fit went astray.
    fn pairs(&self, last: Option<&Pairs>, beta: f64, seed: u64) -> Result<(Pairs, bool), SiError> {
        let both = [self.from(true, beta), self.from(false, beta)];
        let number = |k| seeded(&[self.seed, seed, k]).bits();
        let found = both[0].references(EFFORT, number(1));
        let found = found.and_then(|crossings| {
            let wells = both[1].references(EFFORT, number(2))?;
            Ok(Pairs { crossings, wells })
        });
        if let Ok(pairs) = found {
            let before = last.map(|last| &last.crossings);
            let is_good = pairs.crossings.iter().enumerate().all(|(k, pair)| {
                let width = pair.width * beta;
                let share = pair.time / beta;
                let near = |last: &Vec<Reference>| is_near(last[k].time / beta, share);
                (0.3..1e3).contains(&width) && share.is_finite() && before.is_none_or(near)
            });
            if is_good {
                return Ok((pairs, true));
            }
        }
        if let Some(last) = last {
            return Ok((last.clone(), false));
        }
        let plain = |start: &Start<Known>| -> Result<Vec<Reference>, SiError> {
            let structures = start.structures.iter();
            structures.map(|at| start.plain(at)).collect()
        };
        let pairs = Pairs {
            crossings: plain(&both[0])?,
            wells: plain(&both[1])?,
        };
        Ok((pairs, false))
    }

    /// Where the paths go, on the reactant, on the product and at the hops.
    fn look(&mut self, last: Option<&Pairs>, beta: f64, round: u64) -> Result<Seen, SiError> {
        let (pairs, is_good) = self.pairs(last, beta, round)?;
        let mut candidates = vec![Vec::new(); 3];
        let mut walks = Vec::new();
        let mut signs = seeded(&[self.seed, round, 3]);
        let (known, frame) = (&self.known, &self.frame);
        let mut keep = |state: usize, places: Vec<f64>| candidates[state].extend(places);
        let shares = Share::of(&self.crossings, &[]);
        for (k, (pair, share)) in pairs.crossings.iter().zip(&shares).enumerate() {
            let sampler = Sampler {
                surfaces: known,
                frame,
                shape: &pair.shape,
                share: share.as_ref(),
            };
            let beads = pair.beads();
            let real = pair.shape.paths(beads, pair.time)?;
            let real = real.ok_or_else(|| failed("paths between the learned surfaces"))?;
            let seed = seeded(&[self.seed, round, 4, k as u64]).bits();
            let groups = sampler.anneal(&real, WALKERS, seed);
            let numbers = groups.iter().map(|group| &group.numbers[..]);
            let closed = closed_paths(&real, &numbers.collect::<Vec<_>>().concat());
            for state in 0..3 {
                keep(state, drawn(frame, &closed, beads, state, &mut signs));
            }
            let points: Vec<f64> = closed.concat();
            walks.push(Walk {
                crosses: true,
                places: frame.places(&points),
                beads,
                weights: real.weights.clone(),
            });
            let mut meaning = real.meaning();
            for node in &NODES[1..] {
                if pair.width == 0.0 {
                    break;
                }
                let time = c64::new(pair.time, node / pair.width);
                let next = pair.shape.complex_paths(&real, time, *node, &meaning);
                let Ok((paths, next)) = next else {
                    break;
                };
                meaning = next;
                let groups = sampler.anneal(&paths, WALKERS, seed);
                let numbers = groups.iter().map(|group| &group.numbers[..]);
                let closed = closed_paths(&paths, &numbers.collect::<Vec<_>>().concat());
                for state in 0..3 {
                    keep(state, drawn(frame, &closed, beads, state, &mut signs));
                }
            }
        }
        let shares = Share::of(&self.wells, &[]);
        for (k, (well, share)) in pairs.wells.iter().zip(&shares).enumerate() {
            let sampler = Sampler {
                surfaces: known,
                frame,
                shape: &well.shape,
                share: share.as_ref(),
            };
            let beads = well.beads();
            let paths = well.shape.paths(beads, 0.0)?;
            let paths = paths.ok_or_else(|| failed("paths on the learned reactant"))?;
            let seed = seeded(&[self.seed, round, 5, k as u64]).bits();
            let groups = sampler.anneal(&paths, WALKERS, seed);
            let numbers = groups.iter().map(|group| &group.numbers[..]);
            let closed = closed_paths(&paths, &numbers.collect::<Vec<_>>().concat());
            keep(0, drawn(frame, &closed, beads, 0, &mut signs));
            let points: Vec<f64> = closed.concat();
            walks.push(Walk {
                crosses: false,
                places: frame.places(&points),
                beads,
                weights: paths.weights.clone(),
            });
        }
        Ok(Seen {
            candidates,
            walks,
            pairs: is_good.then_some(pairs),
        })
    }

    /// Logarithm of the weight of each walker on the surfaces as they are.
    fn weigh(&self, walks: &[Walk]) -> Vec<Vec<f64>> {
        let place = 3 * self.atoms();
        let of_walk = |walk: &Walk| {
            let [reactant, product] = walk.beads;
            let length = (reactant + product + 1) * place;
            let mut logs = vec![0.0; walk.places.len() / length];
            for (state, weights) in walk.weights.iter().enumerate() {
                if weights.is_empty() {
                    continue;
                }
                let first = state * reactant * place;
                let own = walk.places.chunks_exact(length);
                let own = own.map(|path| &path[first..][..weights.len() * place]);
                let energies = self
                    .known
                    .energies(state, &own.collect::<Vec<_>>().concat());
                for (log, energies) in logs.iter_mut().zip(energies.chunks_exact(weights.len())) {
                    *log -= energies
                        .iter()
                        .zip(weights)
                        .map(|(e, w)| e * w)
                        .sum::<f64>();
                }
            }
            if walk.crosses {
                for bead in [0, reactant] {
                    let hops = walk.places.chunks_exact(length);
                    let hops = hops.map(|path| &path[bead * place..][..place]);
                    let couplings = self.known.couplings(&hops.collect::<Vec<_>>().concat());
                    for (log, coupling) in logs.iter_mut().zip(couplings.unwrap_or_default()) {
                        *log += (coupling.abs() + 1e-150).ln();
                    }
                }
            }
            logs
        };
        walks.iter().map(of_walk).collect()
    }

    /// Learns for this temperature until `ln k` stands still, or says in words why it does not.
    pub fn settle(&mut self, beta: f64) -> Result<Settled, SiError> {
        let free = 3 * self.atoms() - 6;
        let count = free * (free + 1) / 2;
        // The surfaces keep what they know from another temperature.
        if std::mem::take(&mut self.is_new) {
            self.thermal(beta, count, 1.0)?;
        }
        let batch = (5 * free / 2).max(8);
        let mut good: Vec<Pairs> = Vec::new();
        let mut agree = vec![false; self.known.0.len()];
        let (mut lost, mut calm) = (0, 0);
        let mut moves: Vec<f64> = Vec::new();
        for round in 0..MOST_ROUNDS {
            self.move_structures(beta)?;
            let seen = match self.look(good.first(), beta, round as u64) {
                Ok(seen) => seen,
                Err(error) => {
                    lost += 1;
                    if lost > MOST_LOST {
                        return Err(none(&format!(
                            "no paths go between the learned surfaces: {error}"
                        )));
                    }
                    self.thermal(beta, count, 1.0 + 0.1 * lost as f64)?;
                    continue;
                }
            };
            let before = self.weigh(&seen.walks);
            let mut all_known = true;
            let mut deviation = 0.0_f64;
            for (state, agrees) in agree.iter_mut().enumerate() {
                let unit = if state == 2 { 1.0 } else { 1.0 / beta };
                let places = &seen.candidates[state];
                let found = self.improve(state, places, batch, unit, beta, agrees)?;
                all_known &= found.is_some();
                deviation = deviation.max(found.unwrap_or_default());
            }
            let after = self.weigh(&seen.walks);
            let moved = moved_by(&seen.walks, &before, &after);
            moves.push(moved);
            // References from surfaces that were far off would keep out better ones.
            good.splice(0..0, seen.pairs);
            good.truncate(if moved.abs() < FAR_OFF { 2 } else { 0 });
            let is_calm = !good.is_empty() && all_known && moved.abs() < STILL;
            calm = if is_calm { calm + 1 } else { 0 };
            if calm >= 2 {
                let open = self.learn_returns(&good[0].crossings)?;
                let two = moves.iter().rev().take(2);
                let moved = two.fold(STILL, |most, moved| most.max(moved.abs()));
                return Ok(Settled {
                    error: moved.max(deviation) + open,
                    pairs: good,
                });
            }
        }
        let last = moves.last().copied().unwrap_or(f64::INFINITY);
        Err(none(&format!(
            "the learned surfaces do not settle: in the last of {MOST_ROUNDS} rounds, ln k still \
             moves by {last:.2}"
        )))
    }

    /// Calls the engine at some of `places`, unless the surface agrees with it already. Returns the
    /// deviation over `unit` that the surface expected there, or nothing where many places are far
    /// from known ones.
    fn improve(
        &mut self,
        state: usize,
        places: &[f64],
        batch: usize,
        unit: f64,
        beta: f64,
        agrees: &mut bool,
    ) -> Result<Option<f64>, SiError> {
        let length = 3 * self.atoms();
        let surface = &self.known.0[state];
        let away = surface.away(places);
        let mut sorted = away.clone();
        sorted.sort_by(f64::total_cmp);
        let within = sorted[LEAST_CANDIDATES.min(sorted.len() - 1)].max(CANDIDATES_WITHIN);
        let near = places.chunks_exact(length).zip(&away);
        let near = near.filter(|(_, away)| **away <= within);
        let near: Vec<f64> = near.flat_map(|(place, _)| place).copied().collect();
        let near = self.low(state, &near);
        if near.is_empty() {
            return Ok(None);
        }
        // Walkers on complex paths also show high places, which don't count.
        let away = surface.away(&self.low(state, places));
        let unknown = away
            .iter()
            .filter(|away| rise(away.powi(2)) * beta > UNKNOWN);
        let is_known = (unknown.count() as f64) < MOST_UNKNOWN * away.len() as f64;
        let choice = surface.choose(&near, batch / 2)?;
        let squares = choice.deviations.iter().map(|own| own * own).sum::<f64>();
        let deviation = (squares / choice.deviations.len() as f64).sqrt() / unit;
        if *agrees && deviation < 0.5 * AGREES {
            return Ok(is_known.then_some(deviation));
        }
        let mut chosen = choice.chosen;
        chosen.extend(some_of(
            near.len() / length,
            batch - batch / 2,
            &mut self.signs,
        ));
        chosen.sort_unstable();
        chosen.dedup();
        let chosen: Vec<f64> = chosen
            .iter()
            .flat_map(|k| &near[k * length..][..length])
            .copied()
            .collect();
        let misses = self.take(state, &chosen)?;
        let squares = misses.iter().map(|miss| (miss / unit).powi(2)).sum::<f64>();
        *agrees = (squares / misses.len() as f64).sqrt() < AGREES;
        self.known.0[state].learn()?;
        Ok(is_known.then_some(deviation))
    }

    /// Learns the places from which a molecule comes back to the crossing, until the size of what
    /// comes back stands still. Returns by how much it still moves otherwise.
    fn learn_returns(&mut self, references: &[Reference]) -> Result<f64, SiError> {
        let mut before: Option<Vec<f64>> = None;
        let mut apart = f64::INFINITY;
        for _ in 0..RETURN_ROUNDS {
            let all = || references.iter().zip(&self.crossings);
            let sizes = all().map(|(pair, structure)| {
                let found = later(&self.frame, &self.known, pair, structure, WINDOW, SPACING);
                found.map(|later| later.size)
            });
            let sizes = sizes.collect::<Result<Vec<f64>, _>>().ok();
            if let Some((old, new)) = before.as_ref().zip(sizes.as_ref()) {
                let pairs = || old.iter().zip(new);
                if pairs().all(|(a, b)| (a - b).abs() < 0.02 + 0.15 * a.max(*b)) {
                    return Ok(0.0);
                }
                apart = pairs().map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            }
            before = sizes;
            for (k, pair) in references.iter().enumerate() {
                let structure = self.crossings[k].clone();
                let places = low_places(&self.frame, &self.known, pair, &structure, WINDOW)?;
                for (state, places) in places.into_iter().enumerate() {
                    self.learn_some(state, &places)?;
                }
            }
        }
        // Without two sizes nothing is known about what comes back.
        if apart.is_finite() {
            Ok(apart)
        } else {
            Err(none("what comes back to the crossing could not be found"))
        }
    }

    /// The least known ones of some places. Those that are high already are left out.
    fn learn_some(&mut self, state: usize, places: &[f64]) -> Result<(), SiError> {
        let length = 3 * self.atoms();
        let places = self.low(state, places);
        let taken = some_of(places.len() / length, RETURN_CANDIDATES, &mut self.signs);
        if taken.is_empty() {
            return Ok(());
        }
        let taken: Vec<f64> = taken
            .iter()
            .flat_map(|k| &places[k * length..][..length])
            .copied()
            .collect();
        let choice = self.known.0[state].choose(&taken, RETURN_CALLS)?;
        let chosen: Vec<f64> = choice
            .chosen
            .iter()
            .flat_map(|k| &taken[k * length..][..length])
            .copied()
            .collect();
        self.take(state, &chosen)?;
        self.known.0[state].learn()
    }
}

/// Whether two shares of the time on the product belong to one crossing.
fn is_near(a: f64, b: f64) -> bool {
    let like = |a: f64, b: f64| (0.4..2.5).contains(&(a / b));
    (a - b).abs() < 0.12 && like(a, b) && like(1.0 - a, 1.0 - b)
}

/// A curvature that a step can be divided by.
fn stiff(square: f64) -> f64 {
    square.abs().max(1e-8)
}

/// Curvatures within the directions `inner`, and the vibrations as vectors of all coordinates.
fn eigen(inner: &Mat<f64>, curvature: &Mat<f64>) -> Result<(Vec<f64>, Mat<f64>), SiError> {
    let within = inner.transpose() * curvature * inner;
    let eigen = within
        .self_adjoint_eigen(Side::Lower)
        .map_err(|_| failed("the vibrations of a learned surface"))?;
    let squares = eigen.S().column_vector().iter().copied().collect();
    Ok((squares, inner * eigen.U()))
}

/// Newton step to the lowest crossing.
fn to_crossing(
    inner: &Mat<f64>,
    reactant: &Expansion,
    product: &Expansion,
) -> Result<Col<f64>, SiError> {
    let apart = inner.transpose() * (&product.gradient - &reactant.gradient);
    let slope = inner.transpose() * &reactant.gradient;
    let square = apart.squared_norm_l2();
    let share = -(slope.transpose() * &apart) / square;
    let curvature =
        &reactant.curvature + (&product.curvature - &reactant.curvature) * faer::Scale(share);
    let curvature = inner.transpose() * curvature * inner;
    let across = |vector: Col<f64>| {
        let along = (apart.transpose() * &vector) / square;
        vector - &apart * faer::Scale(along)
    };
    let onto = &apart * faer::Scale(-(product.energy - reactant.energy) / square);
    let left = across(slope + &curvature * &onto);
    let count = apart.nrows();
    let projector = Mat::from_fn(count, count, |i, j| {
        f64::from(u8::from(i == j)) - apart[i] * apart[j] / square
    });
    let (squares, modes) = eigen(&projector, &curvature)?;
    let slopes = modes.transpose() * &left;
    let parts = Col::from_fn(count, |k| {
        if squares[k].abs() > 1e-9 {
            -slopes[k] / stiff(squares[k])
        } else {
            0.0
        }
    });
    Ok(inner * (onto + modes * parts))
}

/// The paths of these numbers, each with its first bead once more at the end.
fn closed_paths<T: Coordinate>(paths: &Paths<T>, numbers: &[f64]) -> Vec<Vec<T>> {
    let points = paths.of(numbers);
    let closed = points.col_iter().map(|path| {
        let first = path.iter().take(paths.dimension);
        path.iter().chain(first).copied().collect()
    });
    closed.collect()
}

/// Some places of the paths on one state, or at the hops for the coupling. A complex place
/// gives its real part, with or without the imaginary part on one of its sides.
fn drawn<T: Coordinate>(
    frame: &Frame,
    closed: &[Vec<T>],
    beads: [usize; 2],
    state: usize,
    signs: &mut Signs,
) -> Vec<f64> {
    let d = frame.dimension();
    let [reactant, product] = beads;
    let mut points = Vec::with_capacity(KEPT * d);
    for _ in 0..KEPT {
        let path = &closed[below(closed.len(), signs)];
        let bead = match state {
            0 => below(reactant + 1, signs),
            1 => reactant + below(product + 1, signs),
            _ => reactant * below(2, signs),
        };
        let side = below(3, signs) as f64 - 1.0;
        let point = path[bead * d..][..d].iter().map(|x| x.complex());
        points.extend(point.map(|x| x.re + side * x.im));
    }
    frame.places(&points)
}

/// A random whole number below `count`.
fn below(count: usize, signs: &mut Signs) -> usize {
    ((signs.share() * count as f64) as usize).min(count - 1)
}

/// At most `most` different numbers below `count`.
fn some_of(count: usize, most: usize, signs: &mut Signs) -> Vec<usize> {
    let mut all: Vec<usize> = (0..count).collect();
    let taken = most.min(count);
    for k in 0..taken {
        all.swap(k, k + below(count - k, signs));
    }
    all.truncate(taken);
    all
}

/// How far `ln k` moves from the weights `before` to those `after`. With several crossings it
/// is the largest move of one of them.
fn moved_by(walks: &[Walk], before: &[Vec<f64>], after: &[Vec<f64>]) -> f64 {
    let mut moves = [Vec::new(), Vec::new()];
    for ((walk, before), after) in walks.iter().zip(before).zip(after) {
        let changes = before.iter().zip(after).map(|(a, b)| b - a);
        let changes: Vec<f64> = changes.filter(|change| change.is_finite()).collect();
        let top = changes.iter().copied().fold(f64::MIN, f64::max);
        let sum: f64 = changes.iter().map(|change| (change - top).exp()).sum();
        moves[usize::from(walk.crosses)].push(top + (sum / changes.len() as f64).ln());
    }
    let [wells, crossings] = moves;
    let states = wells.iter().sum::<f64>() / wells.len() as f64;
    let moves = crossings.iter().map(|own| own - states);
    let largest = moves.max_by(|a, b| a.abs().total_cmp(&b.abs()));
    largest
        .filter(|own| own.is_finite())
        .unwrap_or(f64::INFINITY)
}

#[cfg(test)]
mod tests {
    use super::super::rate::Problem;
    use super::*;

    const AMU: f64 = 1822.888;
    const MASSES: [f64; 3] = [16.0 * AMU, 12.0 * AMU, 16.0 * AMU];
    const BETA: f64 = 1.0 / (3.166_811_563_4e-6 * 500.0);

    /// Three atoms with one bond that is longer on the product.
    struct Molecule {
        has_coupling: bool,
    }

    impl Molecule {
        fn at<T: Coordinate>(&self, state: usize, place: &[T]) -> c64 {
            let bond = |i: usize, j: usize| {
                let apart =
                    [0, 1, 2].map(|k| (place[3 * i + k] + place[3 * j + k].times(-1.0)).complex());
                apart
                    .iter()
                    .fold(c64::new(0.0, 0.0), |sum, x| sum + x * x)
                    .sqrt()
            };
            let (short, long, end) = (bond(0, 1), bond(1, 2), bond(0, 2));
            if state == 2 {
                return c64::new(1.0, 0.0) + (long - 2.4) * 0.5;
            }
            let morse = |r: c64, depth: f64, steep: f64, middle: f64| {
                let part = c64::new(1.0, 0.0) - (-(r - middle) * steep).exp();
                part * part * depth
            };
            let bend = (end - 3.9) * (end - 3.9) * 0.05;
            let rest = morse(short, 0.2, 1.1, 2.2) + bend;
            if state == 0 {
                rest + morse(long, 0.15, 1.1, 2.3)
            } else {
                rest + morse(long, 0.1, 0.9, 2.75) - 0.006
            }
        }

        fn all<T: Coordinate>(&self, state: usize, places: &[T]) -> Vec<c64> {
            let places = places.chunks_exact(9);
            places.map(|place| self.at(state, place)).collect()
        }

        fn call(&self, state: usize, place: &[f64]) -> (f64, Vec<f64>) {
            const STEP: f64 = 1e-20;
            let slope = |k: usize| {
                let mut moved: Vec<c64> = place.iter().map(|x| c64::new(*x, 0.0)).collect();
                moved[k].im = STEP;
                self.at(state, &moved).im / STEP
            };
            (self.at(state, place).re, (0..9).map(slope).collect())
        }
    }

    impl Surfaces for Molecule {
        fn energies(&self, state: usize, places: &[f64]) -> Vec<f64> {
            let all = self.all(state, places).into_iter();
            all.map(|energy| energy.re).collect()
        }

        fn complex_energies(&self, state: usize, places: &[c64]) -> Vec<c64> {
            self.all(state, places)
        }

        fn couplings(&self, places: &[f64]) -> Option<Vec<f64>> {
            self.has_coupling.then(|| self.energies(2, places))
        }

        fn complex_couplings(&self, places: &[c64]) -> Option<Vec<c64>> {
            self.has_coupling.then(|| self.all(2, places))
        }
    }

    fn place(short: f64, long: f64, end: f64) -> Vec<f64> {
        let x = (short * short + end * end - long * long) / (2.0 * end);
        let y = (short * short - x * x).sqrt();
        vec![0.0, 0.0, 0.0, x, y, 0.0, end, 0.0, 0.0]
    }

    fn learning(molecule: &Molecule, most_calls: usize) -> Result<Learning<'_>, SiError> {
        let given = Given {
            masses: MASSES.to_vec(),
            minimum: place(2.2, 2.32, 3.9),
            crossing: place(2.2, 2.5, 3.95),
            noise: [[0.0; 2]; 2],
            has_coupling: molecule.has_coupling,
            calls: 0,
        };
        let engine = |state: usize, place: &[f64]| Ok(molecule.call(state, place));
        Learning::new(Box::new(engine), given, BETA, most_calls, 1)
    }

    /// The rate from about a hundred energies is that of the surfaces themselves.
    #[test]
    fn learned_surfaces_have_the_rate_of_the_true_ones() {
        for has_coupling in [false, true] {
            let molecule = Molecule { has_coupling };
            let mut learning = learning(&molecule, 500).unwrap();
            let settled = learning.settle(BETA).unwrap();
            let error = settled.error;
            assert!((STILL..0.5).contains(&error), "{error}");
            let calls = learning.take_calls();
            assert!((40..250).contains(&calls), "{calls} calls");
            let frame = &learning.frame;
            let (wells, crossings) = (&learning.wells[..], &learning.crossings[..]);
            let learned = Problem {
                surfaces: learning.surfaces(),
                frame,
                wells,
                crossings,
                images: [&[]; 2],
                beta: BETA,
                window: WINDOW,
                known: &settled.pairs,
            };
            let log = learned.rate(1).unwrap().log + 2.0 * learning.coupling.ln();
            let exact = Problem {
                surfaces: &molecule,
                frame,
                wells,
                crossings,
                images: [&[]; 2],
                beta: BETA,
                window: WINDOW,
                known: &[],
            };
            let exact = exact.rate(1).unwrap().log;
            assert!((log - exact).abs() < 0.04, "{log} and {exact}");
        }
    }

    #[test]
    fn too_few_calls_are_refused_in_words() {
        let molecule = Molecule {
            has_coupling: false,
        };
        let mut learning = learning(&molecule, 40).unwrap();
        let refused = learning.settle(BETA).err().unwrap().to_string();
        assert!(refused.contains("after 40 calls"), "{refused}");
    }
}
