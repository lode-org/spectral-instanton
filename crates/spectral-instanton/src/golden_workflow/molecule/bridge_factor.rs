//! What a bridge does to the rate at the crossing points of one kind.
//!
//! The integral over the times on the bridge has a closed form for the quadratic surfaces of the
//! crossing point. A reactant that is not quadratic leaves that form on its way from the minimum,
//! and it does more to the integral than the two other states. With engines the integral is
//! therefore taken again, with the reactant and the product known to second order at some places
//! along the path between them.

mod on_engines;

use std::cell::RefCell;

use on_engines::{away, spaced, Known, Unknown};
use rgsafemath_core::{exact_dot_f64, ln_certified};

use super::{mass_weighted, per_root_mass, row_major, Channel, EngineGate, LobattoGoldenRate, State};
use crate::bridge_state::expanded::Expanded;
use crate::bridge_state::path::{Step, StepFrom, StepPath, ThreeStates, COARSE};
use crate::bridge_state::quadratic::{
    at_crossing, halfway, hop_between, log_step_from_levels, Hop, QuadraticStep,
};
use crate::bridge_state::ring::Surface;
use crate::bridge_state::Integral;
use crate::diabatic_states::bridged::closest_approach;
use crate::error::SiError;
use crate::linalg;
use crate::lower_adiabatic::Local;

/// Places on the path between the outer states where each of them is known to second order, from
/// the hop to the turning point.
const PLACES: [usize; 2] = [4, 3];

/// Error of `ln k` that every row has, from the quadratic surface of the bridge.
const SMALLEST_ERROR: f64 = 0.13;
/// The error of quadratic surfaces in place of those of engines: a part of the distance between
/// the integral and `1 / gap^2`, and what it has more with the bridge below the crossing.
const FROM_GAP: f64 = 0.4;
const BELOW_CROSSING: [f64; 2] = [1.5, 0.5];
/// Distance in `ln k` from the rate through the bridge where a first step no longer counts.
const NEGLIGIBLE: f64 = 6.0;

/// The integral over the times on the bridge, over the same without the bridge.
pub(super) struct BridgeFactor {
    pub log: f64,
    pub mean_time: f64,
    /// `ln` of the part of the integral that is missing.
    pub left: f64,
    /// Error of `ln k` from the surfaces.
    pub error: f64,
    /// There are engines, but no integral with their states along the path.
    pub only_crossing: bool,
}

/// The bridge at the crossing points of one kind.
pub(super) struct AtKind {
    pub factor: Option<BridgeFactor>,
    /// `ln(k Z)` of the first and of the second step at couplings of 1.
    pub steps: [Option<f64>; 2],
    /// Whether that of the first step is an upper limit and not a rate.
    pub limit: bool,
    /// What the first step is without a path of its own.
    pub note: Option<&'static str>,
    /// Why the second step is not known. It has a rough value then, or none.
    pub second_unknown: Option<&'static str>,
    /// Energy of the hop of each step, for two atoms with engines.
    pub hops: [Option<f64>; 2],
}

/// Why there is no first step from a bridge without levels. Its surface has no end below, and
/// nothing says how far off a rate from it is.
const NO_LEVELS: &str = "the energy of the bridge falls along a vibration at the crossing \
                         point, so its surface there has no rate of the first step";

/// Largest change of the vector between two atoms from the crossing point to the hop of a step,
/// over its length. Without an engine the bridge is known only at the crossing point, and farther
/// away the rate from its quadratic surface can be off by any factor. The bends are those of the
/// crossing point on engines too.
const FARTHEST: f64 = 0.3;
/// Largest negative time of an inverted step on one of its states, over `beta`.
const LONGEST_NEGATIVE: f64 = 1.0;
const TOO_FAR: &str = "the first step to the bridge is not known: its path changes the state too \
                       far from the crossing point";
/// Without the least action there is no spread around the path, and no rate from it.
const NOT_LEAST: &str = "the first step to the bridge is not known: the action of its path is not \
                         the least one among the paths around it";

/// A step has this only for a rate. The upper limit from the levels keeps its bend.
const OPEN_BEND: &str = "the first step to the bridge is not known: the reactant or the crossing \
                         with the bridge is almost straight, and its second derivatives do not \
                         show how far it bends";

/// Largest guess of the error of `ln k` of a step from what a quadratic surface leaves out along
/// its path. In random molecules the true error of a step on the surfaces of one place was up to
/// about six times this guess.
const LARGEST_SHAPE_ERROR: f64 = 0.5;
/// The same for surfaces from files. With engines this counts only where they show no path, which is
/// a sign against the one of the crossing point.
const LARGEST_OF_FILES: f64 = std::f64::consts::LN_10;
const SECOND_WITHOUT_PATH: &str = "it has no path";
const SECOND_NOT_LEAST: &str = "the action of its path is not the least one among the paths \
                                around it";
const SECOND_TOO_FAR: &str = "its path changes the state too far from the crossing point";
const SECOND_OPEN_BEND: &str = "the reactant or the crossing of the bridge with the product is \
                                almost straight, and its second derivatives do not show how far \
                                it bends";
const SECOND_SHAPE: &str = "its path goes too far on surfaces that are known only at the \
                            crossing point";

/// The molecule at one kind of crossing points, with the bridge.
pub(super) struct Place<'a, 'm> {
    pub channel: &'a Channel<'m>,
    /// Between the outer states.
    pub path: Option<&'a LobattoGoldenRate>,
    pub bridge: &'a State,
    pub bridge_engine: Option<&'a RefCell<EngineGate>>,
    pub beta: f64,
    /// The same crossing points with nothing of the rotation in their bends.
    pub without_rotation: &'a Channel<'m>,
    /// `ln` of the rate through the bridge with a factor of 1 over the one that a first step with
    /// `k Z = 1` has at its coupling.
    pub over_first_step: Option<f64>,
}

fn copy(local: &Local) -> Local {
    Local {
        energy: local.energy,
        gradient: local.gradient.clone(),
        hessian: local.hessian.clone(),
    }
}

impl Place<'_, '_> {
    /// A state in the mass-weighted internal coordinates, from one in the frame of the crossing
    /// point.
    fn internal(&self, state: &State) -> Result<Local, SiError> {
        let channel = self.channel;
        let weighted = mass_weighted(&state.hessian, &channel.masses)?;
        Ok(Local {
            energy: state.energy,
            gradient: self.along(&per_root_mass(&state.gradient, &channel.masses)),
            hessian: row_major(&channel.split.reduce(&weighted)),
        })
    }

    fn along(&self, vector: &[f64]) -> Vec<f64> {
        let columns = self.channel.split.internal.columns().into_iter();
        columns
            .map(|column| exact_dot_f64(&column.to_vec(), vector))
            .collect()
    }

    /// Where a geometry is in these coordinates, with the molecule turned onto the crossing point.
    fn coordinates(&self, x: &[f64]) -> Option<Vec<f64>> {
        let left = self.channel.frame.left(x)?;
        let weighted: Vec<f64> = (left.iter().zip(&self.channel.masses))
            .map(|(left, mass)| left * mass.sqrt())
            .collect();
        Some(self.along(&weighted))
    }

    /// Largest change of the vector between two atoms from the crossing point to this hop, over
    /// its length at the crossing point. It is the root of the mean square over the spread too: a
    /// soft bend can reach the crossing of the two states only far from the middle of the hop.
    fn distance(&self, hop: &Hop) -> f64 {
        let d = hop.mean.len();
        let crossing = &self.channel.molecule.crossing;
        let moved: Vec<Vec<f64>> = (0..d)
            .map(|k| {
                let mut unit = vec![0.0; d];
                unit[k] = 1.0;
                self.channel.displacement(&unit)
            })
            .collect();
        let over_length = |i: usize, j: usize| -> f64 {
            let mut squares = [0.0; 2];
            for (a, b) in (0..3).map(|k| (3 * i + k, 3 * j + k)) {
                let along: Vec<f64> = moved.iter().map(|moved| moved[a] - moved[b]).collect();
                let spread: Vec<f64> = (hop.spread.chunks_exact(d))
                    .map(|row| exact_dot_f64(row, &along))
                    .collect();
                squares[0] += exact_dot_f64(&along, &hop.mean).powi(2);
                squares[0] += exact_dot_f64(&along, &spread);
                squares[1] += (crossing[a] - crossing[b]).powi(2);
            }
            (squares[0] / squares[1]).sqrt()
        };
        let pairs = (0..crossing.len() / 3).flat_map(|i| (0..i).map(move |j| (i, j)));
        pairs.map(|(i, j)| over_length(i, j)).fold(0.0, f64::max)
    }

    /// Whether a step with this hop has nothing to do with the crossing point any more.
    fn too_far(&self, hop: &Hop) -> bool {
        let negative = (-hop.time).max(hop.time - self.beta);
        self.distance(hop) >= FARTHEST || negative >= LONGEST_NEGATIVE * self.beta
    }

    /// A guess of the error of `ln k` from the terms after the second order of a state, which is
    /// known at the crossing point. The path is farthest from there halfway, and the next order
    /// is about the change of the energy times that of the lengths.
    fn shape_error(&self, state: &Local, hop: &Hop, time: f64) -> Option<f64> {
        let halfway = halfway(state, hop, time)?;
        let x = &halfway.mean;
        let bent: Vec<f64> = (state.hessian.chunks_exact(x.len()))
            .map(|row| exact_dot_f64(row, x))
            .collect();
        let change = exact_dot_f64(&state.gradient, x).abs() + 0.5 * exact_dot_f64(&bent, x).abs();
        Some(time.abs() * change * self.distance(&halfway))
    }

    /// Whether a path with this hop stays where the quadratic surface of a state has its shape.
    fn has_shape(&self, state: &Local, hop: &Hop, time: f64, largest: f64) -> bool {
        let error = self.shape_error(state, hop, time);
        error.is_some_and(|error| error < largest)
    }

    /// Why this second step is not known, with the states that have only their surface of the
    /// crossing point and the time of the path on each.
    fn second_unknown(&self, step: &Step, states: &[(&Local, f64)]) -> Option<&'static str> {
        let Some(hop) = &step.hop else {
            return Some(SECOND_NOT_LEAST);
        };
        if self.too_far(hop) {
            return Some(SECOND_TOO_FAR);
        }
        let largest = if self.bridge_engine.is_some() {
            LARGEST_SHAPE_ERROR
        } else {
            LARGEST_OF_FILES
        };
        let small = |(state, time): &(&Local, f64)| self.has_shape(state, hop, *time, largest);
        (!states.iter().all(small)).then_some(SECOND_SHAPE)
    }

    /// Some points of the path on one state at equal distances, from the hop on.
    fn places(&self, path: &LobattoGoldenRate, which: usize) -> Option<Vec<Vec<f64>>> {
        let points: Vec<Vec<f64>> = (path.orbit.path(which).iter())
            .map(|(_, x)| self.coordinates(x))
            .collect::<Option<_>>()?;
        Some(spaced(&points, PLACES[which], 0.0).0)
    }

    /// What an engine has at a place.
    fn of_engine(&self, engine: &RefCell<EngineGate>, place: &[f64]) -> Result<Local, SiError> {
        let zero = (self.channel.molecule.engines.as_ref()).map_or(0.0, |engines| engines.zero);
        let mut state = State::of_engine(engine, &self.channel.geometry(place))?;
        state.energy -= zero;
        self.internal(&state)
    }

    fn minimum(&self) -> Result<Vec<f64>, SiError> {
        (self.coordinates(&self.channel.molecule.minimum))
            .ok_or_else(|| SiError::value("the reactant has no minimum"))
    }

    /// Where two states come closest, at the lowest energy.
    fn meeting(
        &self,
        states: [&Expanded; 2],
        bridge: &Expanded,
        minimum: &[f64],
    ) -> Result<Vec<f64>, SiError> {
        let d = minimum.len();
        let hop = vec![0.0; d];
        let bottom = || -> Option<Vec<f64>> {
            let here = bridge.local(&hop);
            let step = linalg::solve(&here.hessian, d, &here.gradient).ok()?;
            Some(step.iter().map(|step| -step).collect())
        };
        let halfway: Vec<f64> = minimum.iter().map(|x| 0.5 * x).collect();
        let starts = [Some(hop.clone()), Some(halfway), bottom()];
        let local = states.map(|state| |x: &[f64]| state.local(x));
        let height = |x: &[f64]| local[0](x).energy.max(local[1](x).energy);
        (starts.iter().flatten())
            .filter_map(|near| closest_approach(local.each_ref(), near, minimum).ok())
            .filter(|x| height(x).is_finite())
            .min_by(|a, b| height(a).total_cmp(&height(b)))
            .ok_or_else(|| SiError::runtime("two states do not come close"))
    }

    /// One of the outer states along the path, from the engine. The reactant has its minimum too.
    fn expanded(&self, path: &LobattoGoldenRate, which: usize) -> Result<Known, SiError> {
        let molecule = self.channel.molecule;
        let engines = (molecule.engines.as_ref())
            .ok_or_else(|| SiError::value("the surfaces have no engine"))?;
        let engine = &engines.states[which];
        let line = || SiError::runtime("the atoms of the path come close to a line");
        let mut known = Vec::new();
        for place in self.places(path, which).ok_or_else(line)? {
            let own = self.of_engine(engine, &place)?;
            known.push((place, own));
        }
        if which == 0 {
            let minimum = self.coordinates(&molecule.minimum).ok_or_else(line)?;
            let from_minimum = |k: usize| away(&known[k].0, &minimum);
            // Another order of like atoms has its minimum elsewhere.
            if from_minimum(known.len() - 1) < from_minimum(0) {
                let own = self.of_engine(engine, &minimum)?;
                known.push((minimum, own));
            }
        }
        Ok(known)
    }

    /// Whether the search for the paths of the steps would not change the row, and it takes long
    /// when there is none. That is so without an upper limit of the first step, which then has no
    /// rate, and where the limit is nothing next to the rate through the bridge.
    fn needs_no_steps(&self, limit: Option<f64>, factor: Option<f64>) -> bool {
        let own = self.log_levels_over_reactant();
        let through = (self.over_first_step.zip(factor).zip(own)).map(|((a, b), own)| a + b - own);
        limit.is_none_or(|limit| through.is_some_and(|through| limit < through - NEGLIGIBLE))
    }

    /// The rates that three surfaces have with a path for each. The integral over the bridge times
    /// is only taken when it is not known, and the steps when the limit of the first one matters.
    fn with_paths(
        &self,
        surfaces: [&Expanded; 3],
        known: Option<f64>,
        limit: Option<f64>,
    ) -> Result<ThreePaths, SiError> {
        let [reactant, bridge, product] = surfaces;
        let d = self.channel.internal[0].gradient.len();
        let hop = vec![0.0; d];
        let minimum = self.minimum()?;
        let meeting = |states| self.meeting(states, bridge, &minimum);
        let crossings = [meeting([reactant, bridge])?, meeting([bridge, product])?];
        let one = |_: usize, _: &[f64]| (0.0, vec![0.0; d]);
        let model = ThreeStates {
            reactant,
            bridge,
            product,
            minimum: &minimum,
            frequencies: &self.channel.molecule.frequencies,
            crossings: [&crossings[0], &crossings[1], &hop],
            log_couplings: &one,
        };
        let factor = (known.is_none().then(|| model.factor(self.beta).ok())).flatten();
        let own = known.or(factor.as_ref().map(|own| own.log));
        if self.needs_no_steps(limit, own) {
            return Ok(ThreePaths {
                factor,
                steps: [None, None],
            });
        }
        Ok(ThreePaths {
            factor,
            steps: [false, true].map(|second| {
                let step = model.log_step_on(COARSE, second, self.beta).ok();
                step.filter(|step| step.log.is_finite())
            }),
        })
    }

    /// The two states of a step at the crossing point.
    fn states_of(&self, second: bool) -> [State; 2] {
        let bridge = self.bridge.clone();
        let crossed = &self.without_rotation.molecule.crossed;
        if second {
            [bridge, crossed[1].clone()]
        } else {
            [crossed[0].clone(), bridge]
        }
    }

    /// Whether the bends of a step are too open for its rate.
    fn has_open_bends(&self, second: bool) -> bool {
        let states = self.states_of(second);
        (self.without_rotation).has_open_bends_between(&states, self.beta)
    }

    /// `ln` of what `k Z` of a step along this path has for its bends and for the turns of the
    /// molecule, over the reactant. Without a path it is that of the crossing point.
    fn log_over_reactant(&self, second: bool, path: Option<&StepPath>) -> Option<f64> {
        let channel = self.without_rotation;
        let bends = channel.log_bends_between(&self.states_of(second), self.beta);
        let places: Vec<(f64, Vec<f64>)> = match path {
            None => vec![(1.0, channel.molecule.crossing.clone())],
            Some(path) => {
                let places = path.points.chunks_exact(path.halves[0][0].len());
                (path.shares.iter().zip(places))
                    .map(|(share, place)| (*share, self.channel.geometry(place)))
                    .collect()
            }
        };
        let turns = channel.log_turns_over_reactant(&places).ok()?;
        Some(bends + turns).filter(|log| log.is_finite())
    }

    /// The same for the levels of the bridge. Their vibrations are those of the bridge alone, and
    /// the bends of a crossing can be much softer.
    fn log_levels_over_reactant(&self) -> Option<f64> {
        let channel = self.without_rotation;
        let bends = channel.log_bends_of(self.bridge, self.beta).ok()?;
        let place = [(1.0, channel.molecule.crossing.clone())];
        let turns = channel.log_turns_over_reactant(&place).ok()?;
        Some(bends + turns).filter(|log| log.is_finite())
    }

    /// Energy of the hop of a step between two atoms: the highest one of those where its path turns
    /// on each state and of the lowest level of its first state. The path of the least weight can
    /// have different energies at its two ends. A first step without a path has the levels of the
    /// bridge, from the lowest one on.
    fn energy_of_hop(&self, second: bool, path: Option<&StepPath>) -> Option<f64> {
        let molecule = self.channel.molecule;
        let outer = (molecule.engines.as_ref()).filter(|_| molecule.modes() == 1)?;
        let bridge = self.bridge_engine?;
        let lowest_of_reactant = molecule.lowest_of_bond();
        let Some(path) = path else {
            let lowest = lowest_level(&self.internal(self.bridge).ok()?);
            return (!second).then(|| lowest.max(lowest_of_reactant));
        };
        let turning = [path.halves[0].last()?, path.halves[1].last()?];
        let energy = |engine: &RefCell<EngineGate>, place: &[f64]| {
            let geometry = self.channel.geometry(place);
            let (energy, _) = engine.borrow_mut().one(&geometry).ok()?;
            Some(energy - outer.zero)
        };
        let [first, last] = if second {
            let own = self.of_engine(bridge, turning[0]).ok()?;
            let first = own.energy.max(lowest_level(&own));
            [first, energy(&outer.states[1], turning[1])?]
        } else {
            let first = energy(&outer.states[0], turning[0])?;
            [first.max(lowest_of_reactant), energy(bridge, turning[1])?]
        };
        Some(first.max(last))
    }

    /// A step from its closed form, with a path that has only its hop and the middle on each state.
    fn from_quadratic(&self, states: [&Local; 2], step: QuadraticStep) -> Step {
        let hop = hop_between(states, self.beta, step.time);
        let path = hop.as_ref().and_then(|hop| {
            let times = [self.beta - step.time, step.time];
            let half = |k: usize| {
                let middle = halfway(states[k], hop, times[k])?.mean;
                Some(vec![hop.mean.clone(), middle])
            };
            Some(StepPath {
                halves: [half(0)?, half(1)?],
                points: hop.mean.clone(),
                shares: vec![1.0],
                time: step.time,
            })
        });
        Step {
            log: step.log,
            from: StepFrom::Path,
            hop,
            path,
        }
    }

    pub fn find(&self) -> Result<AtKind, SiError> {
        let bridge = self.internal(self.bridge)?;
        let [reactant, product] = [0, 1].map(|which| {
            let own = &self.channel.internal[which];
            Local {
                energy: own.energy,
                gradient: own.gradient.clone(),
                hessian: own.hessian.clone(),
            }
        });
        let gap = bridge.energy - reactant.energy;
        let closed = at_crossing([&reactant, &bridge, &product], self.beta, None)?;
        let hop = vec![0.0; reactant.gradient.len()];
        let quadratic = |own: &Local| Expanded::new(vec![(hop.clone(), copy(own))]);
        let third = quadratic(&bridge)?;
        let levels = log_step_from_levels(&bridge, self.beta);
        let along = self
            .path
            .filter(|_| self.channel.molecule.engines.is_some());
        let outer = along
            .and_then(|path| Some([self.expanded(path, 0).ok()?, self.expanded(path, 1).ok()?]));
        let along = outer.as_ref().and_then(|[reactant, product]| {
            self.with_paths(
                [&surface(reactant).ok()?, &third, &surface(product).ok()?],
                None,
                levels,
            )
            .ok()
        });
        let known = closed.factor.as_ref().map(|own| own.log);
        let whole = |own: &ThreePaths| {
            let factor = own.factor.as_ref().map(|own| own.log);
            let steps = own.steps.iter().all(Option::is_some);
            factor.is_some() && (steps || self.needs_no_steps(levels, factor))
        };
        let still = if known.is_some()
            && (along.as_ref().is_some_and(whole) || self.needs_no_steps(levels, known))
        {
            None
        } else {
            let own = [quadratic(&reactant)?, quadratic(&product)?];
            self.with_paths([&own[0], &third, &own[1]], known, levels)
                .ok()
        };
        let on_paths = |one: &Option<ThreePaths>| one.as_ref()?.factor.as_ref().map(|own| own.log);
        let quadratic = closed
            .factor
            .as_ref()
            .map(|own| own.log)
            .or(on_paths(&still));
        let over_gap = -2.0 * ln_certified(gap.abs().max(1.0 / self.beta));
        let has_engines = self.channel.molecule.engines.is_some();
        let states = [&reactant, &bridge, &product];
        let first = [&along, &still]
            .into_iter()
            .find_map(|own| own.as_ref()?.steps[0].clone())
            .or_else(|| Some(self.from_quadratic([states[0], states[1]], closed.steps[0]?)));
        // The product is known along the path between the outer states, with engines.
        let own_path = |own: &Option<ThreePaths>| {
            let step = own.as_ref()?.steps[1].clone();
            step.filter(|step| step.from == StepFrom::Path)
        };
        let second = (own_path(&along).map(|step| (step, true)))
            .or_else(|| own_path(&still).map(|step| (step, false)))
            .or_else(|| {
                let step = self.from_quadratic([states[1], states[2]], closed.steps[1]?);
                Some((step, false))
            });
        let second_unknown = match &second {
            None => Some(SECOND_WITHOUT_PATH),
            Some((step, product_is_known)) => {
                let time = step.hop.as_ref().map_or(0.0, |hop| hop.time);
                let states = [(states[1], self.beta - time), (states[2], time)];
                let quadratic = if *product_is_known { 1 } else { 2 };
                self.second_unknown(step, &states[..quadratic])
            }
        };
        let rough = [first.as_ref(), second.as_ref().map(|(step, _)| step)];
        let (known, starts) = (outer.as_ref(), along.as_ref().map(|own| &own.steps));
        let [first_on_engines, second_on_engines] = self
            .steps_on_engines(states, known, starts, rough, second_unknown.is_none())
            .map_or([None, None], |steps| steps.map(Some));

        // The levels of the bridge bound the first step, and without a path that bound is all.
        let on_path = first.filter(|step| step.from == StepFrom::Path);
        let first = match (first_on_engines, on_path, levels) {
            (Some(Ok(step)), ..) => Ok((step.log, StepFrom::Path, step.path)),
            (Some(Err(why)), Some(_), _) => Err(why.of_first()),
            (_, _, None) => Err(NO_LEVELS),
            (_, None, Some(most)) => Ok((most, StepFrom::Levels, None)),
            (_, Some(step), Some(most)) if step.log > most => {
                Ok((most, StepFrom::LevelsBelowPath, step.path))
            }
            (_, Some(step), Some(_)) => match &step.hop {
                None => Err(NOT_LEAST),
                Some(hop) if self.too_far(hop) => Err(TOO_FAR),
                Some(_) => Ok((step.log, StepFrom::Path, step.path)),
            },
        };
        let first = first.and_then(|first| match first.1 {
            StepFrom::Path if self.has_open_bends(false) => Err(OPEN_BEND),
            _ => Ok(first),
        });
        let first_log = first.as_ref().ok().and_then(|(log, from, path)| {
            let over = match from {
                StepFrom::Path => self.log_over_reactant(false, path.as_ref()),
                _ => self.log_levels_over_reactant(),
            };
            Some(log + over?)
        });
        let first_hop =
            (first.as_ref().ok()).and_then(|(_, _, path)| self.energy_of_hop(false, path.as_ref()));
        let (first_from, no_first) = match first {
            Ok((_, from, _)) => (Some(from), None),
            Err(why) => (None, Some(why)),
        };

        let rough = || {
            let paths = [&along, &still].into_iter();
            paths
                .filter_map(|own| own.as_ref()?.steps[1].clone())
                .next()
        };
        let (second, second_unknown) = match second_on_engines {
            Some(Ok(step)) => (Some(step), None),
            Some(Err(why @ (Unknown::NotLeast | Unknown::TooFar))) => {
                (rough(), Some(why.of_second()))
            }
            // The surfaces of the crossing point can have the path that the engines do not show or
            // do not settle, and they hold along it.
            _ if second_unknown.is_none() => (second.map(|(step, _)| step), None),
            _ => (rough().or(second.map(|(step, _)| step)), second_unknown),
        };
        let second_unknown =
            second_unknown.or_else(|| self.has_open_bends(true).then_some(SECOND_OPEN_BEND));
        let second_hop = (second.as_ref())
            .filter(|_| second_unknown.is_none())
            .and_then(|step| self.energy_of_hop(true, step.path.as_ref()));
        let second_log = second
            .and_then(|step| Some(step.log + self.log_over_reactant(true, step.path.as_ref())?));

        let factor = if let Some(own) = along.and_then(|own| own.factor) {
            let moved = (own.log - quadratic.unwrap_or(over_gap)).abs();
            Some(BridgeFactor::new(own, SMALLEST_ERROR + moved, false))
        } else {
            let own = closed.factor.map(Integral::without_place);
            own.or(still.and_then(|own| own.factor)).map(|own| {
                let away = (own.log - over_gap).abs();
                let error = match (has_engines, gap > 0.0) {
                    (false, _) => 0.0,
                    (true, true) => FROM_GAP * away,
                    (true, false) => (FROM_GAP + BELOW_CROSSING[0]) * away + BELOW_CROSSING[1],
                };
                BridgeFactor::new(own, SMALLEST_ERROR + error, has_engines)
            })
        };
        Ok(AtKind {
            factor,
            steps: [first_log, second_log],
            limit: first_from.is_some_and(StepFrom::is_limit),
            note: no_first.or_else(|| first_from?.note()),
            second_unknown,
            hops: [first_hop, second_hop],
        })
    }
}

impl BridgeFactor {
    fn new(own: Integral<()>, error: f64, only_crossing: bool) -> Self {
        Self {
            log: own.log,
            mean_time: own.mean_time,
            left: own.left,
            error,
            only_crossing,
        }
    }
}

/// Energy of the lowest level of one vibration on the quadratic surface of a place.
fn lowest_level(own: &Local) -> f64 {
    let [slope, curvature] = [own.gradient[0], own.hessian[0]];
    if curvature > 0.0 {
        own.energy - 0.5 * slope * slope / curvature + 0.5 * curvature.sqrt()
    } else {
        f64::NEG_INFINITY
    }
}

fn surface(known: &[(Vec<f64>, Local)]) -> Result<Expanded, SiError> {
    let places = known.iter().map(|(place, own)| (place.clone(), copy(own)));
    Expanded::new(places.collect())
}

/// What the paths on three surfaces have.
struct ThreePaths {
    factor: Option<Integral<()>>,
    steps: [Option<Step>; 2],
}
