//! A step to the bridge or from it, with both states from their engines along its own path.
//!
//! The surfaces of the crossing point give a first path, and engines the second order of both
//! states at some places on it. These surfaces have another path, and so on until the rate stays.

use rgsafemath_core::blue_norm2;

use super::*;
use crate::bridge_state::path::{inverted_step, StepPath};
use crate::bridge_state::quadratic::{inverted_between, step_between};

/// Places from the crossing point to the minimum where the engine of the reactant has a Hessian
/// for the first step, without a path between the outer states.
const TO_MINIMUM: usize = 4;
/// Paths of a step, each on the surfaces from the one before it, and the change of `ln k` that
/// ends them.
const REFINED: usize = 10;
const SETTLED: f64 = 0.3;
/// Two places are one below this part of the way from the minimum to the crossing point.
const SAME_PLACE: f64 = 0.02;
/// Places on each state along an inverted path.
const INVERTED_PLACES: usize = 2;
/// Paths of an inverted step after which the next places are halfway from those before.
const DAMPED: usize = 3;
/// Largest step of a point of an inverted path over the distance from the minimum to its hop.
const REACH: f64 = 0.3;
/// The same between places on one path, over their distance.
const SAME_PART: f64 = 0.1;

/// A state at the places where its engine was asked.
pub(super) type Known = Vec<(Vec<f64>, Local)>;

/// Why there is no step with engines.
#[derive(Clone, Copy, Debug)]
pub(super) enum Unknown {
    NoPath,
    NotLeast,
    TooFar,
    NotSettled,
}

impl Unknown {
    pub fn of_first(self) -> &'static str {
        match self {
            Self::NoPath => {
                "the first step to the bridge is not known: it has a path on the surfaces of the \
                 crossing point, and none with the engines along it"
            }
            Self::NotLeast => NOT_LEAST,
            Self::TooFar => TOO_FAR,
            Self::NotSettled => {
                "the first step to the bridge is not known: its rate still changes with each \
                 Hessian of the engines along its path"
            }
        }
    }

    pub fn of_second(self) -> &'static str {
        match self {
            Self::NoPath => SECOND_WITHOUT_PATH,
            Self::NotLeast => SECOND_NOT_LEAST,
            Self::TooFar => SECOND_TOO_FAR,
            Self::NotSettled => {
                "its rate still changes with each Hessian of the engines along its path"
            }
        }
    }
}

impl Place<'_, '_> {
    /// Both steps on the engines of their states. `None` without an engine for each of them. The
    /// outer states can already be known along their own path, with the steps from there, and
    /// `rough` has the steps on any surfaces.
    pub(super) fn steps_on_engines(
        &self,
        [reactant, bridge, product]: [&Local; 3],
        known: Option<&[Known; 2]>,
        starts: Option<&[Option<Step>; 2]>,
        rough: [Option<&Step>; 2],
        second_has_rate: bool,
    ) -> Option<[Result<Step, Unknown>; 2]> {
        let outer = self.channel.molecule.engines.as_ref()?;
        let engine = self.bridge_engine?;
        let at_crossing_point = |own: &Local| vec![(vec![0.0; own.gradient.len()], copy(own))];
        let again = |known: &Known| -> Known {
            (known.iter())
                .map(|(place, own)| (place.clone(), copy(own)))
                .collect()
        };
        let [first_start, second_start] = starts.cloned().unwrap_or_default();
        let (reactants, first_start) = match known {
            Some([known, _]) => (again(known), first_start),
            None => match self.reactant_to_minimum(reactant) {
                Ok(known) => (known, None),
                Err(_) => (at_crossing_point(reactant), rough[0].cloned()),
            },
        };
        let (products, second_start) = match known {
            Some([_, known]) => (again(known), second_start),
            None => (at_crossing_point(product), None),
        };
        let second_start = rough[1].cloned().or(second_start);
        let there = || at_crossing_point(bridge);
        let engines = [&outer.states[0], engine];
        let mut known = [reactants, there()];
        let first = self.step_on_engines(false, &mut known, engines, first_start);
        let engines = [engine, &outer.states[1]];
        let start = (second_start.as_ref()).and_then(|step| step.path.clone());
        let mut known = [there(), products];
        let second = self.step_on_engines(true, &mut known, engines, second_start);
        let is_known = match &second {
            Ok(_) => true,
            Err(Unknown::NotLeast | Unknown::TooFar) => false,
            Err(_) => second_has_rate,
        };
        let inverted = start
            .filter(|_| !is_known)
            .and_then(|start| self.inverted_on_engines(known, engines, start));
        Some([first, inverted.map_or(second, Ok)])
    }

    /// The inverted step on the engines of its two states, from a path on any surfaces. The states
    /// slope the same way where they cross, and the time on one of them is negative. The rate is
    /// from two paths of this search that agree.
    fn inverted_on_engines(
        &self,
        mut known: [Known; 2],
        engines: [&RefCell<EngineGate>; 2],
        mut path: StepPath,
    ) -> Option<Step> {
        let minimum = self.minimum().ok()?;
        let same = SAME_PLACE * blue_norm2(&minimum);
        let mut before: Option<f64> = None;
        for round in 0..REFINED {
            let mut changed = false;
            for (which, half) in path.halves.iter().enumerate() {
                let (places, apart) = spaced(half, INVERTED_PLACES, same);
                changed |= (self.ask(engines[which], &mut known[which], places, apart)).ok()?;
            }
            let [first, other] = known.each_ref().map(|known| surface(known));
            let states = [&first.ok()?, &other.ok()?];
            let next = |path: &StepPath| {
                let reach = REACH * away(&path.halves[0][0], &minimum);
                inverted_step(states, self.beta, path, reach)
            };
            // Without a path yet, the next Hessians are along the one around the hop.
            let (step, around) = match next(&path) {
                Some(step) => (Some(step), None),
                None => {
                    let around = self.inverted_around(states, &path.halves[0][0])?;
                    (next(&around), Some(around))
                }
            };
            let log = step.as_ref().map(|step| step.log);
            if (before.zip(log)).is_some_and(|(a, b)| (a - b).abs() < SETTLED) {
                return self.near_enough(step?).ok();
            }
            // The places of the first path can be known from the search before this one.
            if !changed && round > 0 {
                return None;
            }
            before = log;
            let found = step.and_then(|step| step.path).or(around)?;
            path = if round < DAMPED {
                found
            } else {
                found.halfway_from(&path)
            };
        }
        None
    }

    /// The inverted path on the quadratic surfaces of this place.
    fn inverted_around(&self, states: [&Expanded; 2], place: &[f64]) -> Option<StepPath> {
        let own = states.map(|state| state.local(place));
        let own = [&own[0], &own[1]];
        let mut path = (self.from_quadratic(own, inverted_between(own, self.beta)?)).path?;
        for point in path.halves.iter_mut().flatten() {
            for (own, place) in point.iter_mut().zip(place) {
                *own += place;
            }
        }
        path.points.clone_from(&path.halves[0][0]);
        Some(path)
    }

    /// A state at these places, from its engine where it is not known yet. Whether the places are
    /// others than before.
    fn ask(
        &self,
        engine: &RefCell<EngineGate>,
        known: &mut Known,
        places: Vec<Vec<f64>>,
        apart: f64,
    ) -> Result<bool, SiError> {
        let mut changed = places.len() != known.len();
        let mut next = Known::with_capacity(places.len());
        for place in places {
            let old = (known.iter()).find(|(old, _)| away(old, &place) < apart);
            next.push(match old {
                Some((old, own)) => (old.clone(), copy(own)),
                None => {
                    changed = true;
                    let own = self.of_engine(engine, &place)?;
                    (place, own)
                }
            });
        }
        *known = next;
        Ok(changed)
    }

    /// The reactant on the way from the crossing point to its minimum, from the engine.
    fn reactant_to_minimum(&self, reactant: &Local) -> Result<Known, SiError> {
        let engines = (self.channel.molecule.engines.as_ref())
            .ok_or_else(|| SiError::value("the surfaces have no engine"))?;
        let minimum = self.minimum()?;
        let mut known = vec![(vec![0.0; minimum.len()], copy(reactant))];
        for k in 1..=TO_MINIMUM {
            let part = k as f64 / TO_MINIMUM as f64;
            let place: Vec<f64> = minimum.iter().map(|x| part * x).collect();
            let own = self.of_engine(&engines.states[0], &place)?;
            known.push((place, own));
        }
        Ok(known)
    }

    /// The step on the engines of its two states. `known` has the places where they already are,
    /// and `start` is a step from these.
    fn step_on_engines(
        &self,
        second: bool,
        known: &mut [Known; 2],
        engines: [&RefCell<EngineGate>; 2],
        start: Option<Step>,
    ) -> Result<Step, Unknown> {
        let no_path = |_: SiError| Unknown::NoPath;
        let middle = |step: &Step| step.path.as_ref()?.halves[0].last().cloned();
        let minimum = (self.minimum().ok())
            .or_else(|| start.as_ref().and_then(middle))
            .ok_or(Unknown::NoPath)?;
        let same = SAME_PLACE * blue_norm2(&minimum);
        let mut before: Option<Step> = None;
        let mut given = start.filter(|step| step.path.is_some());
        for _ in 0..REFINED {
            let step = match given.take() {
                Some(step) => step,
                None => {
                    let [first, other] = known.each_ref().map(|known| surface(known));
                    let states = [&first.map_err(no_path)?, &other.map_err(no_path)?];
                    let near = before.as_ref().and_then(|step| step.path.as_ref());
                    self.step_near(second, states, &minimum, near)
                        .ok_or(Unknown::NoPath)?
                }
            };
            let path = step.path.as_ref().ok_or(Unknown::NoPath)?;
            let has_rate = step.from == StepFrom::Path;
            let settled = |before: &Step| {
                before.from == StepFrom::Path && (step.log - before.log).abs() < SETTLED
            };
            if has_rate && before.as_ref().is_some_and(settled) {
                return self.near_enough(step);
            }
            let mut changed = false;
            for (which, half) in path.halves.iter().enumerate() {
                let (places, apart) = spaced(half, PLACES[which], same);
                changed |= (self.ask(engines[which], &mut known[which], places, apart))
                    .map_err(no_path)?;
            }
            if !changed {
                return if has_rate {
                    self.near_enough(step)
                } else {
                    Err(Unknown::NoPath)
                };
            }
            before = Some(step);
        }
        Err(Unknown::NotSettled)
    }

    fn near_enough(&self, step: Step) -> Result<Step, Unknown> {
        match &step.hop {
            None => Err(Unknown::NotLeast),
            Some(hop) if self.too_far(hop) => Err(Unknown::TooFar),
            Some(_) => Ok(step),
        }
    }

    /// The step on these two surfaces, or on the quadratic ones around the hop of the last path.
    fn step_near(
        &self,
        second: bool,
        states: [&Expanded; 2],
        minimum: &[f64],
        near: Option<&StepPath>,
    ) -> Option<Step> {
        let d = minimum.len();
        let place = self.meeting(states, states[1], minimum).ok();
        let one = |_: usize, _: &[f64]| (0.0, vec![0.0; d]);
        let on_path = place.as_ref().and_then(|place| {
            let model = ThreeStates {
                reactant: states[0],
                bridge: states[usize::from(!second)],
                product: states[1],
                minimum,
                frequencies: &self.channel.molecule.frequencies,
                crossings: [place, place, place],
                log_couplings: &one,
            };
            (model.log_step_near(COARSE, second, self.beta, near)).ok()
        });
        let has_rate = on_path
            .as_ref()
            .is_some_and(|step| step.from == StepFrom::Path);
        if has_rate {
            return on_path;
        }
        let hop = (near.map(|near| near.halves[0][0].as_slice())).or(place.as_deref());
        hop.and_then(|hop| self.step_around(states, hop))
            .or(on_path)
    }

    /// The step on the quadratic surfaces of this place, inverted or not. Around their own hop they
    /// are right as long as the path stays near it.
    fn step_around(&self, states: [&Expanded; 2], place: &[f64]) -> Option<Step> {
        let own = states.map(|state| state.local(place));
        let own = [&own[0], &own[1]];
        let found = step_between(own, self.beta)?;
        let mut hop = hop_between(own, self.beta, found.time)?;
        let times = [self.beta - found.time, found.time];
        if !(0..2).all(|k| self.has_shape(own[k], &hop, times[k], LARGEST_SHAPE_ERROR)) {
            return None;
        }
        for (own, place) in hop.mean.iter_mut().zip(place) {
            *own += place;
        }
        let at_hop = vec![hop.mean.clone()];
        Some(Step {
            log: found.log,
            from: StepFrom::Path,
            path: Some(StepPath {
                halves: [at_hop.clone(), at_hop],
                points: hop.mean.clone(),
                shares: vec![1.0],
                time: found.time,
            }),
            hop: Some(hop),
        })
    }
}

pub(super) fn away(place: &[f64], other: &[f64]) -> f64 {
    let step: Vec<f64> = place.iter().zip(other).map(|(a, b)| a - b).collect();
    blue_norm2(&step)
}

/// Some points of a line at equal distances, and the distance below which another place is as
/// good as one of them. A line that is shorter than `same` has only its first point.
pub(super) fn spaced(line: &[Vec<f64>], count: usize, same: f64) -> (Vec<Vec<f64>>, f64) {
    let mut lengths = vec![0.0];
    for pair in line.windows(2) {
        lengths.push(lengths[lengths.len() - 1] + away(&pair[0], &pair[1]));
    }
    let whole = lengths[lengths.len() - 1];
    if whole < same {
        return (vec![line[0].clone()], 0.5 * same);
    }
    let mut found: Vec<usize> = (0..count)
        .map(|k| {
            let at = whole * k as f64 / (count - 1) as f64;
            let closer = |a: &usize, b: &usize| {
                let from = |k: &usize| (lengths[*k] - at).abs();
                from(a).total_cmp(&from(b))
            };
            (0..line.len()).min_by(closer).unwrap_or(0)
        })
        .collect();
    found.dedup();
    let places = found.into_iter().map(|k| line[k].clone()).collect();
    (places, SAME_PART * whole / (count - 1) as f64)
}
