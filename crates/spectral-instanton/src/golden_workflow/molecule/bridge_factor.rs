//! What a bridge does to the rate at the crossing points of one kind.
//!
//! The integral over the times on the bridge has a closed form for the quadratic surfaces of the
//! crossing point. A reactant that is not quadratic leaves that form on its way from the minimum,
//! and it does more to the integral than the two other states. With engines the integral is
//! therefore taken again, with the reactant and the product known to second order at some places
//! along the path between them.

use rgsafemath_core::{blue_norm2, exact_dot_f64, ln_certified};

use super::{mass_weighted, per_root_mass, row_major, Channel, LobattoGoldenRate, State};
use crate::bridge_state::expanded::Expanded;
use crate::bridge_state::path::{Step, StepFrom, ThreeStates, COARSE};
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
}

/// Why there is no first step from a bridge without levels. Its surface has no end below, and
/// nothing says how far off a rate from it is.
const NO_LEVELS: &str = "the energy of the bridge falls along a vibration at the crossing \
                         point, so its surface there has no rate of the first step";

/// Largest change of the vector between two atoms from the crossing point to the hop of a step,
/// over its length. The bridge is known only at the crossing point, and farther away the
/// rate from its quadratic surface can be off by any factor.
const FARTHEST: f64 = 0.3;
const TOO_FAR: &str = "the first step to the bridge is not known: its path changes the state too \
                       far from the crossing point, where the bridge has its only Hessian";
/// Without the least action there is no spread around the path, and no rate from it.
const NOT_LEAST: &str = "the first step to the bridge is not known: the action of its path is not \
                         the least one among the paths around it";

/// Largest error of `ln k` of the second step, by a guess of what the surfaces of the crossing
/// point leave out along its path.
const LARGEST_SHAPE_ERROR: f64 = std::f64::consts::LN_10;
const SECOND_WITHOUT_PATH: &str = "it has no path";
const SECOND_NOT_LEAST: &str = "the action of its path is not the least one among the paths \
                                around it";
const SECOND_TOO_FAR: &str = "its path changes the state too far from the crossing point, where \
                              the bridge has its only Hessian";
const SECOND_SHAPE: &str = "its path goes too far on surfaces that are known only at the \
                            crossing point";

/// The molecule at one kind of crossing points, with the bridge.
pub(super) struct Place<'a, 'm> {
    pub channel: &'a Channel<'m>,
    /// Between the outer states.
    pub path: Option<&'a LobattoGoldenRate>,
    pub bridge: &'a State,
    pub beta: f64,
    /// `ln` of the rate through the bridge with a factor of 1 over the one that a first step with
    /// `k Z = 1` has at its coupling, with the bends that a step has over the reactant.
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

    /// Why this second step is not known, with the states that have only their surface of the
    /// crossing point and the time of the path on each.
    fn second_unknown(&self, step: &Step, states: &[(&Local, f64)]) -> Option<&'static str> {
        let Some(hop) = &step.hop else {
            return Some(SECOND_NOT_LEAST);
        };
        if self.distance(hop) >= FARTHEST {
            return Some(SECOND_TOO_FAR);
        }
        let error = |(state, time): &(&Local, f64)| self.shape_error(state, hop, *time);
        let small = |error: Option<f64>| error.is_some_and(|error| error < LARGEST_SHAPE_ERROR);
        (!states.iter().map(error).all(small)).then_some(SECOND_SHAPE)
    }

    /// Some points of the path on one state at equal distances, from the hop on.
    fn places(&self, path: &LobattoGoldenRate, which: usize) -> Option<Vec<Vec<f64>>> {
        let points: Vec<Vec<f64>> = (path.orbit.path(which).iter())
            .map(|(_, x)| self.coordinates(x))
            .collect::<Option<_>>()?;
        let mut lengths = vec![0.0];
        for pair in points.windows(2) {
            let step: Vec<f64> = pair[0].iter().zip(&pair[1]).map(|(a, b)| a - b).collect();
            lengths.push(lengths[lengths.len() - 1] + blue_norm2(&step));
        }
        let (count, whole) = (PLACES[which], lengths[lengths.len() - 1]);
        let mut found: Vec<usize> = (0..count)
            .map(|k| {
                let at = whole * k as f64 / (count - 1) as f64;
                let closer = |a: &usize, b: &usize| {
                    let away = |k: &usize| (lengths[*k] - at).abs();
                    away(a).total_cmp(&away(b))
                };
                (0..points.len()).min_by(closer).unwrap_or(0)
            })
            .collect();
        found.dedup();
        Some(found.into_iter().map(|k| points[k].clone()).collect())
    }

    /// One of the outer states along the path, from the engine. The reactant has its minimum too.
    fn expanded(&self, path: &LobattoGoldenRate, which: usize) -> Result<Expanded, SiError> {
        let molecule = self.channel.molecule;
        let engines = (molecule.engines.as_ref())
            .ok_or_else(|| SiError::value("the surfaces have no engine"))?;
        let line = || SiError::runtime("the atoms of the path come close to a line");
        let mut known = Vec::new();
        for place in self.places(path, which).ok_or_else(line)? {
            let mut state =
                State::of_engine(&engines.states[which], &self.channel.geometry(&place))?;
            state.energy -= engines.zero;
            known.push((place, self.internal(&state)?));
        }
        if which == 0 {
            let minimum = self.coordinates(&molecule.minimum).ok_or_else(line)?;
            let away = |k: usize| -> f64 {
                let (place, _) = &known[k];
                let step: Vec<f64> = place.iter().zip(&minimum).map(|(a, b)| a - b).collect();
                blue_norm2(&step)
            };
            // Another order of like atoms has its minimum elsewhere.
            if away(known.len() - 1) < away(0) {
                let geometry = self.channel.geometry(&minimum);
                let mut state = State::of_engine(&engines.states[0], &geometry)?;
                state.energy -= engines.zero;
                known.push((minimum, self.internal(&state)?));
            }
        }
        Expanded::new(known)
    }

    /// Whether the search for the paths of the steps would not change the row, and it takes long
    /// when there is none. That is so without an upper limit of the first step, which then has no
    /// rate, and where the limit is nothing next to the rate through the bridge.
    fn needs_no_steps(&self, limit: Option<f64>, factor: Option<f64>) -> bool {
        let through = self.over_first_step.zip(factor).map(|(a, b)| a + b);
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
        let bottom = |surface: &Expanded| -> Option<Vec<f64>> {
            let here = surface.local(&hop);
            let step = linalg::solve(&here.hessian, d, &here.gradient).ok()?;
            Some(step.iter().map(|step| -step).collect())
        };
        let minimum = (self.coordinates(&self.channel.molecule.minimum))
            .ok_or_else(|| SiError::value("the reactant has no minimum"))?;
        let halfway: Vec<f64> = minimum.iter().map(|x| 0.5 * x).collect();
        let starts = [Some(hop.clone()), Some(halfway), bottom(bridge)];
        let meeting = |states: [&Expanded; 2]| -> Result<Vec<f64>, SiError> {
            let local = states.map(|state| |x: &[f64]| state.local(x));
            let height = |x: &[f64]| local[0](x).energy.max(local[1](x).energy);
            (starts.iter().flatten())
                .filter_map(|near| closest_approach(local.each_ref(), near, &minimum).ok())
                .filter(|x| height(x).is_finite())
                .min_by(|a, b| height(a).total_cmp(&height(b)))
                .ok_or_else(|| SiError::runtime("two states do not come close"))
        };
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
        let along = along.and_then(|path| {
            let surfaces = [self.expanded(path, 0).ok()?, self.expanded(path, 1).ok()?];
            self.with_paths([&surfaces[0], &third, &surfaces[1]], None, levels)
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
        let steps = [0, 1].map(|which| {
            let paths = [&along, &still].into_iter().flatten();
            paths.filter_map(|own| own.steps[which].clone()).next()
        });
        let from_quadratic = |states: [&Local; 2], step: QuadraticStep| Step {
            log: step.log,
            from: StepFrom::Path,
            hop: hop_between(states, self.beta, step.time),
        };
        let [first, second] = steps;
        let first = first
            .or_else(|| Some(from_quadratic([&reactant, &bridge], closed.steps[0]?)))
            .map(|step| (step.log, step.from, step.hop));
        // The product is known along the path between the outer states, with engines.
        let own_path = |own: &Option<ThreePaths>| {
            let step = own.as_ref()?.steps[1].clone();
            step.filter(|step| step.from == StepFrom::Path)
        };
        let second_path = (own_path(&along).map(|step| (step, true)))
            .or_else(|| own_path(&still).map(|step| (step, false)))
            .or_else(|| {
                let step = from_quadratic([&bridge, &product], closed.steps[1]?);
                Some((step, false))
            });
        let second_unknown = match &second_path {
            None => Some(SECOND_WITHOUT_PATH),
            Some((step, product_is_known)) => {
                let time = step.hop.as_ref().map_or(0.0, |hop| hop.time);
                let states = [(&bridge, self.beta - time), (&product, time)];
                let quadratic = if *product_is_known { 1 } else { 2 };
                self.second_unknown(step, &states[..quadratic])
            }
        };
        let path = second_path.map(|(step, _)| step.log);
        let second = match second_unknown {
            None => path,
            Some(_) => second.map(|step| step.log).or(path),
        };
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
        // The levels of the bridge bound the first step, and without a path that bound is all.
        let first = match (first, levels) {
            (_, None) => Err(NO_LEVELS),
            (Some((log, StepFrom::Path, _)), Some(most)) if log > most => {
                Ok((most, StepFrom::LevelsBelowPath))
            }
            (Some((log, StepFrom::Path, hop)), Some(_)) => match hop {
                None => Err(NOT_LEAST),
                Some(hop) if self.distance(&hop) < FARTHEST => Ok((log, StepFrom::Path)),
                Some(_) => Err(TOO_FAR),
            },
            (_, Some(most)) => Ok((most, StepFrom::Levels)),
        };
        Ok(AtKind {
            factor,
            steps: [first.ok().map(|(log, _)| log), second],
            limit: first.is_ok_and(|(_, from)| from.is_limit()),
            note: first.map_or_else(Some, |(_, from)| from.note()),
            second_unknown,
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

/// What the paths on three surfaces have.
struct ThreePaths {
    factor: Option<Integral<()>>,
    steps: [Option<Step>; 2],
}
