//! Paths between three surfaces that have a value everywhere.

use rgsafemath_core::{exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};

use super::orders::{covariance, inverted_spread, over_points, over_time, spread_at};
use super::quadratic::{log_step_from_levels, Hop};
use super::ring::{
    log_weight, ClosedPath, Grid, Ring, Smooth, Surface, BRIDGE, DIRECT, REACTANT, THROUGH_BRIDGE,
};
use super::{over_bridge_times, BridgeTimes, End, Integral};
use crate::error::SiError;
use crate::linalg;
use crate::lower_adiabatic::Local;
use crate::spin_boson::log_vibrational_partition;

/// `beta w` of the fastest vibration above which a path is cooled down in steps from a warmer one.
const COLD: f64 = 8.0;
/// The first `beta` of such a path over the last one. The next is for a path that is lost.
const WARM: [f64; 3] = [1.0 / 8.0, 1.0 / 3.0, 1.0];
const COOLING: f64 = 1.5;
/// Parts of `beta` on the second state for paths that start from the minimum of the first one.
const RESTING_SHARES: [f64; 3] = [0.1, 0.2, 0.35];
/// Parts of `beta` on the second state where the search for a path starts without any other one.
const ANY_SHARES: [f64; 6] = [0.5, 0.3, 0.7, 0.15, 0.85, 0.05];
/// The search for the time of the least weight: its steps, the distance of the differences, the
/// largest step and the last one over the shorter one of the two times, and the smallest one of
/// that over `beta`.
const TIME_STEPS: usize = 40;
const DIFFERENCE: f64 = 0.01;
const LONGEST_TIME_STEP: f64 = 0.3;
const SAME_TIME: f64 = 1e-3;
const SMALLEST_ROOM: f64 = 1e-3;
/// Largest negative time in that search, over `beta`.
const LONGEST_PAST: f64 = 2.0;
/// Steps from the second order of the surfaces around a hop to their own shape.
const GRADUAL: usize = 5;
/// Largest fall of `ln` of the weight on the way to an end of the times that still leaves the path.
const LEVEL: f64 = 0.5;
/// Growth of the time on the product with that of all of the path.
const PRODUCT_TIME_GROWTH: f64 = 0.7;
/// Smallest share of the thermal time on either state at the start.
const SMALLEST_SHARE: f64 = 0.08;
/// Largest step of a point over the distance from the minimum to the crossing.
const REACH: f64 = 0.3;
/// Degree of the elements and nodes over the bridge times, and those that check them.
const RESOLUTION: [Grid; 2] = [
    Grid {
        degree: 12,
        nodes: [16, 4],
        newton_steps: 60,
    },
    Grid {
        degree: 10,
        nodes: [12, 3],
        newton_steps: 60,
    },
];
/// The same for surfaces that are expansions, whose error is much larger than that of the paths.
/// The time of a path grows with the third power of the degree and of the number of modes, and
/// most of it is for paths that do not exist.
pub(crate) const COARSE: Grid = Grid {
    degree: 6,
    nodes: [12, 3],
    newton_steps: 24,
};
/// Fastest vibration of the product over that of the reactant, at least.
const PRODUCT_FREQUENCY: f64 = 0.6;

/// A crossing of two surfaces in mass-weighted coordinates.
pub(crate) struct Crossing<'a, S> {
    pub states: [&'a S; 2],
    pub place: &'a [f64],
}

impl<S: Surface> Crossing<'_, S> {
    /// Share of the second state in the force that holds the crossing, and the size of the
    /// difference of the two slopes.
    fn share(&self) -> (f64, f64) {
        let [first, second] = self.states.map(|state| state.local(self.place).gradient);
        let difference: Vec<f64> = first.iter().zip(&second).map(|(a, b)| a - b).collect();
        let square = exact_dot_f64(&difference, &difference);
        let share = exact_dot_f64(&first, &difference) / square;
        (if share.is_finite() { share } else { 0.5 }, square.sqrt())
    }

    /// Whether the difference of the two states has a zero next to this place, and not only a
    /// small minimum. It is taken to second order along the difference of the slopes.
    fn is_met(&self, beta: f64) -> bool {
        let d = self.place.len();
        let [first, second] = self.states.map(|state| state.local(self.place));
        let gap = first.energy - second.energy;
        let slope: Vec<f64> = (first.gradient.iter().zip(&second.gradient))
            .map(|(a, b)| a - b)
            .collect();
        let bent: Vec<f64> = (first.hessian.chunks_exact(d))
            .zip(second.hessian.chunks_exact(d))
            .map(|(a, b)| exact_dot_f64(a, &slope) - exact_dot_f64(b, &slope))
            .collect();
        let square = exact_dot_f64(&slope, &slope);
        let curvature = exact_dot_f64(&bent, &slope) / square;
        beta * gap.abs() <= CROSSED && square > 2.0 * gap * curvature
    }

    /// Largest frequency of the second state at the crossing.
    fn frequency(&self) -> Result<f64, SiError> {
        let hessian = self.states[1].local(self.place).hessian;
        let curvatures = linalg::eigvalsh_values(&hessian, self.place.len())?;
        Ok(curvatures.iter().copied().fold(0.0, f64::max).sqrt())
    }

    /// `ln(k Z)` at a coupling of 1 without tunnelling, with the vibrations of the crossing. Two
    /// states that only come close have the energy of the upper one there.
    fn log_classical(&self, beta: f64) -> Result<f64, SiError> {
        let d = self.place.len();
        let [first, second] = self.states.map(|state| state.local(self.place));
        let (share, slope) = self.share();
        if !(slope > 0.0) {
            return Err(SiError::value(
                "the two states have the same slope where they are closest",
            ));
        }
        let normal: Vec<f64> = (first.gradient.iter().zip(&second.gradient))
            .map(|(a, b)| (a - b) / slope)
            .collect();
        let hessian: Vec<f64> = (first.hessian.iter().zip(&second.hessian))
            .map(|(a, b)| (1.0 - share) * a + share * b)
            .collect();
        let along: Vec<f64> = (hessian.chunks_exact(d))
            .map(|row| exact_dot_f64(row, &normal))
            .collect();
        let both = exact_dot_f64(&along, &normal);
        let within: Vec<f64> = (0..d * d)
            .map(|cell| {
                let (i, j) = (cell / d, cell % d);
                hessian[cell] - normal[i] * along[j] - along[i] * normal[j]
                    + normal[i] * normal[j] * both
            })
            .collect();
        let mut frequencies: Vec<f64> = linalg::eigvalsh_values(&within, d)?
            .iter()
            .map(|curvature| curvature.abs().sqrt())
            .collect();
        frequencies.sort_by(f64::total_cmp);
        // The smallest one is that of the normal, which was taken out.
        frequencies.remove(0);
        Ok(0.5 * ln_certified(2.0 * std::f64::consts::PI / beta)
            - ln_certified(slope)
            - beta * first.energy.max(second.energy)
            + log_partition(&frequencies, beta))
    }
}

/// `ln Z` of vibrations with their zero-point energy.
pub(crate) fn log_partition(frequencies: &[f64], beta: f64) -> f64 {
    log_vibrational_partition(frequencies, beta) - 0.5 * beta * exact_sum_f64(frequencies)
}

/// Largest difference of two states over the thermal energy where they still cross.
const CROSSED: f64 = 1e-3;

/// What the rate of one step to or from the bridge comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StepFrom {
    Path,
    /// The crossing without tunnelling.
    Crossing,
    /// The levels of the bridge, which is an upper limit.
    Levels,
    /// The same, in place of a path with a higher rate.
    LevelsBelowPath,
}

/// One step to or from the bridge.
#[derive(Debug, Clone)]
pub(crate) struct Step {
    /// `ln(k Z)`.
    pub log: f64,
    pub from: StepFrom,
    /// Where the path changes the state. `None` without a path, and for one whose action is not
    /// the least one among the paths around it.
    pub hop: Option<Hop>,
    pub path: Option<StepPath>,
}

/// The path of a step, as a start for the one on other surfaces.
#[derive(Debug, Clone)]
pub(crate) struct StepPath {
    /// On each state, from its hop to the middle of its time there.
    pub halves: [Vec<Vec<f64>>; 2],
    /// All of its points with their parts of the whole time, or only the hop.
    pub points: Vec<f64>,
    pub shares: Vec<f64>,
    /// Time on the second state.
    pub time: f64,
}

impl StepFrom {
    pub fn is_limit(self) -> bool {
        matches!(self, Self::Levels | Self::LevelsBelowPath)
    }

    /// What a row says about its first step.
    pub fn note(self) -> Option<&'static str> {
        match self {
            Self::Path => None,
            Self::Crossing => Some(
                "the first step to the bridge has no path, so first_step_rate_per_s has no \
                 tunnelling",
            ),
            Self::Levels => Some(
                "the first step to the bridge has no path, so first_step_rate_per_s is an upper \
                 limit of it",
            ),
            Self::LevelsBelowPath => Some(
                "the path of the first step to the bridge has a rate above the upper limit from \
                 the levels of the bridge, so first_step_rate_per_s is this limit",
            ),
        }
    }

    /// What a row says about the rate of both steps for this second one.
    pub fn second_note(self) -> Option<&'static str> {
        (self == Self::Crossing).then_some(
            "the second step from the bridge has no path, so two_step_rate_per_s has no \
             tunnelling of it",
        )
    }
}

/// `ln |D|` and its gradient at a point, of the coupling with this number.
type LogCouplings<'a> = dyn Fn(usize, &[f64]) -> (f64, Vec<f64>) + 'a;

/// The three states, their crossings and their couplings, all in mass-weighted coordinates.
pub(crate) struct ThreeStates<'a, S> {
    pub reactant: &'a S,
    pub bridge: &'a S,
    pub product: &'a S,
    /// Minimum of the reactant and its frequencies.
    pub minimum: &'a [f64],
    pub frequencies: &'a [f64],
    /// Lowest crossings of the reactant and the bridge, of the bridge and the product, and of the
    /// reactant and the product.
    pub crossings: [&'a [f64]; 3],
    /// `ln |D|` and its gradient of the couplings of the bridge to the reactant and to the
    /// product.
    pub log_couplings: &'a LogCouplings<'a>,
}

/// The rate through a bridge that is not populated.
#[derive(Clone, Debug)]
pub(crate) struct Through {
    /// `ln(k Z)` with the next orders.
    pub log: f64,
    /// The same for a direct coupling of 1 between the outer states, without the next orders.
    pub log_direct: f64,
    /// Energy of the bridge over the reactant at the hop of the direct path.
    pub gap: f64,
    pub mean_time: f64,
    pub end: End,
    pub left: f64,
    /// Change of `ln k` between two resolutions, if the second one has a result.
    pub numerical: Option<f64>,
    pub time_order: f64,
    pub point_order: f64,
    /// Half of the squares of the sizes of both orders.
    pub beyond: f64,
    /// `(D_RB^2 + D_BP^2) t^2` with the mean time `t` on the bridge.
    pub coupling_order: f64,
    /// Change of `ln k` by the change of the couplings over the width of the path.
    pub coupling_width: f64,
}

/// Where a path through the bridge starts from: its points and the time on the product.
type Start = (Vec<f64>, f64);

struct Paths<'a, S> {
    ring: &'a Ring<'a, S>,
    beta: f64,
    log_couplings: &'a LogCouplings<'a>,
}

/// Coupling at the end of each piece of the path through the bridge.
const COUPLINGS: [usize; 4] = [0, 1, 1, 0];

impl<S: Surface> Paths<'_, S> {
    fn solve(&self, s: f64, r: f64, (x, product): &Start) -> Result<ClosedPath, SiError> {
        let times = [
            self.beta - s - product,
            0.5 * s * (1.0 + r),
            *product,
            0.5 * s * (1.0 - r),
        ];
        self.ring.solve(&THROUGH_BRIDGE, Some([0, 2]), x, &times)
    }

    fn hop<'x>(&self, x: &'x [f64], piece: usize) -> (usize, &'x [f64]) {
        let first = self.ring.end_of(&THROUGH_BRIDGE, piece) * self.ring.dimension;
        (first, &x[first..first + self.ring.dimension])
    }

    fn log_coupling(&self, x: &[f64]) -> f64 {
        let logs = [0, 1, 2, 3]
            .map(|piece| (self.log_couplings)(COUPLINGS[piece], self.hop(x, piece).1).0);
        exact_sum_f64(&logs)
    }
}

impl<S: Surface> BridgeTimes for Paths<'_, S> {
    type Start = Start;

    fn log_weight(&mut self, s: f64, r: f64, from: &Start) -> Option<(f64, Start)> {
        let path = self.solve(s, r, from).ok()?;
        let log = log_weight(&path)? + self.log_coupling(&path.x);
        log.is_finite().then(|| (log, (path.x, path.times[2])))
    }
}

/// The closed path between two states without the bridge, cooled down from a warm one.
fn direct<S: Surface>(
    ring: &Ring<'_, S>,
    crossing: &Crossing<'_, S>,
    fastest: f64,
    beta: f64,
) -> Result<ClosedPath, SiError> {
    let first = if beta * fastest > COLD {
        0
    } else {
        WARM.len() - 1
    };
    let path = (WARM[first..].iter())
        .find_map(|warm| cooled(ring, crossing, warm * beta, beta))
        .ok_or_else(|| SiError::runtime("the two states have no path between them"))?;
    log_weight(&path)
        .ok_or_else(|| SiError::runtime("the path between the two states is unstable"))?;
    Ok(path)
}

/// The closed path between two states from one whose part on the first state falls to the minimum
/// and rests there. Where the first state bends down at the crossing, a path that starts at the
/// crossing runs away from the minimum.
fn from_rest<S: Surface>(
    ring: &Ring<'_, S>,
    crossing: &Crossing<'_, S>,
    minimum: &[f64],
    fastest: f64,
    beta: f64,
) -> Option<ClosedPath> {
    let d = ring.dimension;
    RESTING_SHARES.iter().find_map(|share| {
        let times = [(1.0 - share) * beta, share * beta];
        let mut x = crossing.place.repeat(ring.count(&DIRECT));
        let mut before = 0.0;
        for element in ring.elements(&DIRECT).iter().filter(|own| own.piece == 0) {
            let inside = element.points.iter().zip(&ring.nodes).skip(1);
            for (point, node) in inside.take(ring.degree) {
                let time = times[0] * (before + 0.5 * element.share * (1.0 + node));
                let [near, far, whole] =
                    [time, times[0] - time, times[0]].map(|time| exp_certified(-fastest * time));
                let left = (near + far) / (1.0 + whole);
                for (k, own) in x[point * d..(point + 1) * d].iter_mut().enumerate() {
                    *own = minimum[k] + left * (crossing.place[k] - minimum[k]);
                }
            }
            before += element.share;
        }
        let still = ring.solve(&DIRECT, None, &x, &times).ok()?;
        let path = ring.solve(&DIRECT, Some([0, 1]), &still.x, &times).ok()?;
        log_weight(&path).is_some().then_some(path)
    })
}

/// The path at the time where its weight is the least, and not only that of its action. On a stiff
/// second state the width of the paths falls with the time there faster than the action rises. A
/// weight without a least value that is nearly the one of the path anywhere leaves the path.
fn of_least_weight<S: Surface>(
    ring: &Ring<'_, S>,
    path: ClosedPath,
    beta: f64,
) -> Option<ClosedPath> {
    let mut lowest = log_at_time(&path);
    let found = least_weight(ring, &path, beta, |path| {
        let own = log_at_time(path);
        lowest = lowest.min(own);
        own
    });
    let falls = log_at_time(&path) - lowest;
    found.or_else(|| (falls < LEVEL).then_some(path))
}

/// `ln` of the weight of the paths around this one with its times.
fn log_at_time(path: &ClosedPath) -> f64 {
    -path.action - 0.5 * path.log_determinant
}

fn least_weight<S: Surface>(
    ring: &Ring<'_, S>,
    path: &ClosedPath,
    beta: f64,
    mut log: impl FnMut(&ClosedPath) -> f64,
) -> Option<ClosedPath> {
    let at = |from: &ClosedPath, time: f64| {
        ring.solve(&DIRECT, None, &from.x, &[beta - time, time])
            .ok()
    };
    let mut now = path.clone();
    let [mut low, mut high] = if now.times[1] < 0.0 {
        [-LONGEST_PAST * beta, 0.0]
    } else if now.times[1] > beta {
        [beta, (1.0 + LONGEST_PAST) * beta]
    } else {
        [0.0, beta]
    };
    for _ in 0..TIME_STEPS {
        let time = now.times[1];
        let room = time.min(beta - time).abs();
        if room < SMALLEST_ROOM * beta {
            return None;
        }
        let h = DIFFERENCE * room;
        let here = at(&now, time)?;
        let [before, after] = [at(&now, time - h)?, at(&now, time + h)?].map(|path| log(&path));
        let slope = (after - before) / (2.0 * h);
        let own = log(&here);
        let curvature = (after - own + (before - own)) / (h * h);
        let step = -slope / curvature;
        if curvature > 0.0 && step.abs() < SAME_TIME * room {
            return Some(ClosedPath {
                curvature: Some(-curvature),
                ..here
            });
        }
        if slope > 0.0 {
            high = time;
        } else {
            low = time;
        }
        let longest = LONGEST_TIME_STEP * room;
        let step = if curvature > 0.0 {
            step.clamp(-longest, longest)
        } else {
            -longest * slope.signum()
        };
        let mut next = time + step;
        if next <= low || next >= high {
            next = 0.5 * (low + high);
        }
        now = at(&here, next)?;
    }
    None
}

fn cooled<S: Surface>(
    ring: &Ring<'_, S>,
    crossing: &Crossing<'_, S>,
    warm: f64,
    beta: f64,
) -> Option<ClosedPath> {
    let share = crossing
        .share()
        .0
        .clamp(SMALLEST_SHARE, 1.0 - SMALLEST_SHARE);
    let mut x = crossing.place.repeat(ring.count(&DIRECT));
    let mut now = warm;
    let mut product = share * now;
    loop {
        let starts = [
            product,
            0.5 * product,
            0.25 * product,
            0.7 * product + 0.3 * now,
        ];
        let path = starts.iter().find_map(|time| {
            ring.solve(&DIRECT, Some([0, 1]), &x, &[now - time, *time])
                .ok()
        })?;
        if now == beta {
            return Some(path);
        }
        x = path.x;
        let next = beta.min(COOLING * now);
        product = path.times[1] * (next / now).powf(PRODUCT_TIME_GROWTH);
        now = next;
    }
}

/// The largest frequency of a surface at some places.
fn fastest_at<S: Surface>(state: &S, places: &[&Vec<f64>]) -> Option<f64> {
    let mut most = 0.0_f64;
    for place in places {
        let curvatures = linalg::eigvalsh_values(&state.local(place).hessian, place.len()).ok()?;
        most = curvatures.iter().copied().fold(most, f64::max);
    }
    Some(most.sqrt())
}

impl StepPath {
    /// Whether the time on one of the two states is negative.
    pub fn is_inverted(&self, beta: f64) -> bool {
        self.time < 0.0 || self.time > beta
    }

    fn on<S: Surface>(ring: &Ring<'_, S>, path: &ClosedPath) -> Self {
        let (d, points) = (ring.dimension, ring.count(&DIRECT));
        let hop = ring.end_of(&DIRECT, 0);
        let point = |k: usize| path.x[k * d..(k + 1) * d].to_vec();
        Self {
            halves: [
                (hop / 2..=hop).rev().map(point).collect(),
                (hop..=(hop + points) / 2).map(point).collect(),
            ],
            points: path.x.clone(),
            shares: ring.shares_of_time(&DIRECT, &path.times),
            time: path.times[1],
        }
    }

    /// This path with its hop and the middle on each state halfway from those of another one.
    pub fn halfway_from(self, other: &Self) -> Self {
        let ends = |half: &[Vec<f64>]| [half[0].clone(), half[half.len() - 1].clone()];
        let halves = [0, 1].map(|which| {
            let [own, other] = [&self, other].map(|path| ends(&path.halves[which]));
            (own.iter().zip(&other))
                .map(|(own, other)| own.iter().zip(other).map(|(a, b)| 0.5 * (a + b)).collect())
                .collect()
        });
        Self { halves, ..self }
    }

    /// The path on the points of this ring, from its hop and the middle on each state.
    fn on_ring<S: Surface>(
        &self,
        ring: &Ring<'_, S>,
        times: [f64; 2],
        fastest: [f64; 2],
    ) -> Vec<f64> {
        let d = ring.dimension;
        let mut x = self.halves[0][0].repeat(ring.count(&DIRECT));
        let mut before = [0.0; 2];
        for element in ring.elements(&DIRECT) {
            let which = element.piece;
            let half = &self.halves[which];
            let (hop, middle) = (&half[0], &half[half.len() - 1]);
            let phase = (0.5 * fastest[which] * times[which].abs()).clamp(1e-2, 50.0);
            for (point, node) in element.points.iter().zip(&ring.nodes) {
                let part = before[which] + 0.5 * element.share * (1.0 + node);
                let away = (phase * (1.0 - 2.0 * part)).cosh() - 1.0;
                let left = away / (phase.cosh() - 1.0);
                for (k, own) in x[point * d..(point + 1) * d].iter_mut().enumerate() {
                    *own = middle[k] + left * (hop[k] - middle[k]);
                }
            }
            before[which] += element.share;
        }
        x
    }
}

/// A surface on the way from its second order around a place to its own shape.
struct Between<'a, S> {
    around: (&'a [f64], &'a Local),
    own: &'a S,
    part: f64,
}

impl<S: Surface> Surface for Between<'_, S> {
    fn local(&self, x: &[f64]) -> Local {
        let (place, there) = self.around;
        let step: Vec<f64> = x.iter().zip(place).map(|(a, b)| a - b).collect();
        let bent: Vec<f64> = (there.hessian.chunks_exact(x.len()))
            .map(|row| exact_dot_f64(row, &step))
            .collect();
        let energy = exact_sum_f64(&[
            there.energy,
            exact_dot_f64(&there.gradient, &step),
            0.5 * exact_dot_f64(&bent, &step),
        ]);
        let mut own = self.own.local(x);
        let mix = |own: &mut f64, other: f64| *own = other + self.part * (*own - other);
        mix(&mut own.energy, energy);
        for (own, (slope, bent)) in own
            .gradient
            .iter_mut()
            .zip(there.gradient.iter().zip(&bent))
        {
            mix(own, slope + bent);
        }
        for (own, other) in own.hessian.iter_mut().zip(&there.hessian) {
            mix(own, *other);
        }
        own
    }
}

/// An inverted step between two surfaces, on the path with the least weight next to this one. The
/// two states slope the same way where they cross, and the time on one of them is negative.
pub(crate) fn inverted_step<S: Surface>(
    states: [&S; 2],
    beta: f64,
    near: &StepPath,
    reach: f64,
) -> Option<Step> {
    let time = near.time;
    let past = (-time).max(time - beta);
    if !(past > 0.0) {
        return None;
    }
    let ends = |k: usize| {
        [
            &near.halves[k][0],
            &near.halves[k][near.halves[k].len() - 1],
        ]
    };
    let fastest = [
        fastest_at(states[0], &ends(0))?,
        fastest_at(states[1], &ends(1))?,
    ];
    let d = near.halves[0][0].len();
    let surfaces = [states[0], states[1], states[1]];
    let mut ring = Ring::new(surfaces, d, COARSE, fastest, beta + past, reach).ok()?;
    ring.inverted = true;
    let times = [beta - time, time];
    let points = ring.count(&DIRECT);
    let x = if near.points.len() == points * d {
        near.points.clone()
    } else {
        near.on_ring(&ring, times, fastest)
    };
    let gradually = || {
        let hop = &near.halves[0][0];
        let around = states.map(|state| state.local(hop));
        let mut x = near.on_ring(&ring, times, fastest);
        let mut found = None;
        for k in 0..=GRADUAL {
            let own = [0, 1].map(|which| Between {
                around: (hop, &around[which]),
                own: states[which],
                part: k as f64 / GRADUAL as f64,
            });
            let mut ring = Ring::new(
                [&own[0], &own[1], &own[1]],
                d,
                COARSE,
                fastest,
                beta + past,
                reach,
            )
            .ok()?;
            ring.inverted = true;
            let path = ring.solve(&DIRECT, None, &x, &times).ok()?;
            x.clone_from(&path.x);
            found = Some(path);
        }
        found
    };
    let start = (ring.solve(&DIRECT, None, &x, &times).ok()).or_else(gradually)?;
    let path = least_weight(&ring, &start, beta, log_at_time)?;
    let spread = inverted_spread(&ring, &path)?;
    let log = log_weight(&path).filter(|log| log.is_finite())?;
    let found = StepPath::on(&ring, &path);
    Some(Step {
        log,
        from: StepFrom::Path,
        hop: Some(Hop {
            mean: found.halves[0][0].clone(),
            spread,
            time: path.times[1],
        }),
        path: Some(found),
    })
}

/// What a step without a path of the action starts from, with the number of its points.
enum Search<'a> {
    Near(usize),
    Anywhere(&'a [f64], usize),
}

impl<S: Surface> ThreeStates<'_, S> {
    fn direct_crossing(&self) -> Crossing<'_, S> {
        Crossing {
            states: [self.reactant, self.product],
            place: self.crossings[2],
        }
    }

    fn reach(&self) -> f64 {
        let away: Vec<f64> = (self.minimum.iter().zip(self.crossings[2]))
            .map(|(a, b)| a - b)
            .collect();
        REACH * rgsafemath_core::blue_norm2(&away)
    }

    fn fastest(&self) -> f64 {
        self.frequencies.iter().copied().fold(0.0, f64::max)
    }

    /// `ln(k Z)` of the golden rule for the first step to the bridge, or for the second one from
    /// there. Without a path it is that of the crossing without tunnelling. A first step to a
    /// bridge that the reactant never meets has the levels of the bridge then.
    pub fn log_step(&self, second: bool, beta: f64) -> Result<(f64, StepFrom), SiError> {
        let step = self.log_step_on(RESOLUTION[0], second, beta)?;
        Ok((step.log, step.from))
    }

    /// The same on this grid, with the path.
    pub fn log_step_on(&self, grid: Grid, second: bool, beta: f64) -> Result<Step, SiError> {
        self.step(grid, second, beta, |_| None)
    }

    /// The same with a path from the one on nearly these surfaces first, and from any time where
    /// there is no other. A path whose action is not stationary has a weight that can be.
    pub fn log_step_near(
        &self,
        grid: Grid,
        second: bool,
        beta: f64,
        near: Option<&StepPath>,
    ) -> Result<Step, SiError> {
        self.step(grid, second, beta, |search| match search {
            Search::Near(points) => {
                let near = near?;
                let hop = &near.halves[0][0];
                let same = near.points.len() == points * hop.len();
                let start = if same {
                    near.points.clone()
                } else {
                    hop.repeat(points)
                };
                Some((start, vec![near.time]))
            }
            Search::Anywhere(place, points) => Some((
                place.repeat(points),
                ANY_SHARES.map(|share| share * beta).to_vec(),
            )),
        })
    }

    fn step(
        &self,
        grid: Grid,
        second: bool,
        beta: f64,
        starts: impl Fn(Search<'_>) -> Option<(Vec<f64>, Vec<f64>)>,
    ) -> Result<Step, SiError> {
        let (states, place, coupling) = if second {
            ([self.bridge, self.product], self.crossings[1], 1)
        } else {
            ([self.reactant, self.bridge], self.crossings[0], 0)
        };
        let crossing = Crossing { states, place };
        let fastest = self.fastest();
        let other = crossing.frequency()?.max(PRODUCT_FREQUENCY * fastest);
        let first = if second {
            let own = [states[0], states[0]];
            Crossing { states: own, place }.frequency()?.max(fastest)
        } else {
            fastest
        };
        let ring = Ring::new(
            [states[0], states[1], states[1]],
            place.len(),
            grid,
            [first, other],
            beta,
            self.reach(),
        )?;
        let at = |x: &[f64]| (self.log_couplings)(coupling, x).0;
        let points = ring.count(&DIRECT);
        let search = |search: Search<'_>| {
            let (x, times) = starts(search)?;
            times.iter().find_map(|time| {
                let start = ring.solve(&DIRECT, None, &x, &[beta - time, *time]).ok()?;
                least_weight(&ring, &start, beta, log_at_time)
            })
        };
        let near = search(Search::Near(points));
        let by_action = (near.is_none())
            .then(|| {
                let hot = direct(&ring, &crossing, first, beta).ok();
                hot.or_else(|| {
                    let minimum = (!second).then_some(self.minimum)?;
                    from_rest(&ring, &crossing, minimum, first, beta)
                })
            })
            .flatten();
        let parts = |path: &ClosedPath| StepPath::on(&ring, path);
        let other = by_action.as_ref().map(parts);
        let found = near
            .or_else(|| of_least_weight(&ring, by_action?, beta))
            .or_else(|| search(Search::Anywhere(place, points)));
        let tunnelling = found.and_then(|path| {
            let hops = [0, 1].map(|piece| {
                let own = ring.end_of(&DIRECT, piece) * place.len();
                &path.x[own..own + place.len()]
            });
            let log = log_weight(&path)? + at(hops[0]) + at(hops[1]);
            log.is_finite().then(|| {
                let spread = spread_at(&ring, &DIRECT, &path, ring.end_of(&DIRECT, 0));
                let (mean, time) = (hops[0].to_vec(), path.times[1]);
                let hop = spread.map(|spread| Hop { mean, spread, time });
                (log, hop, parts(&path))
            })
        });
        let levels = (!second)
            .then(|| log_step_from_levels(&self.bridge.local(place), beta))
            .flatten();
        // Where two states only come close, or touch, their slopes are nearly the same, and the
        // classical rate comes out as large as one likes. In the cold it is also too large for a
        // crossing below the lowest level of the bridge. A bridge that falls along a vibration
        // there has no limit, and the first step is then not known without a path.
        let classical = (crossing.is_met(beta).then(|| crossing.log_classical(beta)))
            .unwrap_or_else(|| Err(SiError::value("the two states do not cross")))
            .and_then(|log| match levels {
                Some(most) if log > most => Err(SiError::value(
                    "the classical rate is above the limit of the levels of the bridge",
                )),
                None if !second => Err(SiError::value(
                    "the bridge has no levels that limit the classical rate",
                )),
                _ => Ok(log + 2.0 * at(place)),
            });
        let (log, from, hop, path) = match (tunnelling, classical) {
            // The classical rate can be the higher one. It leaves out the vibration across the
            // crossing, whose energy at rest is large on a light, stiff bridge.
            (Some((log, hop, path)), _) => (log, StepFrom::Path, hop, Some(path)),
            (None, Ok(classical)) => (classical, StepFrom::Crossing, None, other),
            (None, Err(error)) => {
                let log = levels.ok_or(error)?;
                (log + 2.0 * at(place), StepFrom::Levels, None, other)
            }
        };
        Ok(Step {
            log,
            from,
            hop,
            path,
        })
    }

    /// `ln(k Z)` of the outer states at the crossing with the coupling `D_RB D_BP / gap`, without
    /// tunnelling, and that gap.
    pub fn at_crossing(&self, beta: f64) -> Result<(f64, f64), SiError> {
        let place = self.crossings[2];
        let gap = self.bridge.local(place).energy - self.reactant.local(place).energy;
        let couplings = [0, 1].map(|coupling| (self.log_couplings)(coupling, place).0);
        let log = self.direct_crossing().log_classical(beta)? + 2.0 * (couplings[0] + couplings[1])
            - 2.0 * ln_certified(gap.abs().max(1.0 / beta));
        Ok((log, gap))
    }

    fn integral(
        &self,
        grid: Grid,
        beta: f64,
    ) -> Result<(Ring<'_, S>, ClosedPath, f64, Integral<Start>), SiError> {
        let crossing = self.direct_crossing();
        let fastest = self.fastest();
        let product = crossing.frequency()?.max(PRODUCT_FREQUENCY * fastest);
        let d = self.minimum.len();
        let ring = Ring::new(
            [self.reactant, self.bridge, self.product],
            d,
            grid,
            [fastest, product],
            beta,
            self.reach(),
        )?;
        let path = direct(&ring, &crossing, fastest, beta)?;
        // The bridge begins as a point at each hop.
        let hops = [0, 1].map(|piece| ring.end_of(&DIRECT, piece) * d);
        let still = |hop: usize| path.x[hop..hop + d].repeat(ring.count(&[BRIDGE]));
        let (reactant, rest) = path.x.split_at(hops[0]);
        let x = [reactant, &still(hops[0]), rest, &still(hops[1])].concat();
        let hop = &path.x[hops[0]..hops[0] + d];
        let gap = self.bridge.local(hop).energy - self.reactant.local(hop).energy;
        let mut paths = Paths {
            ring: &ring,
            beta,
            log_couplings: self.log_couplings,
        };
        let log = log_weight(&path)
            .ok_or_else(|| SiError::runtime("the path between the two states is unstable"))?;
        let log = log + paths.log_coupling(&x);
        if !log.is_finite() {
            return Err(SiError::value(
                "a coupling of the bridge is zero where the path changes the state",
            ));
        }
        let start = (x, path.times[1]);
        let found = over_bridge_times(&mut paths, beta, gap, grid.nodes, (log, start))?;
        Ok((ring, path, gap, found))
    }

    /// The integral over the times on the bridge, over the same without it for a direct coupling
    /// of 1, on a coarse grid.
    pub fn factor(&self, beta: f64) -> Result<Integral<()>, SiError> {
        let (_, path, _, found) = self.integral(COARSE, beta)?;
        let direct = log_weight(&path)
            .ok_or_else(|| SiError::runtime("the path between the two states is unstable"))?;
        Ok(Integral {
            log: found.log - direct,
            ..found.without_place()
        })
    }
}

impl<S: Smooth> ThreeStates<'_, S> {
    /// The rate through the bridge with a path for each time on it.
    pub fn through(&self, beta: f64) -> Result<Through, SiError> {
        let (ring, path, gap, found) = self.integral(RESOLUTION[0], beta)?;
        let numerical = (self.integral(RESOLUTION[1], beta).ok())
            .map(|(_, _, _, other)| (other.log - found.log).abs())
            .filter(|difference| difference.is_finite());
        let d = self.minimum.len();
        let paths = Paths {
            ring: &ring,
            beta,
            log_couplings: self.log_couplings,
        };
        let mean = paths.solve(found.mean_time, 0.0, &found.near_mean)?;
        let time = over_time(&ring, &THROUGH_BRIDGE, &mean, [0, 2])?;
        let green = covariance(&ring, &THROUGH_BRIDGE, &mean)?;
        let points = over_points(&ring, &THROUGH_BRIDGE, &mean, &green)?;
        let resting = self.minimum.repeat(ring.count(&[REACTANT]));
        let resting = ring.solve(&[REACTANT], None, &resting, &[beta])?;
        let own = over_points(
            &ring,
            &[REACTANT],
            &resting,
            &covariance(&ring, &[REACTANT], &resting)?,
        )?;
        let point_order = points - own;

        let size = mean.x.len();
        let mut slope = vec![0.0; size];
        let mut squares = [0.0; 2];
        for (piece, coupling) in COUPLINGS.into_iter().enumerate() {
            let (first, hop) = paths.hop(&mean.x, piece);
            let (log, gradient) = (self.log_couplings)(coupling, hop);
            squares[coupling] = rgsafemath_core::exp_certified(2.0 * log);
            for (slot, value) in slope[first..first + d].iter_mut().zip(gradient) {
                *slot += value;
            }
        }
        let moved: Vec<f64> = (green.chunks_exact(size))
            .map(|row| exact_dot_f64(row, &slope))
            .collect();
        Ok(Through {
            log: found.log + time.value + point_order,
            log_direct: log_weight(&path).unwrap_or(f64::NAN),
            gap,
            mean_time: found.mean_time,
            end: found.end,
            left: found.left,
            numerical,
            time_order: time.value,
            point_order,
            beyond: 0.5 * (time.size * time.size + point_order * point_order),
            coupling_order: (squares[0] + squares[1]) * found.mean_time * found.mean_time,
            coupling_width: 0.5 * exact_dot_f64(&moved, &slope),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bridge_state::expanded::Expanded;
    use crate::bridge_state::quadratic::{at_crossing, halfway, hop_between, inverted_between};
    use crate::lower_adiabatic::Local;

    const BETA: f64 = 1000.0;

    /// `energy + curvature (x - bottom)^2 / 2` with one coordinate.
    fn parabola(energy: f64, bottom: f64, curvature: f64) -> Expanded {
        let own = Local {
            energy,
            gradient: vec![0.0],
            hessian: vec![curvature],
        };
        Expanded::new(vec![(vec![bottom], own)]).unwrap()
    }

    fn first_step(bridge: &Expanded, place: f64) -> (f64, StepFrom) {
        let reactant = parabola(0.0, 0.0, 1e-4);
        let product = parabola(-0.05, 40.0, 1e-4);
        let one = |_: usize, _: &[f64]| (0.0, vec![0.0]);
        let model = ThreeStates {
            reactant: &reactant,
            bridge,
            product: &product,
            minimum: &[0.0],
            frequencies: &[1e-2],
            crossings: [&[place], &[20.0], &[7.5]],
            log_couplings: &one,
        };
        model.log_step(false, BETA).unwrap()
    }

    #[test]
    fn a_path_has_its_own_rate_below_the_classical_one() {
        // The states cross above the bottom of the bridge, but below its lowest level.
        let bridge = parabola(6.4e-3, 16.0, 1e-4);
        let states = [&parabola(0.0, 0.0, 1e-4), &bridge];
        let classical = (Crossing {
            states,
            place: &[12.0],
        })
        .log_classical(BETA)
        .unwrap();
        let [reactant, there] = states.map(|state| state.local(&[12.0]));
        let levels = log_step_from_levels(&there, BETA).unwrap();
        // The closed form has only the error of the steepest descent over the real time.
        let exact = at_crossing([&reactant, &there, &reactant], BETA, None).unwrap();
        let exact = exact.steps[0].unwrap().log;
        assert!(
            classical > exact + 2.0 && classical < levels,
            "{classical} {exact} {levels}"
        );
        let (log, from) = first_step(&bridge, 12.0);
        assert_eq!(from, StepFrom::Path);
        assert!((log - exact).abs() < 0.02, "{log} {exact}");
    }

    /// The inverted step between two states from the path on their second order around a place.
    fn inverted(states: [&Expanded; 2], place: f64, beta: f64) -> (Step, f64) {
        let own = states.map(|state| state.local(&[place]));
        let own = [&own[0], &own[1]];
        let around = inverted_between(own, beta).unwrap();
        let hop = hop_between(own, beta, around.time).unwrap();
        let there = |x: &Hop| vec![place + x.mean[0]];
        let half = |k: usize| {
            let time = [beta - around.time, around.time][k];
            vec![there(&hop), there(&halfway(own[k], &hop, time).unwrap())]
        };
        let near = StepPath {
            halves: [half(0), half(1)],
            points: there(&hop),
            shares: vec![1.0],
            time: around.time,
        };
        assert!(near.is_inverted(beta));
        let step = inverted_step(states, beta, &near, 0.3 * place.abs()).unwrap();
        (step, around.log)
    }

    #[test]
    fn an_inverted_step_between_quadratic_states_has_the_closed_form() {
        // Both states slope down to the left where they cross at 12, with their bottoms at 0 and 4.
        let first = parabola(0.0, 0.0, 1e-4);
        for (stiff, energy) in [(1e-4, 4e-3), (1.5e-4, 2.4e-3)] {
            let second = parabola(energy, 4.0, stiff);
            let place = 12.0;
            assert!((first.local(&[place]).energy - second.local(&[place]).energy).abs() < 1e-12);
            let (step, exact) = inverted([&first, &second], place, BETA);
            assert!((step.log - exact).abs() < 0.01, "{} {exact}", step.log);
            let hop = step.hop.unwrap();
            let own = [&first, &second].map(|state| state.local(&[place]));
            let there = hop_between([&own[0], &own[1]], BETA, hop.time).unwrap();
            assert!(
                (hop.mean[0] - place - there.mean[0]).abs() < 1e-2,
                "{hop:?}"
            );
            let spread = hop.spread[0] / there.spread[0];
            assert!((spread - 1.0).abs() < 1e-2, "{spread}");
        }
    }

    #[test]
    fn an_inverted_step_does_not_depend_on_the_places_of_a_quadratic_state() {
        let state = |energy: f64, bottom: f64, curvature: f64, places: &[f64]| {
            let own = parabola(energy, bottom, curvature);
            Expanded::new(
                (places.iter())
                    .map(|x| (vec![*x], own.local(&[*x])))
                    .collect(),
            )
            .unwrap()
        };
        let one = [
            state(0.0, 0.0, 1e-4, &[12.0]),
            state(2.4e-3, 4.0, 1.5e-4, &[12.0]),
        ];
        let two = [
            state(0.0, 0.0, 1e-4, &[12.0, 9.0]),
            state(2.4e-3, 4.0, 1.5e-4, &[12.0, 14.0]),
        ];
        let [one, two] = [one, two].map(|own| inverted([&own[0], &own[1]], 12.0, BETA).0.log);
        assert!((one - two).abs() < 1e-3, "{one} {two}");
    }

    #[test]
    fn a_step_to_a_stiff_bridge_has_the_time_of_its_least_weight() {
        // Four times as stiff, and met below its lowest level. The width of the paths falls with the
        // time on the bridge, and the time of the least action has a rate that is 15 times larger.
        let bridge = parabola(1e-3, 10.0, 4e-4);
        let place = 7.186_970_361_804_742;
        let [reactant, there] =
            [&parabola(0.0, 0.0, 1e-4), &bridge].map(|state| state.local(&[place]));
        let exact = at_crossing([&reactant, &there, &reactant], BETA, None).unwrap();
        let exact = exact.steps[0].unwrap().log;
        let (log, from) = first_step(&bridge, place);
        assert_eq!(from, StepFrom::Path);
        assert!((log - exact).abs() < 0.02, "{log} {exact}");
    }

    #[test]
    fn a_path_from_rest_reaches_a_crossing_where_the_reactant_bends_down() {
        // A Morse curve to second order at places from its minimum to past its inflection at 5.8.
        let (depth, range) = (0.01, 0.12);
        let morse = |x: f64| {
            let left = (-range * x).exp();
            let own = Local {
                energy: depth * (1.0 - left) * (1.0 - left),
                gradient: vec![2.0 * depth * range * left * (1.0 - left)],
                hessian: vec![2.0 * depth * range * range * left * (2.0 * left - 1.0)],
            };
            (vec![x], own)
        };
        let place = 9.0;
        let reactant = Expanded::new((0..=6).map(|k| morse(1.5 * f64::from(k))).collect()).unwrap();
        let (_, there) = morse(place);
        assert!(there.hessian[0] < 0.0);
        let bridge = Local {
            energy: there.energy,
            gradient: vec![-1e-3],
            hessian: vec![1e-4],
        };
        let bridge = Expanded::new(vec![(vec![place], bridge)]).unwrap();
        let crossing = Crossing {
            states: [&reactant, &bridge],
            place: &[place],
        };
        let frequency = (2.0 * depth).sqrt() * range;
        let other = crossing.frequency().unwrap();
        let states = [&reactant, &bridge, &bridge];
        let ring = Ring::new(states, 1, COARSE, [frequency, other], BETA, 0.3 * place).unwrap();
        let path = from_rest(&ring, &crossing, &[0.0], frequency, BETA).unwrap();
        let hop = path.x[ring.end_of(&DIRECT, 0)];
        assert!((hop - place).abs() < 0.1, "{hop}");
        let nearest = path.x.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(nearest < 0.2 * place, "{nearest}");
        let shares = ring.shares_of_time(&DIRECT, &path.times);
        assert_eq!(shares.len(), path.x.len());
        assert!((shares.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn a_bridge_that_the_reactant_never_meets_has_the_limit_of_its_levels() {
        // Three times as stiff, with its bottom at 6, so it is closest at 9.
        let bridge = parabola(7.4e-3, 6.0, 3e-4);
        let away = |x: f64| {
            let reactant = parabola(0.0, 0.0, 1e-4);
            bridge.local(&[x]).energy - reactant.local(&[x]).energy
        };
        assert!(away(9.0) > 1e-3 && away(9.0) < away(8.9) && away(9.0) < away(9.1));
        // The slopes are nearly the same there, so the classical rate would have no limit.
        for place in [9.0, 9.001, 8.99] {
            let (log, from) = first_step(&bridge, place);
            let levels = log_step_from_levels(&bridge.local(&[place]), BETA).unwrap();
            assert_eq!(from, StepFrom::Levels);
            assert!((log - levels).abs() < 1e-9, "{log} {levels}");
        }
    }

    #[test]
    fn a_bridge_that_the_reactant_only_touches_has_at_most_the_limit_of_its_levels() {
        // As above, but the states come within 1e-9 hartree at 9, or cross at 8.995 and 9.005.
        for gap in [1e-9, -2.5e-9] {
            let bridge = parabola(2.7e-3 + gap, 6.0, 3e-4);
            for place in [9.0, 9.0 + 1e-6, 9.005] {
                let (log, from) = first_step(&bridge, place);
                let levels = log_step_from_levels(&bridge.local(&[place]), BETA).unwrap();
                assert!(
                    log <= levels + 1e-9,
                    "{gap} {place} {from:?} {log} {levels}"
                );
            }
        }
    }

    #[test]
    fn a_path_without_the_least_action_has_no_spread() {
        // Across the path the reactant bends down, and the bridge holds it only when it is stiff.
        let surface = |bottom: f64, across: f64| {
            let own = Local {
                energy: 0.0,
                gradient: vec![0.0; 2],
                hessian: vec![1e-4, 0.0, 0.0, across],
            };
            Expanded::new(vec![(vec![bottom, 0.0], own)]).unwrap()
        };
        let one = |_: usize, _: &[f64]| (0.0, vec![0.0; 2]);
        for (across, held) in [(1e-4, true), (1e-6, false)] {
            let [reactant, bridge] = [surface(0.0, -5e-6), surface(12.0, across)];
            let model = ThreeStates {
                reactant: &reactant,
                bridge: &bridge,
                product: &bridge,
                minimum: &[0.0, 0.0],
                frequencies: &[1e-2],
                crossings: [&[6.0, 0.0]; 3],
                log_couplings: &one,
            };
            let step = model.log_step_on(COARSE, false, BETA).unwrap();
            assert_eq!((step.from, step.hop.is_some()), (StepFrom::Path, held));
            if let Some(hop) = &step.hop {
                // The closed form is exact between quadratic surfaces.
                let states = [&reactant, &bridge].map(|state| state.local(&[6.0, 0.0]));
                let exact = at_crossing([&states[0], &states[1], &states[0]], BETA, None).unwrap();
                let exact = exact.steps[0].unwrap();
                assert!((step.log - exact.log).abs() < 0.02, "{step:?} {exact:?}");
                assert!((hop.time - exact.time).abs() < 2.0, "{hop:?} {exact:?}");
                let there = hop_between(states.each_ref(), BETA, hop.time).unwrap();
                let mean = 6.0 + there.mean[0];
                assert!((hop.mean[0] - mean).abs() < 1e-2, "{hop:?} {mean}");
                assert!(
                    (hop.spread[0] / there.spread[0] - 1.0).abs() < 1e-2,
                    "{hop:?} {there:?}"
                );
            }
        }
    }

    #[test]
    fn a_bridge_that_the_reactant_meets_has_a_path() {
        let bridge = parabola(0.0, 12.0, 1e-4);
        let (log, from) = first_step(&bridge, 6.0);
        assert_eq!(from, StepFrom::Path);
        // The trace over both parabolas on a grid, by steepest descent over the real time.
        assert!((log - 2.13144).abs() < 1e-3, "{log}");
    }
}
