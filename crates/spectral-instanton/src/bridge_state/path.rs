//! Paths between three surfaces that have a value everywhere.

use rgsafemath_core::{exact_dot_f64, exact_sum_f64, ln_certified};

use super::orders::{covariance, over_points, over_time, spread_at};
use super::quadratic::{log_step_from_levels, Hop};
use super::ring::{
    log_weight, ClosedPath, Grid, Ring, Smooth, Surface, BRIDGE, DIRECT, REACTANT, THROUGH_BRIDGE,
};
use super::{over_bridge_times, BridgeTimes, End, Integral};
use crate::error::SiError;
use crate::linalg;
use crate::spin_boson::log_vibrational_partition;

/// `beta w` of the fastest vibration above which a path is cooled down in steps from a warmer one.
const COLD: f64 = 8.0;
/// The first `beta` of such a path over the last one. The next is for a path that is lost.
const WARM: [f64; 3] = [1.0 / 8.0, 1.0 / 3.0, 1.0];
const COOLING: f64 = 1.5;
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

    /// The same on this grid, with the hop of the path.
    pub fn log_step_on(&self, grid: Grid, second: bool, beta: f64) -> Result<Step, SiError> {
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
        let tunnelling = direct(&ring, &crossing, first, beta).ok().and_then(|path| {
            let hops = [0, 1].map(|piece| {
                let own = ring.end_of(&DIRECT, piece) * place.len();
                &path.x[own..own + place.len()]
            });
            let log = log_weight(&path)? + at(hops[0]) + at(hops[1]);
            log.is_finite().then(|| {
                let spread = spread_at(&ring, &DIRECT, &path, ring.end_of(&DIRECT, 0));
                let (mean, time) = (hops[0].to_vec(), path.times[1]);
                (log, spread.map(|spread| Hop { mean, spread, time }))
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
        let (log, from, hop) = match (tunnelling, classical) {
            // The classical rate can be the higher one. It leaves out the vibration across the
            // crossing, whose energy at rest is large on a light, stiff bridge.
            (Some((log, hop)), _) => (log, StepFrom::Path, hop),
            (None, Ok(classical)) => (classical, StepFrom::Crossing, None),
            (None, Err(error)) => {
                let log = levels.ok_or(error)?;
                (log + 2.0 * at(place), StepFrom::Levels, None)
            }
        };
        Ok(Step { log, from, hop })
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
    use crate::bridge_state::quadratic::at_crossing;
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
            if let Some(hop) = step.hop {
                // As in equilibrium on one parabola, because both have the same curvature.
                let width = 0.5 / (1e-2 * (0.5 * BETA * 1e-2_f64).tanh());
                assert!(
                    (hop.spread[0] / width - 1.0).abs() < 1e-3,
                    "{:?}",
                    hop.spread
                );
                assert!((hop.mean[0] - 6.0).abs() < 1e-6, "{:?}", hop.mean);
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
