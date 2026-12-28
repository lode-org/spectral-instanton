//! Paths between three surfaces that have a value everywhere.

use rgsafemath_core::{exact_dot_f64, exact_sum_f64, ln_certified};

use super::orders::{covariance, over_points, over_time};
use super::ring::{log_weight, ClosedPath, Ring, Surface, BRIDGE, DIRECT, REACTANT, THROUGH_BRIDGE};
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
const RESOLUTION: [(usize, [usize; 2]); 2] = [(12, [16, 4]), (10, [12, 3])];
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
    /// there. It is at least that of the crossing without tunnelling.
    pub fn log_step(&self, second: bool, beta: f64) -> Result<f64, SiError> {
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
            RESOLUTION[0].0,
            [first, other],
            beta,
            self.reach(),
        )?;
        let at = |x: &[f64]| (self.log_couplings)(coupling, x).0;
        let tunnelling = direct(&ring, &crossing, first, beta).ok().and_then(|path| {
            let hops = [0, 1].map(|piece| {
                let own = ring.end_of(&DIRECT, piece) * place.len();
                at(&path.x[own..own + place.len()])
            });
            let log = log_weight(&path)? + hops[0] + hops[1];
            log.is_finite().then_some(log)
        });
        let classical = crossing
            .log_classical(beta)
            .map(|log| log + 2.0 * at(place));
        match (tunnelling, classical) {
            // Tunnelling does not make a rate smaller, so a path with less is another one.
            (Some(log), Ok(classical)) => Ok(log.max(classical)),
            (Some(log), Err(_)) => Ok(log),
            (None, classical) => classical,
        }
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
        (degree, nodes): (usize, [usize; 2]),
        beta: f64,
    ) -> Result<(Ring<'_, S>, ClosedPath, f64, Integral<Start>), SiError> {
        let crossing = self.direct_crossing();
        let fastest = self.fastest();
        let product = crossing.frequency()?.max(PRODUCT_FREQUENCY * fastest);
        let d = self.minimum.len();
        let ring = Ring::new(
            [self.reactant, self.bridge, self.product],
            d,
            degree,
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
        let found = over_bridge_times(&mut paths, beta, gap, nodes, (log, start))?;
        Ok((ring, path, gap, found))
    }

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
