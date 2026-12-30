//! The energies behind the integral over the bend, at each bend by itself.
//!
//! The rate at one temperature has the energies at which the reaction tunnels as a
//! Gaussian about the energy of its orbit. Where that energy nearly jumps with the
//! temperature, because the barrier has a shoulder, they are none.
//!
//! The rate is a sum over the bend, `k(β) = Σ_u w(u, β)`, with `u = λ r²/2` the bend
//! in units of its thermal width, and the step from temperatures to energies is
//! linear. So it is taken at each `u`: the rings of several temperatures give
//! `n(E, u)` by steepest descent, and the rate is `Σ_u ∫ n(E, u) e^{-βE} dE`. A ring
//! that went over to a longer orbit at some bend enters at its own low energy. This
//! integral stands in place of the Gaussian of every ring, so nothing counts twice.
//!
//! With `S(β)` the action of a ring at fixed `u`, `E = S'(β)` and
//! `n(E) = e^{a(E) - θ(E)}`, where `θ = S - βE` has the slope `-β` and
//! `a = ln w + S - ½ ln(-2π S'')` is smooth where `S''` is not.

use std::collections::BTreeMap;

use super::{
    combine, direction, gauss_jacobi_rule, gram, orthonormal, polar, straight_beads,
    threefold_offset, Frame, Held, Pair, Ray, Ring, Straight, BendSettings, LARGEST_REST, PI,
    RIGID, STATIONARY,
};
use crate::cbe;
use crate::cbe_ring::{Factor, Sector};
use crate::cold::system_motion;
use crate::error::SiError;
use crate::pes::Pes;
use crate::step_error::Orbit;
use crate::uniform_rate::ln_share;
use crate::ColdSystem;

/// The temperatures lie at `β/β_c` of `WARMEST STEP^j`, so that several rows share
/// them.
const WARMEST: f64 = 1.06;
const STEP: f64 = 1.07;
/// Relative step in `β` of the derivatives of the action.
const NEAR: f64 = 3e-3;
/// Density of the energies at an end of the family, over the largest one, above
/// which one more temperature is needed there.
const AT_END: f64 = 0.1;
/// Temperatures of one family, and the least that give the energies at one bend.
const MOST: usize = 26;
const LEAST: usize = 5;
/// Two temperatures whose energies differ by less, in hartree, are one.
const SAME_ENERGY: f64 = 1.4e-5;
/// Largest `u`, and the order of the rule along a ray.
const FARTHEST: f64 = 10.0;
const ORDER: usize = 12;
/// `u` up to which the threefold phase of the bend is looked at.
const PHASE: f64 = 5.0;
const POINTS: usize = 2000;
const BINS: usize = 400;
/// Least part of a Gaussian of energies that the family has to cover to tell how far
/// the energies are from it.
const LEAST_COVERED: f64 = 0.5;

/// A rate over a ring at one temperature and one bend.
#[derive(Clone, Copy, Debug)]
struct Point {
    beta: f64,
    /// Logarithm of the rate.
    log: f64,
    action: f64,
    energy: f64,
    /// `-S''`.
    variance: f64,
}

impl Point {
    /// From the actions at `β(1 - NEAR)`, `β` and `β(1 + NEAR)`.
    fn new(beta: f64, log: f64, [warmer, here, colder]: [f64; 3]) -> Self {
        let step = NEAR * beta;
        Self {
            beta,
            log,
            action: here,
            energy: (colder - warmer) / (2.0 * step),
            variance: -(colder - 2.0 * here + warmer) / (step * step),
        }
    }
}

/// `n(E)` between the energies of a family.
struct Density {
    beta: Vec<f64>,
    energy: Vec<f64>,
    /// `θ` and `a` at each of them.
    theta: Vec<f64>,
    smooth: Vec<f64>,
}

/// An integral over the energies of one density.
struct Sum {
    log: f64,
    /// Density at the cold and the hot end over the largest one.
    ends: [f64; 2],
    /// Logarithm of the most that the energies beyond both ends can add.
    beyond: f64,
    /// Energies and the logarithm of what each adds.
    terms: Vec<(f64, f64)>,
}

impl Density {
    /// The points whose energies rise with the temperature, from the coldest one on.
    fn through(points: impl IntoIterator<Item = Point>, least: usize) -> Option<Self> {
        let mut points: Vec<Point> = (points.into_iter())
            .filter(|point| point.variance > 0.0 && point.log.is_finite())
            .collect();
        points.sort_by(|a, b| a.energy.total_cmp(&b.energy));
        let mut kept: Vec<Point> = Vec::with_capacity(points.len());
        for point in points {
            if kept.last().is_none_or(|last| {
                point.energy > last.energy + SAME_ENERGY && point.beta < last.beta
            }) {
                kept.push(point);
            }
        }
        let of = |read: fn(&Point) -> f64| kept.iter().map(read).collect();
        (kept.len() >= least).then(|| Self {
            beta: of(|p| p.beta),
            energy: of(|p| p.energy),
            theta: of(|p| p.action - p.beta * p.energy),
            smooth: of(|p| p.log + p.action - 0.5 * (2.0 * PI * p.variance).ln()),
        })
    }

    /// Whether there are colder and warmer temperatures than `beta`.
    fn is_around(&self, beta: f64) -> bool {
        self.beta[0] > beta && self.beta[self.beta.len() - 1] < beta
    }

    /// Logarithm of `n(E) e^{-bE}` at each temperature, where every energy is higher
    /// by `zero` than that of the ring.
    fn at_points(&self, beta: f64, zero: f64) -> Vec<f64> {
        (0..self.beta.len())
            .map(|i| {
                self.smooth[i] + (self.beta[i] - beta) * zero
                    - self.theta[i]
                    - beta * self.energy[i]
            })
            .collect()
    }

    /// The energy across the orbit, mostly the change of the zero-point energy from the
    /// saddle to the orbit. It makes `a` fall with `β` on a line, and the energies are
    /// those of the ring and this one together. The slope belongs to the energies that
    /// count at `beta`.
    fn across(&self, beta: f64) -> f64 {
        let n = self.beta.len();
        let width = |i: usize| {
            let (low, high) = (i.saturating_sub(1), (i + 1).min(n - 1));
            (self.energy[high] - self.energy[low]).max(SAME_ENERGY)
        };
        let mut zero = 0.0;
        for _ in 0..5 {
            let logs: Vec<f64> = (self.at_points(beta, zero).iter().enumerate())
                .map(|(i, log)| log + width(i).ln())
                .collect();
            let top = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let (mut sum, mut mean) = (0.0, 0.0);
            for (log, b) in logs.iter().zip(&self.beta) {
                sum += (log - top).exp();
                mean += (log - top).exp() * b;
            }
            mean /= sum;
            let (mut square, mut slope) = (0.0, 0.0);
            for ((log, b), a) in logs.iter().zip(&self.beta).zip(&self.smooth) {
                let weight = (log - top).exp() * (b - mean);
                square += weight * (b - mean);
                slope += weight * a;
            }
            zero = -slope / square;
        }
        if zero.is_finite() {
            zero
        } else {
            0.0
        }
    }

    /// `∫ n(E) e^{-bE} dE`, with `zero` from [`Density::across`]. The temperatures have to
    /// be on both sides of `b`.
    fn sum(&self, beta: f64, zero: f64) -> Sum {
        let smooth: Vec<f64> = (self.smooth.iter().zip(&self.beta))
            .map(|(a, b)| a + b * zero)
            .collect();
        let slopes = monotone_slopes(&self.energy, &smooth);
        let last = self.energy.len() - 1;
        let (low, high) = (self.energy[0], self.energy[last]);
        let step = (high - low) / POINTS as f64;
        let mut terms = Vec::with_capacity(POINTS + 1);
        let mut i = 0;
        for k in 0..=POINTS {
            let energy = low + step * k as f64;
            while i + 2 < self.energy.len() && energy > self.energy[i + 1] {
                i += 1;
            }
            let ends = [self.energy[i], self.energy[i + 1]];
            let theta = cubic(
                ends,
                [self.theta[i], self.theta[i + 1]],
                [-self.beta[i], -self.beta[i + 1]],
                energy,
            );
            let smooth = cubic(
                ends,
                [smooth[i], smooth[i + 1]],
                [slopes[i], slopes[i + 1]],
                energy,
            );
            terms.push((energy + zero, smooth - theta - beta * (energy + zero)));
        }
        let top = terms.iter().fold(f64::NEG_INFINITY, |a, t| a.max(t.1));
        let ends = [terms[0].1, terms[POINTS].1];
        for (k, term) in terms.iter_mut().enumerate() {
            term.1 += (if k == 0 || k == POINTS { 0.5 } else { 1.0 } * step).ln();
        }
        // `θ` is convex, so beyond an end the density falls at least as fast as its
        // slope says there.
        let beyond = log_sum([
            ends[0] - (self.beta[0] - beta).ln(),
            ends[1] - (beta - self.beta[last]).ln(),
        ]);
        Sum {
            log: log_sum(terms.iter().map(|term| term.1)),
            ends: ends.map(|end| (end - top).exp()),
            beyond,
            terms,
        }
    }
}

fn log_sum(logs: impl IntoIterator<Item = f64> + Clone) -> f64 {
    let top = (logs.clone().into_iter()).fold(f64::NEG_INFINITY, f64::max);
    if !top.is_finite() {
        return top;
    }
    top + logs
        .into_iter()
        .map(|log| (log - top).exp())
        .sum::<f64>()
        .ln()
}

/// The cubic with the values `f` and the slopes `d` at both ends of `x`.
fn cubic(x: [f64; 2], f: [f64; 2], d: [f64; 2], at: f64) -> f64 {
    let h = x[1] - x[0];
    let t = (at - x[0]) / h;
    let s = 1.0 - t;
    s * s * ((1.0 + 2.0 * t) * f[0] + t * h * d[0])
        + t * t * ((1.0 + 2.0 * s) * f[1] - s * h * d[1])
}

/// Slopes at the points of a cubic that has no maximum or minimum between two of them,
/// after Fritsch and Butland.
fn monotone_slopes(x: &[f64], y: &[f64]) -> Vec<f64> {
    let n = x.len();
    let step: Vec<f64> = x.windows(2).map(|x| x[1] - x[0]).collect();
    let rise: Vec<f64> = (y.windows(2).zip(&step))
        .map(|(y, h)| (y[1] - y[0]) / h)
        .collect();
    if n < 3 {
        return vec![rise[0]; n];
    }
    let end = |h: [f64; 2], d: [f64; 2]| {
        let slope = ((2.0 * h[0] + h[1]) * d[0] - h[0] * d[1]) / (h[0] + h[1]);
        if slope * d[0] <= 0.0 {
            0.0
        } else if d[0] * d[1] <= 0.0 && slope.abs() > 3.0 * d[0].abs() {
            3.0 * d[0]
        } else {
            slope
        }
    };
    let mut out = vec![end([step[0], step[1]], [rise[0], rise[1]])];
    for i in 1..n - 1 {
        let (before, after) = (rise[i - 1], rise[i]);
        out.push(if before * after <= 0.0 {
            0.0
        } else {
            let w = [2.0 * step[i] + step[i - 1], step[i] + 2.0 * step[i - 1]];
            (w[0] + w[1]) / (w[0] / before + w[1] / after)
        });
    }
    let l = n - 2;
    out.push(end([step[l], step[l - 1]], [rise[l], rise[l - 1]]));
    out
}

/// The straight orbit at one temperature as a ring, and the rings over the bend.
struct Rung {
    /// With the Gaussian rate.
    straight: Point,
    y: Vec<f64>,
    /// The straight rings at `β(1 ∓ NEAR)`.
    beside: [Vec<f64>; 2],
    /// Along each direction, at the nodes that have a ring.
    rays: Option<Result<Vec<Vec<Point>>, String>>,
}

/// What a family shares over one pair of modes.
struct Bend {
    pair: Pair,
    /// Vectors of the first ring, which every other one is turned onto, and the phase of
    /// the bend for them.
    onto: Option<(Vec<f64>, f64)>,
}

/// Straight orbits at several temperatures on rings of `n` beads.
pub(crate) struct Family {
    n: usize,
    beta_c: f64,
    /// Vibrations of the saddle.
    frequencies: Vec<f64>,
    rungs: BTreeMap<usize, Result<Rung, String>>,
    bend: Option<Bend>,
}

/// The rate at one temperature with its energies at each bend integrated.
#[derive(Clone, Debug)]
pub(crate) struct Integrated {
    /// `ln κ` on the ring of the family.
    pub log_kappa: f64,
    /// What this integral leaves open.
    pub bar: f64,
    /// The temperatures behind it, as `β`.
    pub betas: Vec<f64>,
    pub spectrum: Spectrum,
}

/// Energies above the lowest level of the saddle, `width` apart, and the share of the
/// rate from each.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Spectrum {
    pub width: f64,
    pub shares: Vec<(f64, f64)>,
}

/// What the energies of the straight orbits do to a rate.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Size {
    pub shift: f64,
    /// [`Density::across`] of these orbits.
    pub zero: f64,
}

/// Which temperatures count for a row, by their place on the grid.
type Range = (usize, usize);

impl Family {
    pub(crate) fn new<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
    ) -> Result<Self, SiError> {
        super::require_molecule(system)?;
        let saddle = cbe::saddle_modes(pes, system.x_ts, system.masses, system_motion(system)?)?;
        let lowest = saddle.values.iter().fold(0.0_f64, |a, v| a.min(*v));
        let frequencies: Vec<f64> = (saddle.values.iter())
            .filter(|value| **value > 0.0)
            .map(|value| value.sqrt())
            .collect();
        Ok(Self {
            n: beads(&frequencies, beta),
            beta_c: 2.0 * PI / (-lowest).sqrt(),
            frequencies,
            rungs: BTreeMap::new(),
            bend: None,
        })
    }

    /// Whether a row at `beta` has rings of as many beads.
    pub(crate) fn holds(&self, beta: f64) -> bool {
        self.n == beads(&self.frequencies, beta)
    }

    /// Logarithm of `∫ n(E) e^{-βE} dE` over `κ`, up to a constant, with energies from
    /// the lowest level of the saddle.
    fn log_saddle(&self, beta: f64) -> f64 {
        let vibrations = self
            .frequencies
            .iter()
            .map(|w| (-(-beta * w).exp()).ln_1p());
        -2.5 * beta.ln() - vibrations.sum::<f64>()
    }

    fn beta(&self, j: usize) -> f64 {
        self.beta_c * WARMEST * STEP.powi(j as i32)
    }

    fn place(&self, beta: f64) -> usize {
        ((beta / (self.beta_c * WARMEST)).ln() / STEP.ln())
            .round()
            .max(0.0) as usize
    }

    /// The straight orbit as a ring at `beta`, with the rings beside it.
    fn straight<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
        orbit: &Orbit,
        log_kappa: f64,
    ) -> Result<Rung, SiError> {
        let mut ring = Ring::new(pes, system, beta, self.n);
        let y = straight_beads(&mut ring, orbit)?;
        let rigid = orthonormal(&ring.generators(&y), RIGID)?;
        let blocks = ring.blocks(&y)?;
        let sector = ring.sector(&blocks, -1.0, &rigid, RIGID);
        let factored = (sector.factor()?, sector);
        let mut actions = [0.0, ring.gradient(&y)?.0, 0.0];
        let mut beside = [Vec::new(), Vec::new()];
        for (side, near) in beside_of(beta).into_iter().enumerate() {
            ring.set_beta(near);
            beside[side] = ring.relax_with(&factored, &y)?;
            actions[2 * side] = ring.gradient(&beside[side])?.0;
        }
        Ok(Rung {
            straight: Point::new(beta, log_kappa + self.log_saddle(beta), actions),
            y,
            beside,
            rays: None,
        })
    }

    fn solve<P: Pes>(&mut self, pes: &mut P, system: &ColdSystem<'_>, j: usize) {
        if self.rungs.contains_key(&j) {
            return;
        }
        let beta = self.beta(j);
        let rung = Straight::solve(pes, system, beta).and_then(|straight| match straight.rate {
            Ok(rate) => self.straight(pes, system, beta, &straight.orbit, rate.log_kappa),
            Err(index) => Err(SiError::index(1, index)),
        });
        self.rungs
            .insert(j, rung.map_err(|error| error.to_string()));
    }

    fn rung(&self, j: usize) -> Result<&Rung, SiError> {
        match self.rungs.get(&j) {
            Some(Ok(rung)) => Ok(rung),
            Some(Err(error)) => Err(SiError::runtime(error.clone())),
            None => Err(SiError::runtime("a temperature of the family is missing")),
        }
    }

    /// The density of the straight orbits of `range`.
    fn of_straight(&self, (warm, cold): Range) -> Option<Density> {
        let points = (warm..=cold).filter_map(|j| Some(self.rung(j).ok()?.straight));
        Density::through(points, LEAST)
    }

    /// Move the ends of `range` out until the energies at `ends` have fallen, and return
    /// why that was not possible.
    fn widen<P: Pes>(
        &mut self,
        pes: &mut P,
        range: &mut Range,
        mut solve: impl FnMut(&mut Self, &mut P, usize) -> Result<(), SiError>,
        ends: impl Fn(&Self, Range) -> Option<[f64; 2]>,
    ) -> Option<String> {
        // Why no further temperature is to be had at the cold and the hot end.
        let mut closed: [Option<String>; 2] = [None, None];
        loop {
            let open = ends(self, *range).map_or([true; 2], |ends| ends.map(|end| end > AT_END));
            if open == [false; 2] {
                return None;
            }
            let mut moved = false;
            for side in [0, 1] {
                if !open[side] || closed[side].is_some() {
                    continue;
                }
                let next = if side == 0 {
                    Some(range.1 + 1)
                } else {
                    range.0.checked_sub(1)
                };
                let Some(next) = next.filter(|_| range.1 - range.0 + 1 < MOST) else {
                    closed[side] = Some(format!(
                        "energies beyond those of {MOST} temperatures, or of the warmest orbit, \
                         still count"
                    ));
                    continue;
                };
                match solve(self, pes, next) {
                    Ok(()) => {
                        if side == 0 {
                            range.1 = next;
                        } else {
                            range.0 = next;
                        }
                        moved = true;
                    }
                    Err(error) => {
                        closed[side] = Some(format!(
                            "the energies of the orbit at {:.0} K count and are not known: {error}",
                            1.0 / (super::KB_DEFAULT * self.beta(next))
                        ));
                    }
                }
            }
            if !moved {
                let reasons = closed.into_iter().zip(open).filter(|(_, open)| *open);
                let reasons: Vec<String> = reasons.filter_map(|(reason, _)| reason).collect();
                return Some(reasons.join(", and "));
            }
        }
    }

    /// How far the energies of the straight orbits alone move the Gaussian rate `log_kappa`
    /// of the straight `orbit` at `beta`, over the energies that the family covers. That
    /// tells whether the energies count. Next to the split a colder orbit has a soft bend
    /// and can hold much of this sum, which its rings at a larger bend do not.
    pub(crate) fn size<P: Pes>(
        &mut self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
        orbit: &Orbit,
        log_kappa: f64,
    ) -> Result<Size, SiError> {
        let own = self.straight(pes, system, beta, orbit, log_kappa)?.straight;
        let middle = self.place(beta);
        self.solve(pes, system, middle);
        self.rung(middle)?;
        let mut range = (middle, middle);
        let short = self.widen(
            pes,
            &mut range,
            |family, pes, j| {
                family.solve(pes, system, j);
                family.rung(j).map(|_| ())
            },
            |family, range| {
                let density =
                    (family.of_straight(range)).filter(|density| density.is_around(beta))?;
                Some(density.sum(beta, density.across(beta)).ends)
            },
        );
        let density = (self.of_straight(range)).filter(|density| density.is_around(beta));
        let density =
            density.ok_or_else(|| {
                SiError::runtime(short.clone().unwrap_or_else(|| {
                    "the energies of the orbits do not fall on cooling".to_string()
                }))
            })?;
        if !(own.variance > 0.0) {
            return Err(SiError::runtime(
                "the energy of the orbit does not fall on cooling",
            ));
        }
        let place = |energy: f64| (energy - own.energy) / own.variance.sqrt();
        let share = |i: usize| ln_share(place(density.energy[i])).map(f64::exp);
        let covered = share(density.energy.len() - 1)? - share(0)?;
        if !(covered > LEAST_COVERED) {
            return Err(SiError::runtime(format!(
                "the orbits of other temperatures have only {covered:.2} of its energies{}",
                short.map_or(String::new(), |short| format!(": {short}"))
            )));
        }
        let zero = density.across(beta);
        Ok(Size {
            shift: density.sum(beta, zero).log - own.log - covered.ln(),
            zero,
        })
    }

    /// The rings over the bend at one temperature.
    fn follow<P: Pes>(&mut self, pes: &mut P, system: &ColdSystem<'_>, j: usize) {
        let Some(Ok(rung)) = self.rungs.get(&j) else {
            return;
        };
        if rung.rays.is_some() {
            return;
        }
        let Some(mut bend) = self.bend.take() else {
            return;
        };
        let mut ring = Ring::new(pes, system, rung.straight.beta, self.n);
        let rays = rays_of(&mut ring, rung, &mut bend);
        self.bend = Some(bend);
        if let Some(Ok(rung)) = self.rungs.get_mut(&j) {
            rung.rays = Some(rays.map_err(|error| error.to_string()));
        }
    }

    fn rays(&self, j: usize) -> Result<&[Vec<Point>], SiError> {
        match &self.rung(j)?.rays {
            Some(Ok(rays)) => Ok(rays),
            Some(Err(error)) => Err(SiError::runtime(error.clone())),
            None => Err(SiError::runtime("the bend was not followed")),
        }
    }

    /// The integral at `beta` over the bend of `pair`, with `zero` of [`Size`].
    pub(crate) fn integrate<P: Pes>(
        &mut self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
        pair: &Pair,
        zero: f64,
    ) -> Result<Integrated, SiError> {
        if !self.bend.as_ref().is_some_and(|bend| bend.pair.is(pair)) {
            self.bend = Some(Bend {
                pair: pair.clone(),
                onto: None,
            });
            for rung in self.rungs.values_mut().flatten() {
                rung.rays = None;
            }
        }
        let middle = self.place(beta);
        self.solve(pes, system, middle);
        self.follow(pes, system, middle);
        self.rays(middle)?;
        let mut range = (middle, middle);
        let rule = Rule::new()?;
        let short = self.widen(
            pes,
            &mut range,
            |family, pes, j| {
                family.solve(pes, system, j);
                family.follow(pes, system, j);
                family.rays(j).map(|_| ())
            },
            |family, range| Some(family.total(&rule, range, None, beta, zero).ok()?.ends),
        );
        if let Some(short) = short {
            return Err(SiError::runtime(short));
        }
        let whole = self.total(&rule, range, None, beta, zero)?;
        let mut change = 0.0_f64;
        for skip in range.0 + 1..range.1 {
            let other = self.total(&rule, range, Some(skip), beta, zero)?;
            change = change.max((other.log - whole.log).abs());
        }
        Ok(Integrated {
            log_kappa: whole.log - self.log_saddle(beta),
            bar: change + whole.beyond.ln_1p(),
            betas: (range.0..=range.1)
                .filter(|j| self.rays(*j).is_ok())
                .map(|j| self.beta(j))
                .collect(),
            spectrum: whole.spectrum,
        })
    }

    /// Sum over the bends and their energies, without the temperature `skip`.
    fn total(
        &self,
        rule: &Rule,
        (warm, cold): Range,
        skip: Option<usize>,
        beta: f64,
        zero: f64,
    ) -> Result<Total, SiError> {
        let rays: Vec<&[Vec<Point>]> = (warm..=cold)
            .filter(|j| Some(*j) != skip)
            .filter_map(|j| self.rays(j).ok())
            .collect();
        let least = LEAST - usize::from(skip.is_some());
        let mut sums = Vec::new();
        let mut rests = Vec::new();
        for (way, angle) in rule.angles.iter().enumerate() {
            let mut last: Option<(f64, f64, f64)> = None;
            for (k, (u, weight)) in rule.nodes.iter().enumerate() {
                let points = rays.iter().filter_map(|rays| rays[way].get(k).copied());
                // Without orbits on both sides nothing bounds the energies beyond them.
                let density =
                    Density::through(points, least).filter(|density| density.is_around(beta));
                let Some(density) = density else {
                    break;
                };
                let sum = density.sum(beta, zero);
                let fall = last.map_or(0.0, |(before, log, _)| (log - sum.log) / (u - before));
                last = Some((*u, sum.log, fall));
                sums.push((angle.1.ln() + weight.ln(), sum));
            }
            let (u, log, fall) = last.unwrap_or_default();
            if !(fall > 0.0) {
                return Err(SiError::runtime(
                    "too few temperatures have a ring at the bends that count",
                ));
            }
            // The nodes that are missing, or the bends beyond the last one.
            rests.push(angle.1.ln() + log - fall * (rule.end_of(u) - u) - fall.ln());
        }
        let log = log_sum(sums.iter().map(|(weight, sum)| weight + sum.log));
        let rest = (log_sum(rests) - log).exp();
        if !(rest <= LARGEST_REST) {
            return Err(SiError::runtime(format!(
                "up to {rest:.2} of it lies at bends where too few temperatures have a ring"
            )));
        }
        let part = |read: &dyn Fn(&Sum) -> f64| -> f64 {
            (sums.iter())
                .map(|(weight, sum)| (weight + sum.log - log).exp() * read(sum))
                .sum()
        };
        let beyond = part(&|sum| (sum.beyond - sum.log).exp());
        Ok(Total {
            log,
            ends: [part(&|sum| sum.ends[0]), part(&|sum| sum.ends[1])],
            beyond: beyond + rest,
            spectrum: Spectrum::of(&sums, log),
        })
    }
}

struct Total {
    log: f64,
    /// Densities at the ends, over the largest one at each bend.
    ends: [f64; 2],
    /// Most that lies beyond the energies and the bends, over the whole.
    beyond: f64,
    spectrum: Spectrum,
}

impl Spectrum {
    fn of(sums: &[(f64, Sum)], log: f64) -> Self {
        let energies = || {
            sums.iter()
                .flat_map(|(_, sum)| &sum.terms)
                .map(|term| term.0)
        };
        let low = energies().fold(f64::INFINITY, f64::min);
        let width = (energies().fold(f64::NEG_INFINITY, f64::max) - low) / BINS as f64;
        let mut shares: Vec<(f64, f64)> = (0..BINS)
            .map(|i| (low + (i as f64 + 0.5) * width, 0.0))
            .collect();
        for (weight, sum) in sums {
            for (energy, term) in &sum.terms {
                let i = (((energy - low) / width) as usize).min(BINS - 1);
                shares[i].1 += (weight + term - log).exp();
            }
        }
        Self { width, shares }
    }

    /// Mean and spread.
    pub(crate) fn moments(&self) -> [f64; 2] {
        let sum = |read: &dyn Fn(f64) -> f64| -> f64 {
            self.shares
                .iter()
                .map(|(energy, share)| share * read(*energy))
                .sum()
        };
        let whole = sum(&|_| 1.0);
        let mean = sum(&|energy| energy) / whole;
        [
            mean,
            (sum(&|energy| (energy - mean).powi(2)) / whole).sqrt(),
        ]
    }
}

/// Directions with their weights, and the nodes in `u` along each.
struct Rule {
    angles: Vec<(f64, f64)>,
    nodes: Vec<(f64, f64)>,
}

impl Rule {
    fn new() -> Result<Self, SiError> {
        let angular = gauss_jacobi_rule(BendSettings::default().angular, -0.5, -0.5)?;
        // `∫ e^W du` is `∫ ρ e^W dρ` over `ρ = √(2u)`.
        let radial = gauss_jacobi_rule(ORDER, 0.0, 1.0)?;
        let half = 0.5 * (2.0 * FARTHEST).sqrt();
        Ok(Self {
            angles: (angular.nodes.iter().zip(&angular.weights))
                .map(|(x, w)| (x.acos(), w / PI))
                .collect(),
            nodes: (radial.nodes.iter().zip(&radial.weights))
                .map(|(x, w)| (0.5 * (half * (1.0 + x)).powi(2), w * half * half))
                .collect(),
        })
    }

    /// Where the integral ends whose last node is at `u`.
    fn end_of(&self, u: f64) -> f64 {
        if self.nodes.last().is_some_and(|last| last.0 == u) {
            FARTHEST
        } else {
            u
        }
    }
}

/// Beads of the coarse ring of a rate at `beta`.
fn beads(frequencies: &[f64], beta: f64) -> usize {
    let stiffest = frequencies.iter().fold(0.0_f64, |a, w| a.max(*w));
    super::beads_of(beta * stiffest, &BendSettings::default())
}

fn beside_of(beta: f64) -> [f64; 2] {
    [beta * (1.0 - NEAR), beta * (1.0 + NEAR)]
}

/// The rate at each node of the rays of `rung`, up to the last one that has a ring of
/// index 1.
fn rays_of<P: Pes>(
    ring: &mut Ring<'_, P>,
    rung: &Rung,
    bend: &mut Bend,
) -> Result<Vec<Vec<Point>>, SiError> {
    let beta = rung.straight.beta;
    let pair_at = |ring: &mut Ring<'_, P>, y: &[f64], onto: Option<&[f64]>| {
        let rigid = orthonormal(&ring.generators(y), RIGID)?;
        let (eigenvalue, plane) = ring.soft_pair(y, &rigid, Some(&bend.pair))?;
        if !(eigenvalue > 0.0) {
            return Err(SiError::index(1, 3));
        }
        let plane = match onto {
            Some(onto) => combine(&plane, 2, &polar(&gram(&plane, 2, onto, 2)), 2),
            None => plane,
        };
        Ok((2.0 * ring.step * eigenvalue, plane))
    };
    let onto = bend.onto.as_ref().map(|(plane, _)| &plane[..]);
    let (curvature, plane) = pair_at(ring, &rung.y, onto)?;
    let mut beside = Vec::with_capacity(2);
    for (beta, y) in beside_of(beta).into_iter().zip(&rung.beside) {
        ring.set_beta(beta);
        let (curvature, plane) = pair_at(ring, y, Some(&plane))?;
        beside.push((beta, curvature, ring.unweighted_frame(y.clone(), &plane)?));
    }
    ring.set_beta(beta);
    let frame = ring.frame(rung.y.clone(), plane)?;
    let about = ring.gaussian_integral(&frame, &frame.y)?;
    let offset = match &bend.onto {
        Some((_, offset)) => *offset,
        None => {
            let radius = (2.0 * PHASE / curvature).sqrt();
            let offset = threefold_offset(ring, &frame, radius)?;
            bend.onto = Some((frame.plane.clone(), offset));
            offset
        }
    };
    let log = rung.straight.log - about - curvature.ln();
    let rule = Rule::new()?;
    let mut rays = Vec::with_capacity(rule.angles.len());
    for (angle, _) in &rule.angles {
        let along = direction(*angle, offset);
        ring.kept = None;
        let mut held = Held::start(&frame);
        let mut points = Vec::with_capacity(rule.nodes.len());
        for (u, _) in &rule.nodes {
            let r = (2.0 * u / curvature).sqrt();
            let mut ray = Ray {
                ring: &mut *ring,
                frame: &frame,
                direction: along,
            };
            let Ok(next) = ray.follow(held, r) else {
                break;
            };
            let weight = ring.weight(next.ring(), &frame, true)?;
            if weight.require_index_one().is_err() {
                break;
            }
            let mut actions = [0.0, weight.action, 0.0];
            let kept = ring.kept.clone();
            for ((beta, curvature, other), place) in beside.iter().zip([0, 2]) {
                ring.set_beta(*beta);
                let near = along.map(|part| part * (2.0 * u / curvature).sqrt());
                actions[place] = held_action(ring, &frame, other, near, next.ring())?;
            }
            ring.set_beta(beta);
            ring.kept = kept;
            points.push(Point::new(beta, log + weight.over(&frame.centre), actions));
            held = next;
        }
        rays.push(points);
    }
    Ok(rays)
}

/// Action of the ring at the bend `z` of `frame`, next to the ring `near` that has the
/// same bend in the frame `from`. It is no number where the two are different paths.
fn held_action<P: Pes>(
    ring: &mut Ring<'_, P>,
    from: &Frame,
    frame: &Frame,
    z: [f64; 2],
    near: &[f64],
) -> Result<f64, SiError> {
    let guess: Vec<f64> = (near.iter().zip(&from.y).zip(&frame.y))
        .map(|((y, from), to)| y - from + to)
        .collect();
    let y = match ring.hold(frame, z, guess) {
        Ok((y, _)) => y,
        Err(SiError::Runtime(_)) => return Ok(f64::NAN),
        Err(error) => return Err(error),
    };
    if ring.has_jumped(near, &y) {
        return Ok(f64::NAN);
    }
    Ok(ring.gradient(&y)?.0)
}

impl<P: Pes> Ring<'_, P> {
    /// The same ring at another temperature.
    fn set_beta(&mut self, beta: f64) {
        self.step = beta / (2 * self.n) as f64;
        self.spring = 1.0 / (self.step * self.step);
    }

    /// Stationary ring near `from`, with the factor of a ring that is close.
    fn relax_with(
        &mut self,
        (factor, sector): &(Factor, Sector),
        from: &[f64],
    ) -> Result<Vec<f64>, SiError> {
        let mut y = from.to_vec();
        let mut before = f64::INFINITY;
        for _ in 0..20 {
            let (_, g) = self.gradient(&y)?;
            let rhs: Vec<f64> = g.iter().map(|v| -v).collect();
            let (step, _) = sector.solve(factor, &rhs, &[0.0; RIGID]);
            let largest = self.largest(&step);
            if !(largest < 0.5 * before) {
                break;
            }
            for (v, s) in y.iter_mut().zip(&step) {
                *v += s;
            }
            if largest < STATIONARY {
                return Ok(y);
            }
            before = largest;
        }
        self.relax(from.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::KB_DEFAULT;

    const WIDTH: f64 = 1e-3;
    const MIDDLE: f64 = 2000.0;

    /// `θ` of a density whose energy moves by many times `WIDTH` over a few kelvin about
    /// the inverse temperature `MIDDLE`, and its first two derivatives.
    fn shoulder(energy: f64) -> [f64; 3] {
        let x = energy / WIDTH;
        [
            -MIDDLE * energy + 0.02 * x * x + 0.01 * x.powi(4),
            -MIDDLE + (0.04 * x + 0.04 * x.powi(3)) / WIDTH,
            (0.04 + 0.12 * x * x) / (WIDTH * WIDTH),
        ]
    }

    fn normal(energy: f64) -> [f64; 3] {
        let x = energy / WIDTH;
        [
            -MIDDLE * energy + 0.5 * x * x,
            -MIDDLE + x / WIDTH,
            1.0 / (WIDTH * WIDTH),
        ]
    }

    /// The orbits with these energies and their Gaussian rates, for a prefactor that
    /// falls by `across` per unit of `β`.
    fn orbits(theta: fn(f64) -> [f64; 3], across: f64, energies: &[f64]) -> Vec<Point> {
        (energies.iter())
            .map(|energy| {
                let [theta, slope, curvature] = theta(*energy);
                let (beta, variance) = (-slope, 1.0 / curvature);
                let action = theta + beta * energy;
                Point {
                    beta,
                    log: -action - across * beta + 0.5 * (2.0 * PI * variance).ln(),
                    action,
                    energy: *energy,
                    variance,
                }
            })
            .collect()
    }

    fn even(largest: f64, count: usize) -> Vec<f64> {
        (0..=count)
            .map(|i| largest * WIDTH * (2.0 * i as f64 / count as f64 - 1.0))
            .collect()
    }

    /// `ln ∫ e^{-θ - bE} dE` by itself.
    fn exact(theta: fn(f64) -> [f64; 3], beta: f64) -> f64 {
        let step = 1e-3 * WIDTH;
        log_sum((-8000..=8000).map(|i| {
            let energy = f64::from(i) * step;
            -theta(energy)[0] - beta * energy + step.ln()
        }))
    }

    #[test]
    fn a_normal_distribution_of_energies_leaves_the_gaussian_rate() {
        let points = orbits(normal, 0.0, &even(6.0, 12));
        let gaussian = points[6].log;
        let density = Density::through(points, LEAST).expect("a density");
        let sum = density.sum(MIDDLE, density.across(MIDDLE));
        assert!((sum.log - gaussian).abs() < 1e-3, "{} {gaussian}", sum.log);
        assert!(sum.ends.iter().all(|end| *end < 1e-6), "{:?}", sum.ends);
    }

    #[test]
    fn energies_that_nearly_jump_are_integrated() {
        for beta in [MIDDLE, MIDDLE - 30.0, MIDDLE + 60.0] {
            let points = orbits(shoulder, 0.0, &even(6.0, 24));
            let density = Density::through(points.clone(), LEAST).expect("a density");
            assert!(density.is_around(beta));
            let sum = density.sum(beta, density.across(beta)).log;
            let exact = exact(shoulder, beta);
            assert!((sum - exact).abs() < 0.01, "{sum} {exact}");
        }
        let gaussian = orbits(shoulder, 0.0, &[0.0])[0].log;
        assert!(gaussian - exact(shoulder, MIDDLE) > 0.5);
    }

    /// The zero-point energy moves with the bend. It shifts the energies, and the rate
    /// by `-βZ` at every temperature.
    #[test]
    fn an_energy_across_the_orbit_moves_every_energy() {
        let zero = 2.5 * WIDTH;
        let points = orbits(shoulder, zero, &even(6.0, 24));
        let density = Density::through(points, LEAST).expect("a density");
        let found = density.across(MIDDLE);
        assert!((found / zero - 1.0).abs() < 1e-9, "{found}");
        let sum = density.sum(MIDDLE, found);
        let exact = exact(shoulder, MIDDLE) - MIDDLE * zero;
        assert!((sum.log - exact).abs() < 0.01, "{} {exact}", sum.log);
        let spectrum = Spectrum::of(&[(0.0, sum)], exact);
        assert!((spectrum.moments()[0] - zero).abs() < 0.02 * WIDTH);
    }

    #[test]
    fn what_lies_beyond_the_warmest_orbit_is_bounded() {
        let mut energies = even(6.0, 24);
        energies.retain(|energy| *energy < 0.9 * WIDTH);
        let density = Density::through(orbits(shoulder, 0.0, &energies), LEAST).expect("some");
        let sum = density.sum(MIDDLE, 0.0);
        assert!(sum.ends[1] > AT_END, "{:?}", sum.ends);
        let missing = exact(shoulder, MIDDLE).exp() - sum.log.exp();
        assert!(missing > 0.0 && sum.beyond.exp() > missing);
    }

    #[test]
    fn only_energies_that_fall_on_cooling_make_a_density() {
        let mut points = orbits(shoulder, 0.0, &even(6.0, 12));
        points[4].variance = -1.0;
        points[7].beta = points[2].beta;
        points[9].log = f64::NAN;
        let density = Density::through(points.clone(), LEAST).expect("a density");
        assert_eq!(density.energy.len(), 10);
        assert!(density.beta.windows(2).all(|pair| pair[1] < pair[0]));
        points.truncate(LEAST);
        assert!(Density::through(points, LEAST).is_none());
    }

    #[test]
    fn the_slopes_make_no_new_extremum() {
        let x = [0.0, 1.0, 1.5, 4.0, 5.0, 6.0];
        let y = [0.0, 0.1, 3.0, 3.1, 2.0, 1.9];
        let d = monotone_slopes(&x, &y);
        for i in 0..x.len() - 1 {
            let (low, high) = (y[i].min(y[i + 1]), y[i].max(y[i + 1]));
            for k in 0..=50 {
                let at = x[i] + (x[i + 1] - x[i]) * f64::from(k) / 50.0;
                let value = cubic([x[i], x[i + 1]], [y[i], y[i + 1]], [d[i], d[i + 1]], at);
                assert!(
                    (low - 1e-12..=high + 1e-12).contains(&value),
                    "{at} {value}"
                );
            }
        }
    }

    /// The rates at each bend of one temperature add up to its bend integral, and the
    /// energies of the orbits are close to a normal distribution.
    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn the_rates_at_each_bend_add_up_to_the_bend_integral() {
        let _serial = crate::cbe::CBE_TEST_LOCK.lock().expect("CBE test lock");
        let mut pes = crate::cbe::CbePes::open_located().expect("libcbe");
        let x_ts = crate::bend::tests::saddle_of_cbe();
        let masses = crate::cbe::masses();
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: pes.evaluate(&x_ts, 1, 18, 0).energy[0],
            molecule: true,
            periodic: false,
        };
        let near = 1.0 / (KB_DEFAULT * 150.0);
        let mut family = Family::new(&mut pes, &system, near).expect("a family");
        let j = family.place(near);
        let beta = family.beta(j);
        let kelvin = 1.0 / (KB_DEFAULT * beta);
        let known =
            crate::bend::bend_integrated_rate(&mut pes, &system, kelvin, &BendSettings::default())
                .expect("the bend integral");
        let straight = Straight::solve(&mut pes, &system, beta).expect("the straight orbit");
        let ln_kappa = straight.rate.expect("a rate").log_kappa;
        let size = family
            .size(&mut pes, &system, beta, &straight.orbit, ln_kappa)
            .expect("a size");
        assert!((size.shift - 0.25).abs() < 0.05, "{size:?}");

        family.bend = Some(Bend {
            pair: known.pair.clone(),
            onto: None,
        });
        family.follow(&mut pes, &system, j);
        let rule = Rule::new().expect("a rule");
        let rays = family.rays(j).expect("rings");
        let sum = log_sum((rays.iter().zip(&rule.angles)).flat_map(|(ray, angle)| {
            assert_eq!(ray.len(), rule.nodes.len());
            (ray.iter().zip(&rule.nodes))
                .map(|(point, node)| point.log + node.1.ln() + angle.1.ln())
                .collect::<Vec<_>>()
        }));
        let miss = sum - family.log_saddle(beta) + known.beads_shift - known.log_kappa;
        assert!(miss.abs() < 0.01, "{miss}");
    }
}
