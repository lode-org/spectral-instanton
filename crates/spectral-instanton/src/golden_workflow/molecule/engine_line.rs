//! Check of an instanton between engines on the line from the minimum to the hop.
//!
//! An instanton is one path with harmonic fluctuations. In an anharmonic well several paths can
//! count, or one far from the exact rate. In one coordinate the exact rate is known, so the check
//! takes both engines at equal steps of the straight line, in mass-weighted coordinates, and
//! compares the instanton with the exact rate there, as [`crate::golden_workflow::line_check`] does
//! for states from a file.

use super::nearest_image::{nearest_image, Image};
use super::*;
use crate::diabatic_states::Surface;
use crate::golden_workflow::bound_to_free::{BoundToFree, ExactRate};
use crate::golden_workflow::diabatic::{USELESS_RATE, WRONG_ON_LINE};
use crate::golden_workflow::line_check::kept_product;
use crate::golden_workflow::line_integral::{ln_of_path, ln_over_classical};
use crate::golden_workflow::line_paths::CrossingLines;

/// Steps from the minimum to the hop, and most of them behind either end. Only a line through
/// another well needs so many.
const STEPS: usize = 16;
const MOST_BEHIND: usize = 64;
/// Energy above the hop, in `k_B T`, up to which the engines give the reactant.
const ABOVE: f64 = 6.0;
/// Halvings of the step.
const FINER: usize = 2;
/// Largest error of an energy between two geometries, in `k_B T`.
const SMOOTH: f64 = 0.01;
/// Gain of the interpolation by half the step.
const GAIN: f64 = 64.0;
/// Largest distance of an atom, in bohr, between two hops with the same line.
const SAME_HOP: f64 = 1e-3;
/// Largest difference of the energies of a minimum and its image, in hartree: 0.1 kcal/mol, which
/// the noise of an engine does not reach.
const SAME_MINIMUM_ENERGY: f64 = 1.6e-4;
/// Error of the logarithm of the exact rate of a bond by its rotation, which the line does not know.
/// Against sums over the levels it was at most 0.04 for bonds of 60 bohr and 0.145 for 106 bonds of
/// 1.8 to 5 bohr.
const ROTATION: f64 = 0.15;

/// Parts of the thermal time that give what the sum over all paths misses, where the exact rate is
/// lost. The first two that have both rates count.
const WARMER: [f64; 5] = [0.8, 0.65, 0.5, 0.4, 0.3];
/// Largest change down to the own temperature, by that between two warmer ones, of what the sum
/// misses and of what the steps change.
const CHANGE_IN_THE_COLD: f64 = 2.0;

/// Parts of the thermal time at which the line is asked for a row that it says nothing about.
const INSTEAD: [f64; 7] = [0.8, 0.65, 0.5, 0.4, 0.3, 0.2, 0.1];
/// Error of the logarithm of a rate that the line says nothing about at any of them.
const NO_LINE: f64 = 0.3;

/// Steps with their energies and slopes that a polynomial between two of them has.
const STENCIL: usize = 6;

/// A state at equal steps of the line, with a polynomial of order `2 STENCIL - 1` between two of
/// them. An inverted rate comes from waves that cancel, and a state with bends at every step has far
/// more of it.
struct Sampled {
    first: f64,
    step: f64,
    /// Coefficients of the powers of the distance from the middle of a step, in steps.
    pieces: Vec<Vec<f64>>,
    /// Curvature behind both ends. The slope there is not inwards when it is above zero.
    behind: f64,
}

/// Coefficients of the polynomial with the values and slopes `nodes` at 0, 1, 2, ..., by the powers
/// of the distance from `origin`.
fn through(nodes: &[[f64; 2]], origin: f64) -> Vec<f64> {
    let places: Vec<f64> = (0..2 * nodes.len()).map(|i| (i / 2) as f64).collect();
    let mut table: Vec<f64> = nodes.iter().flat_map(|[value, _]| [*value; 2]).collect();
    let mut newton = vec![table[0]];
    for order in 1..table.len() {
        for i in 0..table.len() - order {
            let apart = places[i + order] - places[i];
            table[i] = match apart > 0.0 {
                true => (table[i + 1] - table[i]) / apart,
                false => nodes[i / 2][1],
            };
        }
        newton.push(table[0]);
    }
    let mut found = vec![0.0; newton.len()];
    for (value, place) in newton.iter().zip(&places).rev() {
        for i in (0..found.len()).rev() {
            let below = if i > 0 { found[i - 1] } else { *value };
            found[i] = found[i] * (origin - place) + below;
        }
    }
    found
}

impl Sampled {
    /// `values` has energies and slopes, at least two.
    fn new(first: f64, step: f64, values: &[[f64; 2]], is_bound: bool) -> Self {
        let nodes: Vec<[f64; 2]> = values.iter().map(|[e, slope]| [*e, step * slope]).collect();
        let count = STENCIL.min(nodes.len());
        let pieces = (0..nodes.len() - 1).map(|i| {
            let start = (i + 1).saturating_sub(count / 2).min(nodes.len() - count);
            through(&nodes[start..start + count], (i - start) as f64 + 0.5)
        });
        let mut state = Self {
            first,
            step,
            pieces: pieces.collect(),
            behind: 0.0,
        };
        if is_bound {
            let bends = (0..values.len()).map(|i| state.along(first + i as f64 * step)[2]);
            state.behind = bends.fold(0.0, f64::max);
        }
        state
    }

    fn last(&self) -> f64 {
        self.first + self.pieces.len() as f64 * self.step
    }

    /// The state between the steps, or on the polynomial at the end.
    fn inside(&self, x: f64) -> [f64; 3] {
        let place = (x - self.first) / self.step;
        let i = (place as usize).min(self.pieces.len() - 1);
        let t = place - i as f64 - 0.5;
        let start = [0.0; 3];
        let [value, slope, half_bend] =
            (self.pieces[i].iter().rev()).fold(start, |[value, slope, half_bend], coefficient| {
                [
                    value * t + coefficient,
                    slope * t + value,
                    half_bend * t + slope,
                ]
            });
        let step = self.step;
        [value, slope / step, 2.0 * half_bend / (step * step)]
    }
}

impl Surface for Sampled {
    fn energy(&self, x: &[f64]) -> f64 {
        self.along(x[0])[0]
    }

    fn gradient(&self, x: &[f64]) -> Vec<f64> {
        vec![self.along(x[0])[1]]
    }

    fn hessian(&self, x: &[f64]) -> Vec<f64> {
        vec![self.along(x[0])[2]]
    }

    fn along(&self, x: f64) -> [f64; 3] {
        let end = x.clamp(self.first, self.last());
        let at_end = self.inside(end);
        if x == end {
            return at_end;
        }
        let ([value, slope, _], way, bend) = (at_end, x - end, self.behind);
        let slope = match bend > 0.0 {
            true => (slope * way.signum()).max(0.0) * way.signum(),
            false => slope,
        };
        [
            value + way * (slope + 0.5 * bend * way),
            slope + bend * way,
            bend,
        ]
    }
}

/// The line to one hop, or why the engines give none.
pub(super) struct KnownLine {
    hop: Vec<f64>,
    /// Of the atoms, which the isotopes of another crossing can have in another order.
    masses_amu: Vec<f64>,
    /// Thermal time that it was taken for.
    beta: f64,
    line: Result<EngineLine, SiError>,
}

impl KnownLine {
    fn serves(&self, hop: &[f64], masses_amu: &[f64], beta: f64) -> bool {
        // The temperature decides where the engines are asked, and so whether one of them fails.
        self.masses_amu == masses_amu
            && distance(hop, &self.hop) < SAME_HOP
            && match &self.line {
                Ok(line) => line.above() >= (ABOVE - 1e-6) / beta,
                Err(_) => self.beta == beta,
            }
    }
}

/// Both states on the line in mass-weighted coordinates, with the mass 1. The minimum is at 0.
struct EngineLine {
    length: f64,
    /// Energy up to which the engines give the reactant.
    highest: f64,
    fine: OnSteps,
    /// The same from every second step.
    coarse: OnSteps,
    /// Whether the coupling is the same at all steps.
    has_one_coupling: bool,
}

struct OnSteps {
    states: [Sampled; 2],
    /// The coupling over that at the hop, which the instanton has.
    coupling: Sampled,
}

/// What the line says about an instanton.
#[derive(Clone, Copy, Debug)]
pub(super) struct LineRatio {
    /// `ln` of the instanton over the exact rate on the line.
    pub log: f64,
    /// Estimated error of the exact rate.
    pub error: f64,
    /// Whether the product of two atoms holds their bond at the hop, so that the real product has
    /// no exact rate.
    pub is_bound: bool,
}

/// Value and slope of both states and of the coupling at one place. A constant coupling is one.
type Node = [[f64; 2]; 3];

/// The engines at places of the line that are whole numbers of steps from the minimum.
struct Way<'a> {
    engines: &'a Engines,
    minimum: &'a [f64],
    /// Change of the coordinates by one step.
    step: Vec<f64>,
    calls: usize,
}

impl Way<'_> {
    fn at(&mut self, place: f64) -> Result<Node, SiError> {
        let x = self.minimum.iter().zip(&self.step);
        let x: Vec<f64> = x.map(|(x, step)| x + place * step).collect();
        let mut found: Node = [[0.0; 2], [0.0; 2], [1.0, 0.0]];
        for (own, engine) in found.iter_mut().zip(&self.engines.states) {
            let (energy, gradient) = engine.borrow_mut().settled(&x)?;
            *own = [
                energy - self.engines.zero,
                exact_dot_f64(&gradient, &self.step),
            ];
            self.calls += 1;
        }
        if let Some(coupling) = &self.engines.coupling {
            let (value, gradient) = coupling.energy_and_gradient(Part::Coupling, &x)?;
            found[2] = [value, exact_dot_f64(&gradient, &self.step)];
        }
        Ok(found)
    }
}

impl EngineLine {
    fn sample(
        engines: &Engines,
        minimum: &[f64],
        masses: &[f64],
        hop: &[f64],
        beta: f64,
        cost: &mut Cost,
    ) -> Result<Self, SiError> {
        let away: Vec<f64> = hop.iter().zip(minimum).map(|(x, y)| x - y).collect();
        let weighted = away.iter().zip(masses).map(|(x, mass)| x * mass.sqrt());
        let length = blue_norm2(&weighted.collect::<Vec<f64>>());
        if !(length > 0.0 && length.is_finite()) {
            return Err(SiError::value("the hop is at the minimum of the reactant"));
        }
        let mut parts = STEPS;
        let mut way = Way {
            engines,
            minimum,
            step: away.iter().map(|x| x / parts as f64).collect(),
            calls: 0,
        };
        let found = (|| {
            let inside: Result<Vec<_>, SiError> = (0..=parts).map(|i| way.at(i as f64)).collect();
            let inside = inside?;
            let top = inside[parts][0][0];
            if inside[parts][2][0] == 0.0 {
                return Err(SiError::value("the coupling is zero at the hop"));
            }
            let highest = top + ABOVE / beta;
            // An engine without a result ends the line as a high energy does.
            let mut behind = |start: usize, sign: f64| {
                let mut found: Vec<Node> = Vec::new();
                let mut last = inside[start][0][0];
                for i in 1..=MOST_BEHIND {
                    if last > highest {
                        break;
                    }
                    let Ok(own) = way.at(start as f64 + sign * i as f64) else {
                        break;
                    };
                    // Behind a barrier beyond the hop there is another molecule.
                    if own[0][0] < last && last > top {
                        break;
                    }
                    last = own[0][0];
                    found.push(own);
                }
                (last > top).then_some(found)
            };
            let open = || SiError::value("the reactant is not bound on the line");
            let mut before = behind(0, -1.0).ok_or_else(open)?;
            let after = behind(parts, 1.0).ok_or_else(open)?;
            let mut start = before.len();
            before.reverse();
            let mut nodes = before;
            nodes.extend(inside);
            nodes.extend(after);
            for round in 0..=FINER {
                let line = Self::of(&nodes, start, parts, length, highest);
                if round == FINER {
                    return Ok(line);
                }
                let step = length / parts as f64;
                let inner = nodes.iter().enumerate().take(nodes.len() - 1).skip(1);
                let missed = inner
                    .filter(|(i, _)| i.abs_diff(start) % 2 == 1)
                    .flat_map(|(i, node)| {
                        let x = (i as f64 - start as f64) * step;
                        let coarse = &line.coarse.states;
                        [0, 1].map(|state| match node[state][0] < highest {
                            true => coarse[state].energy(&[x]) - node[state][0],
                            false => 0.0,
                        })
                    })
                    .fold(0.0, |most: f64, own| most.max(own.abs()));
                if missed * beta < SMOOTH * GAIN {
                    return Ok(line);
                }
                let mut finer = Vec::with_capacity(2 * nodes.len());
                way.step.iter_mut().for_each(|step| *step *= 0.5);
                parts *= 2;
                for (i, node) in nodes.iter().enumerate() {
                    if i > 0 {
                        finer.push(way.at(2.0 * (i as f64 - start as f64) - 1.0)?);
                    }
                    finer.push(node.map(|[energy, slope]| [energy, 0.5 * slope]));
                }
                start *= 2;
                nodes = finer;
            }
            unreachable!("the last round returns")
        })();
        cost.gradients += way.calls;
        found
    }

    /// `nodes` have the slopes by the step.
    fn of(nodes: &[Node], start: usize, parts: usize, length: f64, highest: f64) -> Self {
        let step = length / parts as f64;
        let at_hop = nodes[start + parts][2][0];
        // The minimum and the hop are among the steps of both.
        let of = |every: usize| {
            let skipped = start % every;
            let first = -((start - skipped) as f64) * step;
            let sampled = |part: usize, unit: f64| {
                let own = nodes.iter().skip(skipped).step_by(every);
                let own: Vec<[f64; 2]> = own
                    .map(|node| [node[part][0] / unit, node[part][1] / unit / step])
                    .collect();
                Sampled::new(first, every as f64 * step, &own, part == 0)
            };
            OnSteps {
                states: [0, 1].map(|state| sampled(state, 1.0)),
                coupling: sampled(2, at_hop),
            }
        };
        Self {
            length,
            highest,
            fine: of(1),
            coarse: of(2),
            has_one_coupling: nodes.iter().all(|node| node[2] == [at_hop, 0.0]),
        }
    }

    /// Energy above the hop up to which the engines give the reactant.
    fn above(&self) -> f64 {
        self.highest - self.fine.states[0].energy(&[self.length])
    }

    /// The instanton with the action `action` over the exact rate on the line.
    fn ratio(&self, beta: f64, action: f64, is_normal: bool) -> Result<LineRatio, SiError> {
        let states = self.surfaces();
        let (hop, zero) = ([self.length], [0.0]);
        let lines = || CrossingLines::new(states, &[1.0], &hop, &zero, self.length);
        let wells = [lines(), lines().turning_on_the_reactant()];
        let own = &wells[..if is_normal { 1 } else { 2 }];
        let path = ln_of_path(own, beta, action)
            .map(|path| path + self.classical(&wells[0], beta))
            .filter(|path| path.is_finite())
            .ok_or_else(|| SiError::value("the line has no path like the instanton"))?;
        let exact = match self.exact(beta) {
            // The sum over all paths has the coupling of one hop.
            Err(SiError::Runtime(lost)) if is_normal && self.has_one_coupling => {
                self.exact_of_the_cold(beta).ok_or(SiError::Runtime(lost))?
            }
            exact => exact?,
        };
        Ok(LineRatio {
            log: path - exact.log_rate,
            error: exact.error,
            is_bound: false,
        })
    }

    /// `ln` of the classical rate on the line, with the harmonic partition function of the well.
    fn classical(&self, well: &CrossingLines<'_>, beta: f64) -> f64 {
        let states = self.surfaces();
        let slopes = states.map(|state| state.along(self.length)[1]);
        let frequency = well.frequency();
        let partition = log_vibrational_partition(&[frequency], beta) - 0.5 * beta * frequency;
        0.5 * ln_certified(2.0 * PI / beta)
            - ln_certified((slopes[0] - slopes[1]).abs())
            - beta * (states[0].energy(&[self.length]) - states[0].energy(&[0.0]))
            - partition
    }

    /// `ln` of the rate of all paths on the line, for one coupling.
    fn sum_of_paths(&self, beta: f64) -> Option<f64> {
        let (hop, zero) = ([self.length], [0.0]);
        let well = CrossingLines::new(self.surfaces(), &[1.0], &hop, &zero, self.length);
        let sum = ln_over_classical(std::slice::from_ref(&well), 0, beta)?;
        Some(sum + self.classical(&well, beta))
    }

    /// The exact rate of deep tunnelling, which is lost in rounding errors, from the sum over all
    /// paths. What the sum misses hardly changes in the cold and comes from warmer temperatures.
    fn exact_of_the_cold(&self, beta: f64) -> Option<ExactRate> {
        let mut missed = WARMER.iter().filter_map(|part| {
            let exact = self.exact(part * beta).ok()?;
            let missed = self.sum_of_paths(part * beta)? - exact.log_rate;
            Some((missed, exact.error))
        });
        let ((near, error), (far, _)) = (missed.next()?, missed.next()?);
        Some(ExactRate {
            log_rate: self.sum_of_paths(beta)? - near,
            error: error + CHANGE_IN_THE_COLD * (near - far).abs(),
        })
    }

    fn surfaces(&self) -> [&dyn Surface; 2] {
        self.fine
            .states
            .each_ref()
            .map(|state| state as &dyn Surface)
    }

    /// The exact rate on the line for a coupling of one hartree at the hop.
    fn exact(&self, beta: f64) -> Result<ExactRate, SiError> {
        let fine = self.exact_on(&self.fine, beta)?;
        // Noise of the engines and too long a step both change it. In the cold rounding errors can
        // take the rate on the coarse steps first, and two warmer temperatures have the change.
        let steps = match self.away_from_coarse(&fine, beta) {
            Err(SiError::Runtime(lost)) => {
                let mut warmer = WARMER.iter().filter_map(|part| {
                    let fine = self.exact_on(&self.fine, part * beta).ok()?;
                    self.away_from_coarse(&fine, part * beta).ok()
                });
                let (Some(near), Some(far)) = (warmer.next(), warmer.next()) else {
                    return Err(SiError::Runtime(lost));
                };
                near + CHANGE_IN_THE_COLD * (near - far).abs()
            }
            steps => steps?,
        };
        let error = fine.error + steps;
        if !within(FAR_FROM_EXACT, error) {
            // Not a runtime error, which stands for a rate that is lost in rounding errors.
            return Err(SiError::value(format!(
                "the exact rate has an estimated error of {error:.1e} by the energies of the engines"
            )));
        }
        Ok(ExactRate { error, ..fine })
    }

    /// Distance of `ln` of the exact rate to that on the coarse steps.
    fn away_from_coarse(&self, fine: &ExactRate, beta: f64) -> Result<f64, SiError> {
        let coarse = self.exact_on(&self.coarse, beta)?;
        Ok((fine.log_rate - coarse.log_rate).abs())
    }

    fn exact_on(&self, on: &OnSteps, beta: f64) -> Result<ExactRate, SiError> {
        let [reactant, product] = &on.states;
        let crossing = reactant.energy(&[self.length]);
        let place = |i: usize| reactant.first + i as f64 * reactant.step;
        let steps = (0..reactant.pieces.len()).map(|i| [i, i + 1].map(place));
        let minima = steps
            .filter(|ends| {
                let [before, after] = ends.map(|x| reactant.along(x));
                before[1] < 0.0 && after[1] >= 0.0 && after[0] < crossing
            })
            .map(|[before, after]| 0.5 * (before + after));
        let minima: Vec<f64> = minima.collect();
        BoundToFree {
            reactant,
            product,
            coupling: &on.coupling,
            mass: 1.0,
            minima: [
                minima.iter().copied().fold(0.0, f64::min),
                minima.iter().copied().fold(0.0, f64::max),
            ],
            crossing,
            product_within: Some(kept_product(reactant, product, self.length)?),
        }
        .log_rate(beta)
    }
}

/// What the rate gets by the line to its hop.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ByTheLine {
    /// `ln` of the rate loses this.
    pub correction: f64,
    /// Error on both sides of the rate.
    pub error: f64,
    /// More of it below and above the rate.
    pub beside: [f64; 2],
}

/// What a row has that the line says nothing about.
#[derive(Clone, Copy, Debug)]
pub(super) enum WithoutLine {
    /// The line at a warmer temperature.
    Warmer { line: LineRatio, beta: f64 },
    /// It says nothing there either.
    Nothing,
}

impl WithoutLine {
    pub(super) fn warning(&self) -> String {
        match self {
            Self::Warmer { line, beta } => format!(
                ". At {:.0} K the instanton is {:.2} times the exact rate there, and the error has \
                 this ratio",
                1.0 / (KB_HARTREE * beta),
                exp_certified(line.log)
            ),
            Self::Nothing => format!(
                ". It has no exact rate at warmer temperatures either, and the error has {NO_LINE} \
                 for that"
            ),
        }
    }
}

impl LineRatio {
    /// Whether the rate needs no doubt. The limit for a bond is that of an exact rate.
    pub(super) fn is_good(&self, modes: usize) -> bool {
        within(if modes == 1 { WRONG } else { WRONG_ON_LINE }, self.log)
    }

    /// Whether the line would raise a rate between bound levels. In 44 rows of such bonds the
    /// instanton was always closer than the line to the mean over levels with a width.
    fn raises_a_bound_one(&self) -> bool {
        self.is_bound && self.log < 0.0
    }

    /// `None` for a ratio close to one, unless it is the `only` number for a row without an error.
    pub(super) fn warning(&self, modes: usize, only: bool) -> Option<String> {
        if within(FAR_FROM_EXACT, self.log) && !only {
            return None;
        }
        let ratio = exp_certified(self.log);
        let ratio = match ratio < 0.01 {
            true => format!("{ratio:.1e}"),
            false => format!("{ratio:.2}"),
        };
        let rate = match (self.is_good(modes), modes) {
            (true, _) => "",
            _ if self.raises_a_bound_one() => {
                ", and the rate is still that of the instanton, because the product holds the bond"
            }
            (false, 1) if self.is_bound => ", and the rate is that of this line",
            (false, 1) => ", and the rate is the exact one",
            (false, _) => ", and the rate is still that of the instanton",
        };
        Some(format!(
            "on the straight line from the minimum to the hop the instanton is {ratio} times the \
             exact rate of the engines{rate}"
        ))
    }
}

impl Molecule {
    /// What the rate gets by the line. An instanton that stays the rate has its distance from the
    /// exact rate of the line in the error. A bond further away has its exact rate from the line,
    /// but not a higher one where the product holds it.
    ///
    /// With more vibrations the line has one of them, and an instanton that is wrong by more than
    /// [`USELESS_RATE`] there is no rate. The other vibrations can add as much again on the same
    /// side, which the error has there. The rate stays: moving it by the line left 5 of 28 rates of
    /// bent molecules of three light atoms outside their error, and nothing checks it for more atoms.
    pub(super) fn by_the_line(&self, line: LineRatio) -> Result<ByTheLine, NoResult> {
        let modes = self.modes();
        if modes == 1 {
            let error = line.error + ROTATION;
            let [correction, error] = match line.is_good(modes) || line.raises_a_bound_one() {
                true => [0.0, line.log.abs() + error],
                false => [line.log, error],
            };
            return Ok(ByTheLine {
                correction,
                error,
                beside: [0.0; 2],
            });
        }
        if !within(USELESS_RATE, line.log) {
            return Err(NoResult::new(
                "numerical-refusal",
                format!(
                    "on the straight line from the minimum to the hop the instanton is {:.1e} \
                     times the exact rate of the engines",
                    exp_certified(line.log)
                ),
            ));
        }
        Ok(ByTheLine {
            correction: 0.0,
            error: line.log.abs(),
            beside: [line.log.max(0.0), (-line.log).max(0.0)],
        })
    }

    /// [`Self::by_the_line`] for a row that the line says nothing about.
    pub(super) fn by_the_line_of(&self, instead: &WithoutLine) -> Result<ByTheLine, NoResult> {
        match instead {
            WithoutLine::Warmer { line, .. } => self.by_the_line(*line),
            WithoutLine::Nothing => Ok(ByTheLine {
                correction: 0.0,
                error: NO_LINE,
                beside: [0.0; 2],
            }),
        }
    }

    /// The line at the first warmer temperature where it says something about the instanton there.
    pub(super) fn without_line(
        &self,
        channel: &Channel<'_>,
        beta: f64,
        coupling: f64,
        cost: &mut Cost,
    ) -> WithoutLine {
        let mut warmer = INSTEAD.iter().filter_map(|part| {
            let beta = part * beta;
            channel.require_path(beta).ok()?;
            let path = instanton(channel, beta, coupling).ok()?;
            let line = self.line_ratio(channel, &path, beta, cost)?.ok()?;
            within(USELESS_RATE, line.log).then_some(WithoutLine::Warmer { line, beta })
        });
        warmer.next().unwrap_or(WithoutLine::Nothing)
    }

    /// The instanton over the exact rate on the line from the minimum to its hop, or why the line
    /// has no such rate. `None` without engines.
    pub(super) fn line_ratio(
        &self,
        channel: &Channel<'_>,
        path: &LobattoGoldenRate,
        beta: f64,
        cost: &mut Cost,
    ) -> Option<Result<LineRatio, SiError>> {
        let is_normal = is_normal(1.0 - path.orbit.tau() / beta);
        let hop = path.orbit.hop();
        let is_bound = self.bound_at(path.orbit.energy()).is_some();
        self.on_line_to(hop, &channel.kind.masses, beta, cost, |line| {
            let ratio = line.ratio(beta, path.orbit.action(), is_normal)?;
            Ok(LineRatio { is_bound, ..ratio })
        })
    }

    /// The exact rate of two atoms on engines with a constant coupling, without the units of the
    /// row: `ln` of it and its error. `None` for another molecule, or when the line has none.
    pub(super) fn exact_of_bond(
        &self,
        beta: f64,
        coupling: f64,
        cost: &mut Cost,
    ) -> Option<[f64; 2]> {
        let engines = self.engines.as_ref()?;
        if self.modes() != 1 || engines.coupling.is_some() {
            return None;
        }
        let exact = self
            .on_line_to(&self.crossing, &self.masses_amu, beta, cost, |line| {
                line.exact(beta)
            })?
            .ok()?;
        let turned = self.turned(&self.crossing, &coordinate_masses(&self.masses_amu));
        let log = exact.log_rate + 2.0 * ln_certified(coupling.abs()) + turned.ok()?;
        Some([log, exact.error + ROTATION])
    }

    /// What `of` finds on the line from the minimum to a hop. The engines are asked once for it.
    fn on_line_to<T>(
        &self,
        hop: &[f64],
        masses_amu: &[f64],
        beta: f64,
        cost: &mut Cost,
        of: impl FnOnce(&EngineLine) -> Result<T, SiError>,
    ) -> Option<Result<T, SiError>> {
        let engines = self.engines.as_ref()?;
        let masses = coordinate_masses(masses_amu);
        let mut hop = hop.to_vec();
        rgmin::align_rigid(&mut hop, &self.minimum, Some(masses_amu), [false; 3]);
        let mut lines = engines.lines.borrow_mut();
        if !lines.iter().any(|line| line.serves(&hop, masses_amu, beta)) {
            let image = self.nearer_minimum(&hop, masses_amu, cost);
            let mut end = hop.clone();
            if let Some(image) = &image {
                rgmin::align_rigid(&mut end, &image.laid, Some(masses_amu), [false; 3]);
            }
            let start = image.as_ref().map_or(&self.minimum, |image| &image.laid);
            let line = EngineLine::sample(engines, start, &masses, &end, beta, cost);
            lines.push(KnownLine {
                hop: hop.clone(),
                masses_amu: masses_amu.to_vec(),
                beta,
                line,
            });
        }
        let known = lines
            .iter()
            .find(|line| line.serves(&hop, masses_amu, beta))?;
        Some(known.line.as_ref().map_err(Clone::clone).and_then(of))
    }

    /// The image of the minimum that lies nearest to a hop. `None` when it is the minimum of the
    /// file, also for a surface that knows equal atoms by their numbers and has no minimum there.
    pub(super) fn nearer_minimum(
        &self,
        hop: &[f64],
        masses_amu: &[f64],
        cost: &mut Cost,
    ) -> Option<Image> {
        let engines = self.engines.as_ref()?;
        let own = [&self.minimum[..], &self.masses_amu];
        let image = nearest_image(&self.elements, own, [hop, masses_amu])?;
        cost.gradients += 1;
        let (energy, _) = engines.states[0].borrow_mut().settled(&image.laid).ok()?;
        ((energy - engines.zero).abs() < SAME_MINIMUM_ENERGY).then_some(image)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diabatic_states::Polynomial;

    #[test]
    fn a_line_without_a_result_is_asked_again_at_another_temperature() {
        let failed = KnownLine {
            hop: vec![0.0, 0.0, 2.0],
            masses_amu: vec![1.0, 2.0],
            beta: 1000.0,
            line: Err(SiError::value("no energy")),
        };
        assert!(failed.serves(&[0.0, 0.0, 2.0], &[1.0, 2.0], 1000.0));
        assert!(!failed.serves(&[0.0, 0.0, 2.0], &[1.0, 2.0], 2000.0));
    }

    /// A polynomial is its own interpolation, also in its derivatives.
    #[test]
    fn a_sampled_state_has_the_values_between_its_steps() {
        let state = Polynomial::in_one_coordinate(&[0.1, -0.2, 0.3, 0.05, -0.02, 0.01]);
        let step = 0.25;
        let values: Vec<[f64; 2]> = (0..9)
            .map(|i| state.along(-1.0 + f64::from(i) * step))
            .map(|[energy, slope, _]| [energy, slope])
            .collect();
        let sampled = Sampled::new(-1.0, step, &values, true);
        for x in [-1.0, -0.9, -0.31, 0.0, 0.62, 1.0] {
            for (found, expected) in sampled.along(x).into_iter().zip(state.along(x)) {
                assert!((found - expected).abs() < 1e-12, "{x}: {found} {expected}");
            }
        }
        // The state goes on without a step, and a reactant closes on both sides.
        for (end, out) in [(-1.0, -1e-7), (1.0, 1e-7)] {
            let [energy, slope, bend] = sampled.along(end + out);
            assert!((energy - state.along(end)[0]).abs() < 1e-6);
            assert!(slope * out >= 0.0 && bend > 0.0, "{end}: {slope} {bend}");
        }
    }
}
