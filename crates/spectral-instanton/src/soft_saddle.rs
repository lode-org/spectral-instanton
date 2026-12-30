//! The integral over the own potential of a soft mode at the saddle.
//!
//! The mode is held at each value and every other mode relaxes, so the unstable
//! one stays at the top of its barrier. The other modes are harmonic about each
//! point, with their quantum fluctuations, and the barrier frequency of the point
//! goes into the uniform factor. The volume of the rotations goes along, so a
//! molecule that is nearly straight needs no expansion in its small moment.

use crate::barrier_top::{Frame, Rotor};
use crate::error::SiError;
use crate::forcegate::{LARGEST_ENERGY_JUMP, WRONG_STATE};
use crate::held_action::{self, Place, Slopes};
use crate::linalg;
use crate::pes::Pes;
use crate::spectral::PI;

/// In the reason of an integral whose energies do not belong to its forces. The rate
/// that is left does not hold what the soft modes do.
pub(crate) const MISFIT: &str =
    "between the saddle and the same saddle moved along a soft mode do not fit its gradients";

pub(crate) fn is_misfit(error: &SiError) -> bool {
    error.to_string().contains(MISFIT)
}

/// Exponent at which the integral ends.
const FALL: f64 = 14.0;
/// Rise of the exponent from one point to the next, where the exponent is small.
const RISE: f64 = 0.7;
/// Longest step, in thermal widths of the harmonic mode.
const LONGEST: f64 = 0.5;
/// Farthest end of the integral, in the same widths.
const FARTHEST: f64 = 60.0;
/// First step, in the smaller of that width and the distance at which the
/// molecule would be straight.
const FIRST: f64 = 0.2;
const SHORTEST: f64 = 0.01;
/// Largest distance from the predicted point, over the step.
const JUMP: f64 = 0.6;
/// Largest part of the smallest moment of inertia that is left where the
/// molecule counts as straight.
const STRAIGHT: f64 = 0.15;
/// Newton step at which a point is relaxed, in thermal widths.
const RELAXED: f64 = 0.03;
/// Fall of the exponent from its highest value that shows another well, and rise of
/// the logarithm of the weight from its lowest one that shows the way out of the
/// molecule.
const OTHER_WELL: f64 = 1.0;
/// Weight over the largest one on the path below which it ends where the next step
/// fails.
const SPENT: f64 = 0.01;
/// Coldest use of points that were made for another temperature.
const REUSE: f64 = 1.3;
const NODES: usize = 12;
/// Largest estimate of what lies beyond the last point, over the integral. All of
/// it is in the error.
const LARGEST_TAIL: f64 = 1.0;

/// The molecule with its soft mode held.
#[derive(Clone)]
struct Held {
    /// Amplitudes of the normal modes of the saddle.
    at: Vec<f64>,
    /// Unit vector across the plane in which the other modes relaxed.
    normal: Vec<f64>,
    energy: f64,
    /// Slope of the energy along `normal`. The others are zero.
    slope: f64,
    /// Volume of the rotations and the smallest moment, over those at the saddle.
    volume: f64,
    smallest: f64,
    /// `ln |det|` of the curvatures in the plane.
    log_det: f64,
    /// Curvatures without the translations. The unstable one is first.
    values: Vec<f64>,
    hessian: Vec<f64>,
}

impl Held {
    /// `ln` of the weight of the point over that of the saddle, without the volume.
    fn log_weight(&self, saddle: &Self, beta: f64) -> Result<f64, SiError> {
        let ratio = (self.values[0] / saddle.values[0]).sqrt();
        let quantum =
            fluctuations(&self.values[1..], beta)? - fluctuations(&saddle.values[1..], beta)?;
        Ok(-beta * self.energy - 0.5 * (self.log_det - saddle.log_det) + ratio.ln() + quantum)
    }

    /// The volume and the smallest moment in a molecule whose smallest moment is
    /// `1/opening` of that at the saddle before this mode moves.
    fn shape(&self, opening: f64) -> [f64; 2] {
        let smallest = 1.0 + opening * (self.smallest - 1.0);
        let others = self.volume / self.smallest;
        [others * smallest, smallest]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum End {
    Open,
    /// The molecule is straight. Beyond it the same shapes come again.
    Straight,
    /// No next point was found.
    Lost,
}

struct Side {
    points: Vec<Held>,
    /// Distances along the path.
    distance: Vec<f64>,
    direction: Vec<f64>,
    step: f64,
    end: End,
}

/// What the integral over one soft mode gives at one temperature.
#[derive(Clone, Debug)]
pub(crate) struct Averages {
    /// `ln` of the integral over the harmonic one.
    pub ln_weight: f64,
    pub error: f64,
    /// Weights and barrier frequencies over that of the saddle.
    pub nodes: Vec<[f64; 2]>,
    /// The smallest moment at the saddle over its mean along the path.
    pub inverse_moment: f64,
}

impl Averages {
    pub fn mean(&self) -> f64 {
        self.nodes
            .iter()
            .map(|[weight, frequency]| weight * frequency)
            .sum()
    }

    pub fn spread(&self) -> f64 {
        let mean = self.mean();
        (self.nodes.iter())
            .map(|[weight, frequency]| weight * (frequency - mean).powi(2))
            .sum()
    }
}

/// The path along one soft mode of the saddle.
pub(crate) struct SoftPath {
    mode: usize,
    /// The other mode of the bend of a linear molecule.
    twin: Option<usize>,
    /// Soft modes whose own path has this mode relaxed, with all that couples the two.
    /// They stay at the saddle here, so that the coupling is counted once.
    kept: Vec<usize>,
    saddle: Option<Held>,
    sides: Vec<Side>,
    /// `β` that the steps were made for.
    made_for: f64,
    /// Smallest moment at the saddle over the one that the modes `kept` leave on the
    /// mean. In a molecule that is almost straight at the saddle only, a stretch
    /// changes the moment there far more than anywhere else.
    opening: f64,
}

/// The rigid parts of the problem.
pub(crate) struct Surroundings<'s, 'a> {
    pub frame: &'s Frame<'a>,
    pub rotor: &'s Rotor,
    pub e_ts: f64,
    pub masses: &'a [f64],
}

impl SoftPath {
    pub fn new(mode: usize, twin: Option<usize>, kept: Vec<usize>) -> Self {
        Self {
            mode,
            twin,
            kept,
            saddle: None,
            sides: Vec::new(),
            made_for: 0.0,
            opening: 1.0,
        }
    }

    /// Relax everything within the plane through `guess` across `normal`.
    fn relax<P: Pes>(
        &self,
        pes: &mut P,
        around: &Surroundings<'_, '_>,
        beta: f64,
        guess: Vec<f64>,
        normal: &[f64],
        mut hessian: Option<Vec<f64>>,
    ) -> Result<Option<Held>, SiError> {
        let frame = around.frame;
        let n = frame.len();
        let size = norm(normal);
        let normal: Vec<f64> = normal.iter().map(|v| v / size).collect();
        let mut fixed = normal.clone();
        let mut columns = 1;
        if let Some(twin) = self.twin {
            fixed = (0..n)
                .flat_map(|l| [normal[l], f64::from(u8::from(l == twin))])
                .collect();
            columns = 2;
        }
        let free = n - columns;
        let plane = linalg::orthonormal_complement(&fixed, n, columns)?;
        let mut at = guess;
        for _ in 0..12 {
            let (energy, mut slope) = frame.energy_and_slope(pes, around.e_ts, &at)?;
            for &k in &self.kept {
                slope[k] = 0.0;
            }
            let fresh = hessian.is_none();
            let current = match hessian.take() {
                Some(known) => known,
                None => frame.without_coupling(frame.hessian(pes, &at)?, &self.kept),
            };
            let inside = frame.in_modes(&current);
            let step = Newton::new(&inside, &slope, &plane, n, free, beta)?;
            let done = step.longest < RELAXED;
            if done && fresh {
                // The step that is left is known. Without it a short step along the
                // path would look like a jump.
                for (at, step) in at.iter_mut().zip(&step.step) {
                    *at += step;
                }
                let along: f64 = (normal.iter().zip(&slope).zip(inside.chunks_exact(n)))
                    .map(|((normal, slope), row)| {
                        let change: f64 = row.iter().zip(&step.step).map(|(h, s)| h * s).sum();
                        normal * (slope + change)
                    })
                    .sum();
                let values = frame.without_translations(&current, around.masses)?;
                let [volume, smallest] = around.rotor.shape(&at)?;
                let unstable = step.values.iter().filter(|value| **value < 0.0).count();
                if unstable != 1 || values[0] >= 0.0 {
                    return Ok(None);
                }
                return Ok(Some(Held {
                    at,
                    normal,
                    energy: energy + 0.5 * step.gain,
                    slope: along,
                    volume,
                    smallest,
                    log_det: step.values.iter().map(|value| value.abs().ln()).sum(),
                    values,
                    hessian: current,
                }));
            }
            let scale = (2.0 / step.longest).min(1.0);
            for (at, step) in at.iter_mut().zip(&step.step) {
                *at += scale * step;
            }
            // A step that the last Hessian made needs its own at the new point,
            // unless a second one with the same Hessian is as good.
            if !done && step.longest < 0.3 && !fresh {
                hessian = Some(current);
            }
        }
        Ok(None)
    }

    fn start<P: Pes>(
        &mut self,
        pes: &mut P,
        around: &Surroundings<'_, '_>,
        beta: f64,
    ) -> Result<(), SiError> {
        let n = around.frame.len();
        let along: Vec<f64> = (0..n)
            .map(|l| f64::from(u8::from(l == self.mode)))
            .collect();
        let saddle = match self.saddle.take() {
            Some(saddle) => saddle,
            None => self
                .relax(pes, around, beta, vec![0.0; n], &along, None)?
                .ok_or_else(|| {
                    SiError::runtime("the saddle does not stay where its soft mode is held")
                })?,
        };
        let width = 1.0 / (beta * around.frame.values[self.mode]).sqrt();
        let bent = 1e-3 * width;
        let slope = around
            .rotor
            .shape(&along.iter().map(|v| bent * v).collect::<Vec<_>>())?[1];
        let to_straight = bent / (self.opening * (slope - 1.0)).abs().max(1e-300);
        let near = if self.twin.is_some() {
            width
        } else {
            width.min(to_straight)
        };
        let signs: &[f64] = if self.twin.is_some() {
            &[1.0]
        } else {
            &[1.0, -1.0]
        };
        self.sides = (signs.iter())
            .map(|sign| Side {
                points: vec![saddle.clone()],
                distance: vec![0.0],
                direction: along.iter().map(|v| sign * v).collect(),
                step: FIRST * near,
                end: End::Open,
            })
            .collect();
        self.saddle = Some(saddle);
        self.made_for = beta;
        Ok(())
    }

    /// Follow the path until its energy ends the integral at `beta`.
    fn follow<P: Pes>(
        &mut self,
        pes: &mut P,
        around: &Surroundings<'_, '_>,
        beta: f64,
    ) -> Result<(), SiError> {
        // Where a path ended early for one temperature, it may go on for another. Used
        // again it would give a bar that depends on the order of the rows.
        let ended = self.sides.iter().any(|side| side.end == End::Lost);
        if self.sides.is_empty() || beta > REUSE * self.made_for || (ended && beta != self.made_for)
        {
            self.start(pes, around, beta)?;
        }
        let width = 1.0 / (beta * around.frame.values[self.mode]).sqrt();
        let along: Vec<f64> = (0..around.frame.len())
            .map(|l| f64::from(u8::from(l == self.mode)))
            .collect();
        let shortest = SHORTEST * self.sides[0].step.min(self.first_step());
        let mut sides = std::mem::take(&mut self.sides);
        let opening = self.opening;
        for side in &mut sides {
            if side.end == End::Straight && !self.kept.is_empty() {
                side.end = End::Open;
            }
            side.end_at_lowest(beta, opening);
            while side.end == End::Open {
                let last = &side.points[side.points.len() - 1];
                let exponent = beta * last.energy;
                if exponent > FALL {
                    break;
                }
                let gone = side.distance[side.distance.len() - 1];
                if gone > FARTHEST * width || exponent < -FALL {
                    side.end = End::Lost;
                    break;
                }
                let guess: Vec<f64> = (last.at.iter().zip(&side.direction))
                    .map(|(at, direction)| at + side.step * direction)
                    .collect();
                // The line back to the saddle. The tangent would pass its own
                // error on where a second mode is as soft.
                let normal = if self.twin.is_some() { &along } else { &guess };
                let hessian = Some(last.hessian.clone());
                let next = self.relax(pes, around, beta, guess.clone(), normal, hessian)?;
                let limit = RISE * exponent.abs().sqrt().max(1.0);
                let straight = (next.as_ref()).is_some_and(|next| next.shape(opening)[1] <= 0.0);
                let good = next.filter(|next| {
                    let jump = distance(&next.at, &guess) / side.step;
                    let rise = beta * (next.energy - last.energy).abs();
                    let has_weight = next.shape(opening)[1] > 0.0
                        && next.log_weight(&side.points[0], beta).is_ok();
                    jump <= JUMP && rise <= 2.0 * limit && has_weight
                });
                let Some(next) = good else {
                    if straight && last.shape(opening)[1] < STRAIGHT {
                        side.end = End::Straight;
                    } else if side.step < shortest || side.is_spent(beta, opening) {
                        side.end = End::Lost;
                    }
                    side.step *= 0.5;
                    continue;
                };
                let length = distance(&next.at, &last.at);
                side.direction = (next.at.iter().zip(&last.at))
                    .map(|(next, last)| (next - last) / length)
                    .collect();
                let rise = beta * (next.energy - last.energy).abs();
                let jump = distance(&next.at, &guess) / side.step;
                let growth = (limit / rise.max(1e-3)).max(0.6).min(1.5);
                side.step *= growth.min((0.2 / jump.max(1e-3)).max(0.6));
                side.step = side.step.min(LONGEST * width);
                side.distance.push(gone + length);
                side.points.push(next);
                side.end_at_top(beta);
                side.end_at_lowest(beta, opening);
            }
        }
        self.sides = sides;
        Ok(())
    }

    fn first_step(&self) -> f64 {
        (self.sides.iter())
            .filter_map(|side| side.distance.get(1))
            .fold(f64::INFINITY, |least, step| least.min(*step))
    }

    /// The integral at `beta`, with the mean `opening` of the modes before this one.
    pub fn averages<P: Pes>(
        &mut self,
        pes: &mut P,
        around: &Surroundings<'_, '_>,
        beta: f64,
        opening: f64,
    ) -> Result<Averages, SiError> {
        self.opening = opening;
        self.follow(pes, around, beta)?;
        let fine = self.integrate(around, beta, 1)?;
        let coarse = self.integrate(around, beta, 2)?;
        let whole: f64 = fine.nodes.iter().map(|node| node[0]).sum();
        let tail = fine.tail / whole;
        if !(whole > 0.0 && whole.is_finite() && tail <= LARGEST_TAIL) {
            return Err(SiError::runtime(
                "the potential of a soft mode at the saddle cannot be followed as far as this \
                 temperature needs",
            ));
        }
        let energies = self.change_by_energies(around, beta)?;
        if energies > beta * LARGEST_ENERGY_JUMP {
            return Err(SiError::runtime(format!(
                "the energies of the surface {MISFIT}: that moves the integral by as much as {:.1e} hartree. {WRONG_STATE}",
                energies / beta
            )));
        }
        let rough: f64 = coarse.nodes.iter().map(|node| node[0]).sum();
        let harmonic = match self.twin {
            Some(_) => 1.0 / (beta * around.frame.values[self.mode]),
            None => (2.0 * PI / (beta * around.frame.values[self.mode])).sqrt(),
        };
        Ok(Averages {
            ln_weight: (whole / harmonic).ln(),
            // The error of the interpolation falls with the cube of the step.
            error: (whole / rough).ln().abs() / 7.0 + tail + energies,
            nodes: (fine.nodes.iter())
                .map(|[weight, frequency]| [weight / whole, *frequency])
                .collect(),
            inverse_moment: whole / fine.moment,
        })
    }

    /// How much the integral changes when the energies come from the slopes along the
    /// path. The changes of the two sides do not cancel.
    fn change_by_energies(&self, around: &Surroundings<'_, '_>, beta: f64) -> Result<f64, SiError> {
        let thermal = 1.0 / (beta * around.frame.values[self.mode]).sqrt();
        let saddle = &self.sides[0].points[0];
        let mut logs = Vec::new();
        let mut misfits = Vec::new();
        for side in self.sides.iter().filter(|side| side.points.len() > 1) {
            let places: Vec<Place> = (side.points.iter().enumerate())
                .map(|(i, point)| Place {
                    at: side.distance[i],
                    action: beta * point.energy,
                    slope: beta * point.slope * dot(&side.tangent(i), &point.normal),
                })
                .collect();
            let slopes = Slopes::new(places.clone(), &[])?;
            let last = places.len() - 1;
            let mut of_side = vec![0.0; misfits.len()];
            for (i, (point, place)) in side.points.iter().zip(&places).enumerate() {
                let mut width =
                    0.5 * (side.distance[(i + 1).min(last)] - side.distance[i.max(1) - 1]);
                if i == last && side.end != End::Straight {
                    // What lies beyond the end belongs to the integral that the slopes
                    // give, where a jump up ended the path.
                    width += (1.0 / place.slope.abs()).min(thermal.max(2.0 * width));
                }
                let radius = self.twin.map_or(1.0, |_| point.at[self.mode].abs());
                let volume = point.shape(self.opening)[0].max(0.0) * radius * side.cosine(i);
                logs.push(
                    point.log_weight(saddle, beta)? + (width * volume).max(f64::MIN_POSITIVE).ln(),
                );
                of_side.push(place.action - slopes.work(place.at));
            }
            misfits.push(of_side);
        }
        Ok((misfits.into_iter())
            .map(|mut of_side| {
                of_side.resize(logs.len(), 0.0);
                held_action::change(&logs, &of_side).abs()
            })
            .sum())
    }

    /// Take every `stride`-th point of the path.
    fn integrate(
        &self,
        around: &Surroundings<'_, '_>,
        beta: f64,
        stride: usize,
    ) -> Result<Sums, SiError> {
        let omega = around.frame.omega();
        let saddle = &self.sides[0].points[0];
        let mut sums = Sums::default();
        for side in &self.sides {
            let last = side.points.len() - 1;
            let mut taken: Vec<usize> = (0..last).step_by(stride).collect();
            taken.push(last);
            taken.dedup();
            let x: Vec<f64> = taken.iter().map(|&i| side.distance[i]).collect();
            let mut logs = Vec::with_capacity(x.len());
            let mut frequency = Vec::with_capacity(x.len());
            let mut volume = Vec::with_capacity(x.len());
            let mut smallest = Vec::with_capacity(x.len());
            for &i in &taken {
                let point = &side.points[i];
                logs.push(point.log_weight(saddle, beta)?);
                frequency.push((-point.values[0]).sqrt() / omega);
                let radius = match self.twin {
                    Some(_) => point.at[self.mode].abs(),
                    None => 1.0,
                };
                let [whole, least] = point.shape(self.opening);
                volume.push(whole.max(0.0) * radius * side.cosine(i));
                smallest.push(least);
            }
            if x.len() < 2 {
                // No point on this side: the molecule is straight at once.
                if side.end == End::Straight {
                    continue;
                }
                return Err(SiError::runtime(
                    "no other mode relaxes where a soft mode of the saddle is held",
                ));
            }
            let slopes = [&logs, &frequency, &volume, &smallest].map(|y| slopes(&x, y));
            for i in 0..x.len() - 1 {
                let step = x[i + 1] - x[i];
                let at = |t: f64, y: &[f64], slopes: &[f64]| {
                    let (s, u) = (t * t * (3.0 - 2.0 * t), 1.0 - t);
                    y[i] * (1.0 - s)
                        + y[i + 1] * s
                        + step * t * u * (u * slopes[i] - t * slopes[i + 1])
                };
                for node in 0..NODES {
                    let t = (node as f64 + 0.5) / NODES as f64;
                    let weight = step / NODES as f64
                        * at(t, &volume, &slopes[2])
                        * at(t, &logs, &slopes[0]).exp();
                    sums.add(
                        weight,
                        at(t, &frequency, &slopes[1]),
                        at(t, &smallest, &slopes[3]),
                    );
                }
            }
            let (end, before) = (x.len() - 1, x.len() - 2);
            let value = volume[end] * logs[end].exp();
            let step = x[end] - x[before];
            if side.end == End::Straight {
                // The smallest moment falls in proportion to the distance.
                let fall = (smallest[before] - smallest[end]) / step;
                let left = (smallest[end] / fall).clamp(0.0, 3.0 * step);
                sums.add(0.5 * left * value, frequency[end], 0.5 * smallest[end]);
            } else {
                sums.tail += value * step.max(1.0 / (beta * around.frame.values[self.mode]).sqrt());
            }
        }
        Ok(sums)
    }
}

impl Side {
    /// End the path at its highest point where it goes on into another well, which
    /// belongs to another saddle or is the same one again.
    fn end_at_top(&mut self, beta: f64) {
        let energies = self.points.iter().map(|point| beta * point.energy);
        let (top, highest) =
            energies.enumerate().fold(
                (0, 0.0),
                |most, next| if next.1 > most.1 { next } else { most },
            );
        let last = beta * self.points[self.points.len() - 1].energy;
        if last < highest - OTHER_WELL {
            self.end_at(top);
        }
    }

    /// End the path where the weight is lowest if it grows again behind that. On a
    /// plateau far from the saddle the molecule falls apart, and its loose parts
    /// have more and more room.
    fn end_at_lowest(&mut self, beta: f64, opening: f64) {
        let mut lowest = (0, 0.0);
        for (i, point) in self.points.iter().enumerate() {
            let Ok(weight) = point.log_weight(&self.points[0], beta) else {
                return;
            };
            let weight = weight + point.shape(opening)[0].max(f64::MIN_POSITIVE).ln();
            if weight < lowest.1 {
                lowest = (i, weight);
            } else if lowest.1 < -OTHER_WELL && weight > lowest.1 + OTHER_WELL {
                self.end_at(lowest.0);
                return;
            }
        }
    }

    /// Whether the last point has next to no weight. Close to a second straight
    /// geometry the steps get shorter and shorter, and nothing is left to find there.
    fn is_spent(&self, beta: f64, opening: f64) -> bool {
        let weight = |point: &Held| {
            let ln = point.log_weight(&self.points[0], beta);
            ln.map_or(0.0, |ln| ln.exp() * point.shape(opening)[0])
        };
        let most = self.points.iter().map(weight).fold(0.0, f64::max);
        (self.points.last()).is_some_and(|last| weight(last) < SPENT * most)
    }

    fn end_at(&mut self, last: usize) {
        self.points.truncate(last + 1);
        self.distance.truncate(last + 1);
        self.end = End::Lost;
    }

    /// Cosine between the path and the direction across the plane at a point.
    fn cosine(&self, i: usize) -> f64 {
        if self.points.len() == 1 {
            return 1.0;
        }
        let tangent = self.tangent(i);
        dot(&tangent, &self.points[i].normal).abs() / norm(&tangent)
    }

    /// The tangent at a point, of the parabola through it and its two neighbours.
    fn tangent(&self, i: usize) -> Vec<f64> {
        let (a, b) = (i.saturating_sub(1), (i + 1).min(self.points.len() - 1));
        let point = &self.points[i];
        let mut tangent = vec![0.0; point.at.len()];
        let mut add = |from: usize, to: usize, share: f64| {
            let length = self.distance[to] - self.distance[from];
            for (sum, (to, from)) in tangent
                .iter_mut()
                .zip(self.points[to].at.iter().zip(&self.points[from].at))
            {
                *sum += share * (to - from) / length;
            }
        };
        if a < i && i < b {
            let (before, after) = (
                self.distance[i] - self.distance[a],
                self.distance[b] - self.distance[i],
            );
            add(a, i, after / (before + after));
            add(i, b, before / (before + after));
        } else {
            add(a, b, 1.0);
        }
        tangent
    }
}

#[derive(Default)]
struct Sums {
    nodes: Vec<[f64; 2]>,
    /// Sum of the weights times the smallest moment.
    moment: f64,
    tail: f64,
}

impl Sums {
    fn add(&mut self, weight: f64, frequency: f64, smallest: f64) {
        self.nodes.push([weight, frequency]);
        self.moment += weight * smallest;
    }
}

/// A Newton step within a plane.
struct Newton {
    step: Vec<f64>,
    /// Longest part of the step, in thermal widths.
    longest: f64,
    /// Twice the change of the energy that the step still makes.
    gain: f64,
    /// Curvatures in the plane.
    values: Vec<f64>,
}

impl Newton {
    fn new(
        inside: &[f64],
        slope: &[f64],
        plane: &[f64],
        n: usize,
        free: usize,
        beta: f64,
    ) -> Result<Self, SiError> {
        let half = crate::bend::combine(inside, n, plane, free);
        let block = crate::bend::gram(plane, free, &half, free);
        let (values, vectors) = linalg::eigh(&block, free)?;
        let force = crate::bend::gram(plane, free, slope, 1);
        let mut step = vec![0.0; n];
        let (mut longest, mut gain) = (0.0_f64, 0.0);
        for (j, value) in values.iter().enumerate() {
            let along: f64 = (0..free).map(|i| vectors[i * free + j] * force[i]).sum();
            let part = -along / value;
            longest = longest.max(part.abs() * (beta * value.abs()).sqrt());
            gain += along * part;
            for (l, step) in step.iter_mut().enumerate() {
                let across: f64 = (0..free)
                    .map(|i| plane[l * free + i] * vectors[i * free + j])
                    .sum();
                *step += part * across;
            }
        }
        if !longest.is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("relaxation at a held soft mode"),
            });
        }
        Ok(Self {
            step,
            longest,
            gain,
            values,
        })
    }
}

/// `ln` of the quantum over the classical fluctuations of the modes.
fn fluctuations(values: &[f64], beta: f64) -> Result<f64, SiError> {
    let mut sum = 0.0;
    for value in values {
        let angle = 0.5 * beta * value.abs().sqrt();
        sum += if angle < 1e-6 {
            0.0
        } else if *value > 0.0 {
            // `ln(sinh(x)/x)` without overflow.
            -(angle + (-(-2.0 * angle).exp()).ln_1p() - (2.0 * angle).ln())
        } else if angle < PI {
            (angle / angle.sin()).ln()
        } else {
            return Err(SiError::runtime(
                "a second mode is unstable where a soft mode of the saddle is held",
            ));
        };
    }
    Ok(sum)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Slopes of a cubic interpolation that adds no maximum or minimum (F. N.
/// Fritsch and J. Butland, SIAM J. Sci. Stat. Comput. 1984, 5, 300).
fn slopes(x: &[f64], y: &[f64]) -> Vec<f64> {
    let last = x.len() - 1;
    let step = |i: usize| x[i + 1] - x[i];
    let rise = |i: usize| (y[i + 1] - y[i]) / step(i);
    let at_end = |near: f64, next: f64, first: f64, second: f64| {
        let slope = ((2.0 * near + next) * first - near * second) / (near + next);
        if slope * first <= 0.0 {
            0.0
        } else if first * second <= 0.0 && slope.abs() > 3.0 * first.abs() {
            3.0 * first
        } else {
            slope
        }
    };
    (0..=last)
        .map(|i| match i {
            _ if last == 1 => rise(0),
            0 => at_end(step(0), step(1), rise(0), rise(1)),
            _ if i == last => at_end(step(i - 1), step(i - 2), rise(i - 1), rise(i - 2)),
            _ => {
                let (before, after) = (rise(i - 1), rise(i));
                if before * after <= 0.0 {
                    return 0.0;
                }
                let first = 2.0 * step(i) + step(i - 1);
                let second = step(i) + 2.0 * step(i - 1);
                (first + second) / (first / before + second / after)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A path with the given energies and `ln |det|` of the other modes.
    fn side(energies: &[f64], log_det: &[f64]) -> Side {
        let points: Vec<Held> = (energies.iter().zip(log_det))
            .map(|(&energy, &log_det)| Held {
                at: vec![0.0],
                normal: vec![1.0],
                energy,
                slope: 0.0,
                volume: 1.0,
                smallest: 1.0,
                log_det,
                values: vec![-1e-9, 1e-9],
                hessian: Vec::new(),
            })
            .collect();
        Side {
            distance: (0..points.len()).map(|i| i as f64).collect(),
            points,
            direction: vec![1.0],
            step: 1.0,
            end: End::Open,
        }
    }

    #[test]
    fn a_path_ends_before_another_well_and_before_the_molecule_falls_apart() {
        let flat = [0.0; 6];
        let ends = |energies: &[f64], log_det: &[f64]| {
            let mut side = side(energies, log_det);
            side.end_at_top(1.0);
            side.end_at_lowest(1.0, 1.0);
            (side.points.len(), side.distance.len(), side.end)
        };
        let rising = [0.0, 0.5, 2.0, 4.5, 8.0, 12.5];
        assert_eq!(ends(&rising, &flat), (6, 6, End::Open));
        let other_well = [0.0, 0.3, 0.6, 0.4, -0.2, -0.9];
        assert_eq!(ends(&other_well, &flat), (3, 3, End::Lost));
        let plateau = [0.0, 2.0, 5.0, 5.2, 5.3, 5.3];
        let looser = [0.0, 0.0, -1.0, -2.0, -4.0, -8.0];
        assert_eq!(ends(&plateau, &looser), (3, 3, End::Lost));
        // A dip of less than one unit stays.
        let shallow = [0.0, 0.4, 0.2, 0.1, 1.0, 3.0];
        assert_eq!(ends(&shallow, &flat), (6, 6, End::Open));
    }

    /// Where the molecule is straight again beyond a well, the volume goes to zero and
    /// the energy does not.
    #[test]
    fn a_path_is_spent_where_the_volume_is_gone() {
        let mut path = side(&[0.0, 1.0, 1.5], &[0.0; 3]);
        assert!(!path.is_spent(1.0, 1.0));
        path.points[2].volume = 0.03;
        assert!(path.is_spent(1.0, 1.0));
    }

    #[test]
    fn the_interpolation_keeps_a_line_and_adds_no_extremum() {
        let x = [0.0, 0.5, 2.0, 2.1, 5.0];
        let line: Vec<f64> = x.iter().map(|x| 3.0 - 2.0 * x).collect();
        assert!(slopes(&x, &line)
            .iter()
            .all(|slope| (slope + 2.0).abs() < 1e-12));
        let bent = slopes(&x, &[0.0, 1.0, 1.1, 4.0, 3.0]);
        assert!(bent[1] > 0.0 && bent[2] > 0.0 && bent[3] == 0.0);
    }

    #[test]
    fn fluctuations_of_a_stiff_and_an_unstable_mode_have_their_closed_forms() {
        let x = |value: f64| 0.5 * 2.0 * f64::abs(value).sqrt();
        let stiff = fluctuations(&[9.0], 2.0).unwrap();
        assert!((stiff - (x(9.0) / x(9.0).sinh()).ln()).abs() < 1e-12);
        let weak = fluctuations(&[-1.0], 2.0).unwrap();
        assert!((weak - (1.0 / 1.0_f64.sin()).ln()).abs() < 1e-12);
        assert!(fluctuations(&[-16.0], 2.0).is_err());
    }
}
