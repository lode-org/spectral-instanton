//! What a jump of the force does to `ln κ` of an orbit.
//!
//! Some surfaces are put together from pieces that meet with the same energy
//! and another gradient. The orbit and its action come from the forces and are
//! right on such a surface. The determinant takes Hessians, which are smooth
//! on both sides, and does not see the crease between them.
//!
//! With the jump `J` of the gradient across the crease, along its unit normal,
//! the energy has the part `J max(0, s)` on top of a smooth one, where `s` is
//! the distance from the crease. Fluctuations of the width `σ` across the
//! crease raise the mean of this part by
//!
//! `J e(s, σ)`, `e = σ φ(s/σ) − |s| Φ(−|s|/σ)`
//!
//! with the normal density `φ` and its integral `Φ`, and `ln κ` falls by the
//! integral of that over the period. The determinant would give the limit of a
//! small `σ` only, which grows without bound where the orbit turns round close
//! to the crease. The crease also counts where the orbit stays on one side of
//! it, up to a distance of about `σ`.
//!
//! Where the orbit goes far enough past the crease, the determinant takes the
//! jump as a kick. In the first order it is `J σ²/(2|v|)` for each crossing at
//! the speed `v`, as if the path went on straight at that speed. What the turn of
//! the path changes in that integral is the relative error of the kick, and that
//! times the measured change of `ln κ` by the kick is left for the bar. A kick
//! that the determinant leaves out counts in full there. Neither has what the
//! fluctuations pick up beyond a crease that the orbit does not cross: the
//! leading order in `ħ` has no such part, so it says how far the rate is from
//! the exact one and stands beside the bar. So does the integral of the part of
//! the period of a left-out kick where that is larger than the kick. No sum here
//! lets two creases cancel.
//!
//! Where the gradient falls across the crease, the second order in `J` has the
//! same sign as the first and is added. For a vibration of the frequency `ω`
//! about a point of the crease it is `(ln 2 + π − 2)/√(2π) · Jσ/ω` of the first.
//! Where the gradient grows, the second order makes the part smaller, and it is
//! left out. A kick holds all orders of the harmonic motion, so none is added
//! there. Both parts are estimates, and neither goes into the rate.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{PI, SQRT_2};

use crate::cold::kick::GRAZE;
use crate::cold::system_motion;
use crate::error::SiError;
use crate::pes::{measured_hessian, measured_hessians};
use crate::step_error::{answers, saddle_modes, variances, Orbit};
use crate::{ColdSystem, ForceKick, Pes};

/// Parts of `ln κ` below this are neither followed nor added.
const SMALLEST_PART: f64 = 3e-3;
/// Factor on the first-order part. Against exact rates of a barrier with a
/// bent path the first order was up to 24 % too small.
const MARGIN: f64 = 1.5;
/// Factor on the widths of the fluctuations in the second count of what they pick
/// up beyond a crease, see [`Path::beyond`].
const WIDER: f64 = 1.15;
/// Widths from which the second count grows no further and
/// [`Surface::harder_to_reach`] is asked. The first order was compared with
/// sampled fluctuations up to 2.3.
const COMPARED: f64 = 2.5;
/// The second count over the first order at [`COMPARED`] widths.
const WIDEST: f64 = 3.0194;
/// Parts of the way from the orbit to a crease in the integral of
/// [`Surface::harder_to_reach`]. Even, for the rule of Simpson.
const WAY: usize = 8;
/// Least share of a kick in the determinant that is left for the bar.
const SMALLEST_REST: f64 = 0.02;
/// Share of a left-out kick that the bar gets beside its change. The quadrature
/// of the periodic orbit with the jump was up to 2 % beyond the change.
const REST_LEFT_OUT: f64 = 0.05;
/// `(ln 2 + π − 2)/√(2π)`.
const SECOND_ORDER: f64 = 0.731_95;
/// Order of the difference that finds a jump among the nodes of the orbit, and
/// the size that it gives a jump of one.
const DIFFERENCE: usize = 6;
const DIFFERENCE_OF_A_JUMP: f64 = 10.0;
/// Cosines below which the series of an orbit has too few nodes for that difference.
pub(crate) const LEAST_COSINES: usize = 2 * DIFFERENCE;
/// Times that the step between two nodes is halved around a place where the
/// force may jump. Each one leaves a 64th of what a smooth force adds to the
/// difference. An orbit of 24 cosines is as good as one of many for the action,
/// but its nodes are too far apart to tell a jump from a smooth force.
const FINER: u32 = 3;
/// Places that are kept for the next halving. Only noise of the forces gives
/// more on an orbit with many nodes.
const PLACES: usize = 64;
/// Creases that are looked for along the half period. Each one that matters costs
/// a determinant, and noise of the forces must not cost many.
pub(crate) const CROSSINGS: usize = 16;
/// Displacement from a turning point, in widths of the fluctuations.
const REACH: f64 = 1.5;
/// Fewest directions in which each turning point is displaced, and what one of
/// them costs, in products. Two gradients count as one product.
const RAYS: usize = 2;
const RAY_COST: usize = 16;
/// Intervals into which each of these displacements is cut, both ways, at first
/// and at most. A smooth force needs the second number only where it changes by
/// much more than the smallest jump that matters.
const CUTS: [usize; 2] = [8, 16];
/// Halvings of the interval that has a jump in it, and those after which its
/// size has to stay.
const HALVINGS: usize = 14;
const SETTLED: usize = 3;
/// Halvings after these where the orbit crosses a crease. They cost a gradient
/// each and leave the place to a thousandth of the step between two nodes.
const SHARPER: usize = 7;
/// Halvings after these where the orbit grazes a crease. How far it goes past it
/// can be less than the error of the orbit.
const SHARPEST: usize = 30;
/// Mapped angle to either side at which the distance from the crease is taken there.
const AROUND: f64 = 0.01 * PI;
/// Points of the integral of the force around that place.
const PUSHES: usize = 12;
/// Distance from the crease, in widths, within which the orbit may graze it.
const ALMOST: f64 = 0.25;
/// Most steps to the place where the orbit grazes a crease, and how far one can go.
const TURNS: usize = 5;
const FARTHEST_TURN: f64 = 0.2 * PI;
/// Share of the error of the orbit that stands for a depth below that error.
const SHALLOWEST: f64 = 0.01;
/// Times of the half period at which a crease is followed, and how far from the
/// expected place it is looked for, in widths of the fluctuations.
const FOLLOWED: usize = 8;
const ASTRAY: f64 = 0.75;
/// Distance from the crease, in widths, beyond which it does not matter.
const FAR: f64 = 4.0;
/// Points of the half period with a Hessian.
const POINTS: std::ops::RangeInclusive<usize> = 4..=16;
/// Points of the half period where the width of the fluctuations is made.
const WIDTHS: usize = 128;
/// Points of the half period in the integral over the period.
const SAMPLES: usize = 2048;

/// Surface calls of [`ln_kappa_force_jump`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Calls {
    pub forces: u64,
    pub products: u64,
}

/// Fluctuations at the saddle in mass-weighted coordinates.
#[derive(Clone, Debug)]
struct Vibrations {
    /// Unit vector and variance of each vibration at the temperature of `beta`.
    modes: Vec<(Vec<f64>, f64)>,
    /// The same of the unstable direction. The variance is that of a free
    /// particle in the middle between two crossings.
    unstable: Vec<(Vec<f64>, f64)>,
}

impl Vibrations {
    /// `hessian` is the mass-weighted one of the saddle.
    fn new(system: &ColdSystem<'_>, beta: f64, hessian: &[f64]) -> Result<Self, SiError> {
        let (stable, unstable): (Vec<_>, Vec<_>) =
            saddle_modes(system, system_motion(system)?, hessian)?
                .into_iter()
                .partition(|(square, _)| *square > 0.0);
        let modes = (stable.into_iter())
            .map(|(square, v)| {
                let omega = square.sqrt();
                (v, 0.5 / (omega * (0.5 * beta * omega).tanh()))
            })
            .collect();
        let unstable = unstable.into_iter().map(|(_, v)| (v, beta / 8.0)).collect();
        Ok(Self { modes, unstable })
    }

    fn all(&self) -> impl Iterator<Item = &(Vec<f64>, f64)> {
        self.unstable.iter().chain(&self.modes)
    }

    /// Width of `modes` along the unit vector `normal`.
    fn width<'a>(
        modes: impl Iterator<Item = &'a (Vec<f64>, f64)>,
        masses: &[f64],
        normal: &[f64],
    ) -> f64 {
        let variance: f64 = modes
            .map(|(v, variance)| {
                let along: f64 = (v.iter().zip(normal).zip(masses))
                    .map(|((v, n), m)| v * n / m.sqrt())
                    .sum();
                variance * along * along
            })
            .sum();
        variance.sqrt()
    }
}

/// A place where the gradient jumps.
#[derive(Clone, Debug)]
struct Crease {
    /// Coordinate of the orbit closest to it.
    phi: f64,
    at: Vec<f64>,
    normal: Vec<f64>,
    jump: f64,
    /// `Jσ/ω = 2μJσ³` over `σ³`, with the mass `μ` along the normal, or zero
    /// where the gradient grows across the crease.
    order: f64,
    /// Factor on the distance of the orbit, see [`Surface::harder_to_reach`].
    further: f64,
}

impl Crease {
    /// `jump` is the change of the gradient across the crease in the direction
    /// of `along`.
    fn new(phi: f64, at: Vec<f64>, jump: &[f64], along: &[f64], masses: &[f64]) -> Self {
        let size = norm(jump);
        let falls = jump.iter().zip(along).map(|(g, a)| g * a).sum::<f64>() < 0.0;
        let normal: Vec<f64> = jump.iter().map(|g| g / size).collect();
        let lightness: f64 = normal.iter().zip(masses).map(|(n, m)| n * n / m).sum();
        Self {
            phi,
            at,
            normal,
            jump: size,
            order: if falls { 2.0 * size / lightness } else { 0.0 },
            further: 1.0,
        }
    }

    fn distance(&self, x: &[f64]) -> f64 {
        (x.iter().zip(&self.at).zip(&self.normal))
            .map(|((x, at), n)| (x - at) * n)
            .sum()
    }

    /// Take what the crease adds behind it off the `gradient` at `x`.
    fn take_off(&self, x: &[f64], gradient: &mut [f64]) {
        if self.distance(x) > 0.0 {
            // The order is that of a gradient which falls along the normal.
            let step = if self.order > 0.0 {
                self.jump
            } else {
                -self.jump
            };
            (gradient.iter_mut().zip(&self.normal)).for_each(|(g, n)| *g += step * n);
        }
    }

    /// Whether `other` is a find of the same crease: the normals agree, and each
    /// lies in the plane of the other within `width`.
    fn is_one_with(&self, other: &Self, width: f64) -> bool {
        let cosine: f64 = (self.normal.iter().zip(&other.normal))
            .map(|(a, b)| a * b)
            .sum();
        let apart = (self.distance(&other.at).abs()).max(other.distance(&self.at).abs());
        cosine.abs() > 0.9 && apart < width
    }
}

/// A place where the orbit goes across a crease.
///
/// With the time `τ₀` of the place, the Hessian along the orbit has the part
/// `jump jumpᵀ / (jump · velocity) δ(τ − τ₀)` there, which no Hessian on
/// either side shows. The way back of the orbit crosses the same place once more.
#[derive(Clone, Debug)]
pub(crate) struct Crossing {
    /// Mapped coordinate of the orbit.
    pub phi: f64,
    pub at: Vec<f64>,
    /// The gradient behind the crease less that before it, for a growing `phi`.
    pub jump: Vec<f64>,
    /// Derivative of the orbit by the imaginary time, for a growing `phi`.
    pub velocity: Vec<f64>,
}

/// Where the force jumps along the half period, about the largest jump first, and the
/// calls that it took to find out.
///
/// A smooth orbit whose sixth difference is small costs only a gradient at each
/// turning point. `small` says of a coordinate and a jump of the gradient there
/// whether it is too small to matter. It also sees estimates of a jump, and most
/// of them are of a smooth force. Jumps below `least` are left out as soon as gradients show them:
/// the series of an orbit, which costs no call, can smear a larger one.
pub(crate) fn crossings<P: Pes>(
    pes: &mut P,
    orbit: &Orbit,
    beta: f64,
    masses: &[f64],
    small: impl Fn(f64, &[f64]) -> bool,
    least: f64,
) -> (Result<Vec<Crossing>, SiError>, Calls) {
    let mut surface = Surface::new(pes);
    surface.least = least;
    let found = surface.crossings(orbit, beta, masses, small);
    (found, surface.calls)
}

/// The find of `sheet` whose coordinate is closest to `phi`.
fn nearest(sheet: &[Crease], phi: f64) -> usize {
    (sheet.iter().enumerate())
        .min_by(|(_, a), (_, b)| (a.phi - phi).abs().total_cmp(&(b.phi - phi).abs()))
        .map_or(0, |(at, _)| at)
}

/// `e(s, σ)` of the module text.
fn excess(s: f64, width: f64) -> f64 {
    let s = s.abs();
    if !(width > 0.0) {
        return 0.0;
    }
    let q = s / width;
    let density = (-0.5 * q * q).exp() / (2.0 * PI).sqrt();
    (width * density - 0.5 * s * libm::erfc(q / SQRT_2)).max(0.0)
}

/// Width `σ` of the fluctuations of an orbit across each crease of `normals`,
/// at the mapped coordinates `phis`: a row for each unit normal.
///
/// `hessians` are the mass-weighted ones at the middles of equal parts of the
/// mapped half period and `saddle` is that of the saddle. No surface is called.
///
/// The fluctuation along the velocity is held once in each half of the period,
/// see [`variances`]. The width across a crease that lies across the path is
/// therefore that of one crossing with its time fixed. It says how far the
/// fluctuations reach, and is not the Green's function of the determinant,
/// which also has the change of the distance between the two.
///
/// No width is below that of the vibrations of the saddle: a Hessian that is a
/// difference of forces across the crease shows a false curvature, which would
/// make the fluctuations narrow. Where the fluctuations keep an unstable mode,
/// as beside a bend that is too soft for the orbit, the least width also has
/// the unstable direction of the saddle.
pub(crate) fn widths_across(
    system: &ColdSystem<'_>,
    beta: f64,
    orbit: &Orbit,
    hessians: &[Vec<f64>],
    saddle: &[f64],
    normals: &[&[f64]],
    phis: &[f64],
) -> Result<Vec<Vec<f64>>, SiError> {
    let masses = system.masses;
    let vibrations = Vibrations::new(system, beta, saddle)?;
    let star = Path::new(orbit, beta)?.fastest(orbit, masses)?;
    let weighted: Vec<Vec<f64>> = (normals.iter())
        .map(|normal| {
            normal
                .iter()
                .zip(masses)
                .map(|(n, m)| n / m.sqrt())
                .collect()
        })
        .collect();
    let places: Vec<f64> = (phis.iter())
        .map(|phi| orbit.map.inverse(*phi).map(|at| at.theta))
        .collect::<Result<_, _>>()?;
    let mut spread = variances(system, beta, orbit, hessians, star, &weighted, &places)?;
    for (row, normal) in spread.variances.iter_mut().zip(normals) {
        let least = if spread.unstable {
            Vibrations::width(vibrations.all(), masses, normal)
        } else {
            Vibrations::width(vibrations.modes.iter(), masses, normal)
        };
        (row.iter_mut()).for_each(|width| *width = width.sqrt().max(least));
    }
    Ok(spread.variances)
}

/// The orbit at [`SAMPLES`] points of its half period.
struct Path {
    phi: Vec<f64>,
    x: Vec<f64>,
    /// Imaginary time of the whole period that each point stands for.
    time: Vec<f64>,
}

impl Path {
    fn new(orbit: &Orbit, beta: f64) -> Result<Self, SiError> {
        let step = PI / SAMPLES as f64;
        let edges: Vec<f64> = (0..=SAMPLES)
            .map(|i| {
                let phi = (step * i as f64).min(PI);
                orbit.map.inverse(phi).map(|at| at.theta)
            })
            .collect::<Result<_, _>>()?;
        let phi: Vec<f64> = (0..SAMPLES).map(|i| step * (i as f64 + 0.5)).collect();
        Ok(Self {
            x: phi.iter().flat_map(|phi| orbit.at_mapped(*phi)).collect(),
            time: (edges.windows(2))
                .map(|edge| beta / PI * (edge[1] - edge[0]).abs())
                .collect(),
            phi,
        })
    }

    /// Mean angle of the kinetic energy.
    fn fastest(&self, orbit: &Orbit, masses: &[f64]) -> Result<f64, SiError> {
        let (mut sum, mut moment) = (0.0, 0.0);
        for (phi, time) in self.phi.iter().zip(&self.time) {
            let at = orbit.map.inverse(*phi)?;
            let slope = orbit.derivative_mapped(*phi, 1);
            let square: f64 = slope.iter().zip(masses).map(|(s, m)| m * s * s).sum();
            let energy = time * square / (at.g * at.g);
            sum += energy;
            moment += energy * at.theta;
        }
        if sum > 0.0 {
            Ok(moment / sum)
        } else {
            Err(SiError::runtime("the orbit does not move"))
        }
    }

    /// `|δ ln κ|` of one crease. Each part of the period takes the jump of the
    /// closest find of `sheet`. `width(find, phi)` is that of the fluctuations
    /// across it, where `find` counts through the sheet.
    fn part(&self, sheet: &[Crease], width: impl Fn(usize, f64) -> f64) -> f64 {
        let d = self.x.len() / self.phi.len();
        let mut sum = 0.0;
        for ((phi, x), time) in (self.phi.iter().zip(self.x.chunks_exact(d))).zip(&self.time) {
            let at = nearest(sheet, *phi);
            if let Some(near) = sheet.get(at) {
                let width = width(at, *phi);
                let second = SECOND_ORDER * near.order * width.powi(3);
                sum += time
                    * near.jump
                    * excess(near.further * near.distance(x), width)
                    * (1.0 + second);
            }
        }
        sum
    }

    /// [`Self::part`] with its margin, for what the fluctuations pick up beyond a
    /// crease that the orbit stays away from: the larger of [`MARGIN`] times the
    /// part and the part of fluctuations that are [`WIDER`]. At a distance of a
    /// few widths only the tail of the normal density reaches the crease. A small
    /// error of the width, or a mode that is softer than its curvature at the
    /// orbit, changes the part there by more than the margin. The second count
    /// stops at [`WIDEST`] times the part.
    fn beyond(&self, sheet: &[Crease], width: impl Fn(usize, f64) -> f64) -> f64 {
        let wider = self.part(sheet, |find, phi| WIDER * width(find, phi));
        let part = self.part(sheet, width);
        wider.clamp(MARGIN * part, WIDEST * part)
    }

    /// The path with the time between the coordinates `from` and `to` only.
    fn between(&self, from: f64, to: f64) -> Self {
        let step = PI / self.phi.len() as f64;
        let share = |phi: f64| {
            let (low, high) = (phi - 0.5 * step, phi + 0.5 * step);
            ((high.min(to) - low.max(from)) / step).clamp(0.0, 1.0)
        };
        Self {
            phi: self.phi.clone(),
            x: self.x.clone(),
            time: (self.phi.iter().zip(&self.time))
                .map(|(phi, time)| share(*phi) * time)
                .collect(),
        }
    }

    /// Relative error of the first order of a kick at `phi`, for the part of the
    /// path between there and `to`. It is that of a fluctuation which keeps its
    /// `width`. The kick takes the path straight, at the speed `speed` across the
    /// `crease`.
    fn bent(&self, crease: &Crease, speed: f64, phi: f64, to: f64, width: f64) -> f64 {
        let part = self.between(phi.min(to), phi.max(to));
        let flat = Crease {
            order: 0.0,
            ..crease.clone()
        };
        let straight = 0.5 * crease.jump * width * width / speed;
        (part.part(&[flat], |_, _| width) / straight - 1.0).abs()
    }

    /// The point of the orbit that comes closest to `sheet` in widths, with the
    /// find there and the number of widths.
    fn closest(
        &self,
        sheet: &[Crease],
        width: impl Fn(usize, f64) -> f64,
    ) -> Option<(&[f64], usize, f64)> {
        let d = self.x.len() / self.phi.len();
        (self.phi.iter().zip(self.x.chunks_exact(d)))
            .map(|(phi, x)| {
                let at = nearest(sheet, *phi);
                (x, at, sheet[at].distance(x).abs() / width(at, *phi))
            })
            .min_by(|a, b| a.2.total_cmp(&b.2))
    }

    /// Coordinates that cut the half period into `parts` equal times, each in
    /// the middle of its part.
    fn even_times(&self, parts: usize) -> Vec<f64> {
        let part = self.time.iter().sum::<f64>() / parts as f64;
        let mut passed = 0.0;
        let mut times = Vec::with_capacity(parts);
        for (phi, time) in self.phi.iter().zip(&self.time) {
            passed += time;
            if times.len() < parts && passed >= part * (times.len() as f64 + 0.5) {
                times.push(*phi);
            }
        }
        times
    }
}

/// Counts what it asks of the surface.
pub(crate) struct Surface<'a, P: Pes> {
    pes: &'a mut P,
    pub calls: Calls,
    /// Whether the orbit has more than [`CROSSINGS`].
    crossings_left: bool,
    /// Size below which a jump of the gradients is left out.
    least: f64,
}

impl<'a, P: Pes> Surface<'a, P> {
    pub(crate) fn new(pes: &'a mut P) -> Self {
        Self {
            pes,
            calls: Calls::default(),
            crossings_left: false,
            least: 0.0,
        }
    }

    fn gradient(&mut self, x: &[f64]) -> Result<Vec<f64>, SiError> {
        self.calls.forces += 1;
        match self.pes.try_evaluate(x, 1, x.len(), 1)?.gradient {
            Some(gradient) if gradient.iter().all(|g| g.is_finite()) => Ok(gradient),
            _ => Err(SiError::runtime(
                "the surface returned no finite gradient beside the orbit",
            )),
        }
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        self.calls.products += 1;
        self.pes.product(x, v)
    }

    /// How many times further away a crease is for the fluctuations than its
    /// `widths` say. At least one.
    ///
    /// The normal density has the exponent `widths²/2`, from the curvatures
    /// along the orbit. On the surface a fluctuation needs an action to reach
    /// the crease from the point `x` of the orbit. In a short period it stays
    /// there, which takes `βU`, and in a long one it goes there and back, which
    /// takes `2∫√(2U) ds`. The linear part of the energy keeps the orbit on its
    /// path and is no part of `U`. The easiest of the directions in `ways` counts.
    /// The exponent is at least half of that action, because a bent way can be
    /// easier still. On a harmonic surface half of it is less than the exponent
    /// unless the frequencies on the way differ by more than a factor of 6.
    fn harder_to_reach(
        &mut self,
        crease: &Crease,
        x: &[f64],
        widths: f64,
        beta: f64,
        masses: &[f64],
        ways: &[Vec<f64>],
    ) -> Result<f64, SiError> {
        let d = x.len();
        let gradient = self.gradient(x)?;
        let mut least = f64::INFINITY;
        for way in ways {
            let across: f64 = way.iter().zip(&crease.normal).map(|(w, n)| w * n).sum();
            let step: Vec<f64> = (way.iter())
                .map(|w| -crease.distance(x) / across * w)
                .collect();
            let points: Vec<f64> = (0..=WAY)
                .flat_map(|i| {
                    let part = i as f64 / WAY as f64;
                    x.iter().zip(&step).map(move |(x, s)| x + part * s)
                })
                .collect();
            self.calls.forces += WAY as u64 + 1;
            let energy = self.pes.try_evaluate(&points, WAY + 1, d, 0)?.energy;
            let slope: f64 = gradient.iter().zip(&step).map(|(g, s)| g * s).sum();
            let rise = |i: usize| (energy[i] - energy[0] - i as f64 / WAY as f64 * slope).max(0.0);
            let length = (step.iter().zip(masses).map(|(s, m)| m * s * s))
                .sum::<f64>()
                .sqrt();
            let mean: f64 = (0..=WAY)
                .map(|i| {
                    let weight = match i {
                        0 | WAY => 1.0,
                        _ if i % 2 == 1 => 4.0,
                        _ => 2.0,
                    };
                    weight / (3 * WAY) as f64 * (2.0 * rise(i)).sqrt()
                })
                .sum();
            least = least.min((2.0 * length * mean).min(beta * rise(WAY)));
        }
        Ok((least.sqrt() / widths).max(1.0))
    }

    /// Mass-weighted Hessians at the middles of `points` equal parts of the
    /// mapped half period, for [`widths_across`].
    pub(crate) fn hessians_along(
        &mut self,
        orbit: &Orbit,
        masses: &[f64],
        points: usize,
    ) -> Result<Vec<Vec<f64>>, SiError> {
        let places: Vec<Vec<f64>> = (0..points)
            .map(|i| orbit.at_mapped(PI * (i as f64 + 0.5) / points as f64))
            .collect();
        let (mut hessians, products) = measured_hessians(self.pes, &places)?;
        self.calls.products += products;
        for hessian in &mut hessians {
            weigh(hessian, masses);
        }
        Ok(hessians)
    }

    /// Mass-weighted Hessian.
    pub(crate) fn hessian(&mut self, x: &[f64], masses: &[f64]) -> Result<Vec<f64>, SiError> {
        let (mut hessian, products) = measured_hessian(self.pes, x)?;
        self.calls.products += products;
        weigh(&mut hessian, masses);
        Ok(hessian)
    }

    /// Where the force may jump along the orbit, the largest jump first. The jumps
    /// in `known` are taken off, or they would hide one that lies close to them.
    /// `gradients` keeps what was asked for from one search to the next.
    ///
    /// The second derivative of the orbit is the force. Its sixth difference over
    /// the nodes shows a jump at full size and takes most of the smooth part
    /// away. Where the rest is not `small`, the gradient on a finer and finer grid
    /// takes the smooth part away as well.
    fn suspects(
        &mut self,
        orbit: &Orbit,
        beta: f64,
        masses: &[f64],
        small: impl Fn(f64, &[f64]) -> bool,
        known: &[Crossing],
        gradients: &mut BTreeMap<i64, Vec<f64>>,
    ) -> Result<Vec<Suspect>, SiError> {
        let (d, n) = (masses.len(), orbit.k_count);
        if n < LEAST_COSINES {
            return Ok(Vec::new());
        }
        // Places count the steps of the finest grid from the first turning point,
        // and the orbit is even about both.
        let widest = 2_i64 << FINER;
        let last = n as i64 * widest;
        let phi = |place: i64| (PI * place as f64 / last as f64).min(PI);
        let mirrored = |place: i64| last - (last - place.abs()).abs();
        let force = forces_at_nodes(orbit, beta, masses)?;
        let mut found: Vec<(i64, Vec<f64>)> = (0..n)
            .map(|j| {
                let node = |i: usize| {
                    let at = (j as i64 + i as i64 - (DIFFERENCE / 2) as i64) * widest + widest / 2;
                    let at = (mirrored(at) / widest) as usize;
                    &force[at * d..(at + 1) * d]
                };
                (j as i64 * widest + widest / 2, jump_in(node))
            })
            .collect();
        // The basis of the orbit ends at its nodes and smears a jump over them.
        found.retain(|(at, jump)| {
            let whole: Vec<f64> = jump.iter().map(|g| 2.0 * g).collect();
            !small(phi(*at), &whole)
        });
        // A jump shows in all windows around it, and most in the one that has it
        // in the middle.
        let peaks = |found: &mut Vec<(i64, Vec<f64>)>, step: i64| {
            found.sort_by(|a, b| norm(&b.1).total_cmp(&norm(&a.1)));
            let mut kept: Vec<(i64, Vec<f64>)> = Vec::new();
            for (at, jump) in found.drain(..) {
                let apart =
                    |other: &(i64, _)| (other.0 - at).abs() > (DIFFERENCE / 2) as i64 * step;
                if kept.len() < PLACES && kept.iter().all(apart) {
                    kept.push((at, jump));
                }
            }
            *found = kept;
        };
        // The series of an orbit whose force jumps swings around it at all nodes,
        // and only the gradients there tell the jump from that. They come first,
        // because a finer grid around every node would cost several times as many.
        for finer in 0..=FINER {
            let step = widest >> finer;
            let beside = match finer {
                0 => 0,
                1 => 4,
                _ => 2,
            };
            let places: BTreeSet<i64> = (found.iter())
                .flat_map(|(at, _)| (-beside..=beside).map(move |i| at + i * step))
                .filter(|place| (0..=last).contains(place))
                .collect();
            found.clear();
            for at in places {
                let window: Vec<i64> = (0..=DIFFERENCE as i64)
                    .map(|i| mirrored(at + (i - (DIFFERENCE / 2) as i64) * step))
                    .collect();
                for place in &window {
                    if !gradients.contains_key(place) {
                        let gradient = self.gradient(&orbit.at_mapped(phi(*place)))?;
                        gradients.insert(*place, gradient);
                    }
                }
                let window: Vec<Vec<f64>> = (window.iter())
                    .map(|place| without(known, phi(*place), gradients[place].clone()))
                    .collect();
                let jump = jump_in(|i| &window[i]);
                if norm(&jump) >= self.least && !small(phi(at), &jump) {
                    found.push((at, jump));
                }
            }
            peaks(&mut found, step);
            if finer == 0 {
                found.extend(self.unseen_turns(orbit, beta, masses, &small, gradients)?);
            }
        }
        let step = PI / last as f64 * (widest >> FINER) as f64;
        let mut kept: Vec<Suspect> = Vec::new();
        for (at, jump) in found {
            let at = phi(at);
            let apart = |other: &Suspect| (other.0 - at).abs() > (DIFFERENCE as f64 + 0.5) * step;
            if kept.len() < 2 * CROSSINGS && kept.iter().all(apart) {
                kept.push((at, 1.5 * step, jump));
            }
        }
        Ok(kept)
    }

    /// The turning points where the orbit does not feel the force that is there,
    /// with the difference of the two.
    ///
    /// An orbit that turns round just behind a crease can have its first node
    /// before it. Then no node has the force behind the crease, and the series of
    /// the orbit is as smooth as if there were none.
    fn unseen_turns(
        &mut self,
        orbit: &Orbit,
        beta: f64,
        masses: &[f64],
        small: impl Fn(f64, &[f64]) -> bool,
        gradients: &mut BTreeMap<i64, Vec<f64>>,
    ) -> Result<Vec<(i64, Vec<f64>)>, SiError> {
        let last = orbit.k_count as i64 * (2_i64 << FINER);
        let mut unseen = Vec::new();
        for (place, phi) in [(0, 0.0), (last, PI)] {
            if !gradients.contains_key(&place) {
                gradients.insert(place, self.gradient(&orbit.at_mapped(phi))?);
            }
            // The path has no velocity here, so this is the whole force on it.
            let rate = 2.0 * PI / (beta * orbit.map.inverse(phi)?.g);
            let missed: Vec<f64> = (orbit.derivative_mapped(phi, 2).iter().zip(masses))
                .zip(&gradients[&place])
                .map(|((curvature, mass), gradient)| gradient - mass * curvature * rate * rate)
                .collect();
            if norm(&missed) >= self.least && !small(phi, &missed) {
                unseen.push((place, missed));
            }
        }
        Ok(unseen)
    }

    /// The work of [`crossings`].
    fn crossings(
        &mut self,
        orbit: &Orbit,
        beta: f64,
        masses: &[f64],
        small: impl Fn(f64, &[f64]) -> bool,
    ) -> Result<Vec<Crossing>, SiError> {
        let mut found: Vec<Crossing> = Vec::new();
        let mut gradients = BTreeMap::new();
        loop {
            let before = found.len();
            for (phi, half, estimate) in
                self.suspects(orbit, beta, masses, &small, &found, &mut gradients)?
            {
                if small(phi, &estimate) {
                    continue;
                }
                if found.len() == CROSSINGS {
                    self.crossings_left = true;
                    return Ok(found);
                }
                let ends = [(phi - half).max(0.0), (phi + half).min(PI)];
                let curve = |phi: f64| (orbit.at_mapped(phi), orbit.derivative_mapped(phi, 1));
                let least = self.least;
                let mut known = Vec::with_capacity(2);
                for end in ends {
                    known.push((end, without(&found, end, self.gradient(&curve(end).0)?)));
                }
                let jump = self.jump_between(
                    curve,
                    known,
                    |phi, gradient| without(&found, phi, gradient),
                    |jump| norm(jump) < least || small(phi, jump),
                    SHARPER,
                )?;
                if let Some((phi, jump)) = jump {
                    let (at, slope) = curve(phi);
                    let rate = 2.0 * PI / (beta * orbit.map.inverse(phi)?.g);
                    found.push(Crossing {
                        phi,
                        at,
                        jump,
                        velocity: slope.iter().map(|s| rate * s).collect(),
                    });
                }
            }
            if found.len() == before {
                break;
            }
        }
        Ok(found)
    }

    /// The jump of the gradient on `line` between -1 and 1, where `centre` is the
    /// gradient at 0.
    ///
    /// The force can change along the line by a hundred times the jump. Its
    /// smooth part goes out of the sixth difference, and the jump stays. The
    /// jumps of the creases in `found` are taken off, or a larger one would hide
    /// the others on the line.
    fn jump_on(
        &mut self,
        line: impl Fn(f64) -> (Vec<f64>, Vec<f64>),
        centre: Vec<f64>,
        small: impl Fn(&[f64]) -> bool,
        found: &[Crease],
    ) -> Result<Option<(f64, Vec<f64>)>, SiError> {
        let mut known = vec![(0.0, centre)];
        for cuts in CUTS {
            let mut finer = Vec::with_capacity(cuts + 1);
            for i in 0..=cuts {
                let t = 2.0 * i as f64 / cuts as f64 - 1.0;
                let gradient = match known.iter().position(|(at, _)| *at == t) {
                    Some(at) => known.swap_remove(at).1,
                    None => self.gradient(&line(t).0)?,
                };
                finer.push((t, gradient));
            }
            known = finer;
            let mut others = known.clone();
            for (t, gradient) in &mut others {
                let x = line(*t).0;
                found
                    .iter()
                    .for_each(|crease| crease.take_off(&x, gradient));
            }
            let suspect = (others.windows(DIFFERENCE + 1).enumerate())
                .map(|(at, window)| (at, jump_in(|i| &window[i].1)))
                .max_by(|a, b| norm(&a.1).total_cmp(&norm(&b.1)));
            let Some((at, estimate)) = suspect else {
                return Ok(None);
            };
            if small(&estimate) {
                return Ok(None);
            }
            if cuts < CUTS[CUTS.len() - 1] {
                continue;
            }
            // The difference is largest with the jump in one of its two middle
            // intervals. Only at the ends of the line the jump can lie in
            // another one.
            let window = &others[at..=at + DIFFERENCE];
            let half = DIFFERENCE / 2;
            let mut places = vec![half - 1, half];
            if at == 0 {
                places.extend(0..half - 1);
            }
            if at + DIFFERENCE == cuts {
                places.extend(half + 1..DIFFERENCE);
            }
            for place in places {
                let ends = known[at + place..=at + place + 1].to_vec();
                let [low, high] = [0, 1].map(|end: usize| line(ends[end].0).0);
                if (found.iter()).any(|crease| crease.distance(&low) * crease.distance(&high) < 0.0)
                {
                    return Ok(None);
                }
                let smooth = beside_a_jump(window, &estimate, place);
                let change = |a: f64, b: f64| {
                    let (a, b) = (smooth(a), smooth(b));
                    b.iter().zip(&a).map(|(b, a)| b - a).collect()
                };
                if let Some(jump) = self.jump(|t| line(t).0, ends, |_, g| g, change, &small, 0)? {
                    return Ok(Some(jump));
                }
            }
        }
        Ok(None)
    }

    /// [`Surface::jump`] between the two places of `known`. The slopes there
    /// predict the change of a smooth gradient.
    fn jump_between(
        &mut self,
        curve: impl Fn(f64) -> (Vec<f64>, Vec<f64>),
        known: Vec<(f64, Vec<f64>)>,
        rest: impl Fn(f64, Vec<f64>) -> Vec<f64>,
        small: impl Fn(&[f64]) -> bool,
        sharper: usize,
    ) -> Result<Option<(f64, Vec<f64>)>, SiError> {
        let [low, high] = [known[0].0, known[1].0];
        let mut slopes = Vec::with_capacity(2);
        for end in [low, high] {
            let (x, tangent) = curve(end);
            slopes.push(self.product(&x, &tangent)?);
        }
        let change = |a: f64, b: f64| -> Vec<f64> {
            let middle = (0.5 * (a + b) - low) / (high - low);
            (slopes[0].iter().zip(&slopes[1]))
                .map(|(first, last)| (b - a) * (first + middle * (last - first)))
                .collect()
        };
        self.jump(|t| curve(t).0, known, rest, change, small, sharper)
    }

    /// The jump of the gradient on `curve` between the first and the last of
    /// `known`, or nothing when the gradient is continuous there or `small` says
    /// that the jump is. `known` has gradients on the curve in the order of its
    /// parameter.
    ///
    /// `off` takes the jumps that are known already off a gradient. The change of
    /// the gradient that `smooth` predicts is taken off as well. Halving
    /// the interval halves the rest of a smooth force, or of one whose slope
    /// jumps, and leaves a jump as it is. `sharper` more halvings follow once
    /// the jump is known.
    fn jump(
        &mut self,
        curve: impl Fn(f64) -> Vec<f64>,
        mut known: Vec<(f64, Vec<f64>)>,
        off: impl Fn(f64, Vec<f64>) -> Vec<f64>,
        smooth: impl Fn(f64, f64) -> Vec<f64>,
        small: impl Fn(&[f64]) -> bool,
        sharper: usize,
    ) -> Result<Option<(f64, Vec<f64>)>, SiError> {
        let (Some(first), Some(last)) = (known.first(), known.last()) else {
            return Ok(None);
        };
        let ends = [first.0, last.0];
        let rest = |a: &(f64, Vec<f64>), b: &(f64, Vec<f64>)| -> Vec<f64> {
            (b.1.iter().zip(&a.1).zip(smooth(a.0, b.0)))
                .map(|((b, a), change)| b - a - change)
                .collect()
        };
        let mut before: Option<Vec<f64>> = None;
        let mut settled = 0;
        for _ in 0..HALVINGS {
            let Some((at, found)) = (known.windows(2).map(|pair| rest(&pair[0], &pair[1])))
                .enumerate()
                .max_by(|a, b| norm(&a.1).total_cmp(&norm(&b.1)))
            else {
                return Ok(None);
            };
            if small(&found) {
                return Ok(None);
            }
            // The smooth part halves with the interval. Without it, only the jump
            // is left.
            if let Some(before) = &before {
                let jump: Vec<f64> = found.iter().zip(before).map(|(a, b)| 2.0 * a - b).collect();
                if norm(&found) < 0.75 * norm(before) && small(&jump) {
                    return Ok(None);
                }
            }
            let stays = before.as_ref().is_some_and(|before| {
                let change: Vec<f64> = found.iter().zip(before).map(|(a, b)| a - b).collect();
                norm(&change) < 0.1 * norm(&found)
            });
            settled = if stays { settled + 1 } else { 0 };
            let (low, high) = (known[at].0, known[at + 1].0);
            let middle = 0.5 * (low + high);
            if settled == SETTLED {
                // Noise of one gradient would also stay. Two new ones beside
                // the interval do not have it.
                let low = (low - (high - middle)).max(ends[0]);
                let high = (high + (middle - known[at].0)).min(ends[1]);
                let below = (low, off(low, self.gradient(&curve(low))?));
                let above = (high, off(high, self.gradient(&curve(high))?));
                let change: Vec<f64> = (rest(&below, &above).iter().zip(&found))
                    .map(|(a, b)| a - b)
                    .collect();
                if norm(&change) > 0.2 * norm(&found) {
                    return Ok(None);
                }
                let mut ends = [known[at].clone(), known[at + 1].clone()];
                for _ in 0..sharper {
                    let middle = 0.5 * (ends[0].0 + ends[1].0);
                    let new = (middle, off(middle, self.gradient(&curve(middle))?));
                    let behind = norm(&rest(&new, &ends[1])) > norm(&rest(&ends[0], &new));
                    ends[usize::from(!behind)] = new;
                }
                let middle = 0.5 * (ends[0].0 + ends[1].0);
                return Ok(Some((middle, rest(&ends[0], &ends[1]))));
            }
            let gradient = off(middle, self.gradient(&curve(middle))?);
            known = vec![known[at].clone(), (middle, gradient), known[at + 1].clone()];
            before = Some(found);
        }
        Ok(None)
    }
}

/// What following a crease needs beside the surface.
struct Follow<'a> {
    orbit: &'a Orbit,
    path: &'a Path,
    masses: &'a [f64],
    vibrations: &'a Vibrations,
}

impl Follow<'_> {
    fn width(&self, normal: &[f64]) -> f64 {
        Vibrations::width(self.vibrations.all(), self.masses, normal)
    }

    /// The most likely displacement of the vibrations that goes along `normal`.
    fn spread(&self, normal: &[f64]) -> Vec<f64> {
        let mut mean = vec![0.0; normal.len()];
        for (v, variance) in self.vibrations.all() {
            let along: f64 = (v.iter().zip(normal).zip(self.masses))
                .map(|((v, n), m)| v * n / m.sqrt())
                .sum();
            for ((x, v), m) in mean.iter_mut().zip(v).zip(self.masses) {
                *x += variance * along * v / m.sqrt();
            }
        }
        mean
    }

    /// `find` and the crease that it belongs to, at the times of the half period
    /// where it matters.
    ///
    /// The jump changes along a crease. Each place gets the mean of three: at
    /// the point of the crease that is closest to the orbit and at two that the
    /// vibrations reach from there. A place where no jump is found does not
    /// count: the crease may have left the reach of the search.
    fn along<P: Pes>(
        &self,
        surface: &mut Surface<'_, P>,
        find: Crease,
    ) -> Result<Vec<Crease>, SiError> {
        let times = self.path.even_times(FOLLOWED);
        let first = (0..times.len())
            .min_by(|a, b| {
                (times[*a] - find.phi)
                    .abs()
                    .total_cmp(&(times[*b] - find.phi).abs())
            })
            .unwrap_or(0);
        let mut kept = Vec::with_capacity(times.len());
        let ways: [Vec<usize>; 2] = [(first..times.len()).collect(), (0..first).rev().collect()];
        let mut start = find.clone();
        for way in ways {
            let mut last = start.clone();
            for at in way {
                let phi = times[at];
                let x = self.orbit.at_mapped(phi);
                if last.distance(&x).abs() > FAR * self.width(&last.normal) {
                    break;
                }
                let Some((foot, jump)) = self.across(surface, &last, &x, 0)? else {
                    continue;
                };
                last = Crease::new(phi, foot, &jump, &last.normal, self.masses);
                if at == first {
                    start = last.clone();
                }
                let mut jumps = vec![last.jump];
                for sign in [1.0, -1.0] {
                    let x = self.shaken(&last, sign);
                    if let Some((_, jump)) = self.across(surface, &last, &x, 0)? {
                        jumps.push(norm(&jump));
                    }
                }
                let mean = jumps.iter().sum::<f64>() / jumps.len() as f64;
                kept.push(Crease {
                    jump: mean,
                    order: last.order * mean / last.jump,
                    ..last.clone()
                });
            }
        }
        // Where the closest point of the crease has no jump that was followed,
        // the find stands for the whole crease.
        if kept.is_empty() {
            kept.push(find);
        }
        Ok(kept)
    }

    /// Where the orbit may only graze the crease of `sheet`: between its turning
    /// points it comes closest to it, or goes furthest past it, and it is behind it
    /// for less than [`GRAZE`] of the half period or may touch it. `kicks` are the
    /// crossings that the determinant found.
    fn grazes<P: Pes>(
        &self,
        surface: &mut Surface<'_, P>,
        sheet: &[Crease],
        kicks: &[ForceKick],
        beta: f64,
    ) -> Result<Vec<Graze>, SiError> {
        let d = self.masses.len();
        let nearby = |(phi, x): (&f64, &[f64])| {
            let near = &sheet[nearest(sheet, *phi)];
            near.distance(x).abs() < ALMOST * self.width(&near.normal)
        };
        if !(self.path.phi.iter().zip(self.path.x.chunks_exact(d))).any(nearby) {
            return Ok(Vec::new());
        }
        // A normal that is a little off moves the place by much where the orbit runs
        // along the crease.
        let mut finds = Vec::with_capacity(sheet.len());
        for find in sheet {
            let x = self.orbit.at_mapped(find.phi);
            if let Some((foot, jump)) = self.across(surface, find, &x, 2 * SHARPER)? {
                finds.push(Crease::new(
                    find.phi,
                    foot,
                    &jump,
                    &find.normal,
                    self.masses,
                ));
            }
        }
        finds.sort_by(|a, b| a.phi.total_cmp(&b.phi));
        // A crease can bend, so its distance has a step where the closest find
        // changes. Each find is taken as far as the next ones.
        let mut turns: Vec<(f64, &Crease, f64)> = Vec::new();
        for (at, find) in finds.iter().enumerate() {
            let from = at.checked_sub(1).map_or(0.0, |last| finds[last].phi);
            let to = finds.get(at + 1).map_or(PI, |next| next.phi);
            let far: Vec<(f64, f64)> = (self.path.phi.iter().zip(self.path.x.chunks_exact(d)))
                .filter(|(phi, _)| (from..=to).contains(*phi))
                .map(|(phi, x)| (*phi, find.distance(x)))
                .collect();
            for three in far.windows(3) {
                let [last, here, next] = [three[0].1, three[1].1, three[2].1];
                let side = if here > last && here >= next {
                    1.0
                } else if here < last && here <= next {
                    -1.0
                } else {
                    continue;
                };
                turns.push((three[1].0, find, side));
            }
        }
        turns.sort_by(|a, b| (a.0 - a.1.phi).abs().total_cmp(&(b.0 - b.1.phi).abs()));
        let mut found: Vec<Graze> = Vec::new();
        let mut asked: Vec<f64> = Vec::new();
        for (phi, near, side) in turns {
            if asked.iter().any(|other| (other - phi).abs() < 2.0 * AROUND) {
                continue;
            }
            // What a pair may take of the half period, and how far the orbit gets in it.
            let pair = GRAZE * 0.5 * beta;
            let rate = 2.0 * PI / (beta * self.orbit.map.inverse(phi)?.g);
            let bend = dot(&near.normal, &self.orbit.derivative_mapped(phi, 2)) * rate * rate;
            let deepest = bend.abs() * pair * pair / 8.0;
            let far = near.distance(&self.orbit.at_mapped(phi)).abs();
            if far > deepest + GRAZE * self.width(&near.normal) {
                continue;
            }
            asked.push(phi);
            let Some(mut graze) = self.graze(surface, near, phi, side, beta)? else {
                continue;
            };
            let (before, after): (Vec<_>, Vec<_>) = (kicks.iter())
                .filter(|kick| self.is_of(kick, near))
                .partition(|kick| kick.phi < graze.phi);
            let last = before.into_iter().max_by(|a, b| a.phi.total_cmp(&b.phi));
            let next = after.into_iter().min_by(|a, b| a.phi.total_cmp(&b.phi));
            let known = last
                .zip(next)
                .filter(|(last, next)| dot(&last.jump, &next.jump) < 0.0);
            let is_one = match known {
                Some((last, next)) => {
                    graze.kicks = vec![last.phi, next.phi];
                    last.grazes && next.grazes
                }
                None => {
                    let time = (graze.behind()).map(|a| (8.0 * graze.depth.max(0.0) / a).sqrt());
                    graze.depth > -graze.astray && time.is_some_and(|time| time < pair)
                }
            };
            if is_one {
                found.push(graze);
            }
        }
        Ok(found)
    }

    /// Whether `kick` can be a crossing of `crease`.
    fn is_of(&self, kick: &ForceKick, crease: &Crease) -> bool {
        let along = self.orbit.derivative_mapped(kick.phi, 1);
        let at = self.orbit.at_mapped(kick.phi);
        let place = Crease::new(kick.phi, at, &kick.jump, &along, self.masses);
        crease.is_one_with(&place, self.width(&place.normal))
    }

    /// The deepest place of the orbit behind the crease of `near`, close to `phi`,
    /// without the answers of its fluctuations. `side` is that of the normal.
    fn graze<P: Pes>(
        &self,
        surface: &mut Surface<'_, P>,
        near: &Crease,
        phi: f64,
        side: f64,
        beta: f64,
    ) -> Result<Option<Graze>, SiError> {
        let orbit = self.orbit;
        let mut near = near.clone();
        let mut phi = phi;
        for _ in 0..TURNS {
            // The crease can bend. Its distance at three places has that.
            let step = AROUND.min(0.5 * phi).min(0.5 * (PI - phi));
            let mut depths = [0.0; 3];
            let mut middle = None;
            for (at, depth) in [1.0, 0.0, -1.0].into_iter().zip(&mut depths) {
                let x = orbit.at_mapped(phi + at * step);
                let Some((foot, jump)) = self.across(surface, &near, &x, SHARPEST)? else {
                    return Ok(None);
                };
                let size = norm(&jump);
                let falls = dot(&jump, &near.normal) < 0.0;
                let out = if falls { -side / size } else { side / size };
                let out: Vec<f64> = jump.iter().map(|g| out * g).collect();
                *depth = (x.iter().zip(&foot).zip(&out))
                    .map(|((x, at), n)| (x - at) * n)
                    .sum();
                if at == 0.0 {
                    middle = Some((foot, out, if falls { -size } else { size }));
                }
            }
            let Some((foot, out, jump)) = middle else {
                return Ok(None);
            };
            let slope = (depths[0] - depths[2]) / (2.0 * step);
            let curve = (depths[0] - 2.0 * depths[1] + depths[2]) / (step * step);
            let more = -slope / curve;
            let there = phi + more;
            if !(curve < 0.0 && more.abs() < FARTHEST_TURN && there > 0.0 && there < PI) {
                return Ok(None);
            }
            if more.abs() < step {
                let depth = depths[1] + 0.5 * slope * more;
                return self.graze_at(surface, there, depth, curve, (foot, out, jump), beta);
            }
            phi = there;
            let along: Vec<f64> = out.iter().map(|n| side * n).collect();
            near.normal = along;
            near.at = foot;
        }
        Ok(None)
    }

    /// [`Self::graze`] once the place `phi` is known. The crease goes through `foot`
    /// there with the normal `out`, and the gradient jumps by `jump` along it.
    /// `curve` is the second derivative of the depth.
    fn graze_at<P: Pes>(
        &self,
        surface: &mut Surface<'_, P>,
        phi: f64,
        depth: f64,
        curve: f64,
        (foot, out, jump): (Vec<f64>, Vec<f64>, f64),
        beta: f64,
    ) -> Result<Option<Graze>, SiError> {
        let orbit = self.orbit;
        let rate = 2.0 * PI / (beta * orbit.map.inverse(phi)?.g);
        // Before the crease along the normal of the way out.
        let width = self.width(&out);
        let before: Vec<f64> = (foot.iter().zip(&out))
            .map(|(x, n)| x - 1e-6 * width * n)
            .collect();
        let gradient = surface.gradient(&before)?;
        let pushed: f64 = (out.iter().zip(&gradient).zip(self.masses))
            .map(|((n, g), m)| n * g / m)
            .sum();
        let lightness: f64 = (out.iter().zip(self.masses)).map(|(n, m)| n * n / m).sum();
        let of_orbit = dot(&out, &orbit.derivative_mapped(phi, 2)) * rate * rate;
        // The rest is what the crease bends along the way.
        let before = -pushed - (curve * rate * rate - of_orbit);
        let bent = curve - of_orbit / (rate * rate);
        let felt = [phi, depth, jump, before - jump * lightness, bent];
        let felt = self.felt(surface, felt, (&foot, &out), beta)?;
        Ok(Some(Graze {
            phi,
            depth,
            astray: dot(&out, &orbit.astray(phi)).abs(),
            kicks: Vec::new(),
            out,
            jump,
            lightness,
            before,
            felt,
            answers: [0.0; 2],
        }))
    }

    /// What the orbit feels of the push behind the crease along `out`, as a share of
    /// what acts there on an orbit that goes past it by `depth`: the change of the
    /// velocity around `phi` that the surface before the crease does not make. The
    /// crease goes through `foot` there, and bends away from its plane by `bent`. The
    /// series smears the push over the step between two nodes.
    fn felt<P: Pes>(
        &self,
        surface: &mut Surface<'_, P>,
        [phi, depth, jump, behind, bent]: [f64; 5],
        (foot, out): (&[f64], &[f64]),
        beta: f64,
    ) -> Result<f64, SiError> {
        if !(depth > 0.0 && behind > 0.0) {
            return Ok(0.0);
        }
        let orbit = self.orbit;
        // The orbit is even about both turning points.
        let rate = |phi: f64| -> Result<f64, SiError> {
            let phi = PI - (PI - phi.abs()).abs();
            Ok(2.0 * PI / (beta * orbit.map.inverse(phi)?.g))
        };
        let time = (2.0 * depth / behind).sqrt();
        let half = time * rate(phi)?;
        let wide = half + 2.0 * PI / orbit.k_count as f64;
        let lightness: f64 = (out.iter().zip(self.masses)).map(|(n, m)| n * n / m).sum();
        let [mut smooth, mut turned] = [0.0; 2];
        for end in [-wide, wide] {
            let speed = dot(out, &orbit.derivative_mapped(phi + end, 1)) * rate(phi + end)?;
            turned += end.signum() * speed;
        }
        let rule = crate::quad::gauss_legendre_rule(PUSHES)?;
        for (node, weight) in rule.nodes.iter().zip(&rule.weights) {
            let at = node * wide;
            let x = orbit.at_mapped(phi + at);
            let past: f64 = (x.iter().zip(foot).zip(out))
                .map(|((x, at), n)| (x - at) * n)
                .sum();
            let gradient = surface.gradient(&x)?;
            let mut pushed: f64 = (out.iter().zip(&gradient).zip(self.masses))
                .map(|((n, g), m)| n * g / m)
                .sum();
            if past + 0.5 * bent * at * at > 0.0 {
                pushed -= jump * lightness;
            }
            smooth += weight * wide * pushed / rate(phi + at)?;
        }
        Ok((turned - smooth) / (2.0 * time * jump * lightness))
    }

    /// The point of `crease`, moved within its plane by every vibration at once.
    fn shaken(&self, crease: &Crease, sign: f64) -> Vec<f64> {
        let mut x = crease.at.clone();
        for (v, variance) in &self.vibrations.modes {
            for ((x, v), m) in x.iter_mut().zip(v).zip(self.masses) {
                *x += sign * (variance / m).sqrt() * v;
            }
        }
        let out = crease.distance(&x);
        (x.iter_mut().zip(&crease.normal)).for_each(|(x, n)| *x -= out * n);
        x
    }

    /// The crease on the line through `x` along the normal of `crease`: the
    /// place and the jump of the gradient.
    fn across<P: Pes>(
        &self,
        surface: &mut Surface<'_, P>,
        crease: &Crease,
        x: &[f64],
        sharper: usize,
    ) -> Result<Option<(Vec<f64>, Vec<f64>)>, SiError> {
        let half = ASTRAY * self.width(&crease.normal);
        let out = crease.distance(x);
        let line = |t: f64| {
            let place: Vec<f64> = (x.iter().zip(&crease.normal))
                .map(|(x, n)| x + (t * half - out) * n)
                .collect();
            let along = crease.normal.iter().map(|n| half * n).collect();
            (place, along)
        };
        let known = vec![
            (-1.0, surface.gradient(&line(-1.0).0)?),
            (1.0, surface.gradient(&line(1.0).0)?),
        ];
        let small = |jump: &[f64]| norm(jump) < 0.02 * crease.jump;
        Ok(surface
            .jump_between(line, known, |_, g| g, small, sharper)?
            .map(|(t, jump)| (line(t).0, jump)))
    }
}

/// The place where the orbit goes past a crease and back, or almost touches it.
#[derive(Clone, Debug)]
struct Graze {
    phi: f64,
    /// Normal of the crease, on the way out.
    out: Vec<f64>,
    /// Places of the two crossings, where the determinant found them.
    kicks: Vec<f64>,
    /// How far it goes past the crease, negative where it stays before it.
    depth: f64,
    /// How far the orbit may be from its place there, across the crease.
    astray: f64,
    /// Jump of the force across the crease, negative where the force falls.
    jump: f64,
    /// Inverse mass across the crease.
    lightness: f64,
    /// Acceleration of the orbit back from the crease, relative to it, by the
    /// surface before it.
    before: f64,
    /// Share of the jump that the orbit feels there.
    felt: f64,
    /// Fluctuations across the crease, see [`answers`].
    answers: [f64; 2],
}

impl Graze {
    /// How far an orbit goes past the crease that feels the jump, if the one here
    /// is off by `further`. `None` where no such orbit reaches the crease.
    ///
    /// The path without the jump goes past it by `s`. The force behind the crease
    /// acts for the time `2√(2d/a)` on each way, with the acceleration `a` there.
    /// It moves the path by `4 J G √(2d/a)` along the crease as a whole, with the
    /// answer `G` of the part that is the same on both ways, and bends it by
    /// `J d/(m a)` at the place itself.
    fn settled(&self, further: f64) -> Option<f64> {
        let [slope, bent] = self.pull()?;
        let smooth = self.smooth()? - further;
        let square = slope * slope + 4.0 * (1.0 - bent) * smooth;
        let root = (square.max(0.0).sqrt() - slope) / (2.0 * (1.0 - bent));
        (square >= 0.0 && root > 0.0).then_some(root * root)
    }

    /// How much less far that path can go until no orbit goes past the crease, where
    /// the jump pushes the orbit on.
    fn edge(&self) -> Option<f64> {
        let [slope, bent] = self.pull()?;
        let smooth = self.smooth()?;
        (slope < 0.0 && bent < 1.0).then(|| smooth + slope * slope / (4.0 * (1.0 - bent)))
    }

    /// How far the path without the jump goes past the crease.
    fn smooth(&self) -> Option<f64> {
        let [slope, bent] = self.pull()?;
        let here = self.depth.max(0.0);
        Some(self.depth + self.felt * (slope * here.sqrt() - bent * here))
    }

    /// What the jump takes off the depth `d`, over `√d` and over `-d`.
    fn pull(&self) -> Option<[f64; 2]> {
        let behind = self.behind()?;
        Some([
            4.0 * self.jump * self.answers[0] * (2.0 / behind).sqrt(),
            self.jump * self.lightness / behind,
        ])
    }

    fn with(&self, answers: [f64; 2]) -> Self {
        Self {
            answers,
            ..self.clone()
        }
    }

    /// Largest size of the change of `ln κ` by the two kicks, at the depth of the
    /// orbit that feels the jump and at the least one that the error of the orbit
    /// leaves open. Where that error can hide the whole depth, or reaches a place
    /// where no such orbit exists, the kicks have no limit, and [`SHALLOWEST`] of
    /// the error stands for the depth.
    fn most(&self) -> f64 {
        let settled = self.settled(0.0);
        let least = self.settled(self.astray);
        let hidden = least.is_none() || settled.is_none_or(|depth| depth <= self.astray);
        let hidden = (hidden && self.astray > 0.0).then_some(SHALLOWEST * self.astray);
        // Two such orbits meet at the edge, where the kicks have no limit either.
        let edge = (self.edge()).filter(|edge| hidden.is_some() && *edge > 0.0);
        let edge = edge.and_then(|edge| self.settled(edge - SHALLOWEST * self.astray));
        (settled.into_iter().chain(least).chain(hidden).chain(edge))
            .filter_map(|depth| self.change(depth))
            .fold(0.0, |most, change| most.max(change.abs()))
    }

    /// Acceleration back from the crease behind it.
    fn behind(&self) -> Option<f64> {
        Some(self.before - self.jump * self.lightness).filter(|behind| *behind > 0.0)
    }

    /// Change of `ln κ` by the two kicks of an orbit that goes past the crease by
    /// `depth`.
    fn change(&self, depth: f64) -> Option<f64> {
        let behind = self.behind()?;
        let bent = self.jump * self.lightness / behind;
        let kick = 2.0 * self.jump / (2.0 * behind * depth).sqrt();
        let change: f64 = (self.answers.iter())
            .map(|answer| 1.0 - bent * bent + 2.0 * kick * answer * (1.0 + bent))
            .map(|factor| -0.5 * factor.abs().ln())
            .sum();
        Some(change).filter(|change| change.is_finite())
    }
}

/// What a jump of the force does to `ln κ` and the determinant leaves out.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct JumpParts {
    /// Error of the rate at the leading order in `ħ`.
    pub leading: f64,
    /// What the fluctuations pick up beyond the crease, which that order lacks.
    pub fluctuations: f64,
    /// The part of `fluctuations` that makes the exact rate smaller, from creases
    /// with a surface that lies higher behind them.
    pub lowering: f64,
    /// Change of the rate by the kicks of the pairs of crossings with which the
    /// orbit only grazes a crease, found or not. The leading order in `ħ` has it
    /// and the exact rate does not.
    pub grazed: f64,
}

impl JumpParts {
    fn add_fluctuations(&mut self, part: f64, crease: &Crease) {
        self.fluctuations += part;
        if crease.order == 0.0 {
            self.lowering += part;
        }
    }

    #[cfg(test)]
    fn both(self) -> f64 {
        self.leading + self.fluctuations
    }
}

/// Estimated size of the parts that a jump of the force has in `ln κ` and the
/// determinant leaves out, with their margin, and the calls that it took. They
/// are zero without a jump. `products` is what the Hessians along the orbit
/// may cost when there is one. `saddle` keeps the Hessian of the saddle for the
/// other temperatures. `kicks` are the crossings that the determinant found. The
/// leading part has all of those that it leaves out.
pub(crate) fn ln_kappa_force_jump<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    orbit: &Orbit,
    products: u64,
    saddle: &mut Option<Vec<f64>>,
    kicks: &[ForceKick],
) -> (Result<JumpParts, SiError>, Calls) {
    // A fitted surface is smooth, and to ask it can cost calls of the true one.
    if pes.gradient_is_smooth() {
        return (Ok(JumpParts::default()), Calls::default());
    }
    let mut surface = Surface::new(pes);
    let parts = parts_of_the_jumps(&mut surface, system, beta, orbit, products, saddle, kicks);
    (parts, surface.calls)
}

fn parts_of_the_jumps<P: Pes>(
    surface: &mut Surface<'_, P>,
    system: &ColdSystem<'_>,
    beta: f64,
    orbit: &Orbit,
    products: u64,
    saddle: &mut Option<Vec<f64>>,
    kicks: &[ForceKick],
) -> Result<JumpParts, SiError> {
    let masses = system.masses;
    let hessian = match saddle {
        Some(hessian) => hessian,
        None => saddle.insert(surface.hessian(system.x_ts, masses)?),
    };
    let vibrations = Vibrations::new(system, beta, hessian)?;
    let path = Path::new(orbit, beta)?;
    let follow = Follow {
        orbit,
        path: &path,
        masses,
        vibrations: &vibrations,
    };
    // Whether a jump of the gradient at `phi` of the orbit would be too small
    // to matter, wherever its crease is within `reach` of the orbit there.
    let small = |phi: f64, gradient: &[f64]| {
        if !(norm(gradient) > 0.0) {
            return true;
        }
        let place = orbit.at_mapped(phi);
        let here = Crease::new(phi, place, gradient, gradient, masses);
        let width = follow.width(&here.normal);
        path.part(&[here], |_, _| width) < SMALLEST_PART
    };

    let mut creases: Vec<Crease> = (surface.crossings(orbit, beta, masses, small)?.into_iter())
        .map(|found| Crease::new(found.phi, found.at, &found.jump, &found.velocity, masses))
        .collect();
    if surface.crossings_left {
        return Err(SiError::runtime(format!(
            "the orbit crosses more than {CROSSINGS} places where the force jumps"
        )));
    }
    let crossed = creases.len();

    // An orbit can cross one crease twice, and the lines take each off once.
    let mut apart: Vec<Crease> = Vec::with_capacity(creases.len());
    for crease in &creases {
        let width = follow.width(&crease.normal);
        if !apart.iter().any(|other| crease.is_one_with(other, width)) {
            apart.push(crease.clone());
        }
    }
    let modes = vibrations.all().count();
    let rays = (products as usize / RAY_COST)
        .max(RAYS)
        .min(modes.next_power_of_two());
    for phi in [0.0, PI] {
        let start = orbit.at_mapped(phi);
        let centre = surface.gradient(&start)?;
        for ray in 0..rays {
            // Following a crease covers the whole period, so one find is enough.
            if ray >= RAYS && !creases.is_empty() {
                break;
            }
            let mut along = vec![0.0; start.len()];
            for (mode, (v, variance)) in vibrations.all().enumerate() {
                for ((a, v), m) in along.iter_mut().zip(v).zip(masses) {
                    *a += sign(ray, mode) * REACH * (variance / m).sqrt() * v;
                }
            }
            let line = |t: f64| {
                let x: Vec<f64> = start.iter().zip(&along).map(|(x, a)| x + t * a).collect();
                (x, along.clone())
            };
            let found = surface.jump_on(line, centre.clone(), |jump| small(phi, jump), &apart)?;
            if let Some((t, jump)) = found {
                let (place, along) = line(t);
                let crease = Crease::new(phi, place, &jump, &along, masses);
                apart.push(crease.clone());
                creases.push(crease);
            }
        }
    }

    let mut sheets: Vec<Vec<Crease>> = Vec::new();
    // Those that the orbit crosses come first.
    let mut sheets_crossed = 0;
    for (number, find) in creases.into_iter().enumerate() {
        let width = follow.width(&find.normal);
        let known =
            |find: &Crease| (sheets.iter().flatten()).any(|other| find.is_one_with(other, width));
        if known(&find) {
            continue;
        }
        let sheet = follow.along(surface, find)?;
        if !sheet.iter().any(known) {
            sheets.push(sheet);
            if number < crossed {
                sheets_crossed = sheets.len();
            }
        }
    }

    let points = (products as usize / masses.len()).clamp(*POINTS.start(), *POINTS.end());
    let mut hessians = if sheets.is_empty() {
        Vec::new()
    } else {
        surface.hessians_along(orbit, masses, points)?
    };
    let widths = if sheets.is_empty() {
        Vec::new()
    } else {
        let normals: Vec<&[f64]> = (sheets.iter().flatten())
            .map(|crease| &crease.normal[..])
            .collect();
        let phis: Vec<f64> = (0..WIDTHS)
            .map(|i| PI * (i as f64 + 0.5) / WIDTHS as f64)
            .collect();
        widths_across(system, beta, orbit, &hessians, hessian, &normals, &phis)?
    };
    // Each kick belongs to the closest crease that it can be a crossing of. Where
    // none was found, the plane at its place stands for the crease.
    let found = sheets.len();
    let mut held: Vec<Vec<(&ForceKick, Crease)>> = sheets.iter().map(|_| Vec::new()).collect();
    for kick in kicks {
        let along = orbit.derivative_mapped(kick.phi, 1);
        let place = Crease::new(
            kick.phi,
            orbit.at_mapped(kick.phi),
            &kick.jump,
            &along,
            masses,
        );
        let width = follow.width(&place.normal);
        let closest = (sheets.iter().enumerate())
            .flat_map(|(at, sheet)| sheet.iter().map(move |crease| (at, crease)))
            .filter(|(_, crease)| crease.is_one_with(&place, width))
            .min_by(|(_, a), (_, b)| {
                let [a, b] = [a, b].map(|crease| crease.distance(&place.at).abs());
                a.total_cmp(&b)
            });
        match closest.map(|(at, _)| at) {
            Some(at) => held[at].push((kick, place)),
            None => {
                sheets.push(vec![place.clone()]);
                held.push(vec![(kick, place)]);
            }
        }
    }
    let mut parts = JumpParts::default();
    let mut grazed = Vec::with_capacity(sheets.len());
    for (sheet, held) in sheets.iter().zip(&held) {
        let found = follow.grazes(surface, sheet, kicks, beta)?;
        if hessians.is_empty() && !found.is_empty() {
            hessians = surface.hessians_along(orbit, masses, points)?;
        }
        let left_out = |kick: &ForceKick| if kick.grazes { kick.change } else { 0.0 };
        let mut alone: f64 = held.iter().map(|(kick, _)| left_out(kick)).sum();
        for graze in &found {
            let pair = |kick: &ForceKick| graze.kicks.contains(&kick.phi);
            let of_pair: f64 = (kicks.iter()).filter(|kick| pair(kick)).map(left_out).sum();
            alone -= of_pair;
            let mut others = Vec::new();
            for kick in kicks.iter().filter(|kick| !pair(kick)) {
                let theta = orbit.map.inverse(kick.phi)?.theta;
                others.push((theta, kick_of(orbit, beta, masses, kick)?));
            }
            let along: Vec<f64> = (graze.out.iter().zip(masses))
                .map(|(n, m)| n / m.sqrt())
                .collect();
            let place = orbit.map.inverse(graze.phi)?.theta;
            let star = path.fastest(orbit, masses)?;
            let answers = answers(
                system,
                beta,
                orbit,
                &hessians,
                star,
                &others,
                (&along, place),
            )?;
            parts.grazed += (1.0 + REST_LEFT_OUT) * of_pair.max(graze.with(answers).most());
        }
        parts.grazed += (1.0 + REST_LEFT_OUT) * alone.max(0.0);
        grazed.push(!found.is_empty());
    }
    let mut row = 0;
    for (number, (sheet, held)) in sheets.iter_mut().zip(&mut held).enumerate() {
        let of_kicks = (held.iter())
            .flat_map(|(kick, _)| kick.widths)
            .fold(0.0, f64::max);
        let width = |find: usize, phi: f64| {
            if number >= found {
                return of_kicks;
            }
            let at = ((phi / PI * WIDTHS as f64) as usize).min(WIDTHS - 1);
            widths[row + find][at]
        };
        if held.is_empty() && number >= sheets_crossed {
            if let Some((x, at, far)) = path.closest(sheet, width).filter(|at| at.2 > COMPARED) {
                let normal = &sheet[at].normal;
                let ways = [normal.clone(), follow.spread(normal)];
                let further = surface.harder_to_reach(&sheet[at], x, far, beta, masses, &ways)?;
                sheet.iter_mut().for_each(|crease| crease.further = further);
            }
        }
        if held.is_empty() {
            // A crossing without a kick is missing in the rate itself.
            if number < sheets_crossed && !grazed[number] {
                parts.leading += MARGIN * path.part(sheet, width);
            } else {
                parts.add_fluctuations(path.beyond(sheet, width), &sheet[0]);
            }
        }
        held.sort_by(|(a, _), (b, _)| a.phi.total_cmp(&b.phi));
        let mut from = 0.0;
        for (i, (kick, place)) in held.iter().enumerate() {
            let to = (held.get(i + 1)).map_or(PI, |(next, _)| 0.5 * (kick.phi + next.phi));
            if kick.taken {
                let rate = 2.0 * PI / (beta * orbit.map.inverse(kick.phi)?.g);
                let along = orbit.derivative_mapped(kick.phi, 1);
                let speed: f64 = along.iter().zip(&place.normal).map(|(a, n)| a * n).sum();
                let speed = (rate * speed).abs();
                let bent: f64 = [from, to]
                    .iter()
                    .zip(kick.widths)
                    .map(|(end, width)| path.bent(place, speed, kick.phi, *end, width))
                    .sum();
                parts.leading += kick.change * (MARGIN * 0.5 * bent + SMALLEST_REST);
            } else {
                let mean = path.between(from, to).beyond(sheet, width);
                let leading = match kick.grazes {
                    true => 0.0,
                    false => (1.0 + REST_LEFT_OUT) * kick.change,
                };
                parts.leading += leading;
                parts.add_fluctuations((mean - leading).max(0.0), place);
            }
            from = to;
        }
        row += sheet.len();
    }
    if (parts.leading + parts.fluctuations + parts.grazed).is_finite() {
        Ok(parts)
    } else {
        Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("part of a jump of the force"),
        })
    }
}

/// The kick `k` of a crossing in mass-weighted coordinates: the part `k kᵀ δ` of the
/// Hessian, or `-k kᵀ δ` where the second one is negative.
fn kick_of(
    orbit: &Orbit,
    beta: f64,
    masses: &[f64],
    kick: &ForceKick,
) -> Result<(Vec<f64>, f64), SiError> {
    let rate = 2.0 * PI / (beta * orbit.map.inverse(kick.phi)?.g);
    let size = norm(&kick.jump);
    let speed = rate * dot(&kick.jump, &orbit.derivative_mapped(kick.phi, 1)) / size;
    let along = (kick.jump.iter().zip(masses))
        .map(|(jump, m)| jump / size / m.sqrt() * (size / speed.abs()).sqrt())
        .collect();
    Ok((along, speed.signum()))
}

/// Sign of a vibration on a line beside a turning point.
///
/// Every vibration moves at once, and the lines differ in the signs. These are
/// the rows of a Hadamard matrix. Over all of them the mean square of the
/// displacement across any crease is that of the fluctuations, so one line at
/// least goes [`REACH`] widths across it.
fn sign(line: usize, mode: usize) -> f64 {
    if (line & mode).count_ones() % 2 == 0 {
        1.0
    } else {
        -1.0
    }
}

/// The coordinate, half the width of the interval that has it, and an estimate of
/// each jump that the force may have along the orbit.
type Suspect = (f64, f64, Vec<f64>);

/// Forces of the orbit at its nodes, from its second derivative.
fn forces_at_nodes(orbit: &Orbit, beta: f64, masses: &[f64]) -> Result<Vec<f64>, SiError> {
    let n = orbit.k_count;
    let mut force = Vec::with_capacity(n * masses.len());
    for j in 0..n {
        let phi = PI / n as f64 * (j as f64 + 0.5);
        let rate = 2.0 * PI / (beta * orbit.map.inverse(phi)?.g);
        let curvature = orbit.derivative_mapped(phi, 2);
        force.extend(
            curvature
                .iter()
                .zip(masses)
                .map(|(c, m)| m * c * rate * rate),
        );
    }
    Ok(force)
}

/// `gradient` at `phi` of the orbit without the jumps of `known`.
fn without(known: &[Crossing], phi: f64, mut gradient: Vec<f64>) -> Vec<f64> {
    for crossing in known.iter().filter(|crossing| phi > crossing.phi) {
        (gradient.iter_mut().zip(&crossing.jump)).for_each(|(g, jump)| *g -= jump);
    }
    gradient
}

/// The jump that the difference of the order [`DIFFERENCE`] shows among evenly
/// spaced gradients. It has its full size where the jump is in the middle.
fn jump_in<'a>(gradient: impl Fn(usize) -> &'a [f64]) -> Vec<f64> {
    let mut jump = vec![0.0; gradient(0).len()];
    let mut binomial = 1.0;
    for i in 0..=DIFFERENCE {
        for (jump, g) in jump.iter_mut().zip(gradient(i)) {
            *jump += binomial * g / DIFFERENCE_OF_A_JUMP;
        }
        binomial *= -((DIFFERENCE - i) as f64) / (i + 1) as f64;
    }
    jump
}

/// The smooth part of gradients on a line, from a `window` of them whose
/// difference [`jump_in`] is `estimate`, with the jump after the node `place`.
/// It is the polynomial of the order below [`DIFFERENCE`] that this leaves.
fn beside_a_jump<'a>(
    window: &'a [(f64, Vec<f64>)],
    estimate: &[f64],
    place: usize,
) -> impl Fn(f64) -> Vec<f64> + 'a {
    // What a jump of one in this place adds to the difference.
    let share: f64 = jump_in(|i| if i > place { &[1.0] } else { &[0.0] })[0];
    let jump: Vec<f64> = estimate.iter().map(|g| g / share).collect();
    move |t| {
        let mut value = vec![0.0; jump.len()];
        for (i, (at, gradient)) in window.iter().enumerate() {
            let weight: f64 = (window.iter().enumerate())
                .filter(|(other, _)| *other != i)
                .map(|(_, (other, _))| (t - other) / (at - other))
                .product();
            for ((value, g), jump) in value.iter_mut().zip(gradient).zip(&jump) {
                *value += weight * if i > place { g - jump } else { *g };
            }
        }
        value
    }
}

/// Mass weights of a Hessian.
fn weigh(hessian: &mut [f64], masses: &[f64]) {
    for (row, a) in hessian.chunks_exact_mut(masses.len()).zip(masses) {
        for (h, b) in row.iter_mut().zip(masses) {
            *h /= (a * b).sqrt();
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|v| v * v).sum::<f64>().sqrt()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{ColdOptions, PesDeriv};

    /// `V = v₀ sech² x + k/2 (y − c sech² x)² + k/2 z²` for one atom, with a
    /// force that jumps where `n·(r − at) = s` changes its sign, by `jump` at
    /// `at` and by `jump · (1 + growth · u)` at the distance `u` from there. The
    /// curvature across the crease is smooth.
    pub(crate) struct BentBarrier {
        jump: f64,
        growth: f64,
        at: [f64; 2],
        normal: [f64; 2],
        /// `c`, zero for a straight path.
        ridge: f64,
        /// Energy of the product side above the reactant side.
        tilt: f64,
    }

    impl BentBarrier {
        const V0: f64 = 0.02;
        const K: f64 = 0.04;
        const C: f64 = 0.3;
        const REACH: f64 = 1.5;

        pub(crate) fn new(jump: f64, at: [f64; 2], normal: [f64; 2]) -> Self {
            Self {
                jump,
                growth: 0.0,
                at,
                normal,
                ridge: Self::C,
                tilt: 0.0,
            }
        }

        /// The distances across the crease and along it, half the jump there
        /// with its window, and the slope of that along the crease.
        fn fold(&self, r: &[f64]) -> (f64, f64, f64, f64) {
            let [a, b] = self.normal;
            let (x, y) = (r[0] - self.at[0], r[1] - self.at[1]);
            let s = a * x + b * y;
            let q = (s / Self::REACH).powi(4);
            let half = 0.5 * self.jump * (-0.25 * q).exp();
            let u = a * y - b * x;
            (s, q, half * (1.0 + self.growth * u), half * self.growth)
        }

        fn energy_and_gradient(&self, r: &[f64]) -> (f64, [f64; 3]) {
            let tanh = r[0].tanh();
            let bell = 1.0 - tanh * tanh;
            let slope = -2.0 * bell * tanh;
            let off = r[1] - self.ridge * bell;
            let (s, q, fold, rise) = self.fold(r);
            let across = fold * (1.0 - q) * s.signum();
            let along = rise * s.abs();
            (
                Self::V0 * bell
                    + 0.5 * self.tilt * (1.0 + tanh)
                    + 0.5 * Self::K * (off * off + r[2] * r[2])
                    + fold * s.abs(),
                [
                    (Self::V0 - Self::K * self.ridge * off) * slope
                        + 0.5 * self.tilt * bell
                        + across * self.normal[0]
                        - along * self.normal[1],
                    Self::K * off + across * self.normal[1] + along * self.normal[0],
                    Self::K * r[2],
                ],
            )
        }

        fn hessian(&self, r: &[f64]) -> [f64; 9] {
            let tanh = r[0].tanh();
            let bell = 1.0 - tanh * tanh;
            let slope = -2.0 * bell * tanh;
            let bend = 2.0 * bell * (2.0 * tanh * tanh - bell);
            let off = r[1] - self.ridge * bell;
            let (s, q, fold, rise) = self.fold(r);
            let across = -fold * s.abs().powi(3) * (5.0 - q) / Self::REACH.powi(4);
            let shear = rise * (1.0 - q) * s.signum();
            let [a, b] = self.normal;
            let cross = -Self::K * self.ridge * slope + across * a * b + shear * (a * a - b * b);
            let along = (Self::V0 - Self::K * self.ridge * off) * bend
                + Self::K * self.ridge * self.ridge * slope * slope
                + 0.5 * self.tilt * slope;
            #[rustfmt::skip]
            let hessian = [
                along + (across * a - 2.0 * shear * b) * a, cross, 0.0,
                cross, Self::K + (across * b + 2.0 * shear * a) * b, 0.0,
                0.0, 0.0, Self::K,
            ];
            hessian
        }

        pub(crate) fn saddle(&self) -> [f64; 3] {
            let mut r = [0.0, self.ridge, 0.0];
            for _ in 0..50 {
                let g = self.energy_and_gradient(&r).1;
                let h = self.hessian(&r);
                let det = h[0] * h[4] - h[1] * h[3];
                r[0] -= (h[4] * g[0] - h[1] * g[1]) / det;
                r[1] -= (h[0] * g[1] - h[3] * g[0]) / det;
            }
            r
        }

        fn system<'a>(&self, saddle: &'a [f64; 3]) -> ColdSystem<'a> {
            ColdSystem {
                masses: &MASSES,
                x_ts: saddle,
                e_ts: self.energy_and_gradient(saddle).0,
                molecule: false,
                periodic: false,
            }
        }
    }

    impl Pes for BentBarrier {
        fn evaluate(&mut self, xs: &[f64], _: usize, d: usize, deriv: u8) -> PesDeriv {
            let (energy, gradient): (Vec<_>, Vec<_>) = (xs.chunks_exact(d))
                .map(|r| self.energy_and_gradient(r))
                .unzip();
            PesDeriv {
                energy,
                gradient: (deriv > 0).then(|| gradient.concat()),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let hessian = self.hessian(x);
            let rows = hessian.chunks_exact(3);
            Ok(rows
                .map(|row| row.iter().zip(v).map(|(h, v)| h * v).sum())
                .collect())
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    pub(crate) const MASSES: [f64; 3] = [20.0 * 1822.888486; 3];
    /// `β` of 26 K, half of the crossover temperature.
    const BETA: f64 = 1.0 / (crate::spectral::KB_DEFAULT * 26.0);

    /// The rate and its orbit.
    fn found(pes: &mut BentBarrier, beta: f64) -> Result<(crate::ColdRate, Orbit), SiError> {
        let start = pes.saddle();
        let system = pes.system(&start);
        let mut orbit = None;
        let rate = crate::cold::found_or_on_the_surface(
            pes,
            &system,
            beta,
            ColdOptions::default(),
            Default::default(),
            crate::orbit_hessians::Missed::Refused,
            &mut |coeff: &[f64], k_count: usize, map| {
                orbit = Some(Orbit::new(coeff, k_count, map));
                Ok(())
            },
        )?;
        Ok((rate, orbit.expect("an orbit")))
    }

    /// `ln κ` and its bar at 26 K, and the part of a jump with the calls that it
    /// took.
    fn rate(pes: &mut BentBarrier) -> Result<(f64, f64, f64, Calls), SiError> {
        let (rate, orbit) = found(pes, BETA)?;
        let start = pes.saddle();
        let system = pes.system(&start);
        let kicks = rate.kicks.as_deref().unwrap_or(&[]);
        let (part, calls) = ln_kappa_force_jump(pes, &system, BETA, &orbit, 1000, &mut None, kicks);
        // The part also has the kicks that the determinant leaves out.
        let left_out = [rate.kicks_left_out, rate.kicks_grazed];
        let bar = rate.bar - left_out.into_iter().flatten().sum::<f64>();
        Ok((rate.log_kappa, bar, part?.both(), calls))
    }

    /// `ln κ` of the smooth barrier from the cumulative reaction probability,
    /// with coupled channels. The other rates of this module come the same way.
    const SMOOTH: f64 = 64.7764;

    #[test]
    fn a_smooth_bent_barrier_has_no_part() -> Result<(), SiError> {
        let (value, _, part, calls) = rate(&mut BentBarrier::new(0.0, [0.0; 2], [0.0, 1.0]))?;
        assert_eq!(part, 0.0);
        assert!((SMOOTH - value).abs() < 0.03, "{value}");
        assert!(calls.forces <= 70 && calls.products <= 15, "{calls:?}");
        Ok(())
    }

    /// The path is bent, so the orbit goes twice across the first crease in its
    /// half period. It stays on one side of the second.
    #[test]
    fn a_crossing_has_its_place_and_its_jump() -> Result<(), SiError> {
        let small = |_: f64, jump: &[f64]| norm(jump) < 5.0e-5;
        for (jump, at, count) in [
            (1.2e-3, [0.7, 0.16], 2),
            (-1.2e-3, [0.7, 0.16], 2),
            (1.2e-3, [1.345, 0.02], 0),
            (0.0, [0.7, 0.16], 0),
        ] {
            let mut barrier = BentBarrier::new(jump, at, [0.0, 1.0]);
            let (_, orbit) = found(&mut barrier, BETA)?;
            let (crossings, calls) = crossings(&mut barrier, &orbit, BETA, &MASSES, small, 0.0);
            let crossings = crossings?;
            assert_eq!(crossings.len(), count, "{jump} at {at:?}: {crossings:?}");
            // The gradients at the nodes, and those around each place.
            let most = if count == 0 {
                2
            } else {
                orbit.k_count + 45 * count
            };
            assert!(calls.forces <= most as u64, "{jump} at {at:?}: {calls:?}");
            for found in crossings {
                assert!((found.at[1] - at[1]).abs() < 1.0e-4, "{found:?}");
                let energy: f64 = (found.velocity.iter().zip(&MASSES))
                    .map(|(v, m)| 0.5 * m * v * v)
                    .sum();
                let lost = barrier.energy_and_gradient(&found.at).0
                    - barrier.energy_and_gradient(&orbit.at_mapped(0.0)).0;
                assert!((energy - lost).abs() < 1.0e-3 * energy, "{energy} {lost}");
                let across = found.jump[1] * found.velocity[1].signum();
                assert!((across - jump).abs() < 5.0e-3 * jump.abs(), "{found:?}");
                assert!(found.jump[0].abs() < 5.0e-3 * jump.abs(), "{found:?}");
            }
        }
        Ok(())
    }

    /// The atom moves in one coordinate and turns round shortly behind the
    /// crease. The limit of small fluctuations `Jσ²/(2|v|)` grows without bound
    /// there. The rate itself is 0.03 off in the last two cases.
    #[test]
    fn the_part_stays_small_where_the_orbit_turns_at_the_crease() -> Result<(), SiError> {
        let beta = 1.0 / (crate::spectral::KB_DEFAULT * 32.0);
        let turn = 1.0822;
        for (before, most) in [(0.6, 0.03), (0.03, 0.1), (0.001, 0.1)] {
            let mut barrier = BentBarrier::new(6.0e-4, [turn - before, 0.0], [1.0, 0.0]);
            barrier.ridge = 0.0;
            let (_, orbit) = found(&mut barrier, beta)?;
            let start = barrier.saddle();
            let system = barrier.system(&start);
            let (part, _) =
                ln_kappa_force_jump(&mut barrier, &system, beta, &orbit, 1000, &mut None, &[]);
            let part = part?.both();
            assert!(part > 0.01 && part < most, "{before}: {part}");

            let mut surface = Surface::new(&mut barrier);
            let saddle = surface.hessian(&start, &MASSES)?;
            let along = surface.hessians_along(&orbit, &MASSES, 16)?;
            let crossings = surface.crossings(&orbit, beta, &MASSES, |_, g| norm(g) < 5.0e-5)?;
            let crossing = (crossings.first()).expect("a crossing before the turn");
            let normal: &[f64] = &[1.0, 0.0, 0.0];
            let phi = [crossing.phi];
            let width = widths_across(&system, beta, &orbit, &along, &saddle, &[normal], &phi)?;
            let kick = crossing.jump[0].abs() / crossing.velocity[0].abs();
            // The orbit goes over the crease and back in its period.
            let limit = 2.0 * 0.5 * kick * width[0][0].powi(2);
            assert!(
                if before > 0.5 {
                    limit < 0.02
                } else {
                    limit > part
                },
                "{before}: {limit} {part}"
            );
        }
        Ok(())
    }

    /// The first node of an orbit lies `π/2K` behind its turning point. Between
    /// the two it goes `(π/2K)²/4` of its length, and a crease there shows at no
    /// node. The orbit is that of the smooth barrier, which the search must not
    /// take for the answer.
    #[test]
    fn a_crease_between_the_turning_point_and_the_first_node_is_found() -> Result<(), SiError> {
        let (jump, small) = (6.0e-4, |_: f64, g: &[f64]| norm(g) < 5.0e-5);
        let mut barrier = BentBarrier::new(0.0, [0.0; 2], [1.0, 0.0]);
        barrier.ridge = 0.0;
        let (_, orbit) = found(&mut barrier, BETA)?;
        let ends = [0.0, PI].map(|phi| orbit.at_mapped(phi)[0]);
        let node = orbit.at_mapped(0.5 * PI / orbit.k_count as f64)[0];
        for share in [0.9, 0.5, 0.1, 0.01, 0.001] {
            let depth = share * (node - ends[0]).abs();
            for end in ends {
                let mut barrier =
                    BentBarrier::new(jump, [end - depth.copysign(end), 0.0], [1.0, 0.0]);
                barrier.ridge = 0.0;
                let (crossings, calls) = crossings(&mut barrier, &orbit, BETA, &MASSES, small, 0.0);
                let crossings = crossings?;
                assert_eq!(crossings.len(), 1, "{share} at {end}: {crossings:?}");
                let found = &crossings[0];
                assert!(
                    (found.at[0] - barrier.at[0]).abs() < 0.05 * depth,
                    "{share} at {end}"
                );
                assert!(
                    (found.jump[0].abs() - jump).abs() < 0.02 * jump,
                    "{found:?}"
                );
                assert!(calls.forces <= 70, "{share} at {end}: {calls:?}");
            }
        }
        Ok(())
    }

    /// One hydrogen atom on a bent path, `V = h exp(-s²) + k/2 (y − g b(s))² + z²/10`
    /// with `s = x/l` and `b = (s/√(1 + s²))³`. Behind the line through `at` with the
    /// normal `normal` the gradient is larger by `jump` along it.
    struct Grazed {
        shape: [f64; 4],
        jump: f64,
        normal: [f64; 2],
        at: [f64; 2],
    }

    impl Grazed {
        /// `b` and its first two derivatives by `s`.
        fn path(&self, s: f64) -> [f64; 3] {
            let q = 1.0 + s * s;
            [
                s.powi(3) * q.powf(-1.5),
                3.0 * s * s * q.powf(-2.5),
                s * (6.0 - 9.0 * s * s) * q.powf(-3.5),
            ]
        }

        fn energy_and_gradient(&self, r: &[f64]) -> (f64, [f64; 3]) {
            let [h, l, k, g] = self.shape;
            let s = r[0] / l;
            let [b, slope, _] = self.path(s);
            let (hill, off) = (h * (-s * s).exp(), r[1] - g * b);
            let past = dot(&self.normal, &[r[0] - self.at[0], r[1] - self.at[1]]);
            let jump = if past > 0.0 { self.jump } else { 0.0 };
            (
                hill + 0.5 * k * off * off + 0.1 * r[2] * r[2] + jump * past,
                [
                    (-2.0 * s * hill - k * off * g * slope) / l + jump * self.normal[0],
                    k * off + jump * self.normal[1],
                    0.2 * r[2],
                ],
            )
        }
    }

    impl Pes for Grazed {
        fn evaluate(&mut self, xs: &[f64], _: usize, d: usize, deriv: u8) -> PesDeriv {
            let (energy, gradient): (Vec<_>, Vec<_>) = (xs.chunks_exact(d))
                .map(|r| self.energy_and_gradient(r))
                .unzip();
            PesDeriv {
                energy,
                gradient: (deriv > 0).then(|| gradient.concat()),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let [h, l, k, g] = self.shape;
            let s = x[0] / l;
            let [b, slope, bend] = self.path(s);
            let (hill, off) = (h * (-s * s).exp(), x[1] - g * b);
            let cross = -k * g * slope / l;
            let along = (4.0 * s * s - 2.0) * hill + k * g * (g * slope * slope - off * bend);
            Ok(vec![
                along / (l * l) * v[0] + cross * v[1],
                cross * v[0] + k * v[1],
                0.2 * v[2],
            ])
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// The exact rate of the first row is 8.83, and its orbit goes 3.4e-6 bohr past
    /// the line, between two nodes. The determinant finds both crossings in the
    /// second row and leaves them out. The path of the last one stays 4e-5 bohr
    /// before the line. The rates with the kicks are from orbits by quadrature.
    #[test]
    fn the_bar_reaches_to_the_rate_with_the_kicks_of_a_grazed_crease() -> Result<(), SiError> {
        let mass = [1.008 * 1822.888486; 3];
        for (barrier, beta, with_kicks, found_by_the_determinant) in [
            (
                Grazed {
                    shape: [
                        0.023446388471824044,
                        0.7394019404694152,
                        0.07265525540664566,
                        0.31369855031885346,
                    ],
                    jump: 0.00021490575903840222,
                    normal: [0.12999117775205488, -0.9915151505179504],
                    at: [0.6417504555236907, 0.06066997363060549],
                },
                1497.5294746353457,
                6.249500070237955,
                false,
            ),
            (
                Grazed {
                    shape: [
                        0.016748100180558036,
                        0.5847248058041385,
                        0.09717108367804371,
                        0.21435128024130357,
                    ],
                    jump: 6.331461627136788e-5,
                    normal: [-0.15321906634306082, 0.9881922473430769],
                    at: [-0.6797884398380692, -0.07180501532114558],
                },
                1679.813381231331,
                9.464820152808436,
                true,
            ),
            (
                Grazed {
                    shape: [
                        0.01651365692026844,
                        0.8535047221616905,
                        0.07012149757387415,
                        0.41249635175609656,
                    ],
                    jump: 0.00041212643783897294,
                    normal: [-0.11625035790936845, 0.9932199425534828],
                    at: [-0.5110302324244161, -0.04177104887883262],
                },
                1599.1695356817684,
                4.066793082206771,
                false,
            ),
        ] {
            let mut barrier = barrier;
            let system = ColdSystem {
                masses: &mass,
                x_ts: &[0.0; 3],
                e_ts: barrier.shape[0],
                molecule: false,
                periodic: false,
            };
            // Those of the `rate` command.
            let options = ColdOptions {
                minimum_cosines: 3,
                grid_map: crate::cold::ColdGridMap::KineticMoments,
                determinant: crate::cold::ColdDeterminant::UniformStormer,
                fluctuation: crate::cold::ColdFluctuation::Shooting,
                ..ColdOptions::default()
            };
            let mut orbit = None;
            let rate = crate::cold::found_or_on_the_surface(
                &mut barrier,
                &system,
                beta,
                options,
                Default::default(),
                crate::orbit_hessians::Missed::Searched,
                &mut |coeff: &[f64], k_count: usize, map| {
                    orbit = Some(Orbit::new(coeff, k_count, map));
                    Ok(())
                },
            )?;
            let mut orbit = orbit.expect("an orbit");
            orbit.astray.clone_from(&rate.astray);
            let kicks = rate.kicks.as_deref().unwrap_or(&[]);
            let grazes = kicks.iter().any(|kick| kick.grazes);
            assert_eq!(rate.kicks_grazed.is_some(), grazes);
            assert_eq!(grazes, found_by_the_determinant, "{kicks:?}");
            let (parts, _) =
                ln_kappa_force_jump(&mut barrier, &system, beta, &orbit, 1000, &mut None, kicks);
            let parts = parts?;
            let own = rate.bar - rate.kicks_grazed.unwrap_or(0.0);
            let miss = (rate.log_kappa - with_kicks).abs();
            assert!(own < 0.02, "{own:e}");
            assert!(miss <= own + parts.grazed, "{miss} {parts:?}");
            assert_eq!(parts.grazed > 0.0, miss > own, "{miss} {parts:?}");
            assert!(parts.grazed < 2.0 * miss, "{miss} {parts:?}");
        }
        Ok(())
    }

    /// The depths and the changes are from orbits by quadrature, with the kicks and
    /// without them. The two paths without the jump are the same in the first two
    /// rows: one orbit was found on the smooth surface, and one feels all of it.
    #[test]
    fn a_grazed_crease_moves_the_orbit_and_the_rate_as_the_quadrature() {
        let (jump, lightness) = (9.287172272726905e-5, 5.442260961454813e-4);
        let smooth = Graze {
            phi: 1.0,
            out: Vec::new(),
            kicks: Vec::new(),
            depth: 1.47011951164705e-6,
            astray: 0.0,
            jump,
            lightness,
            before: 1.7027363068294928e-6,
            felt: 0.0,
            answers: [0.020799413655006305, 0.01755002292245343],
        };
        let (depth, change) = (2.862835595488832e-8, -3.2094483302415724);
        let settled = smooth.settled(0.0).expect("an orbit");
        assert!((settled / depth - 1.0).abs() < 0.01, "{settled:e}");
        assert!((smooth.change(settled).expect("a change") - change).abs() < 0.01);
        let whole = Graze {
            depth: settled,
            felt: 1.0,
            ..smooth.clone()
        };
        let again = whole.settled(0.0).expect("an orbit");
        assert!((again / settled - 1.0).abs() < 1.0e-9, "{again:e}");
        assert!((whole.most() - smooth.most()).abs() < 1.0e-9);
        // An error as large as the depth leaves a hundredth of it.
        let astray = 2.0e-6;
        let hidden = Graze {
            astray,
            ..smooth.clone()
        };
        assert_eq!(hidden.settled(astray), None);
        let most = smooth.change(0.01 * astray).expect("a change").abs();
        assert_eq!(hidden.most(), most);
        // The path stays before a crease that pushes on, and an orbit goes past it.
        let pushed = Graze {
            depth: -1.0e-6,
            jump: -jump,
            ..smooth
        };
        assert!(pushed.settled(0.0).is_some_and(|depth| depth > 0.0));
        let edge = pushed.edge().expect("an edge");
        assert!(pushed.settled(0.999 * edge).is_some() && pushed.settled(1.001 * edge).is_none());
    }

    /// The orbit is much slower on the high side, and the time of its mean kinetic
    /// energy lies where the even fluctuations keep their unstable mode, or next
    /// to it. Held there, their width at the low end was 1.36 on the first
    /// barrier and zero on the second. The exact rates change by 0.005 and 0.02.
    #[test]
    fn a_barrier_with_unlike_sides_has_its_widths() -> Result<(), SiError> {
        for (tilt, kelvin) in [(0.02, 20.1849), (0.04, 16.148)] {
            let beta = 1.0 / (crate::spectral::KB_DEFAULT * kelvin);
            let across: &[f64] = &[1.0, 0.0, 0.0];
            let mut barrier = BentBarrier::new(0.0, [0.0; 2], [1.0, 0.0]);
            (barrier.ridge, barrier.tilt) = (0.0, tilt);
            let (_, orbit) = found(&mut barrier, beta)?;
            let start = barrier.saddle();
            let system = barrier.system(&start);
            let mut surface = Surface::new(&mut barrier);
            let saddle = surface.hessian(&start, &MASSES)?;
            let along = surface.hessians_along(&orbit, &MASSES, 16)?;
            let ends = [0.0, PI].map(|phi| (orbit.at_mapped(phi)[0], phi));
            let (low, high) = if ends[0].0 < ends[1].0 {
                (ends[0], ends[1])
            } else {
                (ends[1], ends[0])
            };
            let phis = [low.1, high.1];
            let width = widths_across(&system, beta, &orbit, &along, &saddle, &[across], &phis)?;
            let [low_width, high_width] = [width[0][0], width[0][1]];
            assert!((0.1..0.2).contains(&low_width), "{tilt}: {low_width}");
            assert!((0.17..0.27).contains(&high_width), "{tilt}: {high_width}");

            barrier.jump = 6.0e-4;
            barrier.at = [low.0 + 0.03, 0.0];
            let (_, orbit) = found(&mut barrier, beta)?;
            let start = barrier.saddle();
            let system = barrier.system(&start);
            let (part, _) =
                ln_kappa_force_jump(&mut barrier, &system, beta, &orbit, 1000, &mut None, &[]);
            let part = part?;
            let part = part.leading + part.fluctuations;
            assert!((0.02..0.1).contains(&part), "{tilt}: {part}");
        }
        Ok(())
    }

    /// Hessians along the orbit that make a bend unstable everywhere, which no
    /// held velocity takes out.
    #[test]
    fn an_unstable_mode_that_stays_makes_no_width_smaller() -> Result<(), SiError> {
        let mut barrier = BentBarrier::new(0.0, [0.0; 2], [0.0, 1.0]);
        let (_, orbit) = found(&mut barrier, BETA)?;
        let start = barrier.saddle();
        let system = barrier.system(&start);
        let mut surface = Surface::new(&mut barrier);
        let saddle = surface.hessian(&start, &MASSES)?;
        let mut along = surface.hessians_along(&orbit, &MASSES, 8)?;
        for hessian in &mut along {
            hessian[8] = -hessian[8];
        }
        let normals: [&[f64]; 2] = [&[1.0, 0.0, 0.0], &[0.0, 0.0, 1.0]];
        let phis = [0.0, 0.5 * PI, PI];
        let widths = widths_across(&system, BETA, &orbit, &along, &saddle, &normals, &phis)?;
        let omega = saddle[8].sqrt();
        let bend = (0.5 / (omega * (0.5 * BETA * omega).tanh()) / MASSES[0]).sqrt();
        let free = (BETA / 8.0 / MASSES[0]).sqrt();
        for (row, least) in widths.iter().zip([free, bend]) {
            assert!(row.iter().all(|width| *width > 0.99 * least), "{widths:?}");
        }
        Ok(())
    }

    /// The force jumps only close to the plane of the orbit, and the vibrations
    /// reach beyond that.
    #[test]
    fn a_place_without_a_find_does_not_lower_the_jump() -> Result<(), SiError> {
        struct Stripe {
            at: f64,
        }
        impl Pes for Stripe {
            fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
                let jumps = xs[1] > self.at && xs[2].abs() < 0.05;
                PesDeriv {
                    energy: vec![0.0],
                    gradient: Some(vec![0.0, if jumps { 1.0e-3 } else { 0.0 }, 0.0]),
                    hessian: None,
                }
            }

            fn product(&mut self, _: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
                Ok(vec![0.0; v.len()])
            }

            fn has_directional_second_derivative(&self) -> bool {
                false
            }
        }
        let mut barrier = BentBarrier::new(0.0, [0.0; 2], [0.0, 1.0]);
        let (_, orbit) = found(&mut barrier, BETA)?;
        let start = barrier.saddle();
        let system = barrier.system(&start);
        let saddle = Surface::new(&mut barrier).hessian(&start, &MASSES)?;
        let vibrations = Vibrations::new(&system, BETA, &saddle)?;
        let path = Path::new(&orbit, BETA)?;
        let follow = Follow {
            orbit: &orbit,
            path: &path,
            masses: &MASSES,
            vibrations: &vibrations,
        };
        let mut at = orbit.at_mapped(0.0);
        at[1] -= 0.02;
        let mut stripe = Stripe { at: at[1] };
        let up = [0.0, 1.0e-3, 0.0];
        let find = Crease::new(0.0, at, &up, &up, &MASSES);
        let sheet = follow.along(&mut Surface::new(&mut stripe), find)?;
        assert!(sheet.len() > 1, "{sheet:?}");
        for crease in &sheet {
            assert!((crease.jump - 1.0e-3).abs() < 1.0e-9, "{crease:?}");
        }
        Ok(())
    }

    /// The orbit crosses the third to the fifth crease. The others lie up to
    /// 0.06 bohr beside its turning point.
    #[test]
    fn the_part_holds_the_exact_rate_of_a_bent_barrier() -> Result<(), SiError> {
        // What the instanton misses without a jump at the next order of `ħ` is
        // 0.02, which another part of the bar holds.
        let next = 0.03;
        let (up, along) = ([0.0, 1.0], [1.0, 0.0]);
        for (jump, at, normal, exact) in [
            (1.2e-3, [1.345, 0.05], up, 65.6476),
            (-1.2e-3, [1.345, 0.107], up, 64.0679),
            (1.2e-3, [0.7, 0.16], up, 65.0515),
            (-1.2e-3, [0.7, 0.16], up, 64.4129),
            (1.2e-3, [1.3, 0.107], along, 69.3159),
            (-3.0e-3, [1.345, 0.107], up, 62.8578),
        ] {
            let (value, bar, part, _) = rate(&mut BentBarrier::new(jump, at, normal))?;
            let off = (exact - value).abs();
            let case = format!("{jump} at {at:?} along {normal:?}: {off:.4}, part {part:.4}");
            assert!(off < part + bar + next, "{case}");
            assert!(off > bar + next, "{case}");
            assert!(part < 3.0 * (off + next), "{case}");
        }
        Ok(())
    }

    /// Two barriers with the same smooth part, and the creases of both.
    struct TwoCreases(BentBarrier, BentBarrier);

    impl Pes for TwoCreases {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
            let mut smooth = BentBarrier::new(0.0, [0.0; 2], [0.0, 1.0]);
            let mut sum = self.0.evaluate(xs, n, d, deriv);
            let (other, less) = (
                self.1.evaluate(xs, n, d, deriv),
                smooth.evaluate(xs, n, d, deriv),
            );
            let add = |sum: &mut [f64], other: &[f64], less: &[f64]| {
                for ((sum, other), less) in sum.iter_mut().zip(other).zip(less) {
                    *sum += other - less;
                }
            };
            add(&mut sum.energy, &other.energy, &less.energy);
            if let (Some(sum), Some(other), Some(less)) =
                (&mut sum.gradient, &other.gradient, &less.gradient)
            {
                add(sum, other, less);
            }
            sum
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let mut smooth = BentBarrier::new(0.0, [0.0; 2], [0.0, 1.0]);
            let (a, b, less) = (
                self.0.product(x, v)?,
                self.1.product(x, v)?,
                smooth.product(x, v)?,
            );
            Ok((a.iter().zip(&b).zip(&less))
                .map(|((a, b), less)| a + b - less)
                .collect())
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// The kicks of `rate` as if the determinant took them and each changed
    /// `ln κ` by `change`.
    fn kicks_of(rate: &crate::ColdRate, change: f64) -> Vec<ForceKick> {
        let mut kicks = rate.kicks.clone().unwrap_or_default();
        (kicks.iter_mut()).for_each(|kick| (kick.taken, kick.change) = (true, change));
        kicks.sort_by(|a, b| a.phi.total_cmp(&b.phi));
        kicks
    }

    fn part_with<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        orbit: &Orbit,
        kicks: &[ForceKick],
    ) -> Result<JumpParts, SiError> {
        ln_kappa_force_jump(pes, system, BETA, orbit, 1000, &mut None, kicks).0
    }

    #[test]
    fn a_kick_leaves_its_error_of_its_crease() -> Result<(), SiError> {
        for jump in [1.2e-3, -1.2e-3] {
            let mut barrier = BentBarrier::new(jump, [0.7, 0.16], [0.0, 1.0]);
            let (rate, orbit) = found(&mut barrier, BETA)?;
            let start = barrier.saddle();
            let system = barrier.system(&start);
            // Without a kick the crossing is missing in the rate itself.
            let missing = part_with(&mut barrier, &system, &orbit, &[])?;
            assert_eq!(missing.fluctuations, 0.0);
            let whole = missing.both();
            let change = 0.5 * whole;
            let kicks = kicks_of(&rate, change);
            assert_eq!(kicks.len(), 2);
            let mut part = |kicks: &[ForceKick]| part_with(&mut barrier, &system, &orbit, kicks);
            let left = part(&kicks)?.both();
            let least = 2.0 * SMALLEST_REST * change;
            assert!(
                left >= least && left < 0.6 * whole,
                "{jump}: {left} of {whole}"
            );

            // Left out, each counts with its change and a little more, or with
            // its part of the period.
            let mut out = kicks.clone();
            for change in [1.0e-3 * whole, 3.0 * whole] {
                let leading = 2.0 * (1.0 + REST_LEFT_OUT) * change;
                let expected = leading.max(whole);
                out.iter_mut()
                    .for_each(|kick| (kick.taken, kick.change) = (false, change));
                let parts = part(&out)?;
                assert!(
                    (parts.both() - expected).abs() < 1.0e-9 * whole
                        && (parts.leading - leading).abs() < 1.0e-9 * whole,
                    "{parts:?} {expected}"
                );
            }
            // One of them alone takes nothing from the rest of the other.
            out[0] = kicks[0].clone();
            let mixed = part(&out)?.both();
            assert!(mixed > 3.0 * whole + 0.5 * least, "{mixed} {left} {whole}");
            let most = 3.0 * whole * (1.0 + REST_LEFT_OUT) + left;
            assert!(mixed < most, "{mixed} {left} {whole}");

            // Kicks across another direction are none of the crease that was
            // found. Each has the error of a plane at its place.
            let mut turned = kicks.clone();
            turned.iter_mut().for_each(|kick| kick.jump.swap(0, 1));
            let own = part(&turned)?.both() - whole;
            assert!(
                own > least && own < 2.0 * MARGIN * change + least,
                "{jump}: {own}"
            );
            turned.iter_mut().for_each(|kick| kick.taken = false);
            let own = part(&turned)?.both() - whole;
            assert!(own > (2.0 - 1.0e-9) * change, "{jump}: {own}");
        }
        Ok(())
    }

    #[test]
    fn a_kick_leaves_another_crease_alone() -> Result<(), SiError> {
        let mut crossed = BentBarrier::new(1.2e-3, [0.7, 0.16], [0.0, 1.0]);
        let mut other = BentBarrier::new(1.2e-3, [1.3, 0.0], [1.0, 0.0]);
        let (rate, orbit) = found(&mut crossed, BETA)?;
        let start = crossed.saddle();
        let system = crossed.system(&start);
        let first = part_with(&mut crossed, &system, &orbit, &[])?.both();
        let kicks = kicks_of(&rate, 0.5 * first);
        let first_left = part_with(&mut crossed, &system, &orbit, &kicks)?.both();
        let second = part_with(&mut other, &system, &orbit, &[])?.both();
        let mut both = TwoCreases(crossed, other);
        let whole = part_with(&mut both, &system, &orbit, &[])?.both();
        let left = part_with(&mut both, &system, &orbit, &kicks)?.both();
        let case = format!("{whole} {left}, {first} {first_left}, {second}");
        assert!(second > 0.02 && first_left < 0.6 * first, "{case}");
        assert!((whole - first - second).abs() < 0.1 * whole, "{case}");
        assert!((left - first_left - second).abs() < 0.1 * whole, "{case}");
        Ok(())
    }

    /// The jump at the place that the search comes to first is far from the one
    /// that counts.
    #[test]
    fn a_jump_that_changes_along_its_crease_is_followed() -> Result<(), SiError> {
        for (jump, growth, y, exact) in [
            (-2.0e-4, 5.0, 0.107, 63.8541),
            (-6.0e-4, 5.0, 0.107, 61.4875),
            (2.0e-4, 5.0, 0.05, 65.8934),
        ] {
            let mut barrier = BentBarrier::new(jump, [1.345, y], [0.0, 1.0]);
            barrier.growth = growth;
            let (value, bar, part, calls) = rate(&mut barrier)?;
            let off = (exact - value).abs();
            let case = format!("{jump} with {growth} at {y}: {off:.4}, part {part:.4}");
            assert!(off < part + bar + 0.03, "{case}");
            assert!(off > bar + 0.03, "{case}");
            assert!(part < 3.0 * off, "{case}");
            assert!(calls.forces < 430, "{case}, {calls:?}");
        }
        Ok(())
    }

    #[test]
    fn a_hessian_of_the_barrier_is_that_of_its_gradient() {
        let mut barrier = BentBarrier::new(1.0e-3, [1.3, 0.1], [0.6, 0.8]);
        barrier.growth = 2.0;
        barrier.tilt = 0.02;
        let r = [0.9, 0.2, 0.05];
        let hessian = barrier.hessian(&r);
        for a in 0..3 {
            let slope = |sign: f64| {
                let mut r = r;
                r[a] += sign * 1.0e-5;
                barrier.energy_and_gradient(&r)
            };
            let (above, below) = (slope(1.0), slope(-1.0));
            let gradient = barrier.energy_and_gradient(&r).1;
            assert!(((above.0 - below.0) / 2.0e-5 - gradient[a]).abs() < 1.0e-9);
            for b in 0..3 {
                let expected = (above.1[b] - below.1[b]) / 2.0e-5;
                assert!((hessian[3 * a + b] - expected).abs() < 1.0e-8, "{a} {b}");
            }
        }
    }

    #[test]
    fn the_lines_cross_every_crease_that_the_vibrations_reach() {
        // Displacement of twelve vibrations across a crease. The first two lines
        // miss it.
        let across: [f64; 12] = [
            0.3, 0.1, -0.2, -0.1, 0.4, 0.2, -0.3, -0.3, 0.1, 0.3, -0.3, -0.2,
        ];
        let lines = across.len().next_power_of_two();
        let out = |line: usize| -> f64 {
            let moved = across.iter().enumerate();
            moved.map(|(mode, a)| sign(line, mode) * a).sum()
        };
        let width = across.iter().map(|a| a * a).sum::<f64>().sqrt();
        assert!(out(0).abs() < 0.1 * width && out(1).abs() < 0.1 * width);
        assert!((0..lines).any(|line| out(line).abs() >= width));
    }

    /// A path that stays at one distance from a crease for a time of one.
    #[test]
    fn far_from_a_crease_the_width_counts_more_than_the_margin() {
        let width = 0.2;
        let up = [1.0e-3];
        let sheet = [Crease::new(0.0, vec![0.0], &up, &up, &[1.0])];
        let at = |widths: f64| {
            let path = Path {
                phi: vec![0.5 * PI],
                x: vec![widths * width],
                time: vec![1.0],
            };
            let part = path.part(&sheet, |_, _| width);
            path.beyond(&sheet, |_, _| width) / part
        };
        for near in [0.0, 0.5, 1.0] {
            assert!((at(near) - MARGIN).abs() < 1.0e-9, "{near}: {}", at(near));
        }
        // Tails of the normal density: e(s, 1.15 σ) / e(s, σ).
        for (far, ratio) in [
            (1.5, 1.7701),
            (2.0, 2.2503),
            (COMPARED, WIDEST),
            (4.0, WIDEST),
        ] {
            assert!((at(far) - ratio).abs() < 2.0e-3, "{far}: {}", at(far));
        }
    }

    /// Two vibrations of unlike frequencies and masses, with a steep but smooth
    /// wall in one direction where its size is not zero.
    struct Wall(f64);

    impl Wall {
        const STIFFNESS: [f64; 2] = [0.2, 0.05];
        const MASSES: [f64; 2] = [2000.0, 20000.0];

        /// The ways to a crease across `normal`, straight and along the
        /// vibrations, and the width there.
        fn ways(normal: [f64; 2], beta: f64) -> ([Vec<f64>; 2], f64) {
            let along = [0, 1].map(|i| {
                let omega = (Self::STIFFNESS[i] / Self::MASSES[i]).sqrt();
                0.5 / (Self::MASSES[i] * omega * (0.5 * beta * omega).tanh()) * normal[i]
            });
            let width = (along[0] * normal[0] + along[1] * normal[1]).sqrt();
            ([normal.to_vec(), along.to_vec()], width)
        }
    }

    impl Pes for Wall {
        fn evaluate(&mut self, xs: &[f64], n: usize, _: usize, _: u8) -> PesDeriv {
            let mut out = PesDeriv {
                energy: Vec::with_capacity(n),
                gradient: Some(Vec::with_capacity(2 * n)),
                hessian: None,
            };
            for x in xs.chunks_exact(2) {
                let [a, b] = Self::STIFFNESS;
                out.energy
                    .push(0.5 * (a * x[0] * x[0] + b * x[1] * x[1]) + self.0 * x[0].powi(4));
                let gradient = [a * x[0] + 4.0 * self.0 * x[0].powi(3), b * x[1]];
                (out.gradient.as_mut().expect("asked for")).extend(gradient);
            }
            out
        }
    }

    /// A crease behind a wall is further away than its distance says, and on a
    /// harmonic surface it is not, at any temperature and for any direction.
    #[test]
    fn a_wall_before_a_crease_keeps_the_fluctuations_away() -> Result<(), SiError> {
        for normal in [[1.0, 0.0], [0.6, 0.8], [0.1, 0.99_f64]] {
            let size = norm(&normal);
            let normal = normal.map(|n| n / size);
            for beta in [30.0, 300.0, 3000.0] {
                let (ways, width) = Wall::ways(normal, beta);
                let x = [0.02, -0.05];
                let at = [0, 1].map(|i| x[i] + 3.0 * width * normal[i]).to_vec();
                let crease = Crease::new(0.0, at, &normal, &normal, &Wall::MASSES);
                let further = |wall: f64| {
                    Surface::new(&mut Wall(wall)).harder_to_reach(
                        &crease,
                        &x,
                        3.0,
                        beta,
                        &Wall::MASSES,
                        &ways,
                    )
                };
                assert!((further(0.0)? - 1.0).abs() < 1.0e-9, "{normal:?} {beta}");
                assert!((further(-0.1)? - 1.0).abs() < 1.0e-9, "{normal:?} {beta}");
                if normal[0] == 1.0 {
                    assert!(further(50.0)? > 1.5, "{beta}: {}", further(50.0)?);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn the_excess_is_the_mean_of_the_crease() {
        let width = 0.2;
        for s in [-0.3, 0.0, 0.05, 0.4] {
            let step = 1.0e-3;
            let mean: f64 = (-8000..8000)
                .map(|i| {
                    let u = step * (i as f64 + 0.5);
                    let density = (-0.5 * u * u).exp() / (2.0 * PI).sqrt();
                    step * density * (s + width * u).max(0.0)
                })
                .sum();
            assert!((mean - s.max(0.0) - excess(s, width)).abs() < 1.0e-7, "{s}");
        }
        assert_eq!(excess(0.1, 0.0), 0.0);
    }

    /// One coordinate with the force `force`.
    struct Line<F>(F);

    impl<F: FnMut(f64) -> f64 + Send> Pes for Line<F> {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; xs.len()],
                gradient: Some(xs.iter().map(|x| (self.0)(*x)).collect()),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let slope = ((self.0)(x[0] + 1.0e-5) - (self.0)(x[0] - 1.0e-5)) / 2.0e-5;
            Ok(vec![slope * v[0]])
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    fn jump_of(force: impl FnMut(f64) -> f64 + Send) -> Option<(f64, Vec<f64>)> {
        let mut line = Line(force);
        let known = [0.0, 1.0].map(|x| (x, vec![(line.0)(x)]));
        let mut surface = Surface::new(&mut line);
        let small = |g: &[f64]| g[0].abs() < 1.0e-5;
        surface
            .jump_between(|t| (vec![t], vec![1.0]), known.to_vec(), |_, g| g, small, 0)
            .expect("a search")
    }

    /// The search on a line beside a turning point.
    fn crossed(force: impl FnMut(f64) -> f64 + Send) -> Option<(f64, Vec<f64>)> {
        let mut line = Line(force);
        let centre = vec![(line.0)(0.0)];
        let mut surface = Surface::new(&mut line);
        let found = surface
            .jump_on(
                |t| (vec![t], vec![1.0]),
                centre,
                |g| g[0].abs() < 1.0e-4,
                &[],
            )
            .expect("a search");
        assert!(surface.calls.forces <= 32, "{:?}", surface.calls);
        found
    }

    /// The CBE surface has such a line beside the orbit of H + CH4 at 70 K.
    #[test]
    fn a_jump_shows_beside_a_much_larger_change_of_the_force() {
        for place in [-0.95, -0.8, -0.6, -0.13, 0.02, 0.715] {
            let steep = |x: f64| 0.05 * (2.5 * x).exp();
            let (at, size) = crossed(|x| steep(x) + if x > place { 2.6e-3 } else { 0.0 })
                .unwrap_or_else(|| panic!("nothing at {place}"));
            assert!((at - place).abs() < 0.02, "{at} for {place}");
            assert!((size[0] - 2.6e-3).abs() < 3.0e-4, "{size:?} at {place}");
        }
    }

    #[test]
    fn only_a_jump_of_the_force_is_one() {
        let smooth = |x: f64| (3.0 * x).sin();
        let (at, size) = jump_of(|x| smooth(x) + if x > 0.3 { 1.0e-2 } else { 0.0 }).expect("jump");
        assert!(
            (at - 0.3).abs() < 0.05 && (size[0] - 1.0e-2).abs() < 2.0e-3,
            "{at} {size:?}"
        );
        assert!(jump_of(smooth).is_none());
        // A kink of the force and a jump of the curvature.
        assert!(jump_of(|x| (x - 0.3).abs()).is_none());
        assert!(crossed(|x| 0.05 * (2.5 * x).exp()).is_none());
        // Noise.
        let mut state = 7_u32;
        assert!(jump_of(move |x| {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            smooth(x) + 1.0e-4 * (f64::from(state >> 16) / 65_536.0 - 0.5)
        })
        .is_none());
    }
}
