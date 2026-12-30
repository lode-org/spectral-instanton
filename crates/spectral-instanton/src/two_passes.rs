//! One rate for two passes that lie next to each other.
//!
//! The rate of an orbit takes every mode across it as harmonic. Where the surface
//! has a second pass beside the first, one of these modes leads over a ridge into
//! the other valley. The orbits over the two passes then belong to one motion, and
//! neither their rates nor the sum of them is the rate.
//!
//! Here the coordinate `y` from pass to pass is quantum mechanical, and the steepest
//! descent is left for all others, `z`:
//!
//! ```text
//! S[z] = ½ ∮ |ż|² dτ − ln Tr T exp(−∮ H_y[z(τ)] dτ)
//! ```
//!
//! One path `z(τ)` serves both passes. Its second variation has the force of the mean
//! over `y` and the correlation of that force between two times. For a harmonic `y`
//! this is the rate of the orbit, and it stays finite where that orbit ends.
//!
//! The rigid motions are among the `z`. Only their mean over the period is fixed, so
//! what the molecule turns along the path is in the rate.
//!
//! The surface is asked at a few times and places of `y`. Between them it is a
//! polynomial, and across them it is of second order in the step of the path.

use std::f64::consts::PI;

use ndarray::{Array1, Array2, ArrayView2, Axis};

use crate::carried::{bofill, NodalCurvature};
use crate::cold::{system_motion, ColdSystem};
use crate::line::MolecularLine;
use crate::spectral::ExternalMotion;
use crate::step_error::{saddle_modes, Orbit};
use crate::uniform_rate::{CrossoverFamily, OwnOrbit};
use crate::{linalg, CallCounter, Pes, SiError};

/// Places of `y` where the surface is asked.
const PLACES: usize = 6;
/// Time steps of the coarser and of the finer of the two paths.
const STEPS: [usize; 2] = [48, 96];
/// Passes farther apart than this many points of `y` have a barrier so classical along `y`
/// that fewer steps do. They are at least so many, and no longer than this part of the
/// fastest vibration in radians.
const FAR_APART: f64 = 50.0;
const FEWEST: usize = 16;
const LONGEST_STEP: f64 = 0.4;
/// Spacing of `y` in units of the thermal length of one time step.
const SPACING: f64 = 0.6;
/// How far the places go beyond either pass, in units of the distance of the two and of
/// the width of the motion along `y` at the first. The larger one counts.
const MARGIN: f64 = 0.55;
/// [`Table::bent`] times this is in the bar. The surface to second order gives half of what a
/// floor that turns with a molecule does to the rate.
const BENT: f64 = 2.0;
const WIDTHS: f64 = 2.5;
/// Longest step of a component of the mass-weighted path, in `√m_e` bohr.
const LONGEST: f64 = 8.0;
/// The same between two rounds where the strip does not lead to the path.
const FOLLOWED: f64 = 3.0;
/// Step at which the path counts as found, and that at which the small strip has done
/// its part.
const FOUND: f64 = 0.05;
const NEAR: f64 = 1.0;
/// Times and places of the small strip that brings the path near its place. With fewer of
/// them the path is not found on some barriers with a ridge of 4 quanta or more.
const SMALL: [usize; 2] = [8, 6];
/// Rounds with the surface, and Newton steps between two of them. The steps also end after
/// so many in a row that are no shorter than [`SHORTER`] of the shortest before.
const ROUNDS: usize = 14;
const NEWTON: usize = 60;
const STALLED: usize = 12;
const SHORTER: f64 = 0.9;
/// While each step is shorter than this part of the one before, Newton's method keeps the
/// second variation, which takes most of the time.
const KEEPS: f64 = 0.3;
/// Largest weight of the ends of the range of `y`. What lies beyond has about this part
/// in the rate.
const END_WEIGHT: f64 = 1.0e-4;
/// `β/β_c` from which the rate over both passes comes from the path at that temperature.
/// Below, it comes from the one at this ratio, which is known at that to [`ANCHOR_CLOSE`]
/// after so many rounds. Where that is not found, a row down to [`LEAST_OWN_PATH`] still
/// tries its own.
const ANCHOR: f64 = 1.35;
const LEAST_OWN_PATH: f64 = 1.1;
/// A second path closer to the crossover. The rate is the mean over both from there on,
/// and half their difference is in the bar: it shows how far one path fixes the rates at
/// other temperatures.
const CLOSER_ANCHOR: f64 = 1.2;
const ANCHOR_CLOSE: f64 = 0.01;
const ANCHOR_ROUNDS: usize = 8;
/// Without an orbit the search for that path starts from waves of these sizes, in units of
/// the classical length of the barrier. An Eckart barrier 3 to 20 times as high as its own
/// frequency has an orbit of 2 to 6 there. The smallest comes first: one that is too small
/// goes back to rest, which shows, and one that is too large can lead to another path.
const WAVES: [f64; 3] = [2.0, 3.3, 5.5];
/// Error of `ln κ` for the choice of the straight line between the passes as `y`. A
/// line that is turned by the bend of one pass moved the rates of the test case by
/// 0.01 to 0.05.
const DIRECTION: f64 = 0.05;
/// Farthest and nearest an atom moves from one pass to the other, in bohr.
const REACH: [f64; 2] = [0.1, 3.0];
/// Energy of the flat place above the first pass from which it has no part in the rate
/// that would show, in units of the temperature and the zero-point energy of the motion
/// to it. The share of the rate over both goes down between the two.
const TOO_HIGH: [f64; 2] = [3.0, 4.0];
/// How far beyond the orbit its fourth order still says where the flat place is, in units
/// of the distance of the orbit from the saddle. The third order says it much farther.
const RESOLVED: f64 = 10.0;
/// How much lower than on the quartic the least curvature may be, in units of that at the
/// saddle: it was up to 0.32 lower on the molecules that were tried. The surface decides,
/// so the pointer has to point too often and not too rarely.
const DOUBT: f64 = 0.35;
/// Points around the flat place that fix it, half the distance from the first to the last
/// in units of the way from the saddle, the rounds that this may take, and the move
/// between two of them at which it is found.
const AROUND: usize = 5;
const AROUND_REACH: f64 = 0.25;
const AROUND_ROUNDS: usize = 8;
const AROUND_FOUND: f64 = 0.01;
/// Steps of the search for the second valley to the place that the pointer names, how far
/// it goes in units of that way, and the most gradients at one place.
const TO_POINTER: f64 = 4.0;
const VALLEY_REACH: f64 = 3.5;
const BEHIND_RIDGE: f64 = 3.0;
/// Energy, in hartree, by which a search on a soft way can stop beside a saddle.
const NEAR_ENERGY: f64 = 1.5e-4;
const VALLEY_GRADIENTS: usize = 8;
/// Distance from the floor of the valley at which the search goes on, that at which it
/// stands next to the saddle, and the slope that counts as none.
const ON_FLOOR: f64 = 0.3;
const ON_SADDLE: f64 = 0.03;
const LEVEL: f64 = 1.0e-6;
/// Energy, in hartree, below which a place counts as on the floor.
const NO_ENERGY: f64 = 1.0e-8;
/// Least curvature across the way that counts, in units of that along it at the saddle.
const SOFTEST: f64 = 0.02;
/// Difference in energy below which two passes are images of each other, in hartree.
const SAME_ENERGY: f64 = 1.0e-7;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn longest_move(shift: &[f64], roots: &[f64]) -> f64 {
    (shift.iter().zip(roots)).fold(0.0, |most, (v, root)| (v / root).abs().max(most))
}

fn weighted(x: &[f64], roots: &[f64]) -> Vec<f64> {
    x.iter().zip(roots).map(|(x, root)| x * root).collect()
}

fn roots_of(masses: &[f64]) -> Vec<f64> {
    masses.iter().map(|mass| mass.sqrt()).collect()
}

/// Mass-weighted displacements of the rigid motions of `x`, a row for each.
fn rigid_motions(x: &[f64], roots: &[f64], motion: ExternalMotion) -> Vec<Vec<f64>> {
    let mut out = Vec::new();
    if motion == ExternalMotion::None {
        return out;
    }
    for axis in 0..3 {
        let row = roots.iter().enumerate();
        out.push(
            row.map(|(i, m)| if i % 3 == axis { *m } else { 0.0 })
                .collect(),
        );
    }
    if matches!(motion, ExternalMotion::Molecule { .. }) {
        for axis in 0..3 {
            let (next, last) = ((axis + 1) % 3, (axis + 2) % 3);
            let mut row = vec![0.0; x.len()];
            for (atom, at) in x.chunks_exact(3).enumerate() {
                row[3 * atom + last] = roots[3 * atom] * at[next];
                row[3 * atom + next] = -roots[3 * atom] * at[last];
            }
            out.push(row);
        }
    }
    out
}

/// Adds the part of `v` across `basis` to it, at unit length. Returns the length.
fn extend(basis: &mut Vec<Vec<f64>>, mut v: Vec<f64>) -> f64 {
    for _pass in 0..2 {
        for q in basis.iter() {
            let c = dot(q, &v);
            v.iter_mut().zip(q).for_each(|(v, q)| *v -= c * q);
        }
    }
    let length = dot(&v, &v).sqrt();
    if length > 0.0 {
        v.iter_mut().for_each(|v| *v /= length);
        basis.push(v);
    }
    length
}

/// The rotation, by rows, that brings `x` closest to `onto` in mass-weighted
/// distance, with both centres of mass.
struct Placement {
    turn: [f64; 9],
    from: [f64; 3],
    to: [f64; 3],
}

impl Placement {
    fn new(
        x: &[f64],
        onto: &[f64],
        masses: &[f64],
        motion: ExternalMotion,
    ) -> Result<Self, SiError> {
        let mut own = Self {
            turn: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            from: [0.0; 3],
            to: [0.0; 3],
        };
        if motion == ExternalMotion::None {
            return Ok(own);
        }
        let total: f64 = masses.iter().step_by(3).sum();
        for (i, mass) in masses.iter().enumerate() {
            own.from[i % 3] += mass * x[i] / total;
            own.to[i % 3] += mass * onto[i] / total;
        }
        if motion == ExternalMotion::Periodic {
            return Ok(own);
        }
        let mut s = [0.0; 9];
        for (i, mass) in masses.iter().enumerate().step_by(3) {
            for a in 0..3 {
                for b in 0..3 {
                    s[3 * a + b] += mass * (x[i + a] - own.from[a]) * (onto[i + b] - own.to[b]);
                }
            }
        }
        // Horn's quaternion: the eigenvector of the largest eigenvalue.
        let [xx, xy, xz, yx, yy, yz, zx, zy, zz] = s;
        #[rustfmt::skip]
        let k = [
            xx + yy + zz, yz - zy, zx - xz, xy - yx,
            yz - zy, xx - yy - zz, xy + yx, zx + xz,
            zx - xz, xy + yx, yy - xx - zz, yz + zy,
            xy - yx, zx + xz, yz + zy, zz - xx - yy,
        ];
        let (_, vectors) = linalg::eigh(&k, 4)?;
        let [w, a, b, c] = [0, 1, 2, 3].map(|row| vectors[row * 4 + 3]);
        own.turn = [
            w * w + a * a - b * b - c * c,
            2.0 * (a * b - w * c),
            2.0 * (a * c + w * b),
            2.0 * (a * b + w * c),
            w * w - a * a + b * b - c * c,
            2.0 * (b * c - w * a),
            2.0 * (a * c - w * b),
            2.0 * (b * c + w * a),
            w * w - a * a - b * b + c * c,
        ];
        Ok(own)
    }

    fn turned(&self, v: &[f64]) -> Vec<f64> {
        if self.turn[0] == 1.0 && self.turn[4] == 1.0 && self.turn[8] == 1.0 {
            return v.to_vec();
        }
        (v.chunks_exact(3))
            .flat_map(|v| [0, 1, 2].map(|a| dot(&self.turn[3 * a..3 * a + 3], v)))
            .collect()
    }

    fn placed(&self, x: &[f64]) -> Vec<f64> {
        let centred: Vec<f64> = (x.iter().enumerate())
            .map(|(i, x)| x - self.from[i % 3])
            .collect();
        (self.turned(&centred).iter().enumerate())
            .map(|(i, x)| x + self.to[i % 3])
            .collect()
    }
}

/// The orbit of a row, with what its rate says about its energy.
#[derive(Clone)]
pub(crate) struct Probe {
    pub orbit: Orbit,
    pub beta: f64,
    /// Energy of the saddle above that of the orbit, in hartree.
    pub depth: f64,
}

/// Where the surface around an orbit says that a second pass or a shoulder lies.
#[derive(Clone, Debug)]
pub(crate) struct Pointer {
    pub start: Vec<f64>,
    /// Farthest move of an atom from the first pass, in bohr.
    pub distance: f64,
}

/// How flat a direction is, from 0 for one that the orbit describes to 1.
///
/// The rate of an orbit takes the modes across it as harmonic, with the curvature `own`
/// at the saddle. A place with the curvature `least` is flat for the motion at `β` where
/// its frequency lies below `2π/β`, and flat at any temperature where the curvature is
/// zero. A mode that is soft and harmonic is not flat, so `least` also counts against
/// half of `own`. Nothing jumps between the two ends.
pub(crate) fn flatness(least: f64, own: f64, beta: f64) -> f64 {
    let thermal = (2.0 * PI / beta).powi(2).min(0.5 * own);
    if thermal > 0.0 {
        (1.0 - least / thermal).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// 1 for a place low enough to have a part in the motion about the first pass, where the
/// curvature is `own`, and 0 for one too high. See [`TOO_HIGH`].
fn lowness(energy: f64, own: f64, beta: f64) -> f64 {
    let height = energy / (beta.recip() + 0.5 * own.sqrt());
    ((TOO_HIGH[1] - height) / (TOO_HIGH[1] - TOO_HIGH[0])).clamp(0.0, 1.0)
}

/// Looks for a second pass or a shoulder beside the saddle, without a call of the surface.
///
/// The energy along the orbit is that of the orbit and the kinetic energy, and its
/// equation of motion has the force. On the line from the saddle to the place where
/// the orbit crosses the barrier the potential, its slope and the Hessian at the
/// saddle give a polynomial of fourth order. It points to its second minimum, or without
/// one to the place where it rises least, or without an inflection to where it bends least.
pub(crate) fn pointer(
    system: &ColdSystem<'_>,
    hessian: &[f64],
    beta: f64,
    probe: &Probe,
) -> Result<Option<Pointer>, SiError> {
    // The orbit is that of its own temperature, and the row can be another.
    let row = beta;
    let beta = probe.beta;
    const POINTS: usize = 400;
    let motion = system_motion(system)?;
    let roots = roots_of(system.masses);
    let speed = |phi: f64| -> Result<(f64, Vec<f64>), SiError> {
        let map = probe.orbit.map.inverse(phi)?;
        let scale = 2.0 * PI / (beta * map.g);
        let v: Vec<f64> = (probe.orbit.derivative_mapped(phi, 1).iter().zip(&roots))
            .map(|(v, root)| v * root * scale)
            .collect();
        Ok((0.5 * dot(&v, &v), v))
    };
    let mut top = (0.0, 0.0);
    for i in 1..POINTS {
        let phi = PI * i as f64 / POINTS as f64;
        let kinetic = speed(phi)?.0;
        if kinetic > top.1 {
            top = (phi, kinetic);
        }
    }
    let (phi, kinetic) = top;
    if kinetic <= 0.0 {
        return Ok(None);
    }
    let map = probe.orbit.map.inverse(phi)?;
    let rate = 2.0 * PI / beta;
    let first = probe.orbit.derivative_mapped(phi, 1);
    let second = probe.orbit.derivative_mapped(phi, 2);
    let force: Vec<f64> = (0..first.len())
        .map(|i| roots[i] * (second[i] - first[i] * map.g_phi / map.g) * (rate / map.g).powi(2))
        .collect();
    let here = probe.orbit.at_mapped(phi);
    let place = Placement::new(&here, system.x_ts, system.masses, motion)?;
    let force = place.turned(&force);
    let shift: Vec<f64> = (place.placed(&here).iter().zip(system.x_ts))
        .map(|(x, own)| x - own)
        .collect();
    let mut shift = weighted(&shift, &roots);
    let mut basis = Vec::new();
    for v in rigid_motions(system.x_ts, &roots, motion) {
        extend(&mut basis, v);
    }
    for q in &basis {
        let c = dot(q, &shift);
        shift.iter_mut().zip(q).for_each(|(v, q)| *v -= c * q);
    }
    let modes = saddle_modes(system, motion, hessian)?;
    let Some((curvature, unstable)) = modes.iter().min_by(|(a, _), (b, _)| a.total_cmp(b)) else {
        return Ok(None);
    };
    // The path crosses the barrier a little beside its highest line.
    let along = dot(unstable, &shift);
    shift
        .iter_mut()
        .zip(unstable)
        .for_each(|(v, u)| *v -= along * u);
    let energy =
        kinetic - probe.depth - along * dot(unstable, &force) + 0.5 * along * along * curvature;
    let slope = dot(&force, &shift);
    let d = shift.len();
    let bent: f64 = (hessian.chunks_exact(d).zip(&shift))
        .map(|(row, v)| v * dot(row, &shift))
        .sum();
    let a2 = 0.5 * bent;
    let a3 = 4.0 * (energy - a2) - (slope - bent);
    let a4 = (slope - bent) - 3.0 * (energy - a2);
    if !(a2 > 0.0 && a3 != 0.0 && a4.is_finite()) {
        return Ok(None);
    }
    let square = dot(&shift, &shift);
    let own = 2.0 * a2 / square;
    let quartic = |a4: f64| -> (f64, f64) {
        let [ridge, inflection] = [32.0, 24.0].map(|part| 9.0 * a3 * a3 - part * a2 * a4);
        let far = if ridge > 0.0 {
            (3.0 * a3.abs() + ridge.sqrt()) / (8.0 * a4)
        } else if inflection > 0.0 {
            (3.0 * a3.abs() + inflection.sqrt()) / (12.0 * a4)
        } else {
            a3.abs() / (4.0 * a4)
        };
        (far, (2.0 * a2 - 0.75 * a3 * a3 / a4) / square)
    };
    // Without the fourth order: the one with which the place is just flat, and the start at
    // twice its distance, where that with which a second minimum begins has this.
    let unknown = 0.375 * a3 * a3 / a2;
    let (mut far, mut least) = quartic(a4.max(f64::MIN_POSITIVE));
    let mut order = a4;
    let unit = longest_move(&shift, &roots);
    if !(a4 > 0.0 && far < RESOLVED && far * unit >= REACH[0]) {
        order = unknown;
        (far, least) = quartic(unknown);
        far = far.max(a3.abs() / (4.0 * unknown));
    }
    // All of these places have the sign of `-a3`.
    let energy = far * far * (a2 + far * (far * order - a3.abs()));
    if order == unknown {
        far *= 2.0;
    }
    let distance = far * unit;
    // No row colder than the crossover misses a place that the one there finds: this energy is
    // an estimate, and that of the surface decides for each row.
    let warm = row.min(2.0 * PI / (-curvature).max(f64::MIN_POSITIVE).sqrt());
    if !(REACH[0]..=REACH[1]).contains(&distance)
        || least > (0.5 + DOUBT) * own
        || lowness(energy, own, warm) <= 0.0
    {
        return Ok(None);
    }
    let far = -a3.signum() * far;
    Ok(Some(Pointer {
        start: (system.x_ts.iter().zip(&shift).zip(&roots))
            .map(|((x, v), root)| x + far * v / root)
            .collect(),
        distance,
    }))
}

/// What a saddle found from a [`Pointer`] is.
pub(crate) enum Other {
    /// The first pass again, in its own place.
    Same,
    Second(Pass),
}

/// The second pass, turned onto the first, or the shoulder in its place.
#[derive(Clone, Debug)]
pub(crate) struct Pass {
    pub x: Vec<f64>,
    pub kind: Kind,
    /// Curvature of the first pass in the direction of this one.
    pub own: f64,
    /// Energy above the first pass, in hartree.
    pub energy: f64,
    /// Farthest move of an atom from the first pass, in bohr.
    pub distance: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Kind {
    Saddle,
    /// The first pass of a free molecule again in another place, such as its mirror image.
    /// The symmetry number of the saddle counts it, so each has half of the rate over both.
    Image,
    /// With the least curvature on the way there.
    Shoulder {
        least: f64,
    },
}

impl Pass {
    /// Share of the rate over both at `β`, by the surface alone, so that the rate of a row
    /// does not depend on how its orbit pointed here.
    pub fn share(&self, beta: f64) -> f64 {
        let flat = match self.kind {
            Kind::Saddle | Kind::Image => 1.0,
            Kind::Shoulder { least } => flatness(least, self.own, beta),
        };
        flat * lowness(self.energy, self.own, beta)
    }

    /// Whether the straight way from the first pass to this one stays low enough for one motion
    /// over both at `beta`.
    pub fn is_joined<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
    ) -> Result<bool, SiError> {
        let middle: Vec<f64> = (self.x.iter().zip(system.x_ts))
            .map(|(a, b)| 0.5 * (a + b))
            .collect();
        let height = pes.settled(&middle)?.0 - system.e_ts;
        Ok(lowness(height, self.own, beta) > 0.0)
    }
}

/// The saddle of a free molecule again in another place next to `x`, which a rotation, a
/// reflection or an exchange of equal atoms makes of the first one. The symmetry number counts
/// both, so only one that keeps the direction of the reaction is taken: one that swaps the
/// reactants with the products is not in that number.
///
/// A symmetry makes a saddle of a saddle, so the place is exact, and that of a search along a
/// soft mode is not. The closest to `x` is taken, no farther from it than the first saddle is.
/// With `beyond` it can also lie farther on in the direction of `x`: on a level floor a search
/// stops anywhere on the way.
///
/// Ten equal atoms have too many names to look at all of them. Close to `x` few of them fit,
/// so the look begins there. An error says that names were left at the distance where it got
/// to: whether the symmetry number counts the second saddle is then not known.
pub(crate) fn image(
    system: &ColdSystem<'_>,
    hessian: &[f64],
    x: &[f64],
    beyond: bool,
) -> Result<Option<Pass>, SiError> {
    /// Most steps through the names of the atoms at one distance from `x`.
    const NAMES: usize = 200_000;
    /// The first of these distances in bohr, and from one to the next.
    const CLOSE: f64 = 0.05;
    const WIDER: f64 = 4.0;
    /// Least move of an atom to another place, in bohr.
    const MOVED: f64 = 1.0e-2;
    if !system.molecule {
        return Ok(None);
    }
    let motion = system_motion(system)?;
    let modes = saddle_modes(system, motion, hessian)?;
    let Some((_, unstable)) = modes.iter().min_by(|(a, _), (b, _)| a.total_cmp(b)) else {
        return Ok(None);
    };
    let way = farthest(x, system.x_ts);
    let reach = if beyond { REACH[1] } else { way };
    let step: Vec<f64> = (unstable.iter().zip(roots_of(system.masses)))
        .map(|(u, root)| u / root)
        .collect();
    let apart = |x: &[f64], i: usize, j: usize| [0, 1, 2].map(|k| x[3 * i + k] - x[3 * j + k]);
    let distance = |x: &[f64], i: usize, j: usize| {
        let apart = apart(x, i, j);
        dot(&apart, &apart).sqrt()
    };
    // How the distance of two atoms changes along the reaction coordinate.
    let change = |i: usize, j: usize| {
        dot(&apart(system.x_ts, i, j), &apart(&step, i, j)) / distance(system.x_ts, i, j)
    };
    let atoms = x.len() / 3;
    let mut best: Option<(f64, Vec<f64>)> = None;
    let mut within = CLOSE.min(reach);
    loop {
        let mut taken = Vec::with_capacity(atoms);
        let mut next = 0;
        let mut all = false;
        // Every way to name the atoms of the second saddle, one after the other.
        for _ in 0..NAMES {
            let i = taken.len();
            if i == atoms {
                let forward: f64 = (0..atoms)
                    .flat_map(|i| (0..i).map(move |j| (i, j)))
                    .map(|(i, j)| change(i, j) * change(taken[i], taken[j]))
                    .sum();
                for side in [1.0, -1.0].into_iter().filter(|_| forward > 0.0) {
                    let mut other = vec![0.0; x.len()];
                    for (i, &name) in taken.iter().enumerate() {
                        other[3 * name] = side * system.x_ts[3 * i];
                        other[3 * name + 1..3 * name + 3]
                            .copy_from_slice(&system.x_ts[3 * i + 1..3 * i + 3]);
                    }
                    let place = Placement::new(&other, system.x_ts, system.masses, motion)?;
                    let other = place.placed(&other);
                    let off = farthest(&other, x);
                    let known = best.as_ref().map_or(within, |(off, _)| *off);
                    // A symmetry that the saddle has leaves it in its place.
                    let moved = farthest(&other, system.x_ts);
                    if off < known && moved > MOVED && (off <= way || off + 0.5 * way <= moved) {
                        best = Some((off, other));
                    }
                }
            }
            let fits = |other: &usize| {
                system.masses[3 * i] == system.masses[3 * other]
                    && !taken.contains(other)
                    && (0..i).all(|j| {
                        let there = distance(x, *other, taken[j]);
                        (distance(system.x_ts, i, j) - there).abs() < 2.0 * 3.0_f64.sqrt() * within
                    })
            };
            let found = if i < atoms {
                (next..atoms).find(fits)
            } else {
                None
            };
            match (found, taken.is_empty()) {
                (Some(other), _) => {
                    taken.push(other);
                    next = 0;
                }
                (None, true) => {
                    all = true;
                    break;
                }
                (None, false) => next = taken.pop().map_or(atoms, |last| last + 1),
            }
        }
        if !all {
            return Err(SiError::runtime(
                "the molecule has too many equal atoms to tell whether that place is the saddle \
                 again, which its symmetry number would count",
            ));
        }
        if best.is_some() || within >= reach {
            break;
        }
        within = (WIDER * within).min(reach);
    }
    best.map(|(_, x)| {
        Ok(Pass {
            own: Frame::new(system, &x)?.curvature(hessian)?,
            distance: farthest(&x, system.x_ts),
            x,
            kind: Kind::Image,
            energy: 0.0,
        })
    })
    .transpose()
}

/// Farthest move of an atom along an axis from one geometry to the other.
pub(crate) fn farthest(from: &[f64], to: &[f64]) -> f64 {
    (from.iter().zip(to)).fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()))
}

/// Whether the way from the saddle to `x` takes the molecule through or next to a line.
/// The pass on the other side of that line is then the saddle turned about it.
pub(crate) fn straightens(system: &ColdSystem<'_>, x: &[f64]) -> Result<bool, SiError> {
    for i in 0..=24 {
        let part = 0.05 * f64::from(i);
        let between: Vec<f64> = (system.x_ts.iter().zip(x))
            .map(|(a, b)| a + part * (b - a))
            .collect();
        if next_to_line(system, &between)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether the molecule is next to a line at `x`, for the bend that the saddle has.
fn next_to_line(system: &ColdSystem<'_>, x: &[f64]) -> Result<bool, SiError> {
    const NEXT_TO_LINE: f64 = 0.25;
    if !system.molecule {
        return Ok(false);
    }
    let own = MolecularLine::through(system.x_ts)?.off_axis;
    Ok(MolecularLine::through(x)?.off_axis < NEXT_TO_LINE * own)
}

/// What the saddle `x` is, to which the search from `start` in the second valley led.
pub(crate) fn compare(
    system: &ColdSystem<'_>,
    hessian: &[f64],
    x: &[f64],
    energy: f64,
    start: &[f64],
    pointer: &Pointer,
) -> Result<Other, SiError> {
    let motion = system_motion(system)?;
    let x = Placement::new(x, system.x_ts, system.masses, motion)?.placed(x);
    let away = |from: &[f64]| farthest(&x, from);
    let distance = away(system.x_ts);
    let energy = energy - system.e_ts;
    let equal = energy.abs() < SAME_ENERGY;
    // Along a soft mode the search can stop beside the first pass with its energy.
    if distance < 0.25 * pointer.distance || equal && distance < away(start) {
        return Ok(Other::Same);
    }
    if energy.abs() < NEAR_ENERGY {
        if let Some(image) = image(system, hessian, &x, equal)? {
            return Ok(Other::Second(image));
        }
    }
    Ok(Other::Second(Pass {
        own: Frame::new(system, &x)?.curvature(hessian)?,
        x,
        kind: Kind::Saddle,
        energy,
        distance,
    }))
}

/// Maps the value and the first `given` derivatives at the nodes to the values on the
/// grid, by one polynomial. Outside `range` it is the Taylor series at the end of that.
fn hermite(
    nodes: &[f64],
    grid: &[f64],
    given: usize,
    range: [f64; 2],
) -> Result<Array2<f64>, SiError> {
    let (first, last) = (nodes[0], nodes[nodes.len() - 1]);
    let (middle, half) = (0.5 * (first + last), 0.5 * (last - first));
    let size = nodes.len() * (given + 1);
    // Chebyshev polynomials with two derivatives in the scaled coordinate.
    let series = |x: f64| -> Vec<[f64; 3]> {
        let mut out: Vec<[f64; 3]> = vec![[1.0, 0.0, 0.0], [x, 1.0, 0.0]];
        for k in 2..size {
            let ([a, a1, a2], [b, b1, b2]) = (out[k - 1], out[k - 2]);
            out.push([
                2.0 * x * a - b,
                2.0 * a + 2.0 * x * a1 - b1,
                4.0 * a1 + 2.0 * x * a2 - b2,
            ]);
        }
        out.truncate(size);
        out
    };
    // The transposed system gives the map without an inverse.
    let mut transposed = vec![0.0; size * size];
    for (j, y) in nodes.iter().enumerate() {
        let at = series((y - middle) / half);
        for order in 0..=given {
            for (k, value) in at.iter().enumerate() {
                transposed[k * size + order * nodes.len() + j] = value[order];
            }
        }
    }
    let mut wanted = vec![0.0; size * grid.len()];
    for (g, y) in grid.iter().enumerate() {
        let inside = y.clamp(range[0], range[1]);
        let out = (y - inside) / half;
        let at = series((inside - middle) / half);
        for (k, value) in at.iter().enumerate() {
            let mut sum = value[0];
            if given > 0 {
                sum += out * value[1];
            }
            if given > 1 {
                sum += 0.5 * out * out * value[2];
            }
            wanted[k * grid.len() + g] = sum;
        }
    }
    let map = linalg::solve_columns(&transposed, size, &wanted, grid.len())?;
    let mut map = Array2::from_shape_vec((size, grid.len()), map)
        .map_err(|error| SiError::runtime(error.to_string()))?;
    for (row, mut entries) in map.outer_iter_mut().enumerate() {
        let scale = half.powi((row / nodes.len()) as i32);
        entries.iter_mut().for_each(|value| *value *= scale);
    }
    Ok(map.reversed_axes().as_standard_layout().into_owned())
}

/// The coordinates `y` and `z` about the middle between the passes.
struct Frame {
    middle: Vec<f64>,
    roots: Vec<f64>,
    along: Vec<f64>,
    /// Unit vectors of `z`, a row for each, the rigid motions first.
    across: Vec<Vec<f64>>,
    rigid: usize,
    motion: ExternalMotion,
    /// Mass-weighted distance of the passes.
    length: f64,
}

impl Frame {
    fn new(system: &ColdSystem<'_>, second: &[f64]) -> Result<Self, SiError> {
        let motion = system_motion(system)?;
        if motion == (ExternalMotion::Molecule { linear: true }) {
            return Err(SiError::runtime(
                "the rate over two passes needs a saddle that is not linear",
            ));
        }
        let roots = roots_of(system.masses);
        let middle: Vec<f64> = (system.x_ts.iter().zip(second))
            .map(|(a, b)| 0.5 * (a + b))
            .collect();
        let mut basis = Vec::new();
        for v in rigid_motions(&middle, &roots, motion) {
            extend(&mut basis, v);
        }
        let rigid = basis.len();
        let way: Vec<f64> = second.iter().zip(system.x_ts).map(|(b, a)| b - a).collect();
        let length = extend(&mut basis, weighted(&way, &roots));
        let d = roots.len();
        while basis.len() < d {
            let across = |axis: usize| 1.0 - basis.iter().map(|q| q[axis] * q[axis]).sum::<f64>();
            let axis = (0..d)
                .max_by(|a, b| across(*a).total_cmp(&across(*b)))
                .unwrap_or(0);
            let mut unit = vec![0.0; d];
            unit[axis] = 1.0;
            extend(&mut basis, unit);
        }
        let along = basis.remove(rigid);
        Ok(Self {
            middle: weighted(&middle, &roots),
            roots,
            along,
            across: basis,
            rigid,
            motion,
            length,
        })
    }

    fn width(&self) -> usize {
        self.across.len()
    }

    /// Curvature along `y` of the floor at a saddle with this Hessian.
    fn curvature(&self, hessian: &[f64]) -> Result<f64, SiError> {
        let free = &self.across[self.rigid..];
        let times = |v: &[f64]| -> Vec<f64> {
            (hessian.chunks_exact(v.len()))
                .map(|row| dot(row, v))
                .collect()
        };
        let along = times(&self.along);
        let images: Vec<Vec<f64>> = free.iter().map(|u| times(u)).collect();
        let across: Vec<f64> = (free.iter())
            .flat_map(|u| images.iter().map(|image| dot(u, image)))
            .collect();
        let mixed: Vec<f64> = free.iter().map(|u| dot(u, &along)).collect();
        let step = linalg::solve(&across, free.len(), &mixed)?;
        Ok(dot(&self.along, &along) - dot(&mixed, &step))
    }

    /// Cartesian coordinates at `y` and `z`.
    fn at(&self, y: f64, z: &[f64]) -> Vec<f64> {
        let mut q: Vec<f64> = (self.middle.iter().zip(&self.along))
            .map(|(q, e)| q + y * e)
            .collect();
        for (z, u) in z.iter().zip(&self.across) {
            q.iter_mut().zip(u).for_each(|(q, u)| *q += z * u);
        }
        q.iter()
            .zip(&self.roots)
            .map(|(q, root)| q / root)
            .collect()
    }

    fn z_of(&self, x: &[f64]) -> Vec<f64> {
        let shift: Vec<f64> = (weighted(x, &self.roots).iter().zip(&self.middle))
            .map(|(q, middle)| q - middle)
            .collect();
        self.across.iter().map(|u| dot(u, &shift)).collect()
    }
}

/// The way between the valleys along a direction: at each place on it the coordinates
/// across are where their force is zero.
struct Floor {
    frame: Frame,
    /// Mass-weighted, that of the saddle with the changes that the gradients give it.
    hessian: Vec<f64>,
    /// Coordinates and gradient of the last call, mass-weighted.
    last: (Vec<f64>, Vec<f64>),
    /// Least curvature that a step across divides by. In a softer mode, such as a twist,
    /// the force is noise, and where it is not the way hardly changes the energy.
    softest: f64,
}

/// A place on the floor.
struct OnFloor {
    y: f64,
    z: Vec<f64>,
    slope: f64,
    energy: f64,
    /// Whether the surface still falls to both sides, as next to a saddle.
    barrier: bool,
}

impl Floor {
    /// Takes the Hessian of the surface at `x`. An update leaves the softest modes, the
    /// twist of a planar saddle among them, too far off for a place away from it.
    fn measure<P: Pes>(
        &mut self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        x: &[f64],
    ) -> Result<(), SiError> {
        let gradient = pes.try_evaluate(x, 1, x.len(), 1)?.gradient;
        let gradient = gradient.unwrap_or_default();
        if gradient.len() != x.len() || gradient.iter().any(|value| !value.is_finite()) {
            return Err(SiError::runtime(
                "the surface returned no finite gradient at the shoulder",
            ));
        }
        let mut counter = CallCounter::default();
        let free = matches!(self.frame.motion, ExternalMotion::Molecule { .. });
        let masses = system.masses;
        let found = NodalCurvature::measured(pes, masses, free, x, &gradient, &mut counter)?;
        let (q, f) = NodalCurvature::weigh(x, &gradient, masses);
        self.last = (q, f);
        self.hessian = found.hessians.concat();
        Ok(())
    }

    /// Curvatures and modes of the Hessian across the direction, over all of `z`.
    fn modes_across(&self) -> Result<Vec<(f64, Vec<f64>)>, SiError> {
        let (d, rigid) = (self.frame.roots.len(), self.frame.rigid);
        let free = &self.frame.across[rigid..];
        let n = free.len();
        let across: Vec<f64> = (free.iter())
            .flat_map(|u| {
                let image: Vec<f64> = self
                    .hessian
                    .chunks_exact(d)
                    .map(|row| dot(row, u))
                    .collect();
                free.iter().map(move |v| dot(v, &image))
            })
            .collect();
        let (values, vectors) = linalg::eigh(&across, n)?;
        Ok((values.iter().enumerate())
            .map(|(mode, value)| {
                let mut z = vec![0.0; rigid];
                z.extend((0..n).map(|a| vectors[a * n + mode]));
                (*value, z)
            })
            .collect())
    }

    /// The place at `y`, from `z`. `None` where it was not found.
    fn at<P: Pes>(
        &mut self,
        pes: &mut P,
        y: f64,
        mut z: Vec<f64>,
        close: f64,
    ) -> Result<Option<OnFloor>, SiError> {
        let frame = &self.frame;
        let (d, free) = (frame.roots.len(), &frame.across[frame.rigid..]);
        for _ in 0..VALLEY_GRADIENTS {
            let x = frame.at(y, &z);
            let answer = pes.try_evaluate(&x, 1, d, 1)?;
            let energy = answer.energy.first().copied().unwrap_or(f64::NAN);
            let gradient = answer.gradient.unwrap_or_default();
            if gradient.len() != d || gradient.iter().any(|value| !value.is_finite()) {
                return Err(SiError::runtime(
                    "the surface returned no finite gradient on the way to the second pass",
                ));
            }
            let gradient: Vec<f64> = gradient
                .iter()
                .zip(&frame.roots)
                .map(|(g, root)| g / root)
                .collect();
            let q = weighted(&x, &frame.roots);
            let step: Vec<f64> = q.iter().zip(&self.last.0).map(|(a, b)| a - b).collect();
            let change: Vec<f64> = gradient
                .iter()
                .zip(&self.last.1)
                .map(|(a, b)| a - b)
                .collect();
            let sizes = [&self.last.1, &gradient].map(|g| dot(g, g).sqrt());
            bofill(&mut self.hessian, &step, &change, sizes[0], sizes[1]);
            let images: Vec<Vec<f64>> = (free.iter())
                .map(|u| {
                    self.hessian
                        .chunks_exact(d)
                        .map(|row| dot(row, u))
                        .collect()
                })
                .collect();
            let across: Vec<f64> = (free.iter())
                .flat_map(|u| images.iter().map(|image| dot(u, image)))
                .collect();
            let force: Vec<f64> = free.iter().map(|u| -dot(u, &gradient)).collect();
            let (values, vectors) = linalg::eigh(&across, free.len())?;
            let n = free.len();
            let mut step = vec![0.0; n];
            for (mode, value) in values.iter().enumerate() {
                let along: f64 = (0..n).map(|a| vectors[a * n + mode] * force[a]).sum();
                let part = along / value.abs().max(self.softest).copysign(*value);
                (0..n).for_each(|a| step[a] += part * vectors[a * n + mode]);
            }
            let largest = step.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
            let slope = dot(&frame.along, &gradient)
                + (step.iter().zip(&images))
                    .map(|(v, image)| v * dot(&frame.along, image))
                    .sum::<f64>();
            self.last = (q, gradient);
            if !largest.is_finite() {
                break;
            }
            let part = (LONGEST / largest).min(1.0);
            z[frame.rigid..]
                .iter_mut()
                .zip(&step)
                .for_each(|(z, step)| *z += part * step);
            // How much energy the rest of the way to the floor has, which a soft twist never
            // finishes and which a stiff mode has only next to it.
            let rest = 0.5 * dot(&force, &step).abs();
            if largest < close || rest < NO_ENERGY {
                let barrier = values[0] < 0.0;
                return Ok(Some(OnFloor {
                    y,
                    z,
                    slope,
                    energy,
                    barrier,
                }));
            }
        }
        Ok(None)
    }
}

/// Where the floor of a valley leads.
pub(crate) enum Valley {
    /// It only rises, and bends too little for a shoulder.
    Rises,
    /// Behind a ridge it stops falling about here.
    Second(Vec<f64>),
    Shoulder(Pass),
}

/// Where a line from the saddle leads.
enum Followed {
    To(Valley),
    /// Past the place where the floor bends least, which is this one.
    Flat {
        floor: Box<Floor>,
        place: Pass,
        /// Whether it bends more again behind it.
        inside: bool,
    },
}

/// Follows the floor in the direction of `pointer` to the place where it stops falling
/// behind a ridge, or to its shoulder. `hottest` is the smallest `β` of the rows.
pub(crate) fn second_valley<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    hessian: &[f64],
    pointer: &Pointer,
    hottest: f64,
) -> Result<Valley, SiError> {
    let (floor, start) = match follow(pes, system, hessian, &pointer.start, hottest)? {
        Followed::To(valley) => return Ok(valley),
        Followed::Flat { floor, place, .. } => (floor, place),
    };
    if let Some(found) = shoulder(pes, system, *floor, start.x, start.own, hottest)? {
        return Ok(found);
    }
    // The floor turns so much that no place bends least on the line to itself. The one on
    // the line along a mode of the saddle does not depend on what pointed there either.
    let start = along_a_mode(system, hessian, &pointer.start)?;
    Ok(match follow(pes, system, hessian, &start, hottest)? {
        Followed::To(valley) => valley,
        Followed::Flat { place, inside, .. } if inside => Valley::Shoulder(place),
        Followed::Flat { .. } => Valley::Rises,
    })
}

/// A place on the line along the mode of the saddle that is closest to the way to `x`, at
/// twice the width of its ground state.
fn along_a_mode(system: &ColdSystem<'_>, hessian: &[f64], x: &[f64]) -> Result<Vec<f64>, SiError> {
    let roots = roots_of(system.masses);
    let way: Vec<f64> = x.iter().zip(system.x_ts).map(|(a, b)| a - b).collect();
    let way = weighted(&way, &roots);
    let modes = saddle_modes(system, system_motion(system)?, hessian)?;
    let (curvature, mode) = (modes.iter())
        .filter(|(curvature, _)| *curvature > 0.0)
        .max_by(|(_, a), (_, b)| dot(a, &way).abs().total_cmp(&dot(b, &way).abs()))
        .ok_or_else(|| SiError::runtime("the saddle has no mode towards the shoulder"))?;
    let far = (2.0 / curvature.sqrt()).sqrt().copysign(dot(mode, &way));
    Ok((system.x_ts.iter().zip(mode).zip(&roots))
        .map(|((x, v), root)| x + far * v / root)
        .collect())
}

fn follow<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    hessian: &[f64],
    towards: &[f64],
    hottest: f64,
) -> Result<Followed, SiError> {
    let to = |valley: Valley| Ok(Followed::To(valley));
    let frame = Frame::new(system, towards)?;
    let (length, width) = (frame.length, frame.width());
    let own = frame.curvature(hessian)?;
    let start = (
        weighted(system.x_ts, &frame.roots),
        vec![0.0; frame.roots.len()],
    );
    let mut floor = Floor {
        frame,
        hessian: hessian.to_vec(),
        last: start,
        softest: SOFTEST * own.abs(),
    };
    let start = |y: f64, z: Vec<f64>| OnFloor {
        y,
        z,
        slope: 0.0,
        energy: system.e_ts,
        barrier: true,
    };
    let mut before = start(-1.5 * length, vec![0.0; width]);
    let mut last = start(-0.5 * length, vec![0.0; width]);
    let mut fell = false;
    let mut at_line = false;
    // The curvatures between two places, and the middle of these.
    let mut bends = vec![(own, last.y)];
    let mut least = (own, last.y, vec![0.0; width]);
    let between = |a: &OnFloor, b: &OnFloor, y: f64| -> Vec<f64> {
        let part = (y - a.y) / (b.y - a.y);
        a.z.iter()
            .zip(&b.z)
            .map(|(a, b)| a + part * (b - a))
            .collect()
    };
    let end = (VALLEY_REACH - 0.5) * length;
    let mut stride = length / TO_POINTER;
    // Once the floor falls behind a ridge, the second pass follows, also one far beyond the
    // place that the orbits point to.
    while last.y < end || fell && last.y < BEHIND_RIDGE * end {
        let y = last.y + stride;
        let Some(here) = floor.at(pes, y, between(&before, &last, y), ON_FLOOR)? else {
            stride *= 0.5;
            if stride < 0.2 * length / TO_POINTER {
                return Err(SiError::runtime("the way to the second pass was lost"));
            }
            continue;
        };
        let curvature = (here.slope - last.slope) / (here.y - last.y);
        bends.push((curvature, 0.5 * (here.y + last.y)));
        // What lies this high or behind it has no part in the motion about the first pass.
        // A flat place on the way here can have one, so the floor is not judged up there. A
        // step over a narrow valley ends on its far side, and the valley is on the way.
        let over_a_valley = fell && here.slope > 0.0;
        if !over_a_valley && lowness(here.energy - system.e_ts, own, hottest) <= 0.0 {
            break;
        }
        // What follows is the turn of the bend through the line, or the first pass turned
        // about it. The rate averaged over the bend has both.
        if next_to_line(system, &floor.frame.at(here.y, &here.z))? {
            at_line = true;
            break;
        }
        if curvature < least.0 {
            let y = 0.5 * (here.y + last.y);
            least = (curvature, y, between(&last, &here, y));
        }
        if !here.barrier {
            if fell || flatness(least.0, own, hottest) > 0.0 {
                return Err(SiError::runtime(
                    "the way along the shoulder leads down from the barrier",
                ));
            }
            return to(Valley::Rises);
        }
        if over_a_valley {
            // Onto the place where the slope is zero, from both sides.
            let mut sides = [last, here];
            for _ in 0..VALLEY_GRADIENTS {
                let [low, high] = &sides;
                let y = (low.y * high.slope - high.y * low.slope) / (high.slope - low.slope);
                let z = between(low, high, y);
                let Some(found) = floor.at(pes, y, z.clone(), ON_SADDLE)? else {
                    return to(Valley::Second(floor.frame.at(y, &z)));
                };
                let done = found.slope.abs() < LEVEL;
                let side = usize::from(found.slope > 0.0);
                if done {
                    return to(Valley::Second(floor.frame.at(y, &found.z)));
                }
                sides[side] = found;
            }
            let [low, high] = &sides;
            let nearer = if low.slope.abs() < high.slope {
                low
            } else {
                high
            };
            return to(Valley::Second(floor.frame.at(nearer.y, &nearer.z)));
        }
        fell |= here.slope < 0.0;
        // Beyond the place of the pointer, and as stiff as next to the saddle again.
        let over = !fell && here.y > 0.45 * length && curvature > 0.5 * own.max(2.0 * least.0);
        (before, last) = (last, here);
        if over {
            break;
        }
    }
    if fell {
        return to(Valley::Rises);
    }
    // The coarse steps see the least curvature a little too high.
    if flatness(least.0 - 0.25 * own, own, hottest) <= 0.0 || least.1 <= -0.5 * length {
        return to(Valley::Rises);
    }
    let (mut bend, mut y, z) = least;
    let i = bends.iter().position(|at| at.1 == y).unwrap_or(0);
    // A floor that bends less and less up to the line has its flat place on it.
    let inside = bends[i + 1..].iter().any(|at| at.0 > bend);
    if at_line && !inside {
        return to(Valley::Rises);
    }
    let three = bends.get(i.max(1) - 1..=i + 1);
    if let Some(&[(a, u), (b, v), (c, w)]) = three {
        // The lowest point of the parabola through three of them.
        let (left, right) = ((b - a) / (v - u), (c - b) / (w - v));
        let turn = (right - left) / (w - u);
        if turn > 0.0 {
            y = (0.5 * (u + v) - 0.5 * left / turn).clamp(u, w);
            bend = a + (y - u) * (left + turn * (y - v));
        }
    }
    let lost = || SiError::runtime("the shoulder beside the saddle was not found");
    let place = floor.at(pes, y, z, ON_SADDLE)?.ok_or_else(lost)?;
    let x = floor.frame.at(place.y, &place.z);
    let pass = Pass {
        distance: (x.iter().zip(system.x_ts)).fold(0.0_f64, |most, (a, b)| most.max((a - b).abs())),
        x,
        kind: Kind::Shoulder { least: bend },
        own,
        energy: place.energy - system.e_ts,
    };
    Ok(Followed::Flat {
        floor: Box::new(floor),
        place: pass,
        inside,
    })
}

/// The place where the floor rises least, or where it bends least if it bends upwards
/// everywhere. The direction to it is that of the floor, so it does not depend on what
/// pointed there. `None` where the direction does not settle.
fn shoulder<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    mut floor: Floor,
    mut x: Vec<f64>,
    own: f64,
    hottest: f64,
) -> Result<Option<Valley>, SiError> {
    const LOOKS: i32 = 400;
    for _ in 0..AROUND_ROUNDS {
        floor.frame = Frame::new(system, &x)?;
        floor.measure(pes, system, &x)?;
        let (length, width) = (floor.frame.length, floor.frame.width());
        let modes = floor.modes_across()?;
        let nodes: Vec<f64> = (0..AROUND)
            .map(|i| AROUND_REACH * (2.0 * i as f64 / (AROUND - 1) as f64 - 1.0))
            .collect();
        // From the middle, which is on the floor and has the Hessian, to both ends.
        let mut found: Vec<OnFloor> = Vec::new();
        for i in (0..=AROUND / 2).rev().chain(AROUND / 2 + 1..AROUND) {
            let near = if i < AROUND / 2 {
                found.first()
            } else {
                found.last()
            };
            let z = near.map_or(vec![0.0; width], |on| on.z.clone());
            let y = (0.5 + nodes[i]) * length;
            let Some(on) = floor.at(pes, y, z, ON_SADDLE)? else {
                return Ok(None);
            };
            found.insert(if i < AROUND / 2 { 0 } else { found.len() }, on);
        }
        let energy = found[AROUND / 2].energy - system.e_ts;
        if lowness(energy, own, hottest) <= 0.0 {
            return Ok(None);
        }
        if found.iter().any(|on| !on.barrier) {
            return Err(SiError::runtime(
                "the way along the shoulder leads down from the barrier",
            ));
        }
        // The slope as a polynomial through these places.
        let size = AROUND;
        let powers: Vec<f64> = (nodes.iter())
            .flat_map(|t| (0..size).map(move |k| t.powi(k as i32)))
            .collect();
        let slopes: Vec<f64> = found.iter().map(|on| on.slope).collect();
        let series = linalg::solve(&powers, size, &slopes)?;
        let slope = |t: f64| (0..size).map(|k| series[k] * t.powi(k as i32)).sum::<f64>();
        let bend = |t: f64| {
            (1..size)
                .map(|k| k as f64 * series[k] * t.powi(k as i32 - 1))
                .sum::<f64>()
                / length
        };
        let at = |i: i32| 1.2 * AROUND_REACH * f64::from(i) / f64::from(LOOKS);
        let lowest = (-LOOKS..=LOOKS)
            .min_by(|a, b| bend(at(*a)).total_cmp(&bend(at(*b))))
            .unwrap_or(0);
        let least = bend(at(lowest));
        let mut t = at(lowest);
        if least < 0.0 {
            t = at((lowest..=LOOKS)
                .find(|i| bend(at(*i)) >= 0.0)
                .unwrap_or(LOOKS));
        }
        let mut own_z = found
            .iter()
            .enumerate()
            .map(|(i, on)| {
                let weight: f64 = (0..size)
                    .filter(|j| *j != i)
                    .map(|j| (t - nodes[j]) / (nodes[i] - nodes[j]))
                    .product();
                (weight, on)
            })
            .fold(vec![0.0; width], |mut sum, (weight, on)| {
                sum.iter_mut()
                    .zip(&on.z)
                    .for_each(|(s, z)| *s += weight * z);
                sum
            });
        // What is left along a mode as soft as a twist would tilt the next direction, and
        // grow from round to round.
        for (value, mode) in &modes {
            let part = dot(mode, &own_z);
            if 0.5 * value.abs() * part * part < NO_ENERGY {
                own_z.iter_mut().zip(mode).for_each(|(z, u)| *z -= part * u);
            }
        }
        x = floor.frame.at((0.5 + t) * length, &own_z);
        if next_to_line(system, &x)? {
            return Ok(Some(Valley::Rises));
        }
        if t.abs() > AROUND_FOUND {
            continue;
        }
        if slope(t) < 0.0 {
            return Ok(Some(Valley::Second(x)));
        }
        let distance =
            (x.iter().zip(system.x_ts)).fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()));
        return Ok(Some(Valley::Shoulder(Pass {
            x,
            kind: Kind::Shoulder { least },
            own,
            energy,
            distance,
        })));
    }
    Ok(None)
}

/// The surface at the nodes: a row of places of `y` for each time.
///
/// The Hessians are measured wherever the path goes. The unstable mode of a cold path is
/// as soft as the error of Hessians that an update carries there.
struct Strip<'a> {
    frame: &'a Frame,
    system: &'a ColdSystem<'a>,
    /// Energies count from here.
    zero: f64,
    times: usize,
    places: Vec<f64>,
    /// The path in half the period in equal steps, and at the times.
    path: Array2<f64>,
    z: Vec<Vec<f64>>,
    energy: Vec<f64>,
    /// Mass-weighted gradients and Hessians.
    gradient: Vec<Vec<f64>>,
    hessian: Vec<Vec<f64>>,
    /// Hessians that were asked for.
    asked: u64,
}

impl<'a> Strip<'a> {
    fn new(
        system: &'a ColdSystem<'a>,
        frame: &'a Frame,
        width: f64,
        [times, places]: [usize; 2],
    ) -> Self {
        let half = 0.5 * frame.length + (MARGIN * frame.length).max(WIDTHS * width);
        let places = (0..places)
            .map(|k| -half * (PI * (k as f64 + 0.5) / places as f64).cos())
            .collect();
        Self {
            frame,
            system,
            zero: system.e_ts,
            times,
            places,
            path: Array2::zeros((0, 0)),
            z: Vec::new(),
            energy: Vec::new(),
            gradient: Vec::new(),
            hessian: Vec::new(),
            asked: 0,
        }
    }

    /// The angles of the period at which the surface is asked.
    fn angles(&self) -> impl DoubleEndedIterator<Item = f64> + '_ {
        (0..self.times).map(|j| PI * (j as f64 + 0.5) / self.times as f64)
    }

    /// Asks the surface along `path` at the times.
    fn ask<P: Pes>(&mut self, pes: &mut P, path: Array2<f64>) -> Result<(), SiError> {
        let z = cosines_at(&path, self.angles());
        let d = self.frame.roots.len();
        let count = self.times * self.places.len();
        let points: Vec<f64> = (z.iter())
            .flat_map(|z| self.places.iter().flat_map(|y| self.frame.at(*y, z)))
            .collect();
        let answer = pes.try_evaluate(&points, count, d, 1)?;
        let gradient = answer.gradient.unwrap_or_default();
        if answer.energy.len() != count || gradient.len() != points.len() {
            return Err(SiError::runtime(
                "the surface returned no energies and gradients between the two passes",
            ));
        }
        if (answer.energy.iter().chain(&gradient)).any(|value| !value.is_finite()) {
            return Err(SiError::runtime(
                "the surface returned an energy or a gradient between the two passes that is not \
                 finite",
            ));
        }
        let (_, f) = NodalCurvature::weigh(&points, &gradient, self.system.masses);
        let f = f.chunks_exact(d).map(<[f64]>::to_vec).collect();
        let mut counter = CallCounter::default();
        let free = matches!(self.frame.motion, ExternalMotion::Molecule { .. });
        let masses = self.system.masses;
        let found = NodalCurvature::measured(pes, masses, free, &points, &gradient, &mut counter)?;
        self.hessian = found.hessians;
        self.asked += count as u64;
        self.energy = answer.energy.iter().map(|e| e - self.zero).collect();
        (self.path, self.z, self.gradient) = (path, z, f);
        Ok(())
    }

    /// Curvature along `y` at the first and the last place, the largest of all times.
    fn ends(&self) -> [f64; 2] {
        [0, self.places.len() - 1].map(|place| {
            let nodes = self.hessian.iter().skip(place).step_by(self.places.len());
            nodes
                .map(|h| {
                    let e = &self.frame.along;
                    let d = e.len();
                    (h.chunks_exact(d).zip(e))
                        .map(|(row, e_a)| e_a * dot(row, e))
                        .sum()
                })
                .fold(f64::NEG_INFINITY, f64::max)
        })
    }
}

/// The surface on a grid of `y` at the steps of half the period, to second order in
/// the step of the path from `z`.
struct Table {
    beta: f64,
    steps: usize,
    y: Vec<f64>,
    z: Array2<f64>,
    /// Rows are the steps, columns the grid, and then the components of `z`.
    v: Array2<f64>,
    g: Vec<Array2<f64>>,
    h: Vec<Array2<f64>>,
    kinetic: Array2<f64>,
}

impl Table {
    /// With `coarse` the potential leaves out the curvature along `y` at the places and
    /// the force its slope. What this changes is the error of the interpolation.
    fn new(
        strip: &Strip<'_>,
        beta: f64,
        steps: usize,
        y: &[f64],
        coarse: bool,
    ) -> Result<Self, SiError> {
        let k = strip.frame.width();
        let (times, places) = (strip.times, strip.places.len());
        let order = usize::from(!coarse);
        let range = [strip.places[0], strip.places[places - 1]];
        let maps = [
            hermite(&strip.places, y, 1 + order, range)?,
            hermite(&strip.places, y, order, range)?,
            hermite(&strip.places, y, 0, range)?,
        ];
        let half = steps / 2;
        let theta = |i: usize| PI * i as f64 / half as f64;
        let z = Array2::from_shape_vec(
            (half + 1, k),
            cosines_at(&strip.path, (0..=half).map(theta)).concat(),
        )
        .map_err(|error| SiError::runtime(error.to_string()))?;
        let frame = strip.frame;
        let d = frame.roots.len();
        // Along `y`, across it, and mixed, of the Hessian at each node.
        let parts: Vec<(f64, Vec<f64>, Vec<f64>)> = (strip.hessian.iter())
            .map(|h| {
                let times =
                    |v: &[f64]| -> Vec<f64> { h.chunks_exact(d).map(|row| dot(row, v)).collect() };
                let along = times(&frame.along);
                let mixed = frame.across.iter().map(|u| dot(u, &along)).collect();
                let images: Vec<Vec<f64>> = frame.across.iter().map(|u| times(u)).collect();
                let across = (frame.across.iter())
                    .flat_map(|u| images.iter().map(|image| dot(u, image)))
                    .collect();
                (dot(&frame.along, &along), mixed, across)
            })
            .collect();
        // `value` gives the entries of one node, for each derivative along `y`.
        let on_grid =
            |map: &Array2<f64>, width: usize, value: &dyn Fn(usize, usize) -> Vec<f64>| {
                let given = map.ncols() / places;
                (0..times)
                    .map(|time| {
                        let mut nodes = Array2::zeros((map.ncols(), width));
                        for order in 0..given {
                            for place in 0..places {
                                let row = value(order, time * places + place);
                                let mut entries = nodes.row_mut(order * places + place);
                                entries.assign(&Array1::from_vec(row));
                            }
                        }
                        map.dot(&nodes)
                    })
                    .collect::<Vec<Array2<f64>>>()
            };
        let project = |v: &[f64]| -> Vec<f64> { frame.across.iter().map(|u| dot(u, v)).collect() };
        let v = on_grid(&maps[0], 1, &|order, node| {
            vec![match order {
                0 => strip.energy[node],
                1 => dot(&frame.along, &strip.gradient[node]),
                _ => parts[node].0,
            }]
        });
        let g = on_grid(&maps[1], k, &|order, node| match order {
            0 => project(&strip.gradient[node]),
            _ => parts[node].1.clone(),
        });
        let h = on_grid(&maps[2], k * k, &|_, node| parts[node].2.clone());
        let (v, g, h) = if times == 1 {
            let same = |a: &[Array2<f64>]| vec![a[0].clone(); half + 1];
            (same(&v), same(&g), same(&h))
        } else {
            let [v, g, h] = in_time(strip, [&v, &g, &h], &z, !coarse)?;
            (v, g, h)
        };
        let mut table = Array2::zeros((half + 1, y.len()));
        for (mut row, v) in table.outer_iter_mut().zip(&v) {
            row.assign(&v.column(0));
        }
        Ok(Self {
            beta,
            steps,
            y: y.to_vec(),
            z,
            v: table,
            g,
            h,
            kinetic: kinetic(y, beta / steps as f64),
        })
    }

    fn step(&self) -> f64 {
        self.beta / self.steps as f64
    }

    /// Potential and force across `y` at step `i` of half the period.
    fn at(&self, i: usize, z: ArrayView2<'_, f64>) -> (Array1<f64>, Array2<f64>) {
        let k = z.ncols();
        let shift = &z.row(i) - &self.z.row(i);
        let mut v = self.v.row(i).to_owned();
        let mut g = self.g[i].clone();
        for (n, h) in self.h[i].outer_iter().enumerate() {
            for a in 0..k {
                let bent: f64 = (0..k).map(|b| h[a * k + b] * shift[b]).sum();
                v[n] += shift[a] * (g[[n, a]] + 0.5 * bent);
            }
            for a in 0..k {
                let bent: f64 = (0..k).map(|b| h[a * k + b] * shift[b]).sum();
                g[[n, a]] += bent;
            }
        }
        (v, g)
    }
}

impl Table {
    /// What the bend of the floor between the passes does to the logarithm of the rate, beyond
    /// the second order that the fluctuations across `y` take along, for the path at rest `z`.
    ///
    /// The strip is straight. Where the floor turns away from it, as that of a twist by a large
    /// angle, the energy at each place falls by `g·h⁻¹·g/2` on the way to it. One path across
    /// `y` cannot follow, so its rate is too low by this.
    fn bent(&self, z: &Array2<f64>, rigid: usize) -> Result<f64, SiError> {
        let k = z.ncols();
        let free = k - rigid;
        let (v, g) = self.at(0, z.view());
        let least = v.iter().copied().fold(f64::INFINITY, f64::min);
        let weight = v.mapv(|v| (-self.beta * (v - least)).exp());
        let weight = &weight / weight.sum();
        let mut on_floor = 0.0;
        let (mut mean, mut curvature, mut second) = (
            vec![0.0; free],
            vec![0.0; free * free],
            vec![0.0; free * free],
        );
        for (n, (g, h)) in g.outer_iter().zip(self.h[0].outer_iter()).enumerate() {
            let g: Vec<f64> = g.iter().skip(rigid).copied().collect();
            let h: Vec<f64> = (0..free * free)
                .map(|e| h[(rigid + e / free) * k + rigid + e % free])
                .collect();
            let fall = 0.5 * dot(&g, &linalg::solve(&h, free, &g)?);
            on_floor += weight[n] * (self.beta * fall).exp();
            for a in 0..free {
                mean[a] += weight[n] * g[a];
                for b in 0..free {
                    curvature[a * free + b] += weight[n] * h[a * free + b];
                    second[a * free + b] += weight[n] * (h[a * free + b] - self.beta * g[a] * g[b]);
                }
            }
        }
        for a in 0..free {
            for b in 0..free {
                second[a * free + b] += self.beta * mean[a] * mean[b];
            }
        }
        let taken =
            0.5 * (linalg::lu_logabs(&curvature, free)? - linalg::lu_logabs(&second, free)?);
        let bent = on_floor.ln() - taken;
        if bent.is_finite() {
            Ok(bent)
        } else {
            Err(SiError::runtime(
                "the way from pass to pass bends too much for one path",
            ))
        }
    }
}

/// First and second derivatives of an even function of the angle at equal steps of half
/// the period, from its values there.
fn slopes(half: usize) -> [Array2<f64>; 2] {
    let at = |i: usize| PI * i as f64 / half as f64;
    let share = |i: usize| if i == 0 || i == half { 0.5 } else { 1.0 };
    [1, 2].map(|order| {
        Array2::from_shape_fn((half + 1, half + 1), |(i, j)| {
            let sum: f64 = (1..=half)
                .map(|m| {
                    let wave = m as f64;
                    let own = share(m) * (wave * at(j)).cos();
                    if order == 1 {
                        -wave * own * (wave * at(i)).sin()
                    } else {
                        -wave * wave * own * (wave * at(i)).cos()
                    }
                })
                .sum();
            2.0 * share(j) * sum / half as f64
        })
    })
}

/// Potential, force and curvature across `y` at the steps of half the period, from those
/// at the times of the strip. `sloped` takes the slopes along the path from the force and
/// the curvature.
fn in_time(
    strip: &Strip<'_>,
    [v, g, h]: [&[Array2<f64>]; 3],
    z: &Array2<f64>,
    sloped: bool,
) -> Result<[Vec<Array2<f64>>; 3], SiError> {
    let (times, half, k, n) = (strip.times, z.nrows() - 1, z.ncols(), v[0].nrows());
    let cosines: Vec<f64> = strip.angles().map(f64::cos).rev().collect();
    let grid: Vec<f64> = (0..=half)
        .map(|i| (PI * i as f64 / half as f64).cos())
        .collect();
    let map = |given| hermite(&cosines, &grid, given, [-1.0, 1.0]);
    let [first, second] = slopes(strip.path.nrows() - 1);
    let bent = first.dot(&strip.path);
    // The speed of the path is odd in time, so over the sine it is even.
    let mut even = second.dot(&strip.path);
    let last = even.nrows() - 1;
    for i in 1..last {
        let sine = (PI * i as f64 / last as f64).sin();
        even.row_mut(i).assign(&(&bent.row(i) / sine));
    }
    let end = -&even.row(last);
    even.row_mut(last).assign(&end);
    let speed = cosines_at(&even, strip.angles());
    let summed = |map: &Array2<f64>, of: &dyn Fn(usize) -> Array2<f64>| -> Vec<Array2<f64>> {
        let nodes: Vec<Array2<f64>> = (0..map.ncols()).map(of).collect();
        (map.outer_iter())
            .map(|row| {
                let mut sum = Array2::zeros(nodes[0].raw_dim());
                row.iter()
                    .zip(&nodes)
                    .for_each(|(w, node)| sum.scaled_add(*w, node));
                sum
            })
            .collect()
    };
    let (plain, twice) = (map(0)?, map(usize::from(sloped))?);
    // The nodes go up in the cosine, and the times go down.
    let time = |column: usize| times - 1 - column % times;
    let v = summed(&twice, &|column| {
        let j = time(column);
        if column < times {
            v[j].clone()
        } else {
            let slope = g[j].dot(&Array1::from_vec(speed[j].clone()));
            -slope.insert_axis(Axis(1))
        }
    });
    let g = summed(&twice, &|column| {
        let j = time(column);
        if column < times {
            g[j].clone()
        } else {
            Array2::from_shape_fn((n, k), |(a, b)| {
                -(0..k)
                    .map(|c| h[j][[a, b * k + c]] * speed[j][c])
                    .sum::<f64>()
            })
        }
    });
    let h = summed(&plain, &|column| h[time(column)].clone());
    Ok([v, g, h])
}

/// `exp(−dτ p²/2)` between the points of an even grid with walls beyond its ends.
fn kinetic(y: &[f64], step: f64) -> Array2<f64> {
    let n = y.len();
    let spacing = y[1] - y[0];
    let waves = Array2::from_shape_fn((n, n), |(a, k)| {
        (2.0 / (n as f64 + 1.0)).sqrt() * (PI * ((a + 1) * (k + 1)) as f64 / (n as f64 + 1.0)).sin()
    });
    let mut damped = waves.clone();
    for (k, mut column) in damped.axis_iter_mut(Axis(1)).enumerate() {
        let momentum = PI * (k as f64 + 1.0) / ((n as f64 + 1.0) * spacing);
        let factor = (-0.5 * step * momentum * momentum).exp();
        column.iter_mut().for_each(|value| *value *= factor);
    }
    damped.dot(&waves.t())
}

/// A product of positive matrices with the logarithm of what was taken out of it.
#[derive(Clone)]
struct Scaled {
    matrix: Array2<f64>,
    log: f64,
}

impl Scaled {
    fn one(n: usize) -> Self {
        Self {
            matrix: Array2::eye(n),
            log: 0.0,
        }
    }

    fn new(matrix: Array2<f64>, log: f64) -> Self {
        let largest = matrix.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
        Self {
            matrix: matrix / largest,
            log: log + largest.ln(),
        }
    }
}

/// The action of a path with its derivatives.
struct Variation {
    action: f64,
    /// Over the steps and components of the full period.
    gradient: Array2<f64>,
    /// Rows of the second variation for the steps of half the period, by the
    /// difference to a step of the full period.
    second: Vec<Vec<Array2<f64>>>,
    /// Weight of the places of `y` at the steps of half the period.
    weight: Array2<f64>,
    /// Mean of the curvature across `y` at these steps.
    curvature: Vec<Array2<f64>>,
}

/// Index of a step of the full period in the half one.
fn folded(i: usize, steps: usize) -> usize {
    let i = i % steps;
    i.min(steps - i)
}

impl Table {
    /// The factors `exp(−dτ V/2) K exp(−dτ V/2)` from each step to the next.
    fn factors(&self, v: &[Array1<f64>]) -> Vec<Array2<f64>> {
        let damp: Vec<Array1<f64>> = v
            .iter()
            .map(|v| v.mapv(|v| (-0.5 * self.step() * v).exp()))
            .collect();
        (0..self.steps)
            .map(|i| {
                let left = &damp[folded(i, self.steps)];
                let right = &damp[folded(i + 1, self.steps)];
                let mut out = self.kinetic.clone();
                for (a, mut row) in out.outer_iter_mut().enumerate() {
                    row.iter_mut()
                        .zip(right)
                        .for_each(|(v, right)| *v *= left[a] * right);
                }
                out
            })
            .collect()
    }

    fn stretch(&self, z: ArrayView2<'_, f64>) -> f64 {
        // Both halves of the period.
        2.0 * (0..self.steps / 2)
            .map(|i| (&z.row(i + 1) - &z.row(i)).mapv(|v| v * v).sum())
            .sum::<f64>()
    }

    /// The action of `z`, the path of half the period, at another period with the same
    /// course.
    fn action(&self, z: ArrayView2<'_, f64>, beta: f64) -> f64 {
        let step = beta / self.steps as f64;
        let other = Self {
            beta,
            kinetic: kinetic(&self.y, step),
            v: self.v.clone(),
            g: Vec::new(),
            h: Vec::new(),
            z: self.z.clone(),
            y: self.y.clone(),
            steps: self.steps,
        };
        let v: Vec<Array1<f64>> = (0..=self.steps / 2).map(|i| self.at(i, z).0).collect();
        let factors = other.factors(&v);
        let mut product = Scaled::one(self.y.len());
        for factor in &factors {
            product = Scaled::new(product.matrix.dot(factor), product.log);
        }
        self.stretch(z) / (2.0 * step) - product.matrix.diag().sum().ln() - product.log
    }

    fn vary(&self, z: ArrayView2<'_, f64>) -> Variation {
        self.varied(z, true)
    }

    /// Without `all` the second variation stays empty.
    fn varied(&self, z: ArrayView2<'_, f64>, all: bool) -> Variation {
        let (steps, half, k, n) = (self.steps, self.steps / 2, z.ncols(), self.y.len());
        let step = self.step();
        let (v, g): (Vec<_>, Vec<_>) = (0..=half).map(|i| self.at(i, z)).unzip();
        let factors = self.factors(&v);
        let mut before = vec![Scaled::one(n)];
        for (i, factor) in factors.iter().enumerate() {
            let last = &before[i];
            before.push(Scaled::new(last.matrix.dot(factor), last.log));
        }
        let mut after = vec![Scaled::one(n)];
        for factor in factors.iter().rev() {
            let last = &after[after.len() - 1];
            after.push(Scaled::new(factor.dot(&last.matrix), last.log));
        }
        after.reverse();
        let whole = &before[steps];
        let trace = whole.matrix.diag().sum();
        let log_trace = trace.ln() + whole.log;
        let mut weight = Array2::zeros((half + 1, n));
        for i in 0..=half {
            let scale = (after[i].log + before[i].log - log_trace).exp();
            for a in 0..n {
                weight[[i, a]] = scale * after[i].matrix.row(a).dot(&before[i].matrix.column(a));
            }
        }
        let force: Vec<Array1<f64>> = (0..=half).map(|i| weight.row(i).dot(&g[i])).collect();
        let curvature: Vec<Array2<f64>> = (0..=half)
            .map(|i| {
                let mean = weight.row(i).dot(&self.h[i]).to_vec();
                Array2::from_shape_vec((k, k), mean).unwrap_or_else(|_| Array2::zeros((k, k)))
            })
            .collect();
        let path = |i: usize| z.row(folded(i, steps));
        let mut gradient = Array2::zeros((steps, k));
        for i in 0..steps {
            let bend = &path(i) * 2.0 - path(i + 1) - path(i + steps - 1);
            let row = bend / step + &force[folded(i, steps)] * step;
            gradient.row_mut(i).assign(&row);
        }
        let rows = if all { half + 1 } else { 0 };
        let mut second = vec![vec![Array2::zeros((k, k)); steps]; rows];
        for i in 0..rows {
            let mut own = &curvature[i] * step;
            for a in 0..n {
                let g = g[i].row(a);
                for b in 0..k {
                    for c in 0..k {
                        own[[b, c]] -= step * step * weight[[i, a]] * g[b] * g[c];
                    }
                }
            }
            for b in 0..k {
                own[[b, b]] += 2.0 / step;
                for c in 0..k {
                    own[[b, c]] += step * step * force[i][b] * force[i][c];
                }
            }
            second[i][0] = own;
            // The path is the same forth and back, so the steps `i` and `j` have the block of
            // `steps - j` and `steps - i`.
            let mut between = Scaled::one(n);
            for j in i + 1..=(steps - i).min(steps - 1) {
                between = Scaled::new(between.matrix.dot(&factors[j - 1]), between.log);
                let scale = (between.log + after[j].log + before[i].log - log_trace).exp();
                let back = after[j].matrix.dot(&before[i].matrix);
                let mut both = &back.t() * &between.matrix;
                both *= scale;
                let other = folded(j, steps);
                let mut found = g[i].t().dot(&both).dot(&g[other]);
                for b in 0..k {
                    for c in 0..k {
                        found[[b, c]] -= force[i][b] * force[other][c];
                    }
                }
                found *= -step * step;
                if j == i + 1 || j + 1 == steps + i {
                    let twice = if steps == 2 { 2.0 } else { 1.0 };
                    (0..k).for_each(|b| found[[b, b]] -= twice / step);
                }
                if j <= half {
                    second[j][steps - (j - i)] = found.t().to_owned();
                }
                if j >= half {
                    second[steps - j][j - i] = found.t().to_owned();
                }
                second[i][j - i] = found;
            }
        }
        // The rows of the second half are those of the first in the other direction, so
        // what is still missing is the part from a step back over the start.
        Variation {
            action: self.stretch(z) / (2.0 * step) - log_trace,
            gradient,
            second,
            weight,
            curvature,
        }
    }
}

impl Variation {
    fn width(&self) -> usize {
        self.gradient.ncols()
    }

    fn steps(&self) -> usize {
        self.gradient.nrows()
    }

    /// The second variation for paths that are even or odd in time, row-major over the
    /// steps of half the period and the components, with orthonormal waves.
    fn sector(&self, even: bool) -> (Vec<f64>, Vec<usize>) {
        let (steps, k) = (self.steps(), self.width());
        let half = steps / 2;
        let places: Vec<usize> = if even {
            (0..=half).collect()
        } else {
            (1..half).collect()
        };
        let size = places.len() * k;
        let mut out = vec![0.0; size * size];
        let ends = |i: usize| i == 0 || i == half;
        for (row, &i) in places.iter().enumerate() {
            for (column, &j) in places.iter().enumerate() {
                let forth = &self.second[i][(j + steps - i) % steps];
                let back = &self.second[i][(2 * steps - j - i) % steps];
                let (forth_part, back_part) = match (even, ends(i), ends(j)) {
                    (true, true, true) => (1.0, 0.0),
                    (true, false, false) => (1.0, 1.0),
                    (true, ..) => (0.5_f64.sqrt(), 0.5_f64.sqrt()),
                    (false, ..) => (1.0, -1.0),
                };
                for a in 0..k {
                    for b in 0..k {
                        out[(row * k + a) * size + column * k + b] =
                            forth_part * forth[[a, b]] + back_part * back[[a, b]];
                    }
                }
            }
        }
        for a in 0..size {
            for b in 0..a {
                let mean = 0.5 * (out[a * size + b] + out[b * size + a]);
                out[a * size + b] = mean;
                out[b * size + a] = mean;
            }
        }
        (out, places)
    }
}

/// Weights of the steps of half the period in the orthonormal even waves.
fn even_weight(i: usize, steps: usize) -> f64 {
    if i == 0 || 2 * i == steps {
        1.0
    } else {
        std::f64::consts::SQRT_2
    }
}

/// Unit vectors of the mean of each rigid motion over the period, in the even waves.
fn fixed_means(rigid: usize, k: usize, steps: usize) -> Vec<Vec<f64>> {
    (0..rigid)
        .map(|axis| {
            let mut v = vec![0.0; (steps / 2 + 1) * k];
            for i in 0..=steps / 2 {
                v[i * k + axis] = even_weight(i, steps) / (steps as f64).sqrt();
            }
            v
        })
        .collect()
}

/// Takes the unit vectors `fixed` out of the symmetric `a` and gives them the value
/// `shift`.
fn hold(a: &mut [f64], fixed: &[Vec<f64>], shift: f64) {
    for v in fixed {
        let n = v.len();
        let image: Vec<f64> = a.chunks_exact(n).map(|row| dot(row, v)).collect();
        let own = dot(v, &image);
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] += (own + shift) * v[i] * v[j] - v[i] * image[j] - image[i] * v[j];
            }
        }
    }
}

/// The path in half the period on the table alone, by Newton's method.
fn newton(table: &Table, start: &Array2<f64>, rigid: usize) -> Result<Array2<f64>, SiError> {
    let mut z = start.clone();
    let mut known = None;
    let [mut before, mut shortest] = [f64::INFINITY; 2];
    let mut stalled = 0;
    for _ in 0..NEWTON {
        let largest = newton_step(table, &mut z, rigid, LONGEST, false, &mut known)?;
        if !largest.is_finite() {
            break;
        }
        if largest < 1.0e-6 {
            return Ok(z);
        }
        if largest > LONGEST || largest > KEEPS * before {
            known = None;
        }
        before = largest;
        if largest < SHORTER * shortest {
            shortest = largest;
            stalled = 0;
        } else {
            stalled += 1;
            if stalled == STALLED {
                break;
            }
        }
    }
    Err(SiError::runtime(
        "the path that serves both passes was not found",
    ))
}

/// Moves the path `z` by one step of Newton's method, by no more than `longest` in any
/// component, and returns what the whole step has there. With `follow` it goes up along
/// the softest direction and down along all others, whatever their curvatures are here.
/// `known` is the second variation for [`linalg::solve`] from a step before, or gets that of
/// this one.
fn newton_step(
    table: &Table,
    z: &mut Array2<f64>,
    rigid: usize,
    longest: f64,
    follow: bool,
    known: &mut Option<Vec<f64>>,
) -> Result<f64, SiError> {
    let (steps, k) = (table.steps, z.ncols());
    let fixed = fixed_means(rigid, k, steps);
    for axis in 0..rigid {
        let mean: f64 = (0..steps).map(|i| z[[folded(i, steps), axis]]).sum::<f64>() / steps as f64;
        z.column_mut(axis).iter_mut().for_each(|v| *v -= mean);
    }
    let here = table.varied(z.view(), known.is_none());
    let size = (steps / 2 + 1) * k;
    let mut force: Vec<f64> = (0..=steps / 2)
        .flat_map(|i| {
            let weight = even_weight(i, steps);
            here.gradient
                .row(i)
                .to_vec()
                .into_iter()
                .map(move |g| -weight * g)
        })
        .collect();
    let second = &*known.get_or_insert_with(|| {
        let (mut second, _) = here.sector(true);
        let scale = (0..size).map(|i| second[i * size + i]).sum::<f64>() / size as f64;
        hold(&mut second, &fixed, scale);
        second
    });
    for v in &fixed {
        let c = dot(v, &force);
        force.iter_mut().zip(v).for_each(|(f, v)| *f -= c * v);
    }
    // The path has left the part of the surface that the table knows.
    if (second.iter().chain(&force)).any(|value| !value.is_finite()) {
        return Ok(f64::INFINITY);
    }
    let mut step = if follow {
        let (values, vectors) = linalg::eigh(second, size)?;
        let mut step = vec![0.0; size];
        for (mode, value) in values.iter().enumerate() {
            let along: f64 = (0..size).map(|a| vectors[a * size + mode] * force[a]).sum();
            let up = if mode == 0 { -1.0 } else { 1.0 };
            let part = up * along / value.abs();
            (0..size).for_each(|a| step[a] += part * vectors[a * size + mode]);
        }
        step
    } else {
        linalg::solve(second, size, &force)?
    };
    for (i, row) in step.chunks_exact_mut(k).enumerate() {
        let weight = even_weight(i, steps);
        row.iter_mut().for_each(|v| *v /= weight);
    }
    let largest = step.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
    if largest.is_finite() {
        let share = (longest / largest).min(1.0);
        z.iter_mut()
            .zip(&step)
            .for_each(|(z, step)| *z += share * step);
    }
    Ok(largest)
}

/// The path at the angles `theta`, from half the period in equal steps.
fn cosines_at(z: &Array2<f64>, theta: impl Iterator<Item = f64>) -> Vec<Vec<f64>> {
    let half = z.nrows() - 1;
    let waves: Vec<Array1<f64>> = (0..=half)
        .map(|m| {
            let mut sum = Array1::zeros(z.ncols());
            for (i, row) in z.outer_iter().enumerate() {
                let ends = if i == 0 || i == half { 0.5 } else { 1.0 };
                sum.scaled_add(ends * (PI * (m * i) as f64 / half as f64).cos(), &row);
            }
            let scale = if m == 0 || m == half { 1.0 } else { 2.0 };
            sum * (scale / half as f64)
        })
        .collect();
    theta
        .map(|theta| {
            let mut out = Array1::<f64>::zeros(z.ncols());
            for (m, wave) in waves.iter().enumerate() {
                out.scaled_add((m as f64 * theta).cos(), wave);
            }
            out.to_vec()
        })
        .collect()
}

/// The path at rest between the times of the crossover.
struct Rest {
    action: f64,
    /// Derivative of the action by `β`.
    energy: f64,
    /// Inverse of the temperature where the path begins to move.
    beta_c: f64,
    /// Mean curvature along the unstable direction, times `β_c`.
    along: f64,
    /// Logarithm of the classical rate over it, over that of the first pass. All of
    /// this is in the rate of the path as well, and none of it grows below the crossover.
    level: f64,
    /// See [`Shared`].
    second_side: f64,
    ridge: f64,
    /// See [`Table::bent`].
    bent: f64,
    /// Where it rests, and the direction in which it begins to move.
    place: Vec<f64>,
    unstable: Vec<f64>,
}

/// What the passes and the path that serves both of them give at one temperature.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shared {
    pub ln_kappa: f64,
    /// Error of the time steps, of the interpolation and of the straight line.
    pub numerical: f64,
    /// Error of the uniform formula on this path, without `numerical`.
    pub model: f64,
    /// Whole Hessians between the passes.
    pub hessians: u64,
    /// Weight of the side of the second pass where the path crosses the barrier.
    pub second_side: f64,
    /// Highest energy between the passes there, above the first pass.
    pub ridge: f64,
}

/// Grid of `y` from one end to the other, `reach` beyond the places.
fn grid(strip: &Strip<'_>, reach: [f64; 2], step: f64) -> Vec<f64> {
    let first = strip.places[0] - reach[0];
    let last = strip.places[strip.places.len() - 1] + reach[1];
    let count = ((last - first) / (SPACING * step.sqrt())).ceil().max(16.0);
    let spacing = (last - first) / count;
    (0..=count as usize)
        .map(|i| first + spacing * i as f64)
        .collect()
}

/// Time steps of the coarser and of the finer of the two paths between passes at this
/// distance, with `fastest` the frequency of the stiffest vibration.
fn time_steps(beta: f64, length: f64, fastest: f64) -> [usize; 2] {
    if length < FAR_APART * SPACING * (beta / STEPS[1] as f64).sqrt() {
        return STEPS;
    }
    // Half the period of either path is a whole number of steps.
    let fine = 4 * (0.25 * beta * fastest / LONGEST_STEP).ceil() as usize;
    let fine = fine.clamp(FEWEST, STEPS[1]);
    [fine / 2, fine]
}

/// Width of the thermal motion along `y` with this curvature.
fn spread(curvature: f64, beta: f64) -> f64 {
    let frequency = curvature.max(0.0).sqrt();
    if frequency * beta < 1.0e-3 {
        return f64::INFINITY;
    }
    (2.0 * frequency * (0.5 * beta * frequency).tanh())
        .recip()
        .sqrt()
}

/// How far the motion along `y` goes beyond a place with this curvature.
fn reach(curvature: f64, beta: f64, length: f64) -> f64 {
    // The potential has risen up to there already.
    (3.5 * spread(curvature, beta)).min(4.0 * length)
}

struct Solver<'a> {
    system: &'a ColdSystem<'a>,
    frame: &'a Frame,
    /// Squared frequencies of the first pass without the unstable one.
    vibrations: Vec<f64>,
    beta: f64,
    /// [`STEPS`], or fewer where the passes are far apart.
    steps: [usize; 2],
    /// Width of the motion along `y` at the first pass.
    width: f64,
}

impl<'a> Solver<'a> {
    /// Rounds of the surface and of [`newton`] until the path moves by less than `found`
    /// between two of them. The surface is then known around the path that comes with it.
    fn path<P: Pes>(
        &self,
        pes: &mut P,
        start: Array2<f64>,
        nodes: [usize; 2],
        steps: usize,
        found: f64,
    ) -> Result<(Strip<'a>, Vec<f64>, Array2<f64>), SiError> {
        let mut strip = Strip::new(self.system, self.frame, self.width, nodes);
        strip.ask(pes, start)?;
        let ends = strip.ends();
        if ends.iter().any(|end| *end <= 0.0) {
            return Err(SiError::runtime(
                "the potential does not rise beyond the two passes: a third one may follow",
            ));
        }
        let y = grid(
            &strip,
            ends.map(|end| reach(end, self.beta, self.frame.length)),
            self.beta / self.steps[1] as f64,
        );
        for _ in 0..ROUNDS {
            let table = Table::new(&strip, self.beta, steps, &y, false)?;
            let z = if strip.times > 1 {
                newton(&table, &table.z, self.frame.rigid).or_else(|error| {
                    // Close to the crossover the path is soft, and the surface next to the
                    // strip does not reach it. One step still leads towards it.
                    let mut z = table.z.clone();
                    let rigid = self.frame.rigid;
                    let largest = newton_step(&table, &mut z, rigid, FOLLOWED, true, &mut None)?;
                    if largest.is_finite() {
                        Ok(z)
                    } else {
                        Err(error)
                    }
                })?
            } else {
                rest(&table, self.frame.rigid)?
            };
            let at_nodes = cosines_at(&z, strip.angles());
            let step = (at_nodes.iter().flatten().zip(strip.z.iter().flatten()))
                .fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()));
            if step < found {
                return Ok((strip, y, z));
            }
            strip.ask(pes, z)?;
        }
        Err(SiError::runtime(
            "the path that serves both passes was not found in the calls it may take",
        ))
    }

    fn at_rest<P: Pes>(&self, pes: &mut P) -> Result<(Rest, u64), SiError> {
        let start = Array2::zeros((self.steps[0] / 2 + 1, self.frame.width()));
        let (strip, y, z) = self.path(pes, start, [1, PLACES], self.steps[0], FOUND)?;
        let table = Table::new(&strip, self.beta, self.steps[0], &y, false)?;
        let here = table.vary(z.view());
        let k = self.frame.width();
        let steps = self.steps[0];
        let mut first = vec![0.0; k * k];
        for (m, block) in here.second[0].iter().enumerate() {
            let wave = (2.0 * PI * m as f64 / steps as f64).cos();
            first
                .iter_mut()
                .zip(block)
                .for_each(|(a, b)| *a += wave * b);
        }
        let fixed: Vec<Vec<f64>> = (0..self.frame.rigid)
            .map(|axis| (0..k).map(|a| f64::from(a == axis)).collect())
            .collect();
        hold(&mut first, &fixed, 1.0e3 / table.step());
        let (values, vectors) = linalg::eigh(&first, k)?;
        let step = table.step();
        let free = (2.0 / step * (PI / steps as f64).sin()).powi(2);
        let curvature = values[0] / step - free;
        if curvature >= 0.0 {
            return Err(SiError::runtime(
                "the motion between the passes takes the barrier away",
            ));
        }
        let beta_c = 2.0 * PI / (-curvature).sqrt();
        let u: Vec<f64> = (0..k).map(|a| vectors[a * k]).collect();
        let along = dot(
            &u,
            &here.curvature[0].dot(&Array1::from_vec(u.clone())).to_vec(),
        );
        let change = 1.0e-3 * self.beta;
        let energy = (table.action(z.view(), self.beta + change)
            - table.action(z.view(), self.beta - change))
            / (2.0 * change);
        let [second_side, ridge] = sides(&table, &here, 0, self.frame.length);
        let rest = Rest {
            action: here.action,
            energy,
            beta_c,
            along: along * beta_c,
            level: self.level(&table, &z, &here, -curvature)?,
            second_side,
            ridge,
            bent: table.bent(&z, self.frame.rigid)?,
            place: z.row(0).to_vec(),
            unstable: u,
        };
        Ok((rest, strip.asked))
    }

    /// Logarithm of the rate over the path at rest as a parabola of the curvature
    /// `-unstable` is classical, over that of the first pass.
    fn level(
        &self,
        table: &Table,
        z: &Array2<f64>,
        here: &Variation,
        unstable: f64,
    ) -> Result<f64, SiError> {
        let (steps, k, rigid) = (table.steps, z.ncols(), self.frame.rigid);
        let step = table.step();
        let fixed: Vec<Vec<f64>> = (0..rigid)
            .map(|axis| (0..k).map(|a| f64::from(a == axis)).collect())
            .collect();
        let mut log_det = 0.0;
        for j in 0..=steps / 2 {
            let mut block = vec![0.0; k * k];
            for (m, part) in here.second[0].iter().enumerate() {
                let wave = (2.0 * PI * (m * j) as f64 / steps as f64).cos();
                block
                    .iter_mut()
                    .zip(part)
                    .for_each(|(a, b)| *a += wave * b / step);
            }
            let free = (2.0 / step * (PI * j as f64 / steps as f64).sin()).powi(2);
            let mut held = 0;
            if j == 0 {
                hold(&mut block, &fixed, 1.0e6 / (step * step));
                held = rigid;
            }
            let values = linalg::eigvalsh(&block, k)?;
            let mut sum: f64 = values[1..k - held]
                .iter()
                .map(|value| value.abs().ln())
                .sum();
            // The unstable one goes through zero at the crossover for `j = 1`.
            if j != 1 {
                sum += (values[0] / (free - unstable)).abs().ln();
            }
            if j > 0 {
                sum -= rigid as f64 * free.ln();
            }
            let count = if j == 0 || 2 * j == steps { 1.0 } else { 2.0 };
            log_det += count * sum;
        }
        let stable = (k - rigid - 1) as f64 * steps as f64 * step.ln();
        let saddle = self.vibrations(steps, step);
        Ok(-here.action - 0.5 * log_det - stable + saddle + self.rotation(table, z, here)?)
    }

    /// Minus the logarithm of the partition function of the vibrations of the first pass.
    fn vibrations(&self, steps: usize, step: f64) -> f64 {
        (self.vibrations.iter())
            .map(|curvature| {
                let sum: f64 = (0..steps)
                    .map(|j| {
                        let wave = (2.0 / step * (PI * j as f64 / steps as f64).sin()).powi(2);
                        (wave + curvature).ln()
                    })
                    .sum();
                0.5 * sum + steps as f64 * step.ln()
            })
            .sum()
    }

    /// Logarithm of the rate of the path `z` over that of the first pass as a classical
    /// barrier, with the same time steps for both, and its error for the strip in time.
    fn ln_kappa(
        &self,
        table: &Table,
        z: &Array2<f64>,
        here: &Variation,
    ) -> Result<[f64; 2], SiError> {
        let (steps, k, rigid) = (table.steps, z.ncols(), self.frame.rigid);
        let step = table.step();
        let (mut even, _) = here.sector(true);
        let size = (steps / 2 + 1) * k;
        let scale = (0..size).map(|i| even[i * size + i]).fold(0.0, f64::max);
        let held = 1.0e3 * scale;
        hold(&mut even, &fixed_means(rigid, k, steps), held);
        let even = linalg::eigvalsh(&even, size)?;
        let (odd, places) = here.sector(false);
        let odd = linalg::eigvalsh(&odd, places.len() * k)?;
        // The highest values are the fixed means, and that next to zero shifts the time.
        let still = (0..odd.len())
            .min_by(|a, b| odd[*a].abs().total_cmp(&odd[*b].abs()))
            .unwrap_or(0);
        let even = even[..size - rigid].to_vec();
        let index = even.iter().chain(&odd).enumerate();
        let index = index
            .filter(|(at, value)| **value < 0.0 && *at != even.len() + still)
            .count();
        if index != 1 {
            return Err(SiError::runtime(format!(
                "the path that serves both passes has {index} unstable modes and not one"
            )));
        }
        let modes = (even.iter()).chain(
            odd.iter()
                .enumerate()
                .filter(|(at, _)| *at != still)
                .map(|(_, v)| v),
        );
        // That one is zero for a potential that does not depend on time. The strip does a
        // little, between its times. The unstable mode of a cold path has the same weight
        // at every time as the shift, so it takes the same error, and is as soft.
        let still = 0.5 * (odd[still] / even[0]).abs();
        let log_det: f64 = modes.map(|value| (value.abs() / step).ln()).sum();
        let stretch = table.stretch(z.view());
        let count = (steps * k - 1 - rigid) as f64;
        let path = -step.ln() + 0.5 * (stretch / (2.0 * PI * step)).ln()
            - here.action
            - 0.5 * log_det
            - count * step.ln();
        let waves: Vec<f64> = (0..steps)
            .map(|j| (2.0 / step * (PI * j as f64 / steps as f64).sin()).powi(2))
            .collect();
        let harmonic = self.vibrations(steps, step);
        let free: f64 = 0.5 * waves.iter().skip(1).map(|wave| wave.ln()).sum::<f64>()
            + (steps - 1) as f64 * step.ln();
        let saddle = -(2.0 * PI * self.beta).ln() - harmonic - rigid as f64 * free;
        Ok([path - saddle + self.rotation(table, z, here)?, still])
    }

    /// Volume of the rigid motions of the mean of the path over that of the first pass.
    fn rotation(&self, table: &Table, z: &Array2<f64>, here: &Variation) -> Result<f64, SiError> {
        let frame = self.frame;
        if frame.rigid == 0 {
            return Ok(0.0);
        }
        let mut mean = Array1::<f64>::zeros(z.ncols());
        let mut y = 0.0;
        for i in 0..table.steps {
            let at = folded(i, table.steps);
            mean += &z.row(at);
            y += (here.weight.row(at).iter().zip(&table.y))
                .map(|(w, y)| w * y)
                .sum::<f64>();
        }
        let steps = table.steps as f64;
        let mean = frame.at(y / steps, &(mean / steps).to_vec());
        let n = frame.rigid;
        let motions = rigid_motions(&mean, &frame.roots, frame.motion);
        let overlap: Vec<f64> = (0..n * n)
            .map(|e| dot(&frame.across[e / n], &motions[e % n]))
            .collect();
        let own = rigid_motions(self.system.x_ts, &frame.roots, frame.motion);
        let gram: Vec<f64> = (0..n * n).map(|e| dot(&own[e / n], &own[e % n])).collect();
        Ok(linalg::lu_logabs(&overlap, n)? - 0.5 * linalg::lu_logabs(&gram, n)?)
    }
}

/// The stationary point of a path at rest.
fn rest(table: &Table, rigid: usize) -> Result<Array2<f64>, SiError> {
    let k = table.z.ncols();
    let fixed: Vec<Vec<f64>> = (0..rigid)
        .map(|axis| (0..k).map(|a| f64::from(a == axis)).collect())
        .collect();
    let mut z = table.z.clone();
    for _ in 0..NEWTON {
        let here = table.vary(z.view());
        let mut second = vec![0.0; k * k];
        for block in &here.second[0] {
            second.iter_mut().zip(block).for_each(|(a, b)| *a += b);
        }
        let scale = (0..k).map(|a| second[a * k + a].abs()).fold(0.0, f64::max);
        hold(&mut second, &fixed, scale);
        let mut force: Vec<f64> = here.gradient.row(0).iter().map(|g| -g).collect();
        force.iter_mut().take(rigid).for_each(|f| *f = 0.0);
        let step = linalg::solve(&second, k, &force)?;
        let largest = step.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
        if !largest.is_finite() {
            break;
        }
        let share = (LONGEST / largest).min(1.0);
        for mut row in z.outer_iter_mut() {
            row.iter_mut()
                .zip(&step)
                .for_each(|(z, step)| *z += share * step);
        }
        if largest < 1.0e-6 {
            return Ok(z);
        }
    }
    Err(SiError::runtime(
        "the place where the path that serves both passes rests was not found",
    ))
}

/// Mean curvature along the path over the period, in the time of the path.
fn curvature_along(table: &Table, z: &Array2<f64>, here: &Variation) -> f64 {
    let half = table.steps / 2;
    let sum: f64 = (0..=half)
        .map(|i| {
            let way = match i {
                0 => &z.row(1) - &z.row(0),
                i if i == half => &z.row(half) - &z.row(half - 1),
                i => &z.row(i + 1) - &z.row(i - 1),
            };
            let square = way.dot(&way);
            let ends = if i == 0 || i == half { 1.0 } else { 2.0 };
            ends * way.dot(&here.curvature[i].dot(&way)) / square
        })
        .sum();
    sum * table.step()
}

/// Times at which the surface is asked. A colder path stays longer at its ends.
fn times(ratio: f64) -> usize {
    match ratio {
        ratio if ratio < 1.8 => 8,
        ratio if ratio < 2.4 => 10,
        ratio if ratio < 3.2 => 12,
        _ => 16,
    }
}

/// Weight of the side of the second pass at a step of half the period, and the highest
/// energy between the passes there.
fn sides(table: &Table, here: &Variation, step: usize, length: f64) -> [f64; 2] {
    let second = (here.weight.row(step).iter().zip(&table.y))
        .filter(|(_, y)| **y > 0.0)
        .map(|(w, _)| w)
        .sum();
    let ridge = (table.v.row(step).iter().zip(&table.y))
        .filter(|(_, y)| y.abs() < 0.5 * length)
        .fold(f64::NEG_INFINITY, |most, (v, _)| most.max(*v));
    [second, ridge]
}

/// The path that serves both passes and is close to its crossover. It has the rates of the
/// rows closer to that and above it, where no path moves.
#[derive(Clone, Debug)]
pub(crate) struct Anchor {
    family: CrossoverFamily,
    closer: Option<CrossoverFamily>,
}

impl Anchor {
    /// From an orbit and its `β`, or without one from waves along the direction in which
    /// the path at rest begins to move.
    pub fn new<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        hessian: &[f64],
        orbit: Option<(&Orbit, f64)>,
        second: &Pass,
    ) -> Result<Self, SiError> {
        let frame = Frame::new(system, &second.x)?;
        let mut path = |ratio: f64| Self::path(pes, system, &frame, hessian, orbit, ratio);
        Ok(Self {
            family: path(ANCHOR)?,
            closer: path(CLOSER_ANCHOR).ok(),
        })
    }

    fn path<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        frame: &Frame,
        hessian: &[f64],
        orbit: Option<(&Orbit, f64)>,
        ratio: f64,
    ) -> Result<CrossoverFamily, SiError> {
        let mut beta = match orbit {
            Some((_, beta)) => beta,
            None => ratio * first_crossover(system, frame, hessian)?,
        };
        for _ in 0..ANCHOR_ROUNDS {
            let solver = Solver::new(system, frame, hessian, beta)?;
            let (still, asked) = solver.at_rest(pes)?;
            let wanted = ratio * still.beta_c;
            if (wanted / beta - 1.0).abs() < ANCHOR_CLOSE {
                let found = match orbit {
                    Some((orbit, _)) => {
                        solver.shared(pes, &still, asked, solver.path_of(orbit)?)?
                    }
                    None => solver.shared_from_waves(pes, &still, asked)?,
                };
                return Ok(CrossoverFamily::of_one(found.own, still.beta_c));
            }
            beta = wanted;
        }
        Err(SiError::runtime(
            "the crossover of the path that serves both passes was not found",
        ))
    }

    /// `ln κ` over the path at rest at this `β/β_c`, with its numerical and its model error.
    fn rate(&self, ratio: f64) -> Result<[f64; 3], SiError> {
        let of = |family: &CrossoverFamily| {
            let beta = ratio * family.beta_c;
            family.uniform(beta).or_else(|_| family.bounded(beta))
        };
        let rate = of(&self.family)?;
        let [mut ln_kappa, numerical, mut model] = [
            rate.ln_kappa,
            rate.bar.numerical,
            rate.bar.total() - rate.bar.numerical,
        ];
        if let Some(closer) = self.closer.as_ref().and_then(|closer| of(closer).ok()) {
            let part = 0.5 * ((ANCHOR - ratio) / (ANCHOR - CLOSER_ANCHOR)).clamp(0.0, 1.0);
            let change = closer.ln_kappa - ln_kappa;
            let other = closer.bar.total() - closer.bar.numerical;
            ln_kappa += part * change;
            model += part * ((other - model) + change.abs());
        }
        Ok([ln_kappa, numerical, model])
    }
}

/// `β` at the crossover of the first pass.
fn first_crossover(
    system: &ColdSystem<'_>,
    frame: &Frame,
    hessian: &[f64],
) -> Result<f64, SiError> {
    let modes = saddle_modes(system, frame.motion, hessian)?;
    let least = (modes.iter()).fold(0.0_f64, |least, (value, _)| least.min(*value));
    Ok(2.0 * PI / (-least).sqrt())
}

/// What [`Solver::shared`] finds.
struct Found {
    own: OwnOrbit,
    hessians: u64,
    second_side: f64,
    ridge: f64,
}

/// The rate over both passes at `β`, which has this `share` in that of the row, and for an
/// image half of it. `orbit` starts the search for the path, and `anchor` gives the one close
/// to the crossover, for a row that needs it.
pub(crate) fn shared_rate<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    hessian: &[f64],
    beta: f64,
    orbit: Option<&Orbit>,
    second: &Pass,
    share: f64,
    anchor: &mut impl FnMut(&mut P) -> Result<Anchor, SiError>,
) -> Result<Shared, SiError> {
    let frame = Frame::new(system, &second.x)?;
    let solver = Solver::new(system, &frame, hessian, beta)?;
    let passes = if second.kind == Kind::Image {
        2.0_f64
    } else {
        1.0
    };
    let (still, asked) = solver.at_rest(pes)?;
    let ratio = beta / still.beta_c;
    let close = if ratio < ANCHOR {
        match anchor(pes) {
            Err(error) if ratio < LEAST_OWN_PATH || orbit.is_none() => return Err(error),
            known => known.ok(),
        }
    } else {
        None
    };
    // That path is known at its ratio to [`ANCHOR_CLOSE`] only. A row between the two takes
    // its own.
    if let Some(anchor) = close.filter(|anchor| ratio <= anchor.family.coldest()) {
        let [ln_kappa, numerical, model] = anchor.rate(ratio)?;
        return Ok(Shared {
            ln_kappa: still.level + ln_kappa + still.bent - passes.ln(),
            numerical,
            model: model + BENT * still.bent.abs(),
            hessians: asked,
            second_side: still.second_side,
            ridge: still.ridge,
        });
    }
    let found = match orbit {
        // The orbit about one pass can be far from the path that cuts the corner between both.
        Some(orbit) => {
            (solver.shared(pes, &still, asked, solver.path_of(orbit)?)).or_else(|error| {
                solver
                    .shared_from_waves(pes, &still, asked)
                    .map_err(|_| error)
            })?
        }
        None if ratio < ANCHOR => solver.shared_from_waves(pes, &still, asked)?,
        None => return Err(SiError::runtime("no orbit leads to the path")),
    };
    let uniform = found.own.uniform_with_share(share)?;
    Ok(Shared {
        ln_kappa: still.level + uniform.ln_kappa + still.bent - passes.ln(),
        numerical: found.own.bar,
        model: uniform.bar.total() - uniform.bar.numerical + BENT * still.bent.abs(),
        hessians: found.hessians,
        second_side: found.second_side,
        ridge: found.ridge,
    })
}

/// Whether the orbit crosses the barrier in the middle between the passes, within a quarter
/// of the way. The two valleys are one along it then: it is stable against the way from pass
/// to pass, and its own rate has the motion over both. Each pass is turned onto the orbit by
/// itself, because the straight line between two twisted ones is no guide.
pub(crate) fn holds_both(
    system: &ColdSystem<'_>,
    second: &Pass,
    orbit: &Orbit,
) -> Result<bool, SiError> {
    let motion = system_motion(system)?;
    let roots = roots_of(system.masses);
    let apart = |a: &[f64], b: &[f64]| -> Result<f64, SiError> {
        let placed = Placement::new(a, b, system.masses, motion)?.placed(a);
        let off = placed.iter().zip(b).zip(&roots);
        Ok(off.map(|((a, b), root)| ((a - b) * root).powi(2)).sum())
    };
    let here = orbit.at(0.5 * PI)?;
    let (first, other) = (apart(system.x_ts, &here)?, apart(&second.x, &here)?);
    Ok((first - other).abs() < 0.5 * apart(&second.x, system.x_ts)?)
}

/// Derivatives of the way from one pass to the other in the coordinates.
pub(crate) fn between(system: &ColdSystem<'_>, second: &Pass) -> Result<Vec<f64>, SiError> {
    let frame = Frame::new(system, &second.x)?;
    let slope = frame.along.iter().zip(&frame.roots);
    Ok(slope.map(|(along, root)| along * root).collect())
}

impl<'a> Solver<'a> {
    fn new(
        system: &'a ColdSystem<'a>,
        frame: &'a Frame,
        hessian: &[f64],
        beta: f64,
    ) -> Result<Self, SiError> {
        let modes = saddle_modes(system, frame.motion, hessian)?;
        let modes: Vec<f64> = modes.iter().map(|(value, _)| *value).collect();
        if modes.iter().filter(|value| **value <= 0.0).count() != 1 {
            return Err(SiError::runtime(
                "the first of the two passes has no single unstable mode",
            ));
        }
        let fastest = modes.iter().fold(0.0_f64, |most, value| most.max(*value));
        Ok(Self {
            system,
            frame,
            vibrations: modes.into_iter().filter(|value| *value > 0.0).collect(),
            beta,
            steps: time_steps(beta, frame.length, fastest.sqrt()),
            width: spread(frame.curvature(hessian)?, beta).min(frame.length),
        })
    }

    /// The orbit in the frame of the strip.
    fn path_of(&self, orbit: &Orbit) -> Result<Array2<f64>, SiError> {
        let (system, frame) = (self.system, self.frame);
        let mean = orbit.at(0.5 * PI)?;
        let place = Placement::new(&mean, system.x_ts, system.masses, frame.motion)?;
        let half = self.steps[0] / 2;
        let start = (0..=half)
            .map(|i| {
                let x = orbit.at(PI * i as f64 / half as f64)?;
                Ok(frame.z_of(&place.placed(&x)))
            })
            .collect::<Result<Vec<_>, SiError>>()?;
        Array2::from_shape_vec((half + 1, frame.width()), start.concat())
            .map_err(|error| SiError::runtime(error.to_string()))
    }

    /// The path that moves, from waves about the path at rest.
    fn shared_from_waves<P: Pes>(
        &self,
        pes: &mut P,
        still: &Rest,
        asked: u64,
    ) -> Result<Found, SiError> {
        let half = self.steps[0] / 2;
        let unit = (still.beta_c / (2.0 * PI)).sqrt();
        let mut last = SiError::runtime("no wave leads to the path that serves both passes");
        for size in WAVES {
            let start = Array2::from_shape_fn((half + 1, still.place.len()), |(i, a)| {
                let wave = size * unit * (PI * i as f64 / half as f64).cos();
                still.place[a] + wave * still.unstable[a]
            });
            match self.shared(pes, still, asked, start) {
                Ok(found) => return Ok(found),
                Err(error) => last = error,
            }
        }
        Err(last)
    }

    /// The path that moves, with the rate over it. `asked` counts the Hessians before.
    fn shared<P: Pes>(
        &self,
        pes: &mut P,
        still: &Rest,
        asked: u64,
        start: Array2<f64>,
    ) -> Result<Found, SiError> {
        let (frame, beta) = (self.frame, self.beta);
        let times = times(beta / still.beta_c);
        let (small, _, start) = self.path(pes, start, SMALL, self.steps[0], NEAR)?;
        let (strip, y, z) = self.path(pes, start, [times, PLACES], self.steps[1], FOUND)?;
        let table = Table::new(&strip, beta, self.steps[1], &y, false)?;
        let here = table.vary(z.view());
        let [fine, still_error] = self.ln_kappa(&table, &z, &here)?;
        let coarse = Table::new(&strip, beta, self.steps[0], &y, false)?;
        let coarse_z = newton(&coarse, &coarse.z, frame.rigid)?;
        let coarse_here = coarse.vary(coarse_z.view());
        let [rough, _] = self.ln_kappa(&coarse, &coarse_z, &coarse_here)?;
        let simple = Table::new(&strip, beta, self.steps[0], &y, true)?;
        let [simple, _] = self.ln_kappa(&simple, &coarse_z, &simple.vary(coarse_z.view()))?;
        let ends = here
            .weight
            .column(0)
            .iter()
            .chain(here.weight.column(y.len() - 1))
            .fold(0.0_f64, |most, w| most.max(*w));
        if ends > END_WEIGHT {
            return Err(SiError::runtime(
                "the motion between the two passes goes on beyond them",
            ));
        }
        let ln_kappa = fine + (fine - rough) / 3.0;
        let interpolated = (simple - rough).abs();
        let numerical = (fine - rough).abs() / 3.0 + interpolated + still_error + DIRECTION;

        let change = 1.0e-3 * beta;
        let energy = (coarse.action(coarse_z.view(), beta + change)
            - coarse.action(coarse_z.view(), beta - change))
            / (2.0 * change);
        let depth = still.energy - energy;
        let gap = still.action - coarse_here.action;
        let next_order = (still.along - curvature_along(&table, &z, &here)) / depth / 24.0;
        let own = OwnOrbit::of_values(
            [beta, still.beta_c],
            [gap, depth],
            [ln_kappa - still.level, numerical],
            next_order,
        )?;
        let [second_side, ridge] = sides(&table, &here, here.weight.nrows() / 2, frame.length);
        Ok(Found {
            own,
            hessians: strip.asked + small.asked + asked,
            second_side,
            ridge,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chirp::ChirpMap;

    /// From a second saddle over a shoulder to none, and from a low place to a high one.
    #[test]
    fn the_share_of_a_shoulder_has_no_jump() {
        const BETA: f64 = 1500.0;
        const OWN: f64 = 1.0e-5;
        let share = |least: f64, height: f64| {
            let energy = height * (1.0 / BETA + 0.5 * OWN.sqrt());
            let kind = Kind::Shoulder { least };
            let (x, own, distance) = (Vec::new(), OWN, 1.0);
            Pass {
                x,
                kind,
                own,
                energy,
                distance,
            }
            .share(BETA)
        };
        let saddle = Pass {
            x: Vec::new(),
            kind: Kind::Saddle,
            own: OWN,
            energy: 0.0,
            distance: 1.0,
        };
        assert_eq!(
            [saddle.share(BETA), share(0.0, 0.0), share(-OWN, 3.0)],
            [1.0; 3]
        );
        assert_eq!([share(0.5 * OWN, 0.0), share(0.0, 4.0)], [0.0; 2]);
        for step in 0..200 {
            let at = |i: i32| 0.005 * f64::from(i);
            let least = [share(at(step) * OWN, 1.0), share(at(step + 1) * OWN, 1.0)];
            let height = [share(0.0, 5.0 * at(step)), share(0.0, 5.0 * at(step + 1))];
            for [a, b] in [least, height] {
                assert!(a >= b && a - b < 0.03, "{a} and {b}");
            }
        }
    }

    /// A barrier with one direction across it. This is the floor there in mass-weighted
    /// coordinates, its slope and how it bends, in units of `OWN`.
    #[derive(Clone, Copy)]
    struct Across(fn(f64) -> [f64; 3]);

    const AMU: f64 = 1822.888486;
    const OWN: f64 = 3.0e-5;
    const FLAT: f64 = 15.0;

    /// It bends least at `FLAT`, and a little less still three times as far away.
    fn two_flat_places(u: f64) -> [f64; 3] {
        const FALLS: f64 = 0.04 / FLAT;
        let q = PI / FLAT;
        let floor = 0.25 * u * u + 0.5 * (1.0 - (q * u).cos()) / (q * q);
        [
            floor - FALLS * u.powi(3) / 6.0,
            0.5 * u + 0.5 * (q * u).sin() / q - 0.5 * FALLS * u * u,
            0.5 + 0.5 * (q * u).cos() - FALLS * u,
        ]
    }

    impl Across {
        fn system(&self) -> ColdSystem<'static> {
            ColdSystem {
                masses: &[AMU; 2],
                x_ts: &[0.0; 2],
                e_ts: 0.0,
                molecule: false,
                periodic: false,
            }
        }

        /// Where the floor leads from the saddle, for a place this far away.
        fn towards(mut self, far: f64) -> Result<Valley, SiError> {
            let system = self.system();
            let hessian: Vec<f64> = (self.hessian(system.x_ts).iter())
                .map(|value| value / AMU)
                .collect();
            let distance = far / AMU.sqrt();
            let start = vec![0.0, distance];
            let pointer = Pointer { start, distance };
            second_valley(&mut self, &system, &hessian, &pointer, 2100.0)
        }

        /// Not mass-weighted.
        fn hessian(&self, x: &[f64]) -> Vec<f64> {
            let mut surface = *self;
            surface.evaluate(x, 1, 2, 2).hessian.expect("asked")
        }
    }

    impl Pes for Across {
        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            Ok((self.hessian(x).chunks_exact(2).map(|row| dot(row, v))).collect())
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }

        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, deriv: u8) -> crate::PesDeriv {
            let root = AMU.sqrt();
            let mut all = [Vec::new(), Vec::new(), Vec::new()];
            for x in xs.chunks_exact(2) {
                let [x, u] = [x[0], x[1]].map(|x| x * root);
                let [floor, slope, bend] = self.0(u);
                all[0].push(OWN * (floor - x * x));
                all[1].extend([-2.0 * OWN * x * root, OWN * slope * root]);
                all[2].extend([-2.0 * OWN * AMU, 0.0, 0.0, OWN * bend * AMU]);
            }
            let [energy, gradient, hessian] = all;
            crate::PesDeriv {
                energy,
                gradient: (deriv > 0).then_some(gradient),
                hessian: (deriv > 1).then_some(hessian),
            }
        }
    }

    #[test]
    fn a_flatter_place_that_lies_too_high_does_not_hide_the_shoulder() {
        let Ok(Valley::Shoulder(place)) = Across(two_flat_places).towards(FLAT) else {
            panic!("no shoulder");
        };
        let far = place.x[1] * AMU.sqrt() / FLAT;
        assert!((far - 1.0).abs() < 0.2, "{far}");
    }

    /// The second pass of this floor is too high for a cold row and low enough for one at the
    /// crossover, by what the orbit shows.
    #[test]
    fn a_cold_row_points_where_one_at_the_crossover_does() {
        // Energy and place of that pass, the place in units of that of the orbit.
        const HIGH: f64 = 0.014;
        const FAR: f64 = 3.0;
        let barrier = Across(two_flat_places);
        let system = barrier.system();
        let hessian: Vec<f64> = (barrier.hessian(system.x_ts).iter())
            .map(|value| value / AMU)
            .collect();
        let whole = 8.0 * HIGH;
        let aside = (2.0 * whole / OWN).sqrt() / FAR;
        let [second, third, fourth] = [
            whole / FAR.powi(2),
            (4.0 * HIGH - 2.0 * whole) / FAR.powi(3),
            (whole - 3.0 * HIGH) / FAR.powi(4),
        ];
        let slope = (2.0 * second + 3.0 * third + 4.0 * fourth) / aside;
        let (beta, ahead) = (1000.0, 50.0);
        let rate = 2.0 * PI / beta;
        let sways = slope / (2.0 * rate).powi(2);
        let coeff = [0.0, aside + sways, ahead, 0.0, 0.0, sways].map(|q| q / AMU.sqrt());
        let probe = Probe {
            orbit: Orbit::new(&coeff, 3, ChirpMap::plain(0.5 * PI).expect("a map")),
            beta,
            depth: 0.5 * (ahead * rate).powi(2) - (second + third + fourth),
        };
        let crossover = PI * (2.0 / OWN).sqrt();
        for row in [crossover, 2.0 * crossover, 10.0 * crossover] {
            let found = pointer(&system, &hessian, row, &probe).expect("a look");
            let far = found.expect("a place").start[1] * AMU.sqrt() / aside;
            assert!((far - FAR).abs() < 1.0e-3, "{far}");
        }
    }

    /// Two valleys with a ridge of one quantum halfway. The step from the near side of the
    /// second one ends far up on its other side.
    #[test]
    fn a_valley_that_a_step_goes_over_is_found() {
        const HALF: f64 = 38.0;
        let floor = |u: f64| {
            let z = u / HALF - 1.0;
            [
                0.125 * HALF * HALF * (z * z - 1.0).powi(2),
                0.5 * HALF * z * (z * z - 1.0),
                0.5 * (3.0 * z * z - 1.0),
            ]
        };
        let found = Across(floor).towards(3.6 * HALF);
        let Ok(Valley::Second(place)) = found else {
            panic!("no second valley");
        };
        let far = place[1] * AMU.sqrt() / HALF;
        assert!((far - 2.0).abs() < 0.2, "{far}");
    }

    /// Against differences of the first one, for a path that is the same forth and back.
    #[test]
    fn the_second_variation_is_the_slope_of_the_first() {
        const H: f64 = 1.0e-5;
        let (steps, half, k) = (8, 4, 2);
        let y: Vec<f64> = (0..9).map(|n| 0.5 * f64::from(n) - 2.0).collect();
        let wave =
            |i: usize, n: usize, c: usize| (0.7 * i as f64 + 0.3 * n as f64 + c as f64).sin();
        let of = |width: usize, value: &dyn Fn(usize, usize, usize) -> f64| -> Vec<Array2<f64>> {
            (0..=half)
                .map(|i| Array2::from_shape_fn((y.len(), width), |(n, c)| value(i, n, c)))
                .collect()
        };
        let table = Table {
            beta: 4.0,
            steps,
            v: Array2::from_shape_fn((half + 1, y.len()), |(i, n)| y[n] * y[n] + wave(i, n, 0)),
            g: of(k, &|i, n, c| wave(i, n, c)),
            // The mixed curvature is the same both ways.
            h: of(k * k, &|i, n, c| wave(i, n, c.count_ones() as usize)),
            kinetic: kinetic(&y, 0.5),
            z: Array2::zeros((half + 1, k)),
            y: y.clone(),
        };
        let z = Array2::from_shape_fn((half + 1, k), |(i, c)| 0.3 * wave(i, 1, c));
        let second = table.vary(z.view()).second;
        for j in 0..=half {
            for c in 0..k {
                let [up, down] = [H, -H].map(|h| {
                    let mut z = z.clone();
                    z[[j, c]] += h;
                    table.varied(z.view(), false).gradient
                });
                for i in 0..=half {
                    for b in 0..k {
                        let slope = (up[[i, b]] - down[[i, b]]) / (2.0 * H);
                        let mut found = second[i][(j + steps - i) % steps][[b, c]];
                        if j % half != 0 {
                            found += second[i][steps - j - i][[b, c]];
                        }
                        assert!((slope - found).abs() < 1.0e-6, "{i} {j}: {slope} {found}");
                    }
                }
            }
        }
    }

    /// Three atoms with a barrier in the difference of their two distances. The potential of
    /// the bend is a parabola in the cosine, or with `flat` gets flat half the way to the line.
    #[derive(Clone, Copy)]
    struct Bent {
        /// Cosine between the bonds of the saddle.
        cosine: f64,
        flat: bool,
    }

    impl Bent {
        const LENGTH: f64 = 2.5;

        /// The saddle, and a bend that has gone this part of the way to the line.
        fn bent(&self, part: f64) -> Vec<f64> {
            let own = self.cosine.acos();
            let (sin, cos) = (own + part * (PI - own)).sin_cos();
            let l = Self::LENGTH;
            vec![l, 0.0, 0.0, 0.0, 0.0, 0.0, l * cos, l * sin, 0.0]
        }

        fn energy(&self, x: &[f64]) -> f64 {
            let arm = |i: usize| [0, 1, 2].map(|a| x[i + a] - x[3 + a]);
            let (a, b) = (arm(0), arm(6));
            let (r, s) = (dot(&a, &a).sqrt(), dot(&b, &b).sqrt());
            let bend = dot(&a, &b) / (r * s) - self.cosine;
            let bend = if self.flat {
                let q = 2.0 * PI / (1.0 + self.cosine);
                0.02 * bend * bend + 0.04 * (1.0 - (q * bend).cos()) / (q * q)
            } else {
                0.1 * bend * bend
            };
            0.3 * (r + s - 2.0 * Self::LENGTH).powi(2) - 0.02 * (r - s).powi(2) + bend
        }

        fn change(&self, x: &[f64], steps: &[(usize, f64)]) -> f64 {
            let mut x = x.to_vec();
            steps.iter().for_each(|(i, h)| x[*i] += h);
            self.energy(&x)
        }

        fn hessian(&self, x: &[f64]) -> Vec<f64> {
            const H: f64 = 1.0e-3;
            let e = |i, a, j, b| self.change(x, &[(i, a * H), (j, b * H)]);
            (0..81)
                .map(|at| (at / 9, at % 9))
                .map(|(i, j)| {
                    e(i, 1.0, j, 1.0) - e(i, 1.0, j, -1.0) - e(i, -1.0, j, 1.0)
                        + e(i, -1.0, j, -1.0)
                })
                .map(|sum| sum / (4.0 * H * H))
                .collect()
        }
    }

    impl Pes for Bent {
        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            Ok((self.hessian(x).chunks_exact(9).map(|row| dot(row, v))).collect())
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }

        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, deriv: u8) -> crate::PesDeriv {
            const H: f64 = 1.0e-4;
            let all = || xs.chunks_exact(9);
            let slope = |x: &[f64], i: usize| {
                (self.change(x, &[(i, H)]) - self.change(x, &[(i, -H)])) / (2.0 * H)
            };
            crate::PesDeriv {
                energy: all().map(|x| self.energy(x)).collect(),
                gradient: (deriv > 0).then(|| {
                    all()
                        .flat_map(|x| (0..9).map(move |i| slope(x, i)))
                        .collect()
                }),
                hessian: (deriv > 1).then(|| all().flat_map(|x| self.hessian(x)).collect()),
            }
        }
    }

    /// What the search from the saddle finds towards the line, for a start that has gone
    /// each `part` of the way there.
    fn towards_the_line(mut pes: Bent, parts: &[f64]) -> Vec<Result<Valley, SiError>> {
        let x = pes.bent(0.0);
        let masses = [16.0, 1.0, 16.0].map(|m| [m * AMU; 3]).concat();
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x,
            e_ts: 0.0,
            molecule: true,
            periodic: false,
        };
        let roots = roots_of(system.masses);
        let hessian: Vec<f64> = (pes.hessian(&x).iter().enumerate())
            .map(|(at, value)| value / (roots[at / 9] * roots[at % 9]))
            .collect();
        let find = |part: &f64| {
            let start = pes.bent(*part);
            let distance =
                (start.iter().zip(&x)).fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()));
            let pointer = Pointer { start, distance };
            second_valley(&mut pes, &system, &hessian, &pointer, 1000.0)
        };
        parts.iter().map(find).collect()
    }

    #[test]
    fn the_first_pass_turned_about_the_line_is_no_second_one() {
        let bent = Bent {
            cosine: -0.94,
            flat: false,
        };
        for found in towards_the_line(bent, &[0.5, 1.0, 2.0]) {
            assert!(matches!(found, Ok(Valley::Rises)));
        }
    }

    #[test]
    fn a_shoulder_on_this_side_of_the_line_is_found() {
        let bent = Bent {
            cosine: -0.3,
            flat: true,
        };
        for found in towards_the_line(bent, &[0.2, 0.4]) {
            let Ok(Valley::Shoulder(place)) = found else {
                panic!("no shoulder");
            };
            let arm = |i: usize| [0, 1, 2].map(|a| place.x[i + a] - place.x[3 + a]);
            let (a, b) = (arm(0), arm(6));
            let cosine = dot(&a, &b) / (dot(&a, &a) * dot(&b, &b)).sqrt();
            assert!((cosine + 0.65).abs() < 0.05, "{cosine}");
        }
    }

    /// Hydrogen in front of a diatomic, nearer to one end of it. `across` says that the
    /// reaction moves it from end to end and not away from both.
    fn before_a_diatomic(ends: [f64; 2], across: bool) -> ([f64; 9], [f64; 9], Vec<f64>) {
        let masses = [1.0, ends[0], ends[1]].map(|m| [m * AMU; 3]).concat();
        let first = [2.0, 0.6, 0.0, 0.0, -1.3, 0.0, 0.0, 1.3, 0.0];
        let other = [2.0, -0.6, 0.0, 0.0, -1.3, 0.0, 0.0, 1.3, 0.0];
        let roots = roots_of(&masses);
        let mut basis = Vec::new();
        for v in rigid_motions(&first, &roots, ExternalMotion::Molecule { linear: false }) {
            extend(&mut basis, v);
        }
        let mut way = vec![0.0; 9];
        way[usize::from(across)] = 1.0;
        extend(&mut basis, way);
        let mode = &basis[6];
        let own = |i: usize, j: usize| {
            let held: f64 = basis[..6].iter().map(|v| v[i] * v[j]).sum();
            f64::from(u8::from(i == j)) - held - 2.0 * mode[i] * mode[j]
        };
        let hessian = (0..81).map(|at| 1.0e-4 * own(at / 9, at % 9)).collect();
        let place = Placement {
            turn: [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            from: [0.0; 3],
            to: [0.0; 3],
        };
        // The second one as a search can leave it: turned about the middle of all.
        let centre = |x: [f64; 9]| {
            let total: f64 = masses.iter().step_by(3).sum();
            let mean = [0, 1, 2]
                .map(|a| (0..3).map(|i| masses[3 * i] * x[3 * i + a]).sum::<f64>() / total);
            std::array::from_fn(|i| x[i] - mean[i % 3])
        };
        let other = place.placed(&centre(other));
        (centre(first), std::array::from_fn(|i| other[i]), hessian)
    }

    fn compared(ends: [f64; 2], across: bool, energy: f64) -> Other {
        let (first, other, hessian) = before_a_diatomic(ends, across);
        let masses = [1.0, ends[0], ends[1]].map(|m| [m * AMU; 3]).concat();
        let system = ColdSystem {
            masses: &masses,
            x_ts: &first,
            e_ts: 0.0,
            molecule: true,
            periodic: false,
        };
        let motion = system_motion(&system).expect("a molecule");
        let place = Placement::new(&other, &first, &masses, motion).expect("a turn");
        let start = place.placed(&other);
        let distance = farthest(&start, &first);
        assert!((1.0..1.3).contains(&distance), "{distance}");
        let start_of = start.clone();
        let pointer = Pointer { start, distance };
        compare(&system, &hessian, &other, energy, &start_of, &pointer).expect("a place")
    }

    #[test]
    fn an_exchange_of_equal_atoms_makes_an_image_and_one_of_isotopes_does_not() {
        let kind = |ends, across, energy| match compared(ends, across, energy) {
            Other::Second(pass) => Some((pass.kind, pass.energy)),
            Other::Same => None,
        };
        let image = Some((Kind::Image, 0.0));
        assert_eq!(kind([16.0; 2], false, 0.0), image);
        // A search on a soft way stops with an energy that is a little off.
        assert_eq!(kind([16.0; 2], false, 1.0e-5), image);
        // The same energy does not make it the first pass.
        let other = Some((Kind::Saddle, 0.0));
        assert_eq!(kind([16.0, 16.001], false, 0.0), other);
        // This exchange takes the products to the reactants, and the symmetry number has
        // no such one.
        assert_eq!(kind([16.0; 2], true, 0.0), other);
    }

    #[test]
    fn an_image_is_found_farther_on_and_not_behind() {
        let (first, other, hessian) = before_a_diatomic([16.0; 2], false);
        let masses = [1.0, 16.0, 16.0].map(|m| [m * AMU; 3]).concat();
        let system = ColdSystem {
            masses: &masses,
            x_ts: &first,
            e_ts: 0.0,
            molecule: true,
            periodic: false,
        };
        let motion = system_motion(&system).expect("a molecule");
        let place = Placement::new(&other, &first, &masses, motion).expect("a turn");
        let other = place.placed(&other);
        let at = |part: f64, beyond: bool| {
            let x: Vec<f64> = (first.iter().zip(&other))
                .map(|(a, b)| a + part * (b - a))
                .collect();
            image(&system, &hessian, &x, beyond).expect("a look")
        };
        for (part, beyond) in [(0.1, true), (0.8, false), (1.3, true)] {
            let found = at(part, beyond).unwrap_or_else(|| panic!("none from {part}"));
            assert!(farthest(&found.x, &other) < 1.0e-9);
        }
        assert!(at(0.1, false).is_none() && at(-0.3, true).is_none());
    }

    #[test]
    fn far_passes_take_fewer_steps() {
        let of = |length: f64, fastest: f64| time_steps(1500.0, length, fastest);
        assert_eq!(of(20.0, 0.018), STEPS);
        assert_eq!(of(400.0, 0.018), [34, 68]);
        assert_eq!(of(400.0, 0.1), STEPS);
        assert_eq!(of(400.0, 1.0e-4), [FEWEST / 2, FEWEST]);
    }
}
