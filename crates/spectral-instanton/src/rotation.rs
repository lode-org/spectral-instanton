//! Instanton rate integrated over a hindered internal rotation.
//!
//! One part of a molecule can turn against the rest about a bond that forms
//! or breaks. The hydroxyl of OH + CH4 does so about the C–O axis. When the
//! action changes by less than `ħ` over the turn, no orbit has a Gaussian
//! neighbourhood in that direction and the harmonic rate is wrong at every
//! temperature, also where the orbit is stable.
//!
//! The turn is integrated instead. With `φ` the angle of the turn averaged
//! over the orbit and every other mode relaxed at fixed `φ`,
//!
//! ```text
//! ln κ = ln κ_G + ln ∫ dφ exp(−ΔS(φ)) P(φ) − ln ∫_G,
//! ```
//!
//! where `κ_G` is the Gaussian rate of one orbit, `∫_G` is the Gaussian
//! approximation of the integral about that orbit, and `P(φ)` holds the
//! determinant of the other modes and the Jacobians of the angle, of the
//! rigid motions and of the imaginary-time phase. `κ_G` comes from the cosine
//! solver and the ratio of the integrals from one ring polymer.
//!
//! **One period, one orbit.** The integral covers one period of the turn,
//! `2π/σ`. The period holds one orbit of the kind that `κ_G` counts, so the
//! integrated `κ` multiplies the same transition-state rate, with the same
//! symmetry number, as the Gaussian one. Nothing is multiplied by `σ`. The
//! symmetry number is not an input: it comes from the atoms that the turn
//! exchanges, and each exchange is tested on the surface. The mirror image of
//! a chiral saddle lies in the same period, so the integral holds both, and a
//! rate with half the symmetry number counts it once.
//!
//! **Limits.** A stiff turn has a narrow integrand, `∫ = ∫_G`, and the
//! Gaussian rate comes back. A free turn has a constant integrand and gives
//! the classical partition function of a rotor over one period, which is that
//! of a free quantum rotor up to paths that wind around the circle.
//!
//! The angle is nonlinear in the coordinates. At fixed `φ` the ring is
//! stationary for `S − μ φ`, so the determinant is that of `S″ − μ φ″`.

pub(crate) mod find;

use std::f64::consts::PI;

use rgmin::continuation::{
    continue_natural, Advance, ContinuationError, Leg, NaturalBranch, NaturalOptions,
};
use rgsafemath_core::log_sum_exp_certified;

use crate::bend::{beside, cosines_of, dot, gram, orthonormal, Ring, Steps, NEAR_SPLIT, RIGID};
use crate::cbe_ring::{Factor, Sector};
use crate::dual::Dual;
use crate::error::SiError;
use crate::orbit_file::CosineOrbit;
use crate::pes::Pes;
use crate::quad::gauss_jacobi_rule;
use crate::step_error::Orbit;
use crate::{linalg, spectral, ColdOptions, ColdRate, ColdSystem, KB_DEFAULT};

/// Smallest distance in bohr of a turning atom from the axis.
const OFF_AXIS: f64 = 0.3;
/// Intervals of an orbit between which no dihedral may jump.
const ORBIT_POINTS: usize = 256;
/// Displacement in bohr of the geometries on which an exchange of atoms is
/// tested.
const EXCHANGE_STEP: f64 = 0.05;
/// Energy change under an exchange that counts as none, in units of `k_B T`.
const EXCHANGE_ENERGY: f64 = 1e-3;
/// Geometries on which a larger change is asked for again, and how far apart
/// they are in bohr.
const EXCHANGE_NEARBY: usize = 8;
const EXCHANGE_SHIFT: f64 = 1e-3;
/// Largest distance in bohr between next neighbours but one on a ring that has
/// shrunk to a point. A ring is stationary to `1e-7`.
const POINT: f64 = 1e-6;
/// Angles in half a period among which a minimum of the action is looked for,
/// and the halvings that close in on it.
const VALLEY_ANGLES: usize = 8;
const VALLEY_HALVINGS: usize = 6;
/// `1/3` of the change under a doubling is left of an error in `1/n²`.
const RICHARDSON: f64 = 1.0 / 3.0;

/// How much more than the middle of the orbit an end counts in the other two
/// choices of the angle. The other end counts as much less.
const TILT: f64 = 0.5;

/// An internal rotation: `rotor` turns against `frame` about the axis from
/// the first to the second atom of `axis`. Atoms count from zero.
///
/// Atoms on the axis, such as a hydrogen that is passed along it, belong to
/// neither group.
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Rotation {
    pub axis: [usize; 2],
    pub rotor: Vec<usize>,
    pub frame: Vec<usize>,
}

/// Discretization of the integral over the rotation.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct RotationSettings {
    /// Largest `β_N ω` of the stiffest saddle mode on the coarse ring. The
    /// ring has the smallest power of two that satisfies it. It can be large,
    /// because the ring gives a ratio only and is doubled once.
    pub stiffest_step: f64,
    /// Smallest number of distinct beads.
    pub minimum_beads: usize,
    /// The angular rule grows until `ln ∫` changes by less than this.
    pub angle_tolerance: f64,
    /// Largest number of angles in one period.
    pub maximum_angles: usize,
    /// An angle whose action lies above the lowest one by more than this
    /// contributes nothing.
    pub fall: f64,
}

impl Default for RotationSettings {
    fn default() -> Self {
        Self {
            stiffest_step: 1.1,
            minimum_beads: 16,
            angle_tolerance: 1e-3,
            maximum_angles: 256,
            fall: 20.0,
        }
    }
}

/// Which orbit the Gaussian rate stands on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotationOrbit {
    /// The orbit continued from the saddle, with Morse index 1.
    Saddle,
    /// The orbit turned by half a period. It takes over where the orbit
    /// continued from the saddle is unstable against the turn.
    HalfPeriod,
    /// The orbit at the angle of the lowest action, where both of these are
    /// unstable against the turn. That is so for a twisted orbit between two
    /// planar ones.
    Turned,
}

/// Parts of the error bar of [`RotationRate::log_kappa`].
///
/// `gaussian` is the stopping bar of the Gaussian rate. Every other part is
/// an estimate, not a bound.
#[derive(Clone, Copy, Debug)]
pub struct RotationBar {
    pub gaussian: f64,
    /// Change under a doubling of the beads. Where noise in the forces ended the
    /// search for a ring, also what its last step changed.
    pub beads: f64,
    /// Change under the last doubling of the angles.
    pub angle: f64,
    /// Larger change under two other choices of the angle, each of which weighs
    /// one end of the orbit more than the other. The exact integral does not
    /// depend on the choice. This one does, because it keeps the other modes
    /// Gaussian.
    pub coordinate: f64,
    /// Share of the paths that wind once around the circle in a free turn.
    /// The integral leaves them out.
    pub winding: f64,
}

impl RotationBar {
    /// Sum of the parts.
    pub fn total(&self) -> f64 {
        self.gaussian + self.beads + self.angle + self.coordinate + self.winding
    }
}

/// A rate integrated over a rotation, and the Gaussian rate beside it.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct RotationRate {
    /// `ln κ` integrated over one period of the rotation.
    pub log_kappa: f64,
    pub bar: RotationBar,
    /// Gaussian `ln κ` of one orbit, and its stopping bar.
    pub gaussian: f64,
    pub gaussian_bar: f64,
    pub gaussian_orbit: RotationOrbit,
    /// The solve behind `gaussian` when it is not the one of the caller.
    pub turned: Option<Box<ColdRate>>,
    /// Morse index of the orbit continued from the saddle.
    pub saddle_orbit_index: usize,
    /// Symmetry number `σ`. The period is `2π/σ`.
    pub symmetry: usize,
    /// Largest less smallest action over the period, in units of `ħ`.
    pub action_range: f64,
    /// Weight of the paths that turn by one period, `2 exp(−2π² I/(β σ²))` in
    /// a free turn. They exchange identical nuclei, and nuclear spin decides
    /// how much of them counts: a quarter for three protons. A transition-state
    /// rate with a symmetry number leaves them out, and so do both rates here.
    /// Zero without an exchange. It is not part of the bar.
    pub exchange: f64,
    /// Angles in one period.
    pub angles: usize,
    /// Beads of the coarse and the fine full ring.
    pub beads: [usize; 2],
    pub forces: u64,
    pub hvps: u64,
}

impl RotationRate {
    /// The orbit of [`Self::turned`].
    pub(crate) fn turned_orbit(&self) -> Option<Result<Orbit, SiError>> {
        self.turned.as_ref().map(|rate| {
            let orbit = CosineOrbit::from_cold(rate)?;
            Ok(Orbit::new(orbit.coeff, orbit.k_count, orbit.map))
        })
    }
}

/// Positions of `orbit` at the distinct beads `τ = (j + ½) β_N` of `ring`.
fn on_ring<P: Pes>(orbit: &Orbit, ring: &Ring<'_, P>) -> Result<Vec<f64>, SiError> {
    let mut out = Vec::with_capacity(ring.n * ring.d);
    for j in 0..ring.n {
        let x = orbit.at(PI * (j as f64 + 0.5) / ring.n as f64)?;
        out.extend(x.iter().zip(&ring.root).map(|(x, r)| x * r));
    }
    Ok(out)
}

fn sub(a: [Dual; 3], b: [Dual; 3]) -> [Dual; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [Dual; 3], b: [Dual; 3]) -> [Dual; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn inner(a: [Dual; 3], b: [Dual; 3]) -> Dual {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Dihedral angle from atom `f` to atom `r` about the axis `a → b`, and its
/// gradient, for the atoms `[f, a, b, r]`.
///
/// The gradient of an atom off the axis is `u × q / |q_⊥|²`. Moving an end of
/// the axis moves the axis at the height of `f` and of `r`, which gives the
/// other two.
fn dihedral(x: &[[Dual; 3]; 4]) -> (f64, [[Dual; 3]; 4]) {
    let [f, a, b, r] = *x;
    let (g, p, q) = (sub(b, a), sub(f, a), sub(r, b));
    let length = inner(g, g).sqrt();
    let u = g.map(|v| v / length);
    let (up, uq) = (cross(u, p), cross(u, q));
    let angle = inner(up, q).re.atan2(inner(up, uq).re);
    let (high_p, high_q) = (inner(p, u) / length, inner(q, u) / length);
    let (np, nq) = (inner(up, up), inner(uq, uq));
    let df = up.map(|v| -(v / np));
    let dr = uq.map(|v| v / nq);
    let one = Dual::real(1.0);
    let da = [0, 1, 2].map(|i| high_q * dr[i] - (one - high_p) * df[i]);
    let db = [0, 1, 2].map(|i| -((one + high_q) * dr[i]) - high_p * df[i]);
    (angle, [df, da, db, dr])
}

/// Value nearest to `near` that differs from `angle` by full turns.
fn unwrap(angle: f64, near: f64) -> f64 {
    angle - 2.0 * PI * ((angle - near) / (2.0 * PI)).round()
}

/// The angle of a turn: the mean dihedral over the pairs of a rotor and a
/// frame atom, zero at the saddle. An exchange of atoms by a turn of `2π/σ`
/// changes it by exactly `2π/σ`, whatever the shape of the two groups.
pub(crate) struct Turn {
    axis: [usize; 2],
    rotor: Vec<usize>,
    /// `[f, a, b, r]` and the dihedral at the saddle.
    pairs: Vec<([usize; 4], f64)>,
    symmetry: usize,
}

impl Turn {
    pub(crate) fn new<P: Pes>(
        rotation: &Rotation,
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
    ) -> Result<Self, SiError> {
        let atoms = system.masses.len() / 3;
        let Rotation { axis, rotor, frame } = rotation;
        let mut named: Vec<usize> = axis.iter().chain(rotor).chain(frame).copied().collect();
        named.sort_unstable();
        if named.last().is_some_and(|&last| last >= atoms) {
            return Err(SiError::value(format!(
                "the rotation names an atom beyond the {atoms} of the molecule"
            )));
        }
        if named.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(SiError::value("the rotation names an atom twice"));
        }
        if rotor.is_empty() || frame.is_empty() {
            return Err(SiError::value(
                "the rotation needs an atom in its rotor and one in its frame",
            ));
        }
        let azimuths = |group: &[usize]| -> Result<Vec<(f64, usize)>, SiError> {
            let mut out = Vec::new();
            for &atom in group {
                let (angle, distance) = azimuth(system.x_ts, *axis, atom);
                if !(distance > OFF_AXIS) {
                    return Err(SiError::value(format!(
                        "atom {atom} of the rotation lies on its axis at the saddle"
                    )));
                }
                out.push((angle, atom));
            }
            out.sort_by(|a, b| a.0.total_cmp(&b.0));
            Ok(out)
        };
        let (turning, fixed) = (azimuths(rotor)?, azimuths(frame)?);
        let folds = [
            fold(&turning, *axis, pes, system, beta)?,
            fold(&fixed, *axis, pes, system, beta)?,
        ];
        let mut pairs = Vec::new();
        for &f in frame {
            for &r in rotor {
                let four = [f, axis[0], axis[1], r];
                let (angle, _) = dihedral(&four.map(|i| place(system.x_ts, i)));
                pairs.push((four, angle));
            }
        }
        Ok(Self {
            axis: *axis,
            rotor: rotor.clone(),
            pairs,
            symmetry: folds[0] / greatest_common_divisor(folds[0], folds[1]) * folds[1],
        })
    }

    fn period(&self) -> f64 {
        2.0 * PI / self.symmetry as f64
    }

    /// Angle of one geometry near `near`, with its gradient and Hessian.
    pub(crate) fn jet(&self, x: &[f64], near: f64) -> (f64, Vec<f64>, Vec<f64>) {
        let d = x.len();
        let share = 1.0 / self.pairs.len() as f64;
        let (mut value, mut gradient, mut hessian) = (0.0, vec![0.0; d], vec![0.0; d * d]);
        for (four, zero) in &self.pairs {
            let mut points = four.map(|i| place(x, i));
            for column in 0..12 {
                points[column / 3][column % 3].du = 1.0;
                let (angle, slopes) = dihedral(&points);
                points[column / 3][column % 3].du = 0.0;
                if column == 0 {
                    value += share * unwrap(angle - zero, near);
                }
                let at = 3 * four[column / 3] + column % 3;
                for (row, slope) in slopes.iter().flatten().enumerate() {
                    let to = 3 * four[row / 3] + row % 3;
                    if column == 0 {
                        gradient[to] += share * slope.re;
                    }
                    hessian[to * d + at] += share * slope.du;
                }
            }
        }
        (value, gradient, hessian)
    }

    /// Angle of an orbit from the saddle, in `(−π, π]`, for [`Self::jet`] to
    /// count from. The dihedrals of an orbit half a turn away lie on both sides
    /// of `±π`, where their mean means nothing. The mean direction does.
    fn direction(&self, beads: &[f64], d: usize) -> f64 {
        let (mut sine, mut cosine) = (0.0, 0.0);
        for x in beads.chunks_exact(d) {
            for (four, zero) in &self.pairs {
                let (angle, _) = dihedral(&four.map(|i| place(x, i)));
                sine += (angle - zero).sin();
                cosine += (angle - zero).cos();
            }
        }
        sine.atan2(cosine)
    }

    /// The atom that `orbit` takes through the axis, if there is one. Its dihedral jumps
    /// by half a turn there, so the mean over the beads is no angle of the molecule.
    fn atom_on_axis(&self, orbit: &Orbit) -> Result<Option<usize>, SiError> {
        let mut before: Option<Vec<f64>> = None;
        for k in 0..=ORBIT_POINTS {
            let x = orbit.at(PI * k as f64 / ORBIT_POINTS as f64)?;
            let of = |x: &[f64], four: &[usize; 4]| dihedral(&four.map(|i| place(x, i))).0;
            let jumps = |last: &Vec<f64>, four: &[usize; 4]| {
                unwrap(of(&x, four) - of(last, four), 0.0).abs() > 0.5 * PI
            };
            let jumped = (before.as_ref())
                .and_then(|last| self.pairs.iter().find(|(four, _)| jumps(last, four)));
            if let Some((four, _)) = jumped {
                let away = |atom: usize| azimuth(&x, self.axis, atom).1;
                let [frame, .., rotor] = *four;
                return Ok(Some(if away(frame) < away(rotor) {
                    frame
                } else {
                    rotor
                }));
            }
            before = Some(x);
        }
        Ok(None)
    }

    /// Turn the rotor of one geometry by `angle` about its axis.
    fn turned(&self, x: &mut [f64], angle: f64) {
        turn_atoms(x, self.axis, self.rotor.iter().copied(), angle);
    }
}

/// Gradient of the angle of `rotation` at `x`, or none where it names no four atoms
/// of `x`.
pub(crate) fn angle_slope(rotation: &Rotation, x: &[f64]) -> Option<Vec<f64>> {
    let Rotation { axis, rotor, frame } = rotation;
    let named = axis.iter().chain(rotor).chain(frame);
    if rotor.is_empty() || frame.is_empty() || named.copied().any(|atom| 3 * atom >= x.len()) {
        return None;
    }
    let share = 1.0 / (rotor.len() * frame.len()) as f64;
    let mut slope = vec![0.0; x.len()];
    for &f in frame {
        for &r in rotor {
            let four = [f, axis[0], axis[1], r];
            let (_, parts) = dihedral(&four.map(|i| place(x, i)));
            for (atom, part) in four.iter().zip(&parts) {
                for (to, part) in slope[3 * atom..].iter_mut().zip(part) {
                    *to += share * part.re;
                }
            }
        }
    }
    slope.iter().all(|part| part.is_finite()).then_some(slope)
}

/// Turn `atoms` of one geometry by `angle` about `axis`.
fn turn_atoms(x: &mut [f64], axis: [usize; 2], atoms: impl Iterator<Item = usize>, angle: f64) {
    let at = |i: usize| [x[3 * i], x[3 * i + 1], x[3 * i + 2]];
    let (a, b) = (at(axis[0]), at(axis[1]));
    let g = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let length = dot(&g, &g).sqrt();
    let u = g.map(|v| v / length);
    let (s, c) = angle.sin_cos();
    for atom in atoms {
        let p = at_offset(x, atom, b);
        let along = dot(&p, &u);
        let across = [
            u[1] * p[2] - u[2] * p[1],
            u[2] * p[0] - u[0] * p[2],
            u[0] * p[1] - u[1] * p[0],
        ];
        for i in 0..3 {
            x[3 * atom + i] = b[i] + c * p[i] + s * across[i] + (1.0 - c) * along * u[i];
        }
    }
}

fn at_offset(x: &[f64], atom: usize, origin: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| x[3 * atom + i] - origin[i])
}

fn place(x: &[f64], atom: usize) -> [Dual; 3] {
    [0, 1, 2].map(|i| Dual::real(x[3 * atom + i]))
}

/// Angle of an atom about the axis from a fixed direction, and its distance
/// from the axis.
fn azimuth(x: &[f64], axis: [usize; 2], atom: usize) -> (f64, f64) {
    let origin = at_offset(x, axis[0], [0.0; 3]);
    let g = at_offset(x, axis[1], origin);
    let length = dot(&g, &g).sqrt();
    let u = g.map(|v| v / length);
    // The Cartesian direction furthest from the axis.
    let least = (0..3)
        .min_by(|&i, &j| u[i].abs().total_cmp(&u[j].abs()))
        .unwrap_or(0);
    let mut e = u.map(|v| -v * u[least]);
    e[least] += 1.0;
    let norm = dot(&e, &e).sqrt();
    let e = e.map(|v| v / norm);
    let h = [
        u[1] * e[2] - u[2] * e[1],
        u[2] * e[0] - u[0] * e[2],
        u[0] * e[1] - u[1] * e[0],
    ];
    let p = at_offset(x, atom, origin);
    let (c, s) = (dot(&p, &e), dot(&p, &h));
    (s.atan2(c), c.hypot(s))
}

fn greatest_common_divisor(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        greatest_common_divisor(b, a % b)
    }
}

/// Largest `k` for which a turn of the group by `2π/k` only exchanges atoms
/// that the masses and the surface do not tell apart. `group` is sorted by
/// angle.
///
/// The surface is asked with the group as it is and turned to both sides.
fn fold<P: Pes>(
    group: &[(f64, usize)],
    axis: [usize; 2],
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
) -> Result<usize, SiError> {
    let m = group.len();
    for k in (2..=m).rev().filter(|k| m.is_multiple_of(*k)) {
        let shift = m / k;
        let exchange = |i: usize| (group[i].1, group[(i + shift) % m]);
        // Each atom lands nearer to the one it replaces than to any other
        // image of itself.
        let lands = (0..m).all(|i| {
            let (from, (angle, to)) = exchange(i);
            let miss = unwrap(angle - group[i].0 - 2.0 * PI / k as f64, 0.0).abs();
            miss < 0.5 * PI / k as f64 && system.masses[3 * from] == system.masses[3 * to]
        });
        if !lands {
            continue;
        }
        let pairs: Vec<(usize, usize)> = (0..m)
            .map(|i| {
                let (from, (_, to)) = exchange(i);
                (from, to)
            })
            .collect();
        let mut unlike = false;
        for side in [0.0, 1.0, -1.0] {
            let mut x = system.x_ts.to_vec();
            let atoms = group.iter().map(|&(_, atom)| atom);
            turn_atoms(&mut x, axis, atoms, side * 0.5 * PI / m as f64);
            for (i, x) in x.iter_mut().enumerate() {
                *x += EXCHANGE_STEP * (1.0 + 2.3 * i as f64).sin();
            }
            if tells_apart(&x, &pairs, pes, beta)? {
                unlike = true;
                break;
            }
        }
        if !unlike {
            return Ok(k);
        }
    }
    Ok(1)
}

/// Whether the energy near `x` depends on which atom of each of `pairs` is
/// where.
///
/// Noise in the energies changes them too. A difference between unlike atoms is
/// smooth, so it has one sign and nearly one size on geometries close to each
/// other. Noise has not.
fn tells_apart<P: Pes>(
    x: &[f64],
    pairs: &[(usize, usize)],
    pes: &mut P,
    beta: f64,
) -> Result<bool, SiError> {
    let mut energy = |x: &[f64]| match pes.try_evaluate(x, 1, x.len(), 0)?.energy.first() {
        Some(value) if value.is_finite() => Ok(*value),
        _ => Err(SiError::runtime(
            "the surface returned no finite energy where two atoms of the rotation were exchanged",
        )),
    };
    let (mut least, mut most) = (f64::INFINITY, f64::NEG_INFINITY);
    for point in 0..EXCHANGE_NEARBY {
        let mut moved = x.to_vec();
        for (i, v) in moved.iter_mut().enumerate() {
            *v += EXCHANGE_SHIFT * (point as f64 * (1.0 + i as f64)).sin();
        }
        let mut exchanged = moved.clone();
        for &(from, to) in pairs {
            exchanged[3 * to..3 * to + 3].copy_from_slice(&moved[3 * from..3 * from + 3]);
        }
        // An engine that starts from its last answer favours the second of two
        // points. The order alternates, so that this has no one sign.
        let change = if point % 2 == 0 {
            let before = energy(&moved)?;
            energy(&exchanged)? - before
        } else {
            energy(&exchanged)? - energy(&moved)?
        };
        if point == 0 && beta * change.abs() < EXCHANGE_ENERGY {
            return Ok(false);
        }
        (least, most) = (least.min(change), most.max(change));
        // `least` and `most` have one sign and differ by less than twofold.
        if !((least > 0.0 && least > 0.5 * most) || (most < 0.0 && most < 0.5 * least)) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// A ring that is stationary at a fixed angle.
#[derive(Clone)]
struct Held {
    angle: f64,
    y: Vec<f64>,
    /// `μ` of `S − μ φ`, in the units of [`Ring::gradient`].
    multiplier: f64,
    action: f64,
    /// Logarithm of the integrand, once it is known.
    log_weight: Option<f64>,
}

/// One ring, one choice of the angle and the rings already held on it.
struct Circle<'r, 'p, P: Pes> {
    ring: &'r mut Ring<'p, P>,
    turn: &'r Turn,
    /// Share of each bead in the angle.
    share: Vec<f64>,
    held: Vec<Held>,
    /// The ways that ended early. A rule with more angles asks for them again.
    lost: Vec<Lost>,
}

/// A way from the ring `from` of [`Circle::held`] to an angle that it did not reach.
struct Lost {
    from: usize,
    angle: f64,
    /// Largest action on the way.
    highest: f64,
    why: String,
}

/// The angle of a ring, its gradient in the distinct beads, and its Hessian,
/// which couples no two beads.
struct RingAngle {
    value: f64,
    gradient: Vec<f64>,
    norm: f64,
    hessian: Vec<Vec<f64>>,
}

impl<'r, 'p, P: Pes> Circle<'r, 'p, P> {
    /// Circle through the stationary ring `y`. The angle weighs the first end of
    /// the orbit with `1 + tilt` and the last with `1 - tilt`.
    fn new(
        ring: &'r mut Ring<'p, P>,
        turn: &'r Turn,
        y: Vec<f64>,
        tilt: f64,
    ) -> Result<Self, SiError> {
        let n = ring.n as f64;
        let share = (0..ring.n)
            .map(|j| {
                let lean = tilt * (PI * (j as f64 + 0.5) / n).cos();
                (1.0 + lean) / n
            })
            .collect();
        let action = ring.gradient(&y)?.0;
        let mut circle = Self {
            ring,
            turn,
            share,
            held: Vec::new(),
            lost: Vec::new(),
        };
        let near = turn.direction(&circle.ring.cartesian(&y), circle.ring.d);
        let angle = circle.angle(&y, near).value;
        circle.held.push(Held {
            angle,
            y,
            multiplier: 0.0,
            action,
            log_weight: None,
        });
        Ok(circle)
    }

    fn lowest(&self) -> f64 {
        self.held
            .iter()
            .fold(f64::INFINITY, |low, held| low.min(held.action))
    }

    fn origin(&self) -> f64 {
        self.held[0].angle
    }

    fn angle(&self, y: &[f64], near: f64) -> RingAngle {
        let d = self.ring.d;
        let x = self.ring.cartesian(y);
        let mut out = RingAngle {
            value: 0.0,
            gradient: Vec::with_capacity(y.len()),
            norm: 0.0,
            hessian: Vec::with_capacity(self.ring.n),
        };
        for (bead, share) in x.chunks_exact(d).zip(&self.share) {
            let (value, gradient, mut hessian) = self.turn.jet(bead, near);
            out.value += share * value;
            let root = &self.ring.root;
            out.gradient
                .extend(gradient.iter().zip(root).map(|(g, r)| share * g / r));
            for (i, h) in hessian.iter_mut().enumerate() {
                *h *= share / (root[i / d] * root[i % d]);
            }
            out.hessian.push(hessian);
        }
        out.norm = dot(&out.gradient, &out.gradient).sqrt();
        out
    }

    /// Even sector of `S − μ φ`, bordered by the rigid motions and the angle.
    fn bordered(
        &self,
        blocks: &mut [Vec<f64>],
        rigid: &[f64],
        angle: &RingAngle,
        multiplier: f64,
    ) -> Sector {
        for (block, hessian) in blocks.iter_mut().zip(&angle.hessian) {
            for (b, h) in block.iter_mut().zip(hessian) {
                *b -= multiplier * h;
            }
        }
        let along: Vec<f64> = angle.gradient.iter().map(|g| g / angle.norm).collect();
        let border = beside(rigid, RIGID, &along, 1);
        self.ring.sector(blocks, -1.0, &border, RIGID + 1)
    }

    /// The ring `from` with every bead turned alike, to the angle `to`.
    fn rigid(&self, from: &Held, to: f64) -> Vec<f64> {
        let d = self.ring.d;
        let mut x = self.ring.cartesian(&from.y);
        for bead in x.chunks_exact_mut(d) {
            self.turn.turned(bead, to - from.angle);
        }
        for (i, v) in x.iter_mut().enumerate() {
            *v *= self.ring.root[i % d];
        }
        x
    }

    /// Whether every bead of `y` lies on one point. That is the saddle at this
    /// angle. It is stationary too, but it has no phase to integrate over.
    fn is_point(&self, y: &[f64]) -> bool {
        self.ring.largest(&self.ring.velocity(y)) < POINT
    }

    /// Ring with the angle `to` and every other mode stationary, near `from`.
    fn hold(&mut self, from: &Held, to: f64) -> Result<Held, SiError> {
        let mut y = self.rigid(from, to);
        let mut multiplier = from.multiplier;
        let mut factored: Option<(Sector, Factor)> = None;
        let mut before = f64::INFINITY;
        let mut steps = Steps::default();
        for _ in 0..40 {
            let (action, g) = self.ring.gradient(&y)?;
            let angle = self.angle(&y, to);
            let fresh = factored.is_none();
            let (sector, factor) = match factored.take() {
                Some(kept) => kept,
                None => {
                    let rigid = orthonormal(&self.ring.generators(&y), RIGID)?;
                    let mut blocks = self.ring.blocks(&y)?;
                    let sector = self.bordered(&mut blocks, &rigid, &angle, multiplier);
                    let factor = sector.factor()?;
                    (sector, factor)
                }
            };
            let rhs: Vec<f64> = g
                .iter()
                .zip(&angle.gradient)
                .map(|(g, b)| multiplier * b - g)
                .collect();
            let mut target = [0.0; RIGID + 1];
            target[RIGID] = (to - angle.value) / angle.norm;
            let (step, forces) = sector.solve(&factor, &rhs, &target);
            let largest = self.ring.largest(&step);
            // An old factor serves while its steps shrink fast.
            if !fresh && !(largest < 0.3 * before) {
                before = f64::INFINITY;
                continue;
            }
            if !(largest < 0.6) {
                break;
            }
            for (v, s) in y.iter_mut().zip(&step) {
                *v += s;
            }
            let shift = -forces[RIGID] / angle.norm;
            multiplier += shift;
            let noisy = !(largest < 1e-7) && steps.end_in_noise(step, largest);
            if largest < 1e-7 || noisy {
                if self.is_point(&y) {
                    return Err(SiError::runtime(
                        "the ring shrinks to a point at a fixed angle of the rotation",
                    ));
                }
                // Every ring on the branch has one negative mode at its angle.
                // Newton's method can leave it for a ring that runs twice in one
                // period, which has more.
                if factor.negative != RIGID + 2 {
                    return Err(SiError::runtime(
                        "a mode besides the rotation turns unstable at a fixed angle",
                    ));
                }
                let mut action = action;
                if noisy {
                    self.ring.unsettled = Some(steps.unsettled(&y, shift));
                    action = self.ring.gradient(&y)?.0;
                }
                return Ok(Held {
                    angle: to,
                    y,
                    multiplier,
                    action,
                    log_weight: None,
                });
            }
            before = largest;
            factored = Some((sector, factor));
        }
        Err(SiError::runtime(
            "the ring did not relax at a fixed angle of the rotation",
        ))
    }

    /// Logarithm of the integrand at a ring. With `held` the angle is fixed,
    /// and without it the angle is one of the Gaussian modes. The second
    /// value counts the negative modes, even and odd.
    ///
    /// `sqrt(β_N / π) ∫ exp(W_held − W_free) dφ` is then the ratio of the
    /// integral to its Gaussian approximation.
    ///
    /// Where noise ended the search for `ring`, the noise of the ring takes in
    /// what its last step changed.
    fn log_weight(&mut self, ring: &Held, held: bool) -> Result<(f64, (usize, usize)), SiError> {
        let weight = self.weight_of(ring, held)?;
        if let Some((y, shift)) = self.ring.before_last_step(&ring.y) {
            let before = Held {
                action: self.ring.gradient(&y)?.0,
                y,
                multiplier: ring.multiplier - shift,
                ..ring.clone()
            };
            let change = (self.weight_of(&before, held)?.0 - weight.0).abs();
            self.ring.noise = self.ring.noise.max(change);
        }
        Ok(weight)
    }

    fn weight_of(&mut self, ring: &Held, held: bool) -> Result<(f64, (usize, usize)), SiError> {
        let generators = self.ring.generators(&ring.y);
        let rigid = orthonormal(&generators, RIGID)?;
        let mut blocks = self.ring.blocks(&ring.y)?;
        let mut log = -ring.action;
        let (sector, borders) = if held {
            let angle = self.angle(&ring.y, ring.angle);
            log -= angle.norm.ln();
            (
                self.bordered(&mut blocks, &rigid, &angle, ring.multiplier),
                RIGID + 1,
            )
        } else {
            (self.ring.sector(&blocks, -1.0, &rigid, RIGID), RIGID)
        };
        let mut velocity = self.ring.velocity(&ring.y);
        let speed = dot(&velocity, &velocity).sqrt();
        velocity.iter_mut().for_each(|v| *v /= speed);
        let even = sector.factor()?;
        let odd = self.ring.sector(&blocks, 1.0, &velocity, 1).factor()?;
        let index = even
            .negative
            .checked_sub(borders)
            .zip(odd.negative.checked_sub(1))
            .ok_or_else(|| SiError::runtime("a bordered sector lost its border"))?;
        log += linalg::lu_logabs(&gram(&rigid, RIGID, &generators, RIGID), RIGID)?;
        log += speed.ln() - 0.5 * (even.logabs + odd.logabs);
        if !log.is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("weight of a turned ring"),
            });
        }
        Ok((log, index))
    }

    /// Position in `held` of the ring at `angle`. It is followed from the
    /// nearest ring that is known, or from the next ones when that one is
    /// lost. A ring is lost at a singular point on the way, where a second
    /// mode turns unstable on the side of a high barrier. `None` when it was
    /// lost there, more than `fall` above the lowest action, and the orbit
    /// turned as it is lies that high at `angle` too, so that no other well
    /// is missed.
    fn at(&mut self, angle: f64, fall: f64) -> Result<Option<usize>, SiError> {
        let miss = |held: &Held| (held.angle - angle).abs();
        let mut order: Vec<usize> = (0..self.held.len()).collect();
        order.sort_by(|&i, &j| miss(&self.held[i]).total_cmp(&miss(&self.held[j])));
        if miss(&self.held[order[0]]) < 1e-9 {
            return Ok(Some(order[0]));
        }
        let options = NaturalOptions::default().with_min_step(1e-2);
        let mut lost = None;
        let mut highest = f64::NEG_INFINITY;
        for number in order.into_iter().take(4) {
            let known = |way: &&Lost| way.from == number && way.angle == angle;
            if let Some(way) = self.lost.iter().find(known) {
                highest = highest.max(way.highest);
                lost.get_or_insert_with(|| way.why.clone());
                continue;
            }
            let from = self.held[number].clone();
            let start = from.angle;
            // The parameter is the distance turned, which grows in both
            // senses.
            let sense = (angle - start).signum();
            let mut path = Follow {
                circle: self,
                start,
                sense,
                highest: from.action,
            };
            let stations = [(angle - start).abs()];
            match continue_natural(&mut path, from, 0.0, &stations, &options) {
                Ok(path) => {
                    self.held.push(Held {
                        angle,
                        ..path.point
                    });
                    return Ok(Some(self.held.len() - 1));
                }
                Err(ContinuationError::Branch(error)) => return Err(error),
                Err(error) => {
                    let top = path.highest;
                    highest = highest.max(top);
                    let cause = match error {
                        ContinuationError::Stalled { at, cause, .. } => format!(
                            "{cause} near {:.1} degrees",
                            (start + sense * at).to_degrees()
                        ),
                        other => other.to_string(),
                    };
                    let why = format!(
                        "the ring was lost on the turn from {:.1} to {:.1} degrees: {cause}",
                        start.to_degrees(),
                        angle.to_degrees()
                    );
                    lost.get_or_insert_with(|| why.clone());
                    self.lost.push(Lost {
                        from: number,
                        angle,
                        highest: top,
                        why,
                    });
                }
            }
        }
        let turned = self.rigid(&self.held[0], angle);
        let ceiling = self.lowest() + fall;
        if highest > ceiling && self.ring.gradient(&turned)?.0 > ceiling {
            return Ok(None);
        }
        Err(SiError::runtime(lost.unwrap_or_default()))
    }

    /// The stable orbit of lowest action, when the first ring and the one half a
    /// period away are both unstable against the turn. The multiplier is the
    /// slope of the action in the angle, so a minimum lies where it changes sign
    /// on the way from the first ring. `None` when it nowhere does.
    fn valley(&mut self) -> Result<Option<Vec<f64>>, SiError> {
        let origin = self.origin();
        let step = self.turn.period() / (2 * VALLEY_ANGLES) as f64;
        let mut lowest: Option<Held> = None;
        for sense in [1.0, -1.0] {
            let mut falls = Some(0.0);
            for k in 1..=VALLEY_ANGLES {
                let mut far = k as f64 * step;
                if !(sense * self.reach(origin + sense * far)?.multiplier > 0.0) {
                    falls = Some(far);
                    continue;
                }
                let Some(mut near) = falls.take() else {
                    continue;
                };
                for _ in 0..VALLEY_HALVINGS {
                    let middle = 0.5 * (near + far);
                    if sense * self.reach(origin + sense * middle)?.multiplier > 0.0 {
                        far = middle;
                    } else {
                        near = middle;
                    }
                }
                let ring = self.reach(origin + sense * far)?;
                if lowest.as_ref().is_none_or(|low| ring.action < low.action) {
                    lowest = Some(ring);
                }
            }
        }
        lowest.map(|ring| self.ring.relax(ring.y)).transpose()
    }

    /// The ring at `angle`, however high its action is.
    fn reach(&mut self, angle: f64) -> Result<Held, SiError> {
        let at = self.at(angle, f64::INFINITY)?;
        at.map(|at| self.held[at].clone())
            .ok_or_else(|| SiError::runtime("the ring was lost on the turn"))
    }

    /// Log-weight at `angle` over that of the free ring, or `−∞` where the
    /// action lies too far above the lowest one.
    fn value(&mut self, angle: f64, fall: f64) -> Result<f64, SiError> {
        let Some(at) = self.at(angle, fall)? else {
            return Ok(f64::NEG_INFINITY);
        };
        if let Some(value) = self.held[at].log_weight {
            return Ok(value);
        }
        let lowest = self.lowest();
        let ring = self.held[at].clone();
        let value = if ring.action - lowest > fall {
            f64::NEG_INFINITY
        } else {
            let (value, index) = self.log_weight(&ring, true)?;
            if index != (1, 0) {
                return Err(SiError::runtime(format!(
                    "{} modes besides the rotation are negative at {:.1} degrees",
                    index.0 + index.1,
                    angle.to_degrees()
                )));
            }
            value
        };
        self.held[at].log_weight = Some(value);
        Ok(value)
    }

    /// `ln ∫ exp(W) dφ` over one period by the trapezoidal rule of `angles`,
    /// a power of two, which starts at the orbit. The rule for a periodic
    /// integrand converges faster than any power of the step. Each doubling
    /// adds the angles midway between the old ones, which are the nodes of a
    /// Gauss–Chebyshev rule in `cos σ(φ − φ₀)` on either side of the orbit.
    fn integral(&mut self, angles: usize, fall: f64) -> Result<f64, SiError> {
        let origin = self.origin();
        let period = self.turn.period();
        let mut logs = vec![self.value(origin, fall)?];
        logs.push(self.value(origin + 0.5 * period, fall)?);
        let mut order = 1;
        while 4 * order <= angles {
            let mut nodes = gauss_jacobi_rule(order, -0.5, -0.5)?.nodes;
            nodes.sort_by(|a, b| b.total_cmp(a));
            for x in nodes {
                let offset = x.acos() / self.turn.symmetry as f64;
                logs.push(self.value(origin + offset, fall)?);
                logs.push(self.value(origin - offset, fall)?);
            }
            order *= 2;
        }
        let step = period / angles as f64;
        Ok(log_sum_exp_certified(&logs) + step.ln())
    }
}

/// Continuation in the distance turned from `start`.
struct Follow<'c, 'r, 'p, P: Pes> {
    circle: &'c mut Circle<'r, 'p, P>,
    start: f64,
    sense: f64,
    /// Largest action on the way.
    highest: f64,
}

impl<P: Pes> NaturalBranch for Follow<'_, '_, '_, P> {
    type Point = Held;
    type Error = SiError;

    fn advance(&mut self, from: &Held, leg: &Leg) -> Result<Advance<Held, SiError>, SiError> {
        match self.circle.hold(from, self.start + self.sense * leg.to) {
            Ok(point) => {
                self.highest = self.highest.max(point.action);
                Ok(Advance::Reached {
                    point,
                    contraction: None,
                })
            }
            Err(cause @ SiError::Runtime(_)) => Ok(Advance::Shorten {
                cause,
                contraction: None,
            }),
            Err(error) => Err(error),
        }
    }
}

/// The orbit of the Gaussian rate on one ring.
struct Reference {
    /// Ring of the orbit continued from the saddle.
    saddle: Vec<f64>,
    index: usize,
    /// The stable orbit, when that is another one, and where it lies.
    turned: Option<(Vec<f64>, RotationOrbit)>,
    /// Logarithm of its Gaussian integral, up to the constant of
    /// [`Circle::log_weight`].
    log_gaussian: f64,
}

/// Find the stable orbit on `ring` from the orbit continued from the saddle.
fn reference<P: Pes>(
    ring: &mut Ring<'_, P>,
    turn: &Turn,
    orbit: &Orbit,
) -> Result<Reference, SiError> {
    let start = on_ring(orbit, ring)?;
    let saddle = ring.relax(start)?;
    let mut circle = Circle::new(ring, turn, saddle.clone(), 0.0)?;
    let first = circle.held[0].clone();
    let (log_gaussian, (even, odd)) = circle.log_weight(&first, false)?;
    match (even, odd) {
        (1, 0) => Ok(Reference {
            saddle,
            index: 1,
            turned: None,
            log_gaussian,
        }),
        (2, 0) => {
            let angle = first.angle + 0.5 * turn.period();
            let start = match circle.at(angle, f64::INFINITY)? {
                Some(at) => circle.held[at].y.clone(),
                None => circle.rigid(&first, angle),
            };
            let half = circle.ring.relax(start)?;
            let stable = |circle: &mut Circle<'_, '_, P>, y: &[f64]| -> Result<_, SiError> {
                let ring = Held {
                    y: y.to_vec(),
                    multiplier: 0.0,
                    action: circle.ring.gradient(y)?.0,
                    ..first.clone()
                };
                let (log_gaussian, index) = circle.log_weight(&ring, false)?;
                Ok((index == (1, 0) && ring.action < first.action).then_some(log_gaussian))
            };
            let mut found =
                stable(&mut circle, &half)?.map(|log| (half, RotationOrbit::HalfPeriod, log));
            if found.is_none() {
                if let Some(y) = circle.valley()? {
                    found = stable(&mut circle, &y)?.map(|log| (y, RotationOrbit::Turned, log));
                }
            }
            let Some((y, place, log_gaussian)) = found else {
                return Err(SiError::runtime(
                    "the orbit is unstable against the rotation and no stable one was found at \
                     another angle",
                ));
            };
            Ok(Reference {
                saddle,
                index: 2,
                turned: Some((y, place)),
                log_gaussian,
            })
        }
        _ => Err(SiError::index(1, even + odd)),
    }
}

/// Rate at `temperature` integrated over an internal rotation, with the
/// Gaussian rate of one orbit beside it.
///
/// Refuses a system that is not a free nonlinear molecule, a rotation that
/// cannot be followed around its period, and an angle at which another mode
/// than the rotation is unstable.
pub fn rotation_integrated_rate<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    temperature: f64,
    rotation: &Rotation,
    settings: &RotationSettings,
) -> Result<RotationRate, SiError> {
    let mut orbit = None;
    let result = crate::cold::cold_ln_kappa_with_orbit(
        pes,
        system,
        1.0 / (KB_DEFAULT * temperature),
        ColdOptions::default(),
        |coeff, k_count, map| {
            orbit = Some(Orbit::new(coeff, k_count, map));
            Ok(())
        },
    );
    let rate = match result {
        Ok(rate) => Some(rate),
        Err(SiError::Index { .. }) => None,
        Err(error) => return Err(error),
    };
    let orbit = orbit.ok_or_else(|| SiError::runtime("the solver returned no orbit"))?;
    let gaussian = rate.as_ref().map(|rate| (rate.log_kappa, rate.bar));
    integrate_over_rotation(
        pes,
        system,
        temperature,
        rotation,
        settings,
        &orbit,
        gaussian,
        ColdOptions::default(),
        |_| {},
    )
}

/// [`rotation_integrated_rate`] about an orbit that is already solved.
/// `gaussian` is its rate and bar, and `None` when its Morse index is not
/// one. `options` are those of a solve for a stable orbit at another angle.
/// `before_turned` is called before that solve, once the integral is done.
#[allow(clippy::too_many_arguments)]
pub(crate) fn integrate_over_rotation<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    temperature: f64,
    rotation: &Rotation,
    settings: &RotationSettings,
    orbit: &Orbit,
    gaussian: Option<(f64, f64)>,
    options: ColdOptions<'_>,
    before_turned: impl FnOnce(&mut P),
) -> Result<RotationRate, SiError> {
    if !matches!(
        crate::cold::system_motion(system)?,
        spectral::ExternalMotion::Molecule { linear: false }
    ) {
        return Err(SiError::value(
            "the rotation integral is defined for a free nonlinear molecule",
        ));
    }
    if !(settings.angle_tolerance > 0.0 && settings.stiffest_step > 0.0 && settings.fall > 0.0)
        || settings.maximum_angles < 16
    {
        return Err(SiError::value(
            "the rotation integral needs positive tolerances and at least 16 angles",
        ));
    }
    let beta = 1.0 / (KB_DEFAULT * temperature);
    let turn = Turn::new(rotation, pes, system, beta)?;
    if let Some(atom) = turn.atom_on_axis(orbit)? {
        return Err(SiError::runtime(format!(
            "the path takes atom {atom} through the axis of the rotation, where its angle has no \
             meaning"
        )));
    }
    let stiffest = {
        let mut saddle = Ring::new(pes, system, beta, 1);
        let y: Vec<f64> = system
            .x_ts
            .iter()
            .zip(&saddle.root)
            .map(|(x, r)| x * r)
            .collect();
        let mut block = saddle.blocks(&y)?.remove(0);
        for i in 0..saddle.d {
            block[i * saddle.d + i] -= 2.0 / (saddle.step * saddle.step);
        }
        linalg::eigvalsh(&block, saddle.d)?
            .last()
            .map_or(0.0, |top| top.max(0.0).sqrt())
    };
    let mut n = settings.minimum_beads.max(8).next_power_of_two();
    while beta * stiffest > settings.stiffest_step * (2 * n) as f64 {
        n *= 2;
    }

    let mut ring = Ring::new(pes, system, beta, n);
    let coarse = reference(&mut ring, &turn, orbit)?;
    if (coarse.index == 1) != gaussian.is_some() {
        return Err(SiError::runtime(format!(
            "{NEAR_SPLIT} the one where the orbit from the saddle becomes unstable: two counts of \
             its negative modes disagree"
        )));
    }
    let mut circle = Circle::new(&mut ring, &turn, coarse.saddle.clone(), 0.0)?;
    let fall = settings.fall;
    let mut angles = 2;
    let mut low = circle.integral(angles, fall)?;
    let (high, change) = loop {
        if 2 * angles > settings.maximum_angles {
            return Err(SiError::runtime(format!(
                "{angles} angles do not resolve the rotation"
            )));
        }
        let next = circle.integral(2 * angles, fall)?;
        let change = (next - low).abs();
        // A symmetry of the surface that no exchange of atoms shows, such as
        // a threefold barrier between unlike atoms, can make two coarse rules
        // agree.
        if change < settings.angle_tolerance && 2 * angles * turn.symmetry >= 12 {
            break (next, change);
        }
        (low, angles) = (next, 2 * angles);
    };
    let (least, most) = circle
        .held
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(least, most), held| {
            (least.min(held.action), most.max(held.action))
        });
    let inertia = inertia(&circle);

    // The end from which the beads count is a matter of how the molecule is
    // written down.
    let mut coordinate = 0.0_f64;
    for tilt in [TILT, -TILT] {
        let tilted =
            Circle::new(&mut ring, &turn, coarse.saddle.clone(), tilt)?.integral(angles, fall)?;
        coordinate = coordinate.max((tilted - low).abs());
    }

    let turned = match (&coarse.turned, gaussian) {
        (Some((y, place)), _) => Some((cosines_of(&ring, y), *place)),
        _ => None,
    };
    let (mut forces, mut hvps, mut noise) = (ring.forces, ring.hvps, ring.noise);

    let mut ring = Ring::new(pes, system, beta, 2 * n);
    let fine = reference(&mut ring, &turn, orbit)?;
    if fine.index != coarse.index {
        return Err(SiError::runtime(format!(
            "{NEAR_SPLIT} the one where the orbit from the saddle becomes unstable"
        )));
    }
    let fine_low =
        Circle::new(&mut ring, &turn, fine.saddle.clone(), 0.0)?.integral(angles, fall)?;
    forces += ring.forces;
    hvps += ring.hvps;
    noise += ring.noise;

    let mut rate = None;
    let (gaussian, gaussian_bar, gaussian_orbit) = match (gaussian, turned) {
        (Some((value, bar)), _) => (value, bar, RotationOrbit::Saddle),
        (None, Some(((coeff, k), place))) => {
            before_turned(pes);
            let solved = crate::cold::cold_ln_kappa_from_uniform(
                pes,
                system,
                beta,
                options,
                &coeff,
                k,
                |_, _, _| Ok(()),
            )?;
            let found = (solved.log_kappa, solved.bar, place);
            rate = Some(Box::new(solved));
            found
        }
        (None, None) => return Err(SiError::runtime("no orbit of index 1 was found")),
    };
    // `ln sqrt(β_N/π)` of the coarse ring. The fine one has half its `β_N`.
    let scale = 0.5 * (beta / ((2 * n) as f64 * PI)).ln();
    let doubling =
        (fine_low - fine.log_gaussian - 0.5 * std::f64::consts::LN_2) - (low - coarse.log_gaussian);
    let corrected = gaussian + scale - coarse.log_gaussian + (1.0 + RICHARDSON) * doubling;
    // Action of a free path that turns once around the circle.
    let turning = 2.0 * PI * PI * inertia / beta;
    let bar = RotationBar {
        gaussian: gaussian_bar,
        // Two weights of each ring count, each at most `1 + RICHARDSON` times.
        beads: doubling.abs() + 2.0 * (1.0 + RICHARDSON) * noise,
        angle: change,
        coordinate,
        winding: 2.0 * (-turning).exp(),
    };
    let exchange = if turn.symmetry > 1 {
        2.0 * (-turning / (turn.symmetry * turn.symmetry) as f64).exp()
    } else {
        0.0
    };
    let log_kappa = corrected + high;
    if !(log_kappa.is_finite() && bar.total().is_finite()) {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("rate integrated over the rotation"),
        });
    }
    Ok(RotationRate {
        log_kappa,
        bar,
        gaussian,
        gaussian_bar,
        gaussian_orbit,
        turned: rate,
        saddle_orbit_index: coarse.index,
        symmetry: turn.symmetry,
        action_range: most - least,
        exchange,
        angles: 2 * angles,
        beads: [2 * n, 4 * n],
        forces,
        hvps,
    })
}

/// Reduced moment of inertia of the turn, averaged over the beads of the
/// orbit from the saddle: the inverse of the squared mass-weighted gradient
/// of the angle.
fn inertia<P: Pes>(circle: &Circle<'_, '_, P>) -> f64 {
    let ring = &circle.ring;
    let x = ring.cartesian(&circle.held[0].y);
    let inverse: f64 = x
        .chunks_exact(ring.d)
        .map(|bead| {
            let (_, gradient, _) = circle.turn.jet(bead, circle.origin());
            gradient
                .iter()
                .zip(&ring.root)
                .map(|(g, r)| (g / r).powi(2))
                .sum::<f64>()
        })
        .sum();
    ring.n as f64 / inverse
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chirp::ChirpMap;
    use crate::pes::PesDeriv;

    /// Sum of all squared distances, which no exchange of atoms changes.
    struct Pairs;

    impl Pes for Pairs {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, _: u8) -> PesDeriv {
            assert_eq!(xs.len(), n * d);
            let energy = xs
                .chunks_exact(d)
                .map(|x| {
                    let square: f64 = x.iter().map(|v| v * v).sum();
                    let centre: f64 = (0..3)
                        .map(|k| x.iter().skip(k).step_by(3).sum::<f64>().powi(2))
                        .sum();
                    (d / 3) as f64 * square - centre
                })
                .collect();
            PesDeriv {
                energy,
                gradient: None,
                hessian: None,
            }
        }
    }

    /// Every atom on a spring of its own, and a barrier `−0.035 q² + 0.07 q⁴`
    /// along the difference `q` of the first two atoms in `z`, or none in a `well`.
    struct Tethers {
        rest: Vec<f64>,
        well: bool,
        /// Largest error of a force.
        noise: f64,
        calls: u64,
    }

    impl Tethers {
        const SPRING: f64 = 0.3;

        fn across(v: &[f64]) -> f64 {
            (v[2] - v[5]) / 2.0_f64.sqrt()
        }

        /// `spring · v` with another value along `q`.
        fn with(v: &[f64], along: f64) -> Vec<f64> {
            let more = (along - Self::SPRING * Self::across(v)) / 2.0_f64.sqrt();
            let mut out: Vec<f64> = v.iter().map(|v| Self::SPRING * v).collect();
            out[2] += more;
            out[5] -= more;
            out
        }

        fn from_rest(&self, x: &[f64]) -> Vec<f64> {
            x.iter().zip(&self.rest).map(|(x, r)| x - r).collect()
        }

        /// The energy along `q` and its derivatives.
        fn along(&self, q: f64) -> [f64; 3] {
            if self.well {
                let k = Self::SPRING;
                return [0.5 * k * q * q, k * q, k];
            }
            [
                -0.035 * q * q + 0.07 * q.powi(4),
                -0.07 * q + 0.28 * q.powi(3),
                -0.07 + 0.84 * q * q,
            ]
        }
    }

    impl Pes for Tethers {
        fn evaluate(&mut self, xs: &[f64], _: usize, d: usize, _: u8) -> PesDeriv {
            let (mut energy, mut gradient) = (Vec::new(), Vec::new());
            for x in xs.chunks_exact(d) {
                let off = self.from_rest(x);
                let q = Self::across(&off);
                let apart: f64 = off.iter().map(|v| v * v).sum::<f64>() - q * q;
                let [value, slope, _] = self.along(q);
                energy.push(0.5 * Self::SPRING * apart + value);
                for g in Self::with(&off, slope) {
                    self.calls += 1;
                    let call = self.calls as f64;
                    gradient.push(g + self.noise * (2.3 * call * call).sin());
                }
            }
            PesDeriv {
                energy,
                gradient: Some(gradient),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let q = Self::across(&self.from_rest(x));
            Ok(Self::with(v, self.along(q)[2] * Self::across(v)))
        }
    }

    /// Ask `then` about the circle of a ring of four beads that is `size` long, in
    /// noisy forces.
    fn on_tethers(well: bool, size: f64, then: impl FnOnce(&mut Circle<'_, '_, Tethers>)) {
        let rest = vec![0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 1.9, 0.0, -0.7, 0.9, 1.6, 4.4];
        let masses = [1837.0; 12];
        let rotation = Rotation {
            axis: [0, 1],
            rotor: vec![3],
            frame: vec![2],
        };
        let system = ColdSystem {
            masses: &masses,
            x_ts: &rest,
            e_ts: 0.0,
            molecule: true,
            periodic: false,
        };
        let mut surface = Tethers {
            rest: rest.clone(),
            well,
            noise: 1e-7,
            calls: 0,
        };
        let turn = Turn::new(&rotation, &mut surface, &system, 1e3).expect("turn");
        let mut ring = Ring::new(&mut surface, &system, 1000.0, 2);
        let root = ring.root.clone();
        let y: Vec<f64> = [size, -size]
            .iter()
            .flat_map(|by| {
                let mut x = rest.clone();
                x[2] += by;
                x[5] -= by;
                x.into_iter()
                    .zip(&root)
                    .map(|(x, r)| x * r)
                    .collect::<Vec<_>>()
            })
            .collect();
        let mut circle = Circle::new(&mut ring, &turn, y, 0.0).expect("circle");
        then(&mut circle);
    }

    #[test]
    fn the_last_step_at_a_fixed_angle_counts_with_its_multiplier() {
        // The ring of these beads over the barrier.
        let size = ((0.07 - 1837.0 * 3.2e-5) / 0.56_f64).sqrt();
        on_tethers(false, size, |circle| {
            let first = circle.held[0].clone();
            let to = first.angle + 0.1;
            let held = circle.hold(&first, to).expect("a ring at the angle");
            let (_, shift) = circle.ring.before_last_step(&held.y).expect("noise");
            assert!(shift != 0.0);

            // A step that moves only the multiplier.
            let shift = 1e-3;
            circle.ring.unsettled = Some(Steps::default().unsettled(&first.y, shift));
            let mut moved = first.clone();
            moved.multiplier -= shift;
            let change = circle.weight_of(&moved, true).expect("weight").0
                - circle.weight_of(&first, true).expect("weight").0;
            circle.log_weight(&first, true).expect("weight");
            assert!(change != 0.0);
            assert!((circle.ring.noise - change.abs()).abs() < 1e-3 * change.abs());
        });
    }

    #[test]
    fn noise_does_not_make_a_ring_of_a_point() {
        on_tethers(true, 0.0, |circle| {
            let first = circle.held[0].clone();
            let held = circle.hold(&first, first.angle + 0.1);
            let error = held.err().expect("a refusal").to_string();
            assert!(error.contains("shrinks to a point"), "{error}");
        });
    }

    #[test]
    fn the_angle_and_its_derivatives_match_differences() {
        let third = 2.0 * PI / 3.0;
        let mut rest = vec![0.0, 0.0, 0.0, 0.0, 0.0, 4.0];
        for k in 0..3 {
            let (s, c) = (third * k as f64).sin_cos();
            rest.extend([1.9 * c, 1.9 * s, -0.7]);
        }
        rest.extend([1.8 * 0.5, 1.8 * 0.75_f64.sqrt(), 4.4]);
        let masses = [22000.0, 29000.0, 1837.0, 1837.0, 1837.0, 1837.0].map(|m| [m; 3]);
        let masses = masses.concat();
        let rotation = Rotation {
            axis: [0, 1],
            rotor: vec![5],
            frame: vec![2, 3, 4],
        };
        let system = ColdSystem {
            masses: &masses,
            x_ts: &rest,
            e_ts: 0.0,
            molecule: true,
            periodic: false,
        };
        let turn = Turn::new(&rotation, &mut Pairs, &system, 1e3).expect("turn");
        assert_eq!(turn.symmetry, 3);
        assert!(turn.jet(&rest, 0.0).0.abs() < 1e-14);
        for angle in [0.4, 2.0 * PI / 3.0, -2.5, 6.0] {
            let mut x = rest.clone();
            turn.turned(&mut x, angle);
            assert!((turn.jet(&x, angle).0 - angle).abs() < 1e-13, "{angle}");
        }
        // Half a turn away and a little twisted, the dihedrals lie on both sides
        // of `±π`.
        let mut x = rest.clone();
        turn.turned(&mut x, PI);
        x[3 * 3] += 0.1;
        x[3 * 4] -= 0.1;
        let near = turn.direction(&x, 18);
        assert!((turn.jet(&x, near).0.abs() - PI).abs() < 0.05);
        let x: Vec<f64> = rest
            .iter()
            .enumerate()
            .map(|(i, v)| v + 0.1 * (1.0 + i as f64).sin())
            .collect();
        let (_, gradient, hessian) = turn.jet(&x, 0.0);
        let h = 1e-5;
        for i in 0..18 {
            let mut moved = x.clone();
            moved[i] += h;
            let up = turn.jet(&moved, 0.0);
            moved[i] -= 2.0 * h;
            let down = turn.jet(&moved, 0.0);
            assert!((gradient[i] - (up.0 - down.0) / (2.0 * h)).abs() < 1e-8);
            for j in 0..18 {
                let slope = (up.1[j] - down.1[j]) / (2.0 * h);
                assert!((hessian[j * 18 + i] - slope).abs() < 1e-8, "{i} {j}");
                assert!((hessian[j * 18 + i] - hessian[i * 18 + j]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn an_atom_that_goes_through_the_axis_leaves_no_angle() {
        let rotation = Rotation {
            axis: [0, 1],
            rotor: vec![3],
            frame: vec![2],
        };
        let masses = [22000.0, 29000.0, 1837.0, 1837.0].map(|m| [m; 3]).concat();
        // Atom `moves` swings by `swing` bohr along x, `beside` the axis.
        let found = |moves: usize, swing: f64, beside: f64| {
            let mut rest = vec![0.0, 0.0, 0.0, 0.0, 0.0, 4.0];
            rest.extend([0.5, 0.0, -0.7, 0.5, 0.0, 4.7]);
            rest[3 * moves + 1] = beside;
            let system = ColdSystem {
                masses: &masses,
                x_ts: &rest,
                e_ts: 0.0,
                molecule: true,
                periodic: false,
            };
            let turn = Turn::new(&rotation, &mut Pairs, &system, 1e3).expect("turn");
            let mut coeff = [rest.clone(), vec![0.0; 12]].concat();
            coeff[12 + 3 * moves] = swing;
            let map = ChirpMap::plain(0.5 * PI).expect("map");
            turn.atom_on_axis(&Orbit::new(&coeff, 2, map))
                .expect("orbit")
        };
        for atom in [2, 3] {
            assert_eq!(found(atom, 1.0, 0.0), Some(atom));
            assert_eq!(found(atom, 0.4, 0.0), None);
            // Beside the axis the angle changes by up to half a turn without a jump.
            assert_eq!(found(atom, 3.0, 0.1), None);
        }
    }

    /// Repulsion of three atoms from a fourth, times `scale`. The first of the
    /// three repels by `share` more, and the sum carries `noise` hartree.
    struct Repulsion {
        scale: f64,
        share: f64,
        noise: f64,
    }

    impl Pes for Repulsion {
        fn evaluate(&mut self, x: &[f64], n: usize, _: usize, _: u8) -> PesDeriv {
            assert_eq!(n, 1);
            let distance = |i: usize| {
                let gap: [f64; 3] = [0, 1, 2].map(|k| x[3 * i + k] - x[15 + k]);
                dot(&gap, &gap).sqrt()
            };
            let sum = (1.0 + self.share) / distance(2) + 1.0 / distance(3) + 1.0 / distance(4);
            let order: f64 = (x.iter().enumerate())
                .map(|(i, v)| (1.0 + i as f64).sqrt() * v)
                .sum();
            PesDeriv {
                energy: vec![1e-2 * self.scale * sum + self.noise * (1e6 * order).sin()],
                gradient: None,
                hessian: None,
            }
        }
    }

    #[test]
    fn equal_atoms_are_told_from_unlike_ones_under_noise_and_in_every_unit() {
        let mut rest = vec![0.0, 0.0, 0.0, 0.0, 0.0, 4.0];
        for k in 0..3 {
            let (s, c) = (2.0 * PI / 3.0 * k as f64).sin_cos();
            rest.extend([1.9 * c, 1.9 * s, -0.7]);
        }
        rest.extend([1.8 * 0.5, 1.8 * 0.75_f64.sqrt(), 4.4]);
        let masses = [1837.0; 18];
        let rotation = Rotation {
            axis: [0, 1],
            rotor: vec![2, 3, 4],
            frame: vec![5],
        };
        let system = ColdSystem {
            masses: &masses,
            x_ts: &rest,
            e_ts: 0.0,
            molecule: true,
            periodic: false,
        };
        let symmetry = |scale: f64, share: f64, noise: f64, beta: f64| {
            let mut pes = Repulsion {
                scale,
                share,
                noise,
            };
            Turn::new(&rotation, &mut pes, &system, beta).map(|turn| turn.symmetry)
        };
        for noise in [0.0, 1e-9, 1e-8, 1e-6, 1e-5, 1e-3] {
            assert_eq!(symmetry(1.0, 0.0, noise, 1e3).unwrap(), 3, "{noise:e}");
        }
        for share in [-0.5, 0.02, 0.1, 0.5] {
            assert_eq!(symmetry(1.0, share, 0.0, 3e3).unwrap(), 1, "{share}");
            assert_eq!(symmetry(1.0, share, 1e-8, 3e3).unwrap(), 1, "{share}");
        }
        // Energies and temperatures divided by one number are the same system.
        for scale in [1.0, 1e-4, 1e-7] {
            assert_eq!(symmetry(scale, 0.5, 0.0, 1e3 / scale).unwrap(), 1);
            assert_eq!(symmetry(scale, 0.0, 0.0, 1e3 / scale).unwrap(), 3);
        }
        assert!(symmetry(f64::NAN, 0.0, 0.0, 1e3).is_err());
        // Atoms of another mass are never equal, whatever the surface says.
        let mut heavier = masses;
        heavier[6..9].fill(3671.0);
        let system = ColdSystem {
            masses: &heavier,
            ..system
        };
        let mut pes = Repulsion {
            scale: 1.0,
            share: 0.0,
            noise: 1e-8,
        };
        let turn = Turn::new(&rotation, &mut pes, &system, 1e3).expect("turn");
        assert_eq!(turn.symmetry, 1);
    }
}
