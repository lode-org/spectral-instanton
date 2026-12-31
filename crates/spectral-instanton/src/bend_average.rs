//! The rate of a saddle that is straight or can become so, as an average over its bend.
//!
//! A bent saddle has a bend and a turn about its axis. As the molecule becomes
//! straight the two are one motion in a plane, and neither is harmonic. The bend
//! is held at each amplitude `r` from the straight molecule outwards, every other
//! coordinate relaxes, and `r` is the distance along the softest bend of the straight
//! molecule. The weight of a point is
//!
//! `r J(r) exp(−βV(r)) κ(r) Π(1/ω)`,
//!
//! where `J` is the volume of the rotations over `r`, and `κ(r)` the uniform rate
//! ([`crate::uniform_rate`]) of the barrier that is left when the bend is held,
//! with the quartic part of that barrier for its orbits. The integral over `r` over
//! the harmonic partition function of the saddle is `κ`. No orbit is needed, so its
//! shape does not matter, and nothing diverges where one straightens.
//!
//! The bend is quantum: `V − ln κ/β` is smeared with the width of the free
//! fluctuations about each centroid, by the variational effective potential of
//! Feynman and Kleinert (Phys. Rev. A 34, 5080 (1986),
//! [`10.1103/PhysRevA.34.5080`](https://doi.org/10.1103/PhysRevA.34.5080)). The
//! factors `x/sinh x` belong to the modes of the whole Hessian at a point. The
//! curvature of the relaxed path is smaller than that of the bend by its coupling to
//! the other modes, and with it instead the rate of a C-H-C saddle was 0.3 too high.

use std::f64::consts::PI;

use crate::cbe::SaddleModes;
use crate::cold::{system_motion, ColdSystem};
use crate::error::SiError;
use crate::linalg::{self, eigh};
use crate::pes::{measured_hessian, Pes, Phase};
use crate::spectral::{principal_inertia, ExternalMotion};
use crate::uniform_rate::quartic_ln_kappa;

/// Smallest distance of two atoms in the straight molecule over that in the bent
/// one. A saddle with a methyl group has no straight shape.
const KEPT_DISTANCE: f64 = 0.6;
/// Energy of the straight molecule above the saddle, over `kT`, up to which the
/// molecule counts as one that straightens.
const REACH: f64 = 8.0;
/// Energy over `kT` where the path of a temperature ends.
const TOP: f64 = 18.0;
/// Longest and shortest step along the bend, in thermal lengths `ħ√β_c`.
const STEPS: [f64; 2] = [0.075, 0.2];
/// Newton step at which a point is relaxed, and the longest one, in that length. The
/// energy has the last step to second order, and noise of the forces cannot meet less.
const RELAXED: f64 = 1e-3;
const LONGEST: f64 = 0.25;
const NEWTON_STEPS: usize = 40;
/// The longest steps reach [`TOP`] in 100 points where the bend has a shallow well.
const MOST_POINTS: usize = 200;
/// Fewest points that carry a curve and its curvature.
const FEWEST_POINTS: usize = 6;
/// Times that a step without a next point is halved.
const HALVED: usize = 3;
/// Action of the step along the barrier over `ħ`, `π ω s²`.
const ACTION: f64 = 0.25;
/// Largest `ln A` over that of the straight molecule. Where the bend is far out the
/// quartic part of the barrier can vanish, and `A` has no value.
const WIDEST_BARRIER: f64 = 1.5;
/// The same limit where the bar looks at what it does.
const NARROWER: f64 = WIDEST_BARRIER - 1.0;
/// Largest energy over `kT` that the path may miss the saddle by.
const MISSED: f64 = 0.05;
/// Largest share of the integral beyond the last point. A path that ends below [`TOP`]
/// may go on as flat as it ends, so all of its length counts again at the last weight.
const LARGEST_TAIL: f64 = 0.3;
/// Largest `h` that exact rates were compared with. It has no limit where another mode
/// is about to become unstable, far from the saddle and above the crossover of the
/// barrier there, and the rate hardly depends on it.
const LARGEST_H: f64 = 3.0;
const NODES: usize = 4000;
/// Skew angles between which the part of the bar for a light atom between heavy ones
/// falls from [`REAL_TIME`] to nothing. An atom that goes over along so sharp a turn
/// can cross at once and recross, which no orbit has. Exact rates of models with two
/// bond lengths at 0.87 to 0.95 `T_c` lie up to 0.94 above their uniform rate at 19°
/// to 26°, and within 0.3 of it from 46° on.
const SKEWS: [f64; 2] = [20.0, 45.0];
const REAL_TIME: f64 = 1.0;
/// The first correction in `ħ` along the symmetric Eckart barrier is `π²/4A` at the
/// crossover and below, and the bar has it twice, as that of the uniform rate.
const NEXT_ORDER: f64 = 2.0 * PI * PI / 4.0;

/// The molecule with its bend held.
#[derive(Clone, Debug)]
struct Held {
    amplitude: f64,
    /// Above the saddle.
    energy: f64,
    slope: f64,
    /// Barrier frequency of the whole molecule.
    omega: f64,
    /// `v` of the barrier with the bend held.
    quartic: f64,
    /// `−h v` of [`crate::uniform_rate`], from the modes that stiffen along the orbit.
    stiffening: f64,
    /// `ln` of the volume of the rotations over the amplitude.
    ln_volume: f64,
    /// Curvatures with the bend and the rotations held. The unstable one is first.
    values: Vec<f64>,
    /// Hessian without the translations, and the direction of the bend and that
    /// about the axis in the same coordinates.
    hessian: Vec<f64>,
    along: Vec<f64>,
    around: Vec<f64>,
}

impl Held {
    /// `1/A` of [`crate::uniform_rate`].
    fn inverse(&self) -> f64 {
        self.quartic / (8.0 * PI * self.omega.powi(3))
    }

    /// The barrier here with `inverse` as its `1/A`.
    fn barrier(&self, inverse: f64) -> HeldBarrier {
        HeldBarrier {
            omega: self.omega,
            ln_a: -inverse.ln(),
            h: (-self.stiffening / (inverse * 8.0 * PI * self.omega.powi(3)))
                .clamp(-LARGEST_H, LARGEST_H),
        }
    }
}

/// The barrier that is left where the bend is held.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HeldBarrier {
    pub omega: f64,
    /// `ln A` of [`crate::uniform_rate`], `A = 4 β_c ω⁴/v`.
    pub ln_a: f64,
    /// `h` of [`crate::uniform_rate`] from the modes across the barrier.
    pub h: f64,
}

/// `ln κ` averaged over the bend, and the parts of its error estimate.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct BendAverage {
    pub ln_kappa: f64,
    /// The first correction in `ħ` along the barrier, twice.
    pub next_order: f64,
    /// What the smearing of the bend's potential changes.
    pub smearing: f64,
    /// Change with every second point of the path, change with the largest `A`,
    /// and what lies beyond the last point.
    pub path: f64,
    /// What a light atom between heavy ones can add, see [`SKEWS`].
    pub skew: f64,
}

impl BendAverage {
    pub fn bar(&self) -> f64 {
        self.next_order + self.smearing + self.path + self.skew
    }
}

/// Why the integral does not belong to a saddle. The bend is then free for another
/// treatment. A saddle that it belongs to and whose path is not found is an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OtherBend {
    /// It is no free molecule, or has fewer than three atoms.
    NoBend,
    /// Two atoms would lie on each other in the straight molecule.
    AtomsMeet,
    /// The straight molecule is out of reach at the warmest temperature, and so at
    /// every colder one.
    Rigid,
}

/// The path along the bend of a saddle, from the straight molecule outwards.
#[derive(Clone, Debug)]
pub(crate) struct BendPath {
    points: Vec<Held>,
    /// Why the path ends before the warmest temperature needs it to.
    stopped: Option<String>,
    warmest: f64,
    /// Energy of the straight molecule above the saddle.
    straight: f64,
    /// Amplitude of the saddle.
    at_saddle: f64,
    /// Stable curvatures of the saddle, and `ln √ΠI` of its moments.
    saddle: Vec<f64>,
    ln_rotations: f64,
    /// Whether the saddle itself is straight.
    linear: bool,
    /// Skew angle of the straight molecule in degrees, where an atom goes over.
    skew: Option<f64>,
}

/// How [`BendPath::integrate`] does its integral.
#[derive(Clone, Copy)]
struct Manner {
    smeared: bool,
    widest: f64,
    stride: usize,
    /// The path reaches [`TOP`].
    complete: bool,
}

const FULL: Manner = Manner {
    smeared: true,
    widest: WIDEST_BARRIER,
    stride: 1,
    complete: true,
};

/// The directions that stay the same along the path, each mass-weighted.
struct Frame<'a> {
    masses: &'a [f64],
    root: Vec<f64>,
    n: usize,
    unit: f64,
    /// The line of the straight molecule and two axes across it.
    axes: [[f64; 3]; 3],
    /// Along the softest bend and about the axis.
    along: Vec<f64>,
    around: Vec<f64>,
    /// The two rotations of the line.
    tilts: [Vec<f64>; 2],
    /// Everything but these and the translations, `n` rows.
    others: Vec<f64>,
    /// Everything but the translations, `n` rows.
    inner: Vec<f64>,
}

/// The directions at the straight molecule, that molecule, and the saddle about its
/// centre of mass.
type Straight<'a> = (Frame<'a>, Relaxed, Vec<f64>);

/// A stationary point within a space.
struct Relaxed {
    x: Vec<f64>,
    energy: f64,
    gradient: Vec<f64>,
    hessian: Vec<f64>,
    values: Vec<f64>,
    /// Columns in the coordinates of the molecule.
    vectors: Vec<Vec<f64>>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// `C^T H C` for `width` columns in the rows of `c`.
fn within(hessian: &[f64], c: &[f64], n: usize, width: usize) -> Vec<f64> {
    let half = crate::bend::combine(hessian, n, c, width);
    crate::bend::gram(c, width, &half, width)
}

fn columns(vectors: &[&[f64]], n: usize) -> Vec<f64> {
    (0..n)
        .flat_map(|row| vectors.iter().map(move |vector| vector[row]))
        .collect()
}

fn column(c: &[f64], width: usize, k: usize) -> Vec<f64> {
    c.iter().skip(k).step_by(width).copied().collect()
}

/// Rotation of the mass-weighted positions `x` about `axis`.
fn turned(x: &[f64], axis: [f64; 3]) -> Vec<f64> {
    x.chunks_exact(3)
        .flat_map(|atom| cross(axis, [atom[0], atom[1], atom[2]]))
        .collect()
}

fn translations(masses: &[f64]) -> [Vec<f64>; 3] {
    let total: f64 = masses.iter().step_by(3).sum();
    [0, 1, 2].map(|c| {
        (masses.iter().enumerate())
            .map(|(i, mass)| {
                if i % 3 == c {
                    (mass / total).sqrt()
                } else {
                    0.0
                }
            })
            .collect()
    })
}

fn moved(x: &[f64], by: f64, direction: &[f64]) -> Vec<f64> {
    (x.iter().zip(direction))
        .map(|(x, direction)| x + by * direction)
        .collect()
}

/// Energy, gradient and Hessian in mass-weighted coordinates.
fn measured<P: Pes>(
    pes: &mut P,
    root: &[f64],
    x: &[f64],
) -> Result<(f64, Vec<f64>, Vec<f64>), SiError> {
    let place: Vec<f64> = x.iter().zip(root).map(|(x, root)| x / root).collect();
    let (energy, gradient) = pes.settled(&place)?;
    let (mut hessian, _) = measured_hessian(pes, &place)?;
    for (row, a) in hessian.chunks_exact_mut(x.len()).zip(root) {
        for (value, b) in row.iter_mut().zip(root) {
            *value /= a * b;
        }
    }
    let gradient = gradient.iter().zip(root).map(|(g, root)| g / root);
    Ok((energy, gradient.collect(), hessian))
}

/// Newton's search from `x` within the columns of `space`, up along the lowest
/// curvature and down along every other.
fn relax<P: Pes>(
    pes: &mut P,
    root: &[f64],
    unit: f64,
    mut x: Vec<f64>,
    space: &[f64],
) -> Result<Option<Relaxed>, SiError> {
    let n = x.len();
    let width = space.len() / n;
    for _ in 0..NEWTON_STEPS {
        let (energy, gradient, hessian) = measured(pes, root, &x)?;
        let (values, own) = eigh(&within(&hessian, space, n, width), width)?;
        let vectors: Vec<Vec<f64>> = {
            let whole = crate::bend::combine(space, width, &own, width);
            (0..width).map(|k| column(&whole, width, k)).collect()
        };
        let mut step = vec![0.0; n];
        for (k, (value, vector)) in values.iter().zip(&vectors).enumerate() {
            let curvature = if k == 0 { -value.abs() } else { value.abs() };
            let by = -dot(vector, &gradient) / curvature;
            step = moved(&step, by, vector);
        }
        let size = dot(&step, &step).sqrt() / unit;
        if !size.is_finite() {
            return Ok(None);
        }
        if size < RELAXED {
            return Ok(Some(Relaxed {
                x,
                energy: energy + 0.5 * dot(&gradient, &step),
                gradient,
                hessian,
                values,
                vectors,
            }));
        }
        x = moved(&x, (LONGEST / size).min(1.0), &step);
    }
    Ok(None)
}

impl<'a> Frame<'a> {
    /// The straight molecule next to the saddle `x`, and the directions there.
    fn new<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'a>,
        unit: f64,
        warmest: f64,
    ) -> Result<Result<Straight<'a>, OtherBend>, SiError> {
        let masses = system.masses;
        let n = masses.len();
        let inertia = principal_inertia(system.x_ts, masses)?;
        let least = (0..3)
            .min_by(|&a, &b| inertia.moments[a].total_cmp(&inertia.moments[b]))
            .unwrap_or(0);
        let line = inertia.axes[least];
        let across = inertia.axes[(least + 1) % 3];
        let axes = [line, across, cross(line, across)];
        let root: Vec<f64> = masses.iter().map(|mass| mass.sqrt()).collect();
        let rest = translations(masses);
        let mut saddle: Vec<f64> = system.x_ts.iter().zip(&root).map(|(x, r)| x * r).collect();
        for shift in &rest {
            saddle = moved(&saddle, -dot(shift, &saddle), shift);
        }
        let on = |axis: [f64; 3], atom: usize| -> Vec<f64> {
            let mut out = vec![0.0; n];
            out[3 * atom..3 * atom + 3].copy_from_slice(&axis);
            out
        };
        let atoms = n / 3;
        let flat: Vec<f64> = (0..atoms)
            .flat_map(|atom| {
                let place = dot(&line, &saddle[3 * atom..3 * atom + 3]);
                line.map(|c| place * c)
            })
            .collect();
        let distance = |x: &[f64], i: usize, j: usize| {
            (0..3)
                .map(|c| (x[3 * i + c] / root[3 * i] - x[3 * j + c] / root[3 * j]).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        let close = (0..atoms).any(|i| {
            (0..i).any(|j| distance(&flat, i, j) < KEPT_DISTANCE * distance(&saddle, i, j))
        });
        if close {
            return Ok(Err(OtherBend::AtomsMeet));
        }
        // Along the line, without the translation.
        let on_axis = |axis: [f64; 3], without: &[&[f64]]| -> Result<Vec<f64>, SiError> {
            let whole: Vec<Vec<f64>> = (0..atoms).map(|atom| on(axis, atom)).collect();
            let whole: Vec<&[f64]> = whole.iter().map(Vec::as_slice).collect();
            let whole = columns(&whole, n);
            let fixed = columns(without, n);
            let fixed = crate::bend::gram(&whole, atoms, &fixed, without.len());
            let left = linalg::orthonormal_complement(&fixed, atoms, without.len())?;
            Ok(crate::bend::combine(
                &whole,
                atoms,
                &left,
                atoms - without.len(),
            ))
        };
        let shift_along = |axis: [f64; 3]| -> Vec<f64> {
            (0..n)
                .map(|i| (0..3).map(|c| axis[c] * rest[c][i]).sum())
                .collect()
        };
        let space = on_axis(line, &[&shift_along(line)])?;
        let Some(straight) = relax(pes, &root, unit, flat, &space)? else {
            return Err(SiError::runtime(
                "no stationary shape of the straight molecule was found, so it is not known \
                 whether the saddle can straighten",
            ));
        };
        if warmest * (straight.energy - system.e_ts) > REACH {
            return Ok(Err(OtherBend::Rigid));
        }
        // The bends in one plane through the line. That across it is alike.
        let tilt = |axis: [f64; 3]| {
            let tilt = turned(&straight.x, axis);
            let size = dot(&tilt, &tilt).sqrt();
            tilt.iter().map(|v| v / size).collect::<Vec<f64>>()
        };
        let tilts = [tilt(axes[1]), tilt(axes[2])];
        let bends = on_axis(axes[1], &[&shift_along(axes[1]), &tilts[1]])?;
        let width = atoms - 2;
        let (_, vectors) = eigh(&within(&straight.hessian, &bends, n, width), width)?;
        let softest = column(
            &crate::bend::combine(&bends, width, &vectors, width),
            width,
            0,
        );
        // Into the plane of the saddle.
        let beside = turned(&softest, line);
        let [a, b] = if system_motion(system)? == (ExternalMotion::Molecule { linear: true }) {
            [1.0, 0.0]
        } else {
            [dot(&softest, &saddle), dot(&beside, &saddle)]
        };
        let size = a.hypot(b);
        if !(size > 0.0) {
            return Err(SiError::runtime(
                "the saddle is not bent along the softest bend of the straight molecule",
            ));
        }
        let along: Vec<f64> = (softest.iter().zip(&beside))
            .map(|(u, v)| (a * u + b * v) / size)
            .collect();
        let around = turned(&along, line);
        let held: Vec<&[f64]> = (rest.iter().chain(&tilts))
            .chain([&along, &around])
            .map(Vec::as_slice)
            .collect();
        let others = linalg::orthonormal_complement(&columns(&held, n), n, held.len())?;
        let inner = linalg::orthonormal_complement(&columns(&held[..3], n), n, 3)?;
        let frame = Self {
            masses,
            root,
            n,
            unit,
            axes,
            along,
            around,
            tilts,
            others,
            inner,
        };
        Ok(Ok((frame, straight, saddle)))
    }

    /// The point with the bend held at `amplitude`, from `x`, or why there is none.
    fn hold<P: Pes>(
        &self,
        pes: &mut P,
        e_ts: f64,
        amplitude: f64,
        x: &[f64],
    ) -> Result<Result<(Held, Vec<f64>), &'static str>, SiError> {
        let mut x = moved(x, amplitude - dot(&self.along, x), &self.along);
        for held in [&self.around, &self.tilts[0], &self.tilts[1]] {
            x = moved(&x, -dot(held, &x), held);
        }
        let Some(found) = relax(pes, &self.root, self.unit, x, &self.others)? else {
            return Ok(Err("the other coordinates do not relax"));
        };
        let values = &found.values;
        if values[0] >= 0.0 {
            return Ok(Err("there is no barrier"));
        }
        if values.iter().skip(1).any(|value| *value <= 0.0) {
            return Ok(Err("a second mode is unstable"));
        }
        let rotations = self.axes.map(|axis| turned(&found.x, axis));
        let curvature = self.barrier(&found, &rotations, amplitude > 0.0)?;
        if curvature >= 0.0 {
            return Ok(Err("there is no barrier"));
        }
        let omega = (-curvature).sqrt();
        let [quartic, stiffening] = self.quartic(pes, &found, omega)?;
        let ln_volume = self.volume(&rotations, amplitude).ln();
        let width = self.n - 3;
        let inner = |v: &[f64]| crate::bend::gram(&self.inner, width, v, 1);
        let point = Held {
            amplitude,
            energy: found.energy - e_ts,
            slope: dot(&found.gradient, &self.along),
            omega,
            quartic,
            stiffening,
            ln_volume,
            hessian: within(&found.hessian, &self.inner, self.n, width),
            along: inner(&self.along),
            around: inner(&self.around),
            values: found.values,
        };
        let whole = [point.energy, point.slope, quartic, stiffening, ln_volume];
        let finite = whole.iter().all(|value| value.is_finite());
        Ok((finite.then_some((point, found.x))).ok_or("the surface gives no finite value"))
    }

    /// The lowest curvature of the molecule without its rigid motions.
    fn barrier(
        &self,
        found: &Relaxed,
        rotations: &[Vec<f64>; 3],
        bent: bool,
    ) -> Result<f64, SiError> {
        let shifts = translations(self.masses);
        let turns = &rotations[usize::from(!bent)..];
        let rigid: Vec<Vec<f64>> = (shifts.iter().chain(turns))
            .map(|motion| {
                let size = dot(motion, motion).sqrt();
                motion.iter().map(|v| v / size).collect()
            })
            .collect();
        let rigid: Vec<&[f64]> = rigid.iter().map(Vec::as_slice).collect();
        let free = linalg::orthonormal_complement(&columns(&rigid, self.n), self.n, rigid.len())?;
        let width = self.n - rigid.len();
        let (values, _) = eigh(&within(&found.hessian, &free, self.n, width), width)?;
        Ok(values[0])
    }

    /// Jacobian of the rotations over the amplitude: the first rotation is about the
    /// line, and moves the molecule about it by the amplitude.
    fn volume(&self, rotations: &[Vec<f64>; 3], amplitude: f64) -> f64 {
        let rows = [&self.tilts[0], &self.tilts[1], &self.around];
        let [about, first, second] = rotations;
        let line = if amplitude > 0.0 {
            rows.map(|row| dot(row, about) / amplitude)
        } else {
            [0.0, 0.0, 1.0]
        };
        let [first, second] = [first, second].map(|turn| rows.map(|row| dot(row, turn)));
        dot(&line, &cross(first, second)).abs()
    }

    /// `v` of a path `a cos ντ` along the barrier, `v a⁴ β/64`, with the other modes
    /// relaxed and only the second harmonic of the bend free to follow, and what the
    /// path does to the frequencies `w` of these modes.
    ///
    /// Its square is `a² = 16 ω² δ/v` at `δ = β/β_c − 1`. To that order the Floquet
    /// exponent of a mode moves by `δ(w²)/2w`, where `δ(w²)` is `a²/4` times the change
    /// of its curvature along the path and with the static part of what follows it,
    /// less the coupling to every other mode by one quantum of the path.
    fn quartic<P: Pes>(
        &self,
        pes: &mut P,
        found: &Relaxed,
        omega: f64,
    ) -> Result<[f64; 2], SiError> {
        let path = &found.vectors[0];
        let step = (ACTION / (PI * omega)).sqrt();
        let mut gradient = |sign: f64| -> Result<Vec<f64>, SiError> {
            let place: Vec<f64> = (moved(&found.x, sign * step, path).iter().zip(&self.root))
                .map(|(x, root)| x / root)
                .collect();
            let (_, gradient) = pes.settled(&place)?;
            Ok(gradient
                .iter()
                .zip(&self.root)
                .map(|(g, r)| g / r)
                .collect())
        };
        let (plus, minus) = (gradient(1.0)?, gradient(-1.0)?);
        let second: Vec<f64> = (plus.iter().zip(&minus).zip(&found.gradient))
            .map(|((plus, minus), here)| (plus + minus - 2.0 * here) / (step * step))
            .collect();
        let slope = (dot(&plus, path) - dot(&minus, path)) / (2.0 * step);
        let whole = 6.0 * (slope - found.values[0]) / (step * step);
        let square = omega * omega;
        let taken: f64 = (found.values.iter().zip(&found.vectors))
            .map(|(value, vector)| {
                dot(&second, vector).powi(2) * (2.0 / value + 1.0 / (value + 4.0 * square))
            })
            .sum();
        let bend = within(&found.hessian, &self.along, self.n, 1)[0].max(0.0);
        let quartic = whole - taken - dot(&second, &self.along).powi(2) / (bend + 4.0 * square);

        let mut aside = found.x.clone();
        for (value, vector) in found.values.iter().zip(&found.vectors) {
            let by = -0.5 * step * step * dot(&second, vector) / value;
            aside = moved(&aside, by, vector);
        }
        let mut curvatures = |sign: f64| -> Result<Vec<f64>, SiError> {
            Ok(measured(pes, &self.root, &moved(&aside, sign * step, path))?.2)
        };
        let (plus, minus) = (curvatures(1.0)?, curvatures(-1.0)?);
        let (change, coupling): (Vec<f64>, Vec<f64>) =
            (plus.iter().zip(&minus).zip(&found.hessian))
                .map(|((plus, minus), here)| {
                    let change = (plus + minus - 2.0 * here) / (step * step);
                    (change, (plus - minus) / (2.0 * step))
                })
                .unzip();
        let stiffening = (found.values.iter().zip(&found.vectors).skip(1))
            .map(|(own, mode)| {
                let row = columns(&[mode], self.n);
                let coupled: Vec<f64> = (coupling.chunks_exact(self.n))
                    .map(|coupling| dot(coupling, mode))
                    .collect();
                let follows: f64 = (found.values.iter().zip(&found.vectors))
                    .map(|(value, vector)| {
                        let off = value - own + square;
                        let shape = 2.0 * off / (off * off + 4.0 * own * square);
                        dot(&coupled, vector).powi(2) * shape
                    })
                    .sum();
                let frequency = own.sqrt();
                let moved = within(&change, &row, self.n, 1)[0] - follows;
                2.0 * PI * omega * moved / (frequency * (PI * frequency / omega).tanh())
            })
            .sum();
        Ok([quartic, stiffening])
    }
}

impl BendPath {
    /// The path of `system` for temperatures whose largest `kT` is `1/warmest`. The
    /// rate at a temperature does not depend on `warmest`.
    pub fn new<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        modes: &SaddleModes,
        warmest: f64,
    ) -> Result<Result<Self, OtherBend>, SiError> {
        let ExternalMotion::Molecule { linear } = system_motion(system)? else {
            return Ok(Err(OtherBend::NoBend));
        };
        if system.masses.len() < 9 {
            return Ok(Err(OtherBend::NoBend));
        }
        let beta_c = crate::uniform_rate::crossover_beta_of(modes)?;
        let unit = beta_c.sqrt();
        pes.set_phase(Phase::Saddle);
        let (frame, straight, saddle) = match Frame::new(pes, system, unit, warmest)? {
            Ok(found) => found,
            Err(other) => return Ok(Err(other)),
        };
        let [shortest, longest] = STEPS.map(|step| step * unit);
        let (at_saddle, step) = if linear {
            (0.0, longest)
        } else {
            let at_saddle = dot(&frame.along, &saddle);
            (at_saddle, (at_saddle / 6.0).clamp(shortest, longest))
        };
        let (first, x) = (frame.hold(pes, system.e_ts, 0.0, &straight.x)?).map_err(|reason| {
            SiError::runtime(format!(
                "the saddle can straighten, but its rate cannot be averaged over the bend: in the \
                 straight molecule {reason}"
            ))
        })?;
        let mut places = vec![x];
        let mut points = vec![first];
        let mut stopped = None;
        while points.len() < MOST_POINTS && !ends(&points, at_saddle, warmest) {
            let from = points[points.len() - 1].amplitude;
            let place = &places[places.len() - 1];
            let onwards: Option<Vec<f64>> = (points.len() > 1).then(|| {
                let before = points.len() - 2;
                let length = from - points[before].amplitude;
                (place.iter().zip(&places[before]))
                    .map(|(x, before)| (x - before) / length)
                    .collect()
            });
            let mut next = Err(String::new());
            for halved in 0..=HALVED {
                let by = step * 0.5_f64.powi(halved as i32);
                let guess = match &onwards {
                    Some(onwards) => moved(place, by, onwards),
                    None => place.clone(),
                };
                // A point that only a warmer row needs must not end this one, so the
                // failure of an engine ends the path too.
                next = match frame.hold(pes, system.e_ts, from + by, &guess) {
                    Ok(found) => found.map_err(str::to_string),
                    Err(error) => Err(error.to_string()),
                };
                if next.is_ok() {
                    break;
                }
            }
            let (next, x) = match next {
                Ok(next) => next,
                Err(reason) => {
                    stopped = Some(reason);
                    break;
                }
            };
            // Downhill past the saddle lies another one.
            if next.slope < 0.0 && next.amplitude > at_saddle + shortest {
                stopped = Some("the energy falls again".to_string());
                break;
            }
            points.push(next);
            places.push(x);
        }
        let last = points[points.len() - 1].amplitude;
        if points.len() < FEWEST_POINTS || last < at_saddle {
            return Err(SiError::runtime(format!(
                "the path along the bend from the straight molecule does not reach the saddle{}",
                because(&stopped)
            )));
        }
        let mut moments = principal_inertia(system.x_ts, system.masses)?.moments;
        moments.sort_by(f64::total_cmp);
        let turning = &moments[usize::from(linear)..];
        Ok(Ok(Self {
            linear,
            skew: skew(&frame, &straight),
            points,
            stopped,
            warmest,
            straight: straight.energy - system.e_ts,
            at_saddle,
            saddle: (modes.values.iter().copied())
                .filter(|value| *value > 0.0)
                .collect(),
            ln_rotations: 0.5 * turning.iter().map(|moment| moment.ln()).sum::<f64>(),
        }))
    }

    /// Whether the molecule becomes straight at `beta`. A saddle that does not has
    /// a bend of its own, and its rotations are those of a rigid molecule.
    pub fn straightens(&self, beta: f64) -> bool {
        beta * self.straight <= REACH
    }

    /// The points that a path for `beta` alone would have, and whether they reach [`TOP`].
    fn needed(&self, beta: f64) -> Result<(&[Held], bool), SiError> {
        if beta < self.warmest {
            return Err(SiError::value(
                "the path along the bend is for colder temperatures than this one",
            ));
        }
        let all = self.points.len();
        let count = (1..=all).find(|&count| ends(&self.points[..count], self.at_saddle, beta));
        let points = &self.points[..count.unwrap_or(all)];
        let [amplitudes, energies]: [Vec<f64>; 2] = [
            points.iter().map(|point| point.amplitude).collect(),
            points.iter().map(|point| point.energy).collect(),
        ];
        let missed = Even::new(&amplitudes, &energies, None)?.at(self.at_saddle)[0];
        if !(beta * missed.abs() < MISSED) {
            return Err(SiError::runtime(
                "the path along the bend from the straight molecule passes the saddle",
            ));
        }
        Ok((points, count.is_some()))
    }

    /// `ln κ` at `beta` with the uniform rate of the barrier at each point.
    pub fn ln_kappa(&self, beta: f64) -> Result<BendAverage, SiError> {
        self.average(beta, |barrier| {
            quartic_ln_kappa(beta * barrier.omega / (2.0 * PI), barrier.ln_a, barrier.h)
        })
    }

    /// `ln` of the integral over the bend over the harmonic saddle, with
    /// `exp(rate)` of the held barrier as the factor for its tunnelling.
    pub fn average(
        &self,
        beta: f64,
        rate: impl Fn(HeldBarrier) -> Result<f64, SiError>,
    ) -> Result<BendAverage, SiError> {
        let [[ln_kappa, inverse, tail], others @ ..] =
            self.in_each_manner(self.needed(beta)?, beta, rate)?;
        let [smearing, sparse, narrow] = others.map(|[other, ..]| (other - ln_kappa).abs());
        let ratio = beta * self.points[0].omega / (2.0 * PI);
        Ok(BendAverage {
            ln_kappa,
            next_order: NEXT_ORDER * inverse * ratio.min(1.0),
            smearing,
            path: sparse + narrow + tail,
            skew: self.skew.map_or(0.0, |angle| {
                REAL_TIME * ((SKEWS[1] - angle) / (SKEWS[1] - SKEWS[0])).clamp(0.0, 1.0)
            }),
        })
    }

    /// `ln κ` at `beta` in each manner of [`Self::in_each_manner`], from the points that
    /// `coldest` needs, so that `beta` can be warmer than the path is for.
    pub fn readings(&self, beta: f64, coldest: f64) -> Result<[f64; Self::MANNERS], SiError> {
        let rate = |barrier: HeldBarrier| {
            quartic_ln_kappa(beta * barrier.omega / (2.0 * PI), barrier.ln_a, barrier.h)
        };
        let found = self.in_each_manner(self.needed(coldest)?, beta, rate)?;
        Ok(found.map(|[ln_kappa, ..]| ln_kappa))
    }

    /// `ln A` of the barrier of the straight molecule.
    pub fn ln_a(&self) -> f64 {
        -self.points[0].inverse().ln()
    }

    pub const MANNERS: usize = 4;

    /// [`Self::integrate`] as it is, without the smearing, with every second point and
    /// with narrower barriers.
    fn in_each_manner(
        &self,
        (path, complete): (&[Held], bool),
        beta: f64,
        rate: impl Fn(HeldBarrier) -> Result<f64, SiError>,
    ) -> Result<[[f64; 3]; Self::MANNERS], SiError> {
        let mut held = path.len();
        for widest in [WIDEST_BARRIER, NARROWER] {
            let least = self.least(widest)?;
            let without = (path[..held].iter())
                .position(|point| rate(point.barrier(point.inverse().max(least))).is_err());
            held = without.unwrap_or(held);
        }
        if held < FEWEST_POINTS {
            return Err(SiError::runtime(
                "the barrier next to the straight molecule has no rate at this temperature",
            ));
        }
        let full = Manner {
            complete: complete && held == path.len(),
            ..FULL
        };
        let path = &path[..held];
        let integral = |manner: Manner| self.integrate(path, beta, &rate, manner);
        Ok([
            integral(full)?,
            integral(Manner {
                smeared: false,
                ..full
            })?,
            integral(Manner { stride: 2, ..full })?,
            integral(Manner {
                widest: NARROWER,
                ..full
            })?,
        ])
    }

    /// Least `1/A` of a point for barriers up to `e^widest` times as wide in `A` as
    /// that of the straight molecule.
    fn least(&self, widest: f64) -> Result<f64, SiError> {
        let least = self.points[0].inverse() * (-widest).exp();
        if !(least > 0.0) {
            return Err(SiError::runtime(
                "the barrier of the straight molecule is wider than its parabola, and its rate \
                 below the crossover temperature does not follow from the derivatives at its top",
            ));
        }
        Ok(least)
    }

    /// `ln κ`, the mean of `1/A`, and the share beyond the last point.
    fn integrate(
        &self,
        path: &[Held],
        beta: f64,
        rate: &impl Fn(HeldBarrier) -> Result<f64, SiError>,
        manner: Manner,
    ) -> Result<[f64; 3], SiError> {
        let end = path.len() - 1;
        let mut kept: Vec<usize> = (0..end).step_by(manner.stride).collect();
        kept.push(end);
        let points: Vec<&Held> = kept.iter().map(|&i| &path[i]).collect();
        let amplitudes: Vec<f64> = points.iter().map(|point| point.amplitude).collect();
        let least = self.least(manner.widest)?;
        let inverse: Vec<f64> = (points.iter())
            .map(|point| point.inverse().max(least))
            .collect();
        let mut factor = Vec::with_capacity(points.len());
        let mut inside = Vec::with_capacity(points.len());
        for (point, inverse) in points.iter().zip(&inverse) {
            let kappa = rate(point.barrier(*inverse))?;
            let stable = &point.values[1..];
            let fluctuations = quantum(stable, beta)?;
            inside.push(fluctuations);
            let ln_stiff: f64 = stable.iter().map(|value| value.ln()).sum();
            let barrier = point.omega.ln() - 0.5 * (-point.values[0]).ln();
            factor.push(kappa + fluctuations - 0.5 * ln_stiff + barrier + point.ln_volume);
        }
        let energies: Vec<f64> = points.iter().map(|point| point.energy).collect();
        let slope = points[points.len() - 1].slope;
        let energy = Even::new(&amplitudes, &energies, Some(slope))?;
        let free: Vec<f64> = (energies.iter().zip(&factor))
            .map(|(energy, factor)| energy - factor / beta)
            .collect();
        let free = Even::new(&amplitudes, &free, None)?;
        let mut exponents = Vec::with_capacity(points.len());
        for (point, inside) in points.iter().zip(&inside) {
            let r = point.amplitude;
            let [mean, along, around] = if manner.smeared {
                smeared(&free, r, beta)?
            } else {
                let [value, curvature, about] = free.radial(r);
                [value, curvature, about]
            };
            let [_, own_along, own_around] = energy.radial(r);
            let width = point.along.len();
            let mut hessian = point.hessian.clone();
            for (row, (a, b)) in point.along.iter().zip(&point.around).enumerate() {
                for column in 0..width {
                    hessian[row * width + column] += (along - own_along) * a * point.along[column]
                        + (around - own_around) * b * point.around[column];
                }
            }
            let (values, _) = eigh(&hessian, width)?;
            exponents.push(quantum(&values[1..], beta)? - inside - beta * mean);
        }
        let exponent = Even::new(&amplitudes, &exponents, None)?;
        let inverse = Even::new(&amplitudes, &inverse, None)?;
        let last = amplitudes[amplitudes.len() - 1];
        let step = last / NODES as f64;
        let at = |i: usize| exponent.at(step * i as f64)[0] + (step * i as f64).ln();
        let logs: Vec<f64> = (1..=NODES).map(at).collect();
        let highest = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let (mut whole, mut weighted) = (0.0, 0.0);
        for (i, log) in logs.iter().enumerate() {
            let share = if i + 1 == NODES { 0.5 } else { 1.0 } * step * (log - highest).exp();
            whole += share;
            weighted += share * inverse.at(step * (i + 1) as f64)[0];
        }
        let falls = -(exponent.at(last)[1] + 1.0 / last);
        let spacing = last - amplitudes[amplitudes.len() - 2];
        let reach = if !manner.complete {
            last
        } else if falls > 0.0 {
            (1.0 / falls).min(3.0 * spacing)
        } else {
            3.0 * spacing
        };
        let tail = (logs[NODES - 1] - highest).exp() * reach / whole;
        let ln_stiff: f64 = self.saddle.iter().map(|value| value.ln()).sum();
        let harmonic = quantum(&self.saddle, beta)? - 0.5 * ln_stiff + self.ln_rotations;
        // A straight saddle has two bends and no turn about its axis.
        let gaussians = (beta / (2.0 * PI)).ln();
        let turns = if self.linear {
            gaussians + (2.0 * PI).ln()
        } else {
            0.5 * gaussians
        };
        let ln_kappa = whole.ln() + highest + turns - harmonic;
        if !(ln_kappa.is_finite() && tail <= LARGEST_TAIL) {
            return Err(SiError::runtime(format!(
                "the path along the bend ends before the integral over it does{}",
                because(&self.stopped)
            )));
        }
        Ok([ln_kappa, weighted / whole, tail])
    }
}

/// Angle in degrees between the valleys of `AB + C` and `A + BC` in mass-weighted
/// coordinates, `cos² = m_A m_C/((m_A + m_B)(m_B + m_C))`. `B` is the part of the line
/// that goes over along the unstable mode of the `straight` molecule.
fn skew(frame: &Frame<'_>, straight: &Relaxed) -> Option<f64> {
    let read = |v: &[f64], atom: usize| {
        dot(&frame.axes[0], &v[3 * atom..3 * atom + 3]) / frame.root[3 * atom]
    };
    let mut atoms: Vec<[f64; 3]> = (0..frame.n / 3)
        .map(|atom| {
            let mass = frame.masses[3 * atom];
            [
                read(&straight.x, atom),
                read(&straight.vectors[0], atom),
                mass,
            ]
        })
        .collect();
    atoms.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let longer: Vec<f64> = atoms
        .windows(2)
        .map(|pair| pair[1][1] - pair[0][1])
        .collect();
    let cuts =
        (0..longer.len()).flat_map(|left| (left + 1..longer.len()).map(move |right| (left, right)));
    let (left, right) = cuts
        .filter(|&(left, right)| longer[left] * longer[right] < 0.0)
        .min_by(|a, b| (longer[a.0] * longer[a.1]).total_cmp(&(longer[b.0] * longer[b.1])))?;
    let mass = |part: &[[f64; 3]]| part.iter().map(|atom| atom[2]).sum::<f64>();
    let [a, b, c] = [
        &atoms[..=left],
        &atoms[left + 1..=right],
        &atoms[right + 1..],
    ]
    .map(mass);
    Some((a * c / ((a + b) * (b + c))).sqrt().acos().to_degrees())
}

/// Whether the path has all that `beta` needs. Colder temperatures need less of it.
fn ends(points: &[Held], at_saddle: f64, beta: f64) -> bool {
    let last = &points[points.len() - 1];
    let lowest = (points.iter()).fold(f64::INFINITY, |least, point| least.min(point.energy));
    points.len() >= FEWEST_POINTS
        && last.amplitude > at_saddle
        && beta * (last.energy - lowest) > TOP
}

fn because(stopped: &Option<String>) -> String {
    (stopped.as_ref()).map_or_else(String::new, |reason| format!(": {reason}"))
}

/// `ln Π x/sinh x`, `x = β√λ/2`, and `x/sin x` where `λ < 0`.
fn quantum(values: &[f64], beta: f64) -> Result<f64, SiError> {
    let mut sum = 0.0;
    for value in values {
        let angle = 0.5 * beta * value.abs().sqrt();
        sum += if angle < 1e-4 {
            -value * beta * beta / 24.0
        } else if *value > 0.0 {
            // `ln(sinh(x)/x)` without overflow.
            -(angle + (-(-2.0 * angle).exp()).ln_1p() - (2.0 * angle).ln())
        } else if angle < PI {
            (angle / angle.sin()).ln()
        } else {
            return Err(SiError::runtime(
                "a second mode of the molecule with its bend held is unstable at this temperature",
            ));
        };
    }
    Ok(sum)
}

/// Mean square of the fluctuations of a mode with the curvature `k` about its
/// centroid.
fn spread(k: f64, beta: f64) -> f64 {
    let square = 0.25 * beta * beta * k;
    if square > 1e-6 {
        let x = square.sqrt();
        (x / x.tanh() - 1.0) / (beta * k)
    } else if square < -1e-6 {
        // At `x = π` the first mode of the ring is unstable.
        let x = (-square).sqrt().min(3.0);
        (x / x.tan() - 1.0) / (beta * k)
    } else {
        beta / 12.0
    }
}

/// Nodes and weights of the normal distribution, exact for polynomials of degree 31.
fn normal_nodes() -> Result<Vec<[f64; 2]>, SiError> {
    let n = 16;
    let mut jacobi = vec![0.0; n * n];
    for k in 1..n {
        let beside = (k as f64).sqrt();
        jacobi[(k - 1) * n + k] = beside;
        jacobi[k * n + k - 1] = beside;
    }
    let (nodes, vectors) = eigh(&jacobi, n)?;
    Ok((nodes.iter().enumerate())
        .map(|(k, node)| [*node, vectors[k].powi(2)])
        .collect())
}

/// The potential `free` of the plane, smeared about the centroid at `r`. Its width
/// along the bend and that about the axis are those of the smeared curvatures
/// themselves. Returns the mean less half the curvatures times the widths, and the
/// two curvatures.
fn smeared(free: &Even, r: f64, beta: f64) -> Result<[f64; 3], SiError> {
    let nodes = normal_nodes()?;
    let mean = |widths: [f64; 2]| {
        let mut sums = [0.0; 3];
        for [x, a] in &nodes {
            for [y, b] in &nodes {
                let place = (r + widths[0].sqrt() * x).hypot(widths[1].sqrt() * y);
                let value = a * b * free.at(place)[0];
                sums[0] += value;
                sums[1] += value * (x * x - 1.0) / widths[0];
                sums[2] += value * (y * y - 1.0) / widths[1];
            }
        }
        sums
    };
    let mut widths = [beta / 12.0; 2];
    for _ in 0..300 {
        let [value, along, around] = mean(widths);
        let next = [along, around].map(|k| spread(k, beta));
        let change = (next[0] - widths[0]).abs().max((next[1] - widths[1]).abs());
        if change < 1e-9 * widths[0].max(widths[1]) {
            let taken = 0.5 * (along * widths[0] + around * widths[1]);
            return Ok([value - taken, along, around]);
        }
        widths = [0, 1].map(|i| 0.5 * (widths[i] + next[i]));
    }
    Err(SiError::runtime(
        "the width of the bend about a point of its path does not settle",
    ))
}

/// Cubic spline of an even function of the amplitude. Beyond the last knot it goes
/// on as a line.
struct Even {
    x: Vec<f64>,
    y: Vec<f64>,
    slopes: Vec<f64>,
}

impl Even {
    fn new(x: &[f64], y: &[f64], last: Option<f64>) -> Result<Self, SiError> {
        let end = x.len() - 1;
        let step = |i: usize| x[i + 1] - x[i];
        let rise = |i: usize| (y[i + 1] - y[i]) / step(i);
        // The parabola through the last three knots.
        let last = last.unwrap_or_else(|| {
            let (near, far) = (step(end - 1), step(end - 2));
            rise(end - 1) + (rise(end - 1) - rise(end - 2)) * near / (near + far)
        });
        // Continuous curvature at the inner knots, by elimination.
        let mut upper = vec![0.0; end];
        let mut right = vec![0.0; end];
        for i in 1..end {
            let (before, after) = (step(i - 1), step(i));
            let pivot = 2.0 * (before + after) - after * upper[i - 1];
            upper[i] = before / pivot;
            let target = 3.0 * (after * rise(i - 1) + before * rise(i));
            right[i] = (target - after * right[i - 1]) / pivot;
        }
        let mut slopes = vec![0.0; end + 1];
        slopes[end] = last;
        for i in (1..end).rev() {
            slopes[i] = right[i] - upper[i] * slopes[i + 1];
        }
        if slopes.iter().any(|slope| !slope.is_finite()) {
            return Err(SiError::runtime("the curve along the bend is not finite"));
        }
        Ok(Self {
            x: x.to_vec(),
            y: y.to_vec(),
            slopes,
        })
    }

    /// Value and first and second derivative.
    fn at(&self, x: f64) -> [f64; 3] {
        let end = self.x.len() - 1;
        if x >= self.x[end] {
            let curvature = if x > self.x[end] {
                0.0
            } else {
                self.within(end - 1, x)[2]
            };
            let by = x - self.x[end];
            return [
                self.y[end] + self.slopes[end] * by,
                self.slopes[end],
                curvature,
            ];
        }
        let i = self.x.partition_point(|knot| *knot <= x).clamp(1, end) - 1;
        self.within(i, x)
    }

    fn within(&self, i: usize, x: f64) -> [f64; 3] {
        let step = self.x[i + 1] - self.x[i];
        let t = (x - self.x[i]) / step;
        let rise = (self.y[i + 1] - self.y[i]) / step;
        let (first, second) = (self.slopes[i], self.slopes[i + 1]);
        let (b, c) = (
            3.0 * rise - 2.0 * first - second,
            first + second - 2.0 * rise,
        );
        [
            self.y[i] + step * t * (first + t * (b + t * c)),
            first + t * (2.0 * b + 3.0 * t * c),
            (2.0 * b + 6.0 * t * c) / step,
        ]
    }

    /// Value, curvature along the amplitude, and curvature about the axis.
    fn radial(&self, r: f64) -> [f64; 3] {
        let [value, slope, curvature] = self.at(r);
        [
            value,
            curvature,
            if r > 0.0 { slope / r } else { curvature },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cbe::saddle_modes;
    use crate::cold::leave::Row;
    use crate::pes::PesDeriv;
    use crate::uniform_rate::Source;
    use crate::KB_DEFAULT;

    fn masses(atoms: &[f64]) -> Vec<f64> {
        (atoms.iter().flat_map(|mass| [1822.89 * mass; 3])).collect()
    }

    fn at<P: Pes>(
        mut pes: P,
        masses: &[f64],
        x_ts: &[f64],
        beta: f64,
    ) -> Result<Result<BendAverage, OtherBend>, SiError> {
        path(&mut pes, masses, x_ts, beta)?
            .map(|path| path.ln_kappa(beta))
            .map_or_else(|other| Ok(Err(other)), |rate| rate.map(Ok))
    }

    fn path<P: Pes>(
        pes: &mut P,
        masses: &[f64],
        x_ts: &[f64],
        warmest: f64,
    ) -> Result<Result<BendPath, OtherBend>, SiError> {
        let system = ColdSystem {
            masses,
            x_ts,
            e_ts: pes.settled(x_ts)?.0,
            molecule: true,
            periodic: false,
        };
        let modes = saddle_modes(pes, x_ts, masses, system_motion(&system)?)?;
        BendPath::new(pes, &system, &modes, warmest)
    }

    /// The path integral over all nine coordinates has 64 beads, and its error of the
    /// centroid is taken out.
    #[test]
    fn the_average_holds_the_path_integral_where_the_orbits_straighten() -> Result<(), SiError> {
        let masses = masses(&[12.0, 1.0, 12.0]);
        for (kelvin, exact) in [(188.0, 2.49), (195.0, 2.21), (240.0, 1.16), (300.0, 0.45)] {
            let beta = 1.0 / (KB_DEFAULT * kelvin);
            let saddle = Row::STRAIGHTENS.saddle();
            let rate = at(Row::STRAIGHTENS, &masses, &saddle, beta)?.expect("a bend");
            let off = rate.ln_kappa - exact;
            assert!(off.abs() < 0.26, "{kelvin}: {off}");
            // The path integral has no real time, so that part of the bar is not for it.
            let bar = rate.bar() - rate.skew;
            assert!(off.abs() < bar && bar < 0.6, "{kelvin}: {rate:?}");
        }
        Ok(())
    }

    /// `A` and `h` of the straight molecule from its derivatives by the two bond lengths.
    /// The differences here are as wide as the zero-point motion and are 1% off. A
    /// symmetric molecule has no coupling between its stretches.
    #[test]
    fn a_held_barrier_has_the_modes_across_it() -> Result<(), SiError> {
        for (atoms, expected) in [
            ([12.0, 1.0, 12.0], [26.284, 0.0]),
            ([2.0, 2.0, 1.0], [28.821, -0.0979]),
            ([1.0, 2.0, 35.0], [31.429, -0.7687]),
        ] {
            let beta = 1.0 / (KB_DEFAULT * 240.0);
            let saddle = Row::STRAIGHTENS.saddle();
            let mut pes = Row::STRAIGHTENS;
            let path = path(&mut pes, &masses(&atoms), &saddle, beta)?.expect("a bend");
            let straight = &path.points[0];
            let barrier = straight.barrier(straight.inverse());
            let [a, h] = [barrier.ln_a.exp(), barrier.h];
            assert!((a / expected[0] - 1.0).abs() < 0.02, "{atoms:?}: {a}");
            assert!((h - expected[1]).abs() < 0.03, "{atoms:?}: {h}");
        }
        Ok(())
    }

    #[test]
    fn a_light_atom_between_heavy_ones_has_a_wider_bar() -> Result<(), SiError> {
        for (atoms, angle, part) in [
            ([12.0, 1.0, 12.0], 22.62, 0.895),
            ([2.0, 1.0, 12.0], 38.33, 0.267),
            ([1.0, 1.0, 1.0], 60.0, 0.0),
        ] {
            let beta = 1.0 / (KB_DEFAULT * 200.0);
            let saddle = Row::STRAIGHTENS.saddle();
            let mut pes = Row::STRAIGHTENS;
            let path = path(&mut pes, &masses(&atoms), &saddle, beta)?.expect("a bend");
            let found = path.skew.expect("an atom goes over");
            assert!((found - angle).abs() < 0.01, "{atoms:?}: {found}");
            let rate = path.ln_kappa(beta)?;
            assert!((rate.skew - part).abs() < 1e-3, "{atoms:?}: {rate:?}");
        }
        Ok(())
    }

    #[test]
    fn noise_of_the_forces_leaves_the_average_alone() -> Result<(), SiError> {
        let masses = masses(&[12.0, 1.0, 12.0]);
        let beta = 1.0 / (KB_DEFAULT * 195.0);
        let saddle = Row::STRAIGHTENS.saddle();
        let rate = |noise: f64| {
            at(Row::STRAIGHTENS.with_noise(noise), &masses, &saddle, beta)
                .map(|rate| rate.expect("a bend").ln_kappa)
        };
        let apart = rate(1.0e-6)? - rate(0.0)?;
        assert!(apart.abs() < 0.01, "{apart}");
        Ok(())
    }

    /// The third atom of [`Row`] is a stiff pair of atoms that keeps to the line of
    /// the first atom and its own centre.
    struct Pair(Row);

    impl Pair {
        const LENGTH: f64 = 0.02;
        const STIFF: f64 = 2.0;

        fn at(&self, x: &[f64]) -> (f64, Vec<f64>) {
            let axes = [0, 1, 2];
            let centre = axes.map(|k| 0.5 * (x[6 + k] + x[9 + k]));
            let pair = axes.map(|k| x[9 + k] - x[6 + k]);
            let way = axes.map(|k| centre[k] - x[k]);
            let far = dot(&way, &way).sqrt();
            let line = way.map(|v| v / far);
            let left = axes.map(|k| pair[k] - Self::LENGTH * line[k]);
            let (energy, slope, _) = self.0.at(&[&x[..6], &centre[..]].concat(), &[0.0; 9]);
            let along = dot(&left, &line);
            let mut gradient = vec![0.0; 12];
            for k in axes {
                let pull = Self::STIFF * left[k];
                // The line turns with the first atom and the centre.
                let turn = -Self::STIFF * Self::LENGTH * (left[k] - along * line[k]) / far;
                gradient[k] = slope[k] - turn;
                gradient[3 + k] = slope[3 + k];
                gradient[6 + k] = 0.5 * (slope[6 + k] + turn) - pull;
                gradient[9 + k] = 0.5 * (slope[6 + k] + turn) + pull;
            }
            (energy + 0.5 * Self::STIFF * dot(&left, &left), gradient)
        }
    }

    impl Pes for Pair {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            let (energy, gradient) = self.at(xs);
            PesDeriv {
                energy: vec![energy],
                gradient: Some(gradient),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            const STEP: f64 = 1e-4;
            let [ahead, behind] = [STEP, -STEP].map(|step| self.at(&moved(x, step, v)).1);
            Ok((ahead.iter().zip(&behind))
                .map(|(ahead, behind)| (ahead - behind) / (2.0 * STEP))
                .collect())
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    #[test]
    fn a_stiff_pair_counts_as_one_atom() -> Result<(), SiError> {
        let beta = 1.0 / (KB_DEFAULT * 195.0);
        let saddle = Row::STRAIGHTENS.saddle();
        let one = at(Row::STRAIGHTENS, &masses(&[12.0, 1.0, 12.0]), &saddle, beta)?;
        let way = [0, 1, 2].map(|k| saddle[6 + k] - saddle[k]);
        let half = 0.5 * Pair::LENGTH / dot(&way, &way).sqrt();
        let ends = [-half, half].map(|by| moved(&saddle[6..], by, &way));
        let four = [&saddle[..6], &ends.concat()].concat();
        let two = at(
            Pair(Row::STRAIGHTENS),
            &masses(&[12.0, 1.0, 6.0, 6.0]),
            &four,
            beta,
        )?;
        let [one, two] = [one, two].map(|rate| rate.expect("a bend").ln_kappa);
        assert!((one - two).abs() < 0.02, "{one} {two}");
        Ok(())
    }

    /// A bend that costs more than the temperature can pay belongs to a rigid molecule.
    #[test]
    fn a_saddle_that_cannot_straighten_has_no_average() -> Result<(), SiError> {
        let masses = masses(&[12.0, 1.0, 12.0]);
        let saddle = Row::STRAIGHTENS.saddle();
        let rate = at(Row::STRAIGHTENS, &masses, &saddle, 1e7);
        assert_eq!(rate?.err(), Some(OtherBend::Rigid));
        Ok(())
    }

    /// Another temperature in the input makes the path longer, and no more.
    #[test]
    fn a_warmer_temperature_changes_no_rate() -> Result<(), SiError> {
        let masses = masses(&[12.0, 1.0, 12.0]);
        let saddle = Row::STRAIGHTENS.saddle();
        let beta = |kelvin: f64| 1.0 / (KB_DEFAULT * kelvin);
        let find = |warmest: f64| {
            path(
                &mut Row::STRAIGHTENS.with_noise(0.0),
                &masses,
                &saddle,
                beta(warmest),
            )
        };
        let warm = find(188.0)?.expect("a bend");
        let places = |points: &[Held]| -> Vec<[f64; 2]> {
            (points.iter().map(|point| [point.amplitude, point.energy])).collect()
        };
        for kelvin in [30.0, 45.0] {
            let alone = find(kelvin)?.expect("a bend");
            assert!(alone.points.len() < warm.points.len());
            let (needed, _) = warm.needed(beta(kelvin))?;
            assert_eq!(places(needed), places(&alone.points));
        }
        assert!(warm.ln_kappa(beta(200.0)).is_err());
        Ok(())
    }

    /// Its values at fixed temperatures hold the average between them, warmer than the
    /// path is for and whatever the path is for.
    #[test]
    fn the_average_over_the_temperature_follows_the_path() -> Result<(), SiError> {
        let masses = masses(&[12.0, 1.0, 12.0]);
        let saddle = Row::STRAIGHTENS.saddle();
        let modes = {
            let mut pes = Row::STRAIGHTENS;
            let system = ColdSystem {
                masses: &masses,
                x_ts: &saddle,
                e_ts: pes.settled(&saddle)?.0,
                molecule: true,
                periodic: false,
            };
            saddle_modes(&mut pes, &saddle, &masses, system_motion(&system)?)?
        };
        let beta_c = crate::uniform_rate::crossover_beta_of(&modes)?;
        let source = |warmest: f64| -> Result<(BendPath, Source), SiError> {
            let mut pes = Row::STRAIGHTENS;
            let path = path(&mut pes, &masses, &saddle, warmest * beta_c)?.expect("a bend");
            let source = Source::of_average(&path, beta_c)?;
            Ok((path, source))
        };
        let (path, warm) = source(1.0)?;
        let (_, cold) = source(1.18)?;
        assert_eq!(warm.ways(), BendPath::MANNERS);
        for ratio in [1.02, 1.11, 1.2] {
            let direct = path.ln_kappa(ratio * beta_c)?;
            let apart = warm.ln_kappa(0, ratio)? - direct.ln_kappa;
            assert!(apart.abs() < 2.0e-3, "{ratio}: {apart:e}");
            let plain = warm.ln_kappa(1, ratio)? - direct.ln_kappa;
            assert!(
                (plain.abs() - direct.smearing).abs() < 2.0e-3,
                "{ratio}: {plain}"
            );
            for way in 0..warm.ways() {
                let apart = warm.ln_kappa(way, ratio)? - cold.ln_kappa(way, ratio)?;
                assert!(apart.abs() < 1.0e-9, "{ratio}, {way}: {apart:e}");
            }
        }
        Ok(())
    }

    /// A bend that is not found is an error, and no bend of another kind.
    #[test]
    fn a_failed_search_is_not_another_bend() -> Result<(), SiError> {
        struct Fails(Row, usize);
        impl Pes for Fails {
            fn evaluate(&mut self, xs: &[f64], a: usize, b: usize, order: u8) -> PesDeriv {
                self.0.evaluate(xs, a, b, order)
            }

            fn settled(&mut self, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
                self.1 = (self.1.checked_sub(1)).ok_or_else(|| SiError::runtime("no force"))?;
                self.0.settled(x)
            }

            fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
                self.0.product(x, v)
            }

            fn has_directional_second_derivative(&self) -> bool {
                self.0.has_directional_second_derivative()
            }
        }
        let masses = masses(&[12.0, 1.0, 12.0]);
        let saddle = Row::STRAIGHTENS.saddle();
        let beta = 1.0 / (KB_DEFAULT * 195.0);
        let mut counted = Fails(Row::STRAIGHTENS, usize::MAX);
        let whole = path(&mut counted, &masses, &saddle, 0.3 * beta)?.expect("a bend");
        let calls = usize::MAX - counted.1;
        for left in [1, calls / 8] {
            let mut pes = Fails(Row::STRAIGHTENS, left);
            assert!(path(&mut pes, &masses, &saddle, beta).is_err(), "{left}");
        }
        // Beyond what the colder temperature needs.
        let mut pes = Fails(Row::STRAIGHTENS, calls - 1);
        let short = path(&mut pes, &masses, &saddle, 0.3 * beta)?.expect("a bend");
        assert!(short.stopped.is_some());
        assert_eq!(short.ln_kappa(beta)?, whole.ln_kappa(beta)?);
        Ok(())
    }

    /// In H + CH4 the hydrogens beside the axis would lie on each other. This is known
    /// from the geometry, without a force.
    #[test]
    fn a_molecule_whose_atoms_would_meet_has_another_bend() -> Result<(), SiError> {
        let text = include_str!("../examples/geometries/h-ch4-cbe.xyz");
        let x_ts: Vec<f64> = (text.lines().skip(2))
            .flat_map(|line| line.split_whitespace().skip(1))
            .map(|value| value.parse().expect("a coordinate"))
            .collect();
        let system = ColdSystem {
            masses: &masses(&[1.0, 12.0, 1.0, 1.0, 1.0, 1.0]),
            x_ts: &x_ts,
            e_ts: 0.0,
            molecule: true,
            periodic: false,
        };
        let found = Frame::new(&mut Row::STRAIGHTENS.with_noise(0.0), &system, 1.0, 1000.0)?;
        assert_eq!(found.err(), Some(OtherBend::AtomsMeet));
        Ok(())
    }

    /// The effective potential of an oscillator is exact.
    #[test]
    fn a_harmonic_plane_keeps_its_potential() -> Result<(), SiError> {
        let (k, beta) = (3e-6, 1500.0);
        let x: Vec<f64> = (0..12).map(|i| 20.0 * f64::from(i)).collect();
        let y: Vec<f64> = x.iter().map(|x| 0.5 * k * x * x).collect();
        let plane = Even::new(&x, &y, None)?;
        for r in [0.0, 30.0, 75.0] {
            let [mean, along, around] = smeared(&plane, r, beta)?;
            assert!((mean - 0.5 * k * r * r).abs() * beta < 1e-9, "{r}: {mean}");
            assert!((along / k - 1.0).abs() < 1e-9 && (around / k - 1.0).abs() < 1e-9);
        }
        Ok(())
    }
}
