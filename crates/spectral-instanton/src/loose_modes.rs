//! What a mode across the path that is softer than the barrier does to the
//! uniform rate, as a part of its error bar.
//!
//! The formula of [`crate::uniform_rate`] keeps such a mode harmonic twice. Its
//! partition function at the saddle is that of the parabola, and the path is
//! relaxed in it without a limit. A soft bend has a potential of its own over
//! the width that the temperature gives it: near a straight shape it is quartic,
//! and the volume of the rotations grows along it. Two sizes follow, and neither
//! needs a fitted factor.
//!
//! 1. `|ln ∫ J e^{-βV} dq / ∫ e^{-βλq²/2} dq|` over the mode, with the third and
//!    fourth derivative of `V` at the saddle. The other modes are relaxed, which
//!    takes `3 Σ V‴²/λ` off the fourth one. `J` is the volume of the rotations.
//! 2. The change of the uniform rate at the crossover when the mode does not
//!    follow the path. A path `a cos ντ` along the unstable mode `F` has the
//!    quartic part `v a⁴ β/64`, of which each mode takes
//!    `V‴_FFk² (2/λ_k + 1/(λ_k + 4ν²))` away, and `A = 4 β_c ω⁴/v`.
//!
//! A mode in its ground state has no classical width. Each size carries the factor
//! `x / sinh x`, `x = βω/2`, which leaves out its zero-point part.
//!
//! The derivatives are differences of two gradients along each mode and two along
//! the path. A harmonic mode that does not couple to the path gives zero. Where the
//! derivatives of the surface have an error of their own, one step cannot tell it
//! from an anharmonic mode: a force error `ε` gives a fourth derivative of about
//! `6ε/s³`. Six steps, each twice as long as the last, show which one to take. For
//! a mode that is mostly quartic the longer steps can be the wrong ones, so the
//! value of the short step is there too, and the larger size counts.
//!
//! The two modes of a degenerate pair have no directions of their own, see
//! [`crate::degenerate_pair`]. They are one entry, with the integral over their
//! plane. Up to the fourth order the potential there is
//! `λr²/2 + c r³ cos 3φ/6 + (q + p cos 4φ) r⁴/24` from some direction `φ = 0`, with
//! `c` only about an axis of three positions and `p` only about one of four. The
//! path is symmetric about the axis, so a pair does not follow it.

use std::f64::consts::PI;

use crate::cbe::SaddleModes;
use crate::cold::{system_motion, ColdSystem};
use crate::degenerate_pair::Paired;
use crate::error::SiError;
use crate::pes::{Pes, Phase};
use crate::soft_mode::ln_erfcx;
use crate::spectral::{principal_inertia, ExternalMotion};
use crate::vibration_shift::{own_first_order, pair_first_order};

/// Action of a step over `ħ`, `π ω s²`.
const STEP: f64 = 0.25;
/// Actions of the steps on a surface whose derivatives have an error of their own.
const LADDER: [f64; 6] = [0.0625, STEP, 1.0, 4.0, 16.0, 64.0];
/// Place of [`STEP`] among them.
const SHORT: usize = 1;
/// Fewest of these steps that show which of them to take.
const FEWEST: usize = 4;
/// Directions in the plane of a degenerate pair, a multiple of three and of four.
const DIRECTIONS: usize = 24;
/// Energy over `kT` where the integral over a mode ends.
const TOP: f64 = 14.0;
/// Thermal widths of the harmonic mode where it ends at the latest.
const WIDEST: f64 = 12.0;
const POINTS: usize = 2000;
/// The uniform formula is the limit from the side above the crossover there.
const NEXT_TO_CROSSOVER: f64 = 1.0 - 1e-6;
/// Rounds that settle the parabola of a ring.
const ROUNDS: usize = 40;
/// A ring in a potential that bends down falls apart at `x = π`.
const LAST_TURN: f64 = 0.9;
/// Part of the kinetic energy of a mode that is the turn of two rigid groups, from
/// which it counts as one.
const TURN: f64 = 0.5;
/// Distance in bohr from an axis within which an atom does not turn about it.
const ON_AXIS: f64 = 0.3;
/// Most gradients that relax the other modes at one step, and the change of the force
/// along the mode, over that of its parabola, at which they are relaxed.
const RELAXATIONS: usize = 12;
const RELAXED: f64 = 1e-3;
/// Largest `1/A` that is the rounding of a mode that does not follow the path.
const UNCOUPLED: f64 = 1e-6;

#[derive(Clone, Debug)]
struct Mode {
    /// Place among the vibrations, and that of the partner in a pair.
    at: [Option<usize>; 2],
    curvature: f64,
    cubic: f64,
    quartic: f64,
    /// What the mode takes off the quartic part of the path.
    taken: f64,
    /// The plane where this is a degenerate pair of modes.
    plane: Option<Plane>,
    volume: Volume,
}

/// Where the potential of a degenerate pair depends on the direction.
#[derive(Clone, Debug)]
struct Plane {
    /// `p` of `p cos 4φ`. The cubic term of the mode goes with `cos 3φ`.
    ripple: f64,
    /// Angle of `φ = 0` from the first mode of the pair.
    start: f64,
    /// Along the second mode.
    volume: Volume,
}

/// Modes softer than the barrier at a saddle.
#[derive(Clone, Debug)]
pub(crate) struct LooseModes {
    beta_c: f64,
    omega: f64,
    /// `v` of the path with every mode relaxed.
    quartic: f64,
    /// Third derivatives twice along the path and once along each vibration.
    pull: Vec<f64>,
    modes: Vec<Mode>,
    /// Every vibration.
    all: Paired,
    root: Vec<f64>,
    /// Frequency of the softest single mode that turns two groups against each other.
    turn: Option<f64>,
    /// The same with the derivatives of one short step, where the others come from
    /// several.
    short: Option<Box<LooseModes>>,
}

/// One mode softer than the barrier, or a degenerate pair, with its own integral.
#[derive(Clone, Debug)]
pub(crate) struct Held {
    /// Places among [`LooseModes::vibrations`].
    pub at: Vec<usize>,
    pub curvature: f64,
    /// Change of `ln κ` by the integral.
    pub shift: f64,
    /// First order of the derivatives behind it.
    pub first_order: f64,
}

/// The modes beside a coordinate that a rate is integrated over.
struct Beside {
    /// `∂φ/∂q` of every vibration, and `Σ (∂φ/∂q)²/λ`.
    moves: Vec<f64>,
    whole: f64,
    /// Part of the thermal motion of each soft mode that does not move the coordinate.
    shares: Vec<f64>,
}

/// Inertia over its moments at the saddle, `1 + q S`, linear along a mode.
#[derive(Clone, Debug)]
struct Volume(Vec<f64>);

impl Volume {
    /// In the direction at `angle` from this one to `other`.
    fn toward(&self, other: &Self, angle: f64) -> Self {
        let (sin, cos) = angle.sin_cos();
        let slopes = self.0.iter().zip(&other.0);
        Self(slopes.map(|(a, b)| cos * a + sin * b).collect())
    }

    fn at(&self, q: f64) -> f64 {
        let s = &self.0;
        let cell = |i: usize, n: usize| q * s[i] + if i % (n + 1) == 0 { 1.0 } else { 0.0 };
        match s.len() {
            4 => cell(0, 2) * cell(3, 2) - cell(1, 2) * cell(2, 2),
            9 => {
                let m: Vec<f64> = (0..9).map(|i| cell(i, 3)).collect();
                m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
                    + m[2] * (m[3] * m[7] - m[4] * m[6])
            }
            _ => 1.0,
        }
    }
}

/// `S` of every mode of a free molecule, and nothing for another system.
fn volumes(
    system: &ColdSystem<'_>,
    motion: ExternalMotion,
    vectors: &[Vec<f64>],
) -> Result<Vec<Volume>, SiError> {
    if !matches!(motion, ExternalMotion::Molecule { .. }) || system.masses.len() == 3 {
        return Ok(vec![Volume(Vec::new()); vectors.len()]);
    }
    let inertia = principal_inertia(system.x_ts, system.masses)?;
    let kept: Vec<usize> = (0..3)
        .filter(|&axis| inertia.moments[axis] > inertia.floor)
        .collect();
    let total: f64 = system.masses.iter().step_by(3).sum();
    let centre = [0, 1, 2].map(|c| {
        let weighted = system.x_ts.iter().zip(system.masses).skip(c).step_by(3);
        weighted.map(|(x, mass)| x * mass).sum::<f64>() / total
    });
    let arm = |i: usize| (system.x_ts[i] - centre[i % 3]) * system.masses[i].sqrt();
    let on = |axis: usize, atom: usize, v: &dyn Fn(usize) -> f64| -> f64 {
        (0..3)
            .map(|c| inertia.axes[axis][c] * v(3 * atom + c))
            .sum()
    };
    let along = |vector: &Vec<f64>| {
        let v = |i: usize| vector[i];
        let mut slope = Vec::with_capacity(kept.len() * kept.len());
        for &a in &kept {
            for &b in &kept {
                let whole = if a == b {
                    (0..vector.len()).map(|i| arm(i) * v(i)).sum()
                } else {
                    0.0
                };
                let shared: f64 = (0..vector.len() / 3)
                    .map(|n| on(a, n, &arm) * on(b, n, &v) + on(a, n, &v) * on(b, n, &arm))
                    .sum();
                let size = (inertia.moments[a] * inertia.moments[b]).sqrt();
                slope.push((whole - 0.5 * shared) / size);
            }
        }
        Volume(slope)
    };
    Ok(vectors.iter().map(along).collect())
}

/// Largest part of the kinetic energy of the mass-weighted `mode` that two rigid groups
/// have which turn in opposite directions about an axis through two atoms. The atoms on
/// each side of zero are one group.
fn turning_part(x: &[f64], root: &[f64], mode: &[f64]) -> f64 {
    let atoms = x.len() / 3;
    let at = |a: usize| [0, 1, 2].map(|c| x[3 * a + c]);
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let whole: f64 = mode.iter().map(|v| v * v).sum();
    let about = |a: usize, b: usize| -> f64 {
        let (from, to) = (at(a), at(b));
        let axis = [0, 1, 2].map(|c| to[c] - from[c]);
        let length = dot(axis, axis).sqrt();
        if length < ON_AXIS {
            return 0.0;
        }
        let axis = axis.map(|part| part / length);
        // Angular momentum and moment of inertia of the group on each side.
        let mut groups = [[0.0; 2]; 2];
        for atom in 0..atoms {
            let place = at(atom);
            let arm = [0, 1, 2].map(|c| place[c] - from[c]);
            let across = [0, 1, 2].map(|c| {
                axis[(c + 1) % 3] * arm[(c + 2) % 3] - axis[(c + 2) % 3] * arm[(c + 1) % 3]
            });
            let square = dot(across, across);
            if square < ON_AXIS * ON_AXIS {
                continue;
            }
            let root = root[3 * atom];
            let momentum = root * dot(across, [0, 1, 2].map(|c| mode[3 * atom + c]));
            let group = &mut groups[usize::from(momentum < 0.0)];
            group[0] += momentum;
            group[1] += root * root * square;
        }
        if groups.iter().any(|group| group[1] == 0.0) {
            return 0.0;
        }
        groups
            .iter()
            .map(|[momentum, inertia]| momentum * momentum / inertia)
            .sum()
    };
    let pairs = (0..atoms).flat_map(|a| (0..a).map(move |b| (b, a)));
    pairs.map(|(a, b)| about(a, b)).fold(0.0, f64::max) / whole
}

impl LooseModes {
    /// Derivatives along the `modes` at the saddle. It takes two gradients for each
    /// mode softer than the barrier and two along the path, and none where every
    /// mode is stiffer. A pair takes four, six about an axis of four positions, and
    /// two about one of more. A surface whose derivatives have an error takes up to six
    /// times as many.
    pub fn new<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        modes: &SaddleModes,
    ) -> Result<Self, SiError> {
        pes.set_phase(Phase::Saddle);
        let motion = system_motion(system)?;
        let modes = Paired::new(system, motion, modes)?;
        let values = &modes.values;
        let unstable = (0..values.len())
            .min_by(|&i, &j| values[i].total_cmp(&values[j]))
            .filter(|&i| values[i] < 0.0)
            .ok_or_else(|| SiError::runtime("the saddle has no unstable mode"))?;
        let barrier = -values[unstable];
        let omega = barrier.sqrt();
        let root: Vec<f64> = system.masses.iter().map(|mass| mass.sqrt()).collect();
        let mut out = Self {
            beta_c: 2.0 * PI / omega,
            omega,
            quartic: 0.0,
            pull: Vec::new(),
            modes: Vec::new(),
            all: modes.clone(),
            root: root.clone(),
            turn: None,
            short: None,
        };
        let mut loose: Vec<usize> = (0..values.len())
            .filter(|&k| values[k] > 0.0 && values[k] < barrier)
            .collect();
        if loose.is_empty() {
            return Ok(out);
        }
        loose.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
        if matches!(motion, ExternalMotion::Molecule { .. }) {
            let turns = |k: &&usize| {
                modes.partner(**k).is_none()
                    && turning_part(system.x_ts, &root, &modes.vectors[**k]) >= TURN
            };
            out.turn = loose.iter().find(turns).map(|&k| values[k].sqrt());
        }
        let ahead: Vec<f64> = (modes.vectors[unstable].iter().zip(&root))
            .map(|(v, root)| v / root)
            .collect();
        // Only forces enter below. A failed answer shows that the products are measured,
        // and is no reason to go without the derivatives.
        let noisy = !matches!(pes.independent_product(system.x_ts, &ahead), Ok(None));
        let mut short = Vec::new();
        // Second difference of the gradient along a `direction` in every mode, and
        // the fourth derivative along it.
        let along = |direction: &[(usize, f64)]| -> Result<Derivatives, SiError> {
            let curvature = values[direction[0].0];
            let length = |action: f64| (action / (PI * curvature.abs().sqrt())).sqrt();
            let mut gradient = |shift: f64| -> Result<Vec<f64>, SiError> {
                let mut moved = system.x_ts.to_vec();
                for (k, part) in direction {
                    for ((x, v), root) in moved.iter_mut().zip(&modes.vectors[*k]).zip(&root) {
                        *x += shift * part * v / root;
                    }
                }
                let (_, slope) = pes.settled(&moved)?;
                Ok((modes.vectors.iter())
                    .map(|vector| {
                        let terms = vector.iter().zip(&slope).zip(&root);
                        terms.map(|((v, g), root)| v * g / root).sum()
                    })
                    .collect())
            };
            // The sum of the gradients on both sides by modes, and the curvature last.
            let mut both = |step: f64| -> Result<Vec<f64>, SiError> {
                let (plus, minus) = (gradient(step)?, gradient(-step)?);
                let mut sums: Vec<f64> = plus.iter().zip(&minus).map(|(a, b)| a + b).collect();
                let slopes = (direction.iter()).map(|(k, part)| part * (plus[*k] - minus[*k]));
                sums.push(slopes.sum::<f64>() / (2.0 * step));
                Ok(sums)
            };
            let over = |step: f64, mut sums: Vec<f64>| -> Derivatives {
                sums[values.len()] -= curvature;
                split(sums.iter().map(|sum| sum / (step * step)).collect())
            };
            if noisy {
                let mut levels = Vec::with_capacity(LADDER.len());
                for (level, action) in LADDER.into_iter().enumerate() {
                    match both(length(action)) {
                        Ok(sums) => levels.push((length(action).powi(2), sums)),
                        // The surface may end before the longest step.
                        Err(error) if level < FEWEST => return Err(error),
                        Err(_) => break,
                    }
                }
                short.push(over(length(STEP), levels[SHORT].1.clone()));
                Ok(split(settled(&levels)))
            } else {
                Ok(over(length(STEP), both(length(STEP))?))
            }
        };
        let volumes = volumes(system, motion, &modes.vectors)?;
        let mut found = out.clone().with(unstable, &loose, &volumes, along)?;
        let bent: Vec<Option<[[f64; 2]; 2]>> = (found.modes.iter())
            .map(|mode| {
                let (Some(k), None) = (mode.at[0], &mode.plane) else {
                    return None;
                };
                valley(pes, system.x_ts, &root, &modes, k, noisy).ok()
            })
            .collect();
        if noisy {
            // The directions are the same and come in the same order.
            let mut short = short.into_iter();
            let next = |_: &[(usize, f64)]| {
                (short.next()).ok_or_else(|| SiError::runtime("a direction has no short step"))
            };
            out = out.with(unstable, &loose, &volumes, next)?;
            out.follow(bent.iter().map(|own| own.map(|[_, short]| short)));
            found.short = Some(Box::new(out));
        }
        found.follow(bent.iter().map(|own| own.map(|[long, _]| long)));
        Ok(found)
    }

    /// Take the third and fourth derivatives that [`valley`] found.
    fn follow(&mut self, found: impl Iterator<Item = Option<[f64; 2]>>) {
        for (mode, found) in self.modes.iter_mut().zip(found) {
            if let Some([cubic, quartic]) = found {
                (mode.cubic, mode.quartic) = (cubic, quartic);
            }
        }
    }

    /// Fill in the modes `loose` from the derivatives `along` each direction that they
    /// need.
    fn with(
        mut self,
        unstable: usize,
        loose: &[usize],
        volumes: &[Volume],
        mut along: impl FnMut(&[(usize, f64)]) -> Result<Derivatives, SiError>,
    ) -> Result<Self, SiError> {
        let modes = &self.all;
        let values = &modes.values;
        let barrier = -values[unstable];
        let (pull, whole) = along(&[(unstable, 1.0)])?;
        let taken =
            |k: usize| pull[k].powi(2) * (2.0 / values[k] + 1.0 / (values[k] + 4.0 * barrier));
        self.quartic = whole - (0..values.len()).map(taken).sum::<f64>();
        self.pull = pull.clone();
        // Third derivative along a direction, and the fourth with the modes across
        // it relaxed.
        let mut relaxed = |direction: &[(usize, f64)]| -> Result<[f64; 2], SiError> {
            let (second, own) = along(direction)?;
            let across: f64 = (0..values.len())
                .filter(|&l| direction.iter().all(|(k, _)| *k != l))
                .map(|l| second[l].powi(2) / values[l])
                .sum();
            let cubic = direction.iter().map(|(k, part)| part * second[*k]).sum();
            Ok([cubic, own - 3.0 * across])
        };
        for &k in loose {
            let Some(partner) = modes.partner(k) else {
                let [cubic, quartic] = relaxed(&[(k, 1.0)])?;
                self.modes.push(Mode {
                    at: [Some(k), None],
                    curvature: values[k],
                    cubic,
                    quartic,
                    taken: taken(k),
                    plane: None,
                    volume: volumes[k].clone(),
                });
                continue;
            };
            let other = partner.mode;
            if other < k && loose.contains(&other) {
                continue;
            }
            let mut at = |angle: f64| relaxed(&[(k, angle.cos()), (other, angle.sin())]);
            let [first, quartic] = at(0.0)?;
            let (cubic, quartic, ripple, start) = match partner.fold {
                3 => {
                    let [second, across] = at(0.5 * PI)?;
                    // `cos 3φ` and `sin 3φ` are 0 and -1 there.
                    let start = (-second).atan2(first) / 3.0;
                    (first.hypot(second), 0.5 * (quartic + across), 0.0, start)
                }
                4 => {
                    let ([_, between], [_, diagonal]) = (at(PI / 8.0)?, at(PI / 4.0)?);
                    let mean = 0.5 * (quartic + diagonal);
                    let (cos, sin) = (quartic - mean, between - mean);
                    (0.0, mean, cos.hypot(sin), sin.atan2(cos) / 4.0)
                }
                _ => (0.0, quartic, 0.0, 0.0),
            };
            self.modes.push(Mode {
                at: [Some(k), Some(other)],
                curvature: values[k],
                cubic,
                quartic,
                taken: 0.0,
                plane: Some(Plane {
                    ripple,
                    start,
                    volume: volumes[other].clone(),
                }),
                volume: volumes[k].clone(),
            });
        }
        Ok(self)
    }

    /// The larger `part` of the two sets of derivatives where there are two. None of
    /// them is right for every mode, and an error bar must not be too small.
    pub fn larger(&self, part: &dyn Fn(&Self) -> Result<f64, SiError>) -> Result<f64, SiError> {
        let own = part(self)?;
        match &self.short {
            Some(short) => Ok(own.max(part(short)?)),
            None => Ok(own),
        }
    }

    /// The part of the bar of `ln κ` at `beta`. A rate with the integral over a bend
    /// needs it too: `h` of the orbits has a part of what that integral takes off.
    pub fn size(&self, beta: f64) -> Result<f64, SiError> {
        let mut sum = 0.0;
        for mode in &self.modes {
            let of_path = self.of_path(self.quartic, mode.taken, beta)?;
            sum += (mode.shift(beta).abs() + of_path) * mode.classical(beta);
        }
        finite(sum)
    }

    /// The same for a plain rate with an integral over a coordinate, without what
    /// that integral holds. `slope` is the gradient of the coordinate at the saddle.
    ///
    /// The integral takes every other mode relaxed and harmonic. So it holds the
    /// potential along the coordinate and what the path does in it, and nothing of
    /// the other modes. A mode counts with the part of its thermal motion that does
    /// not move the coordinate, `1 - (∂φ/∂q)²/λ / Σ (∂φ/∂q)²/λ`.
    ///
    /// The integral holds the mean of the coordinate over the path. So the modes cannot
    /// shift it with the path, `Σ ∂φ/∂q V_FFq/λ`, and twice the square of that over
    /// `Σ (∂φ/∂q)²/λ` stays in the quartic part. All modes are in both sums, also the
    /// ones stiffer than the barrier, which have no part of their own.
    ///
    /// Where a mode takes more than is left of that part, its size at the saddle has no
    /// scale. `drop` is how far the action of the orbit lies below the barrier. It gives
    /// the quartic part of the whole path, which then takes the place of the one at the
    /// saddle, up to what the mode takes. So the size does not jump there.
    ///
    /// Such a rate is far below the crossover, where the zero-point part of a mode
    /// that is mostly quartic is the larger one. It is in here.
    pub fn size_beside(&self, beta: f64, slope: &[f64], drop: Option<f64>) -> Result<f64, SiError> {
        let Beside {
            moves,
            whole,
            shares,
        } = self.beside(slope)?;
        let shift: f64 = (moves.iter().zip(&self.pull).zip(&self.all.values))
            .map(|((along, pull), value)| along * pull / value)
            .sum();
        let left = self.quartic + 2.0 * shift * shift / whole;
        let ratio = beta / self.beta_c;
        let on_path = drop
            .filter(|drop| *drop > 0.0 && ratio > 1.0)
            .map(|drop| (ratio - 1.0).powi(2) / (ratio * drop) * self.quartic_scale());
        let mut sum = 0.0;
        for (mode, share) in self.modes.iter().zip(shares) {
            let taken = share * mode.taken;
            let left = on_path.map_or(left, |path| left.max(path.min(taken)));
            let of_path = self.of_path(left, taken, beta)?;
            sum += share * mode.quantum_shift(beta).abs() + of_path * mode.classical(beta);
        }
        finite(sum)
    }

    /// How far the potential of the modes themselves moves `ln κ`, each with the same
    /// part of its thermal motion as in [`Self::size_beside`], and the sum of the sizes.
    pub fn shift_beside(&self, beta: f64, slope: &[f64]) -> Result<[f64; 2], SiError> {
        self.shift_with(beta, |set| Ok(set.beside(slope)?.shares))
    }

    /// The same with every mode, or without the degenerate pairs.
    pub fn shift_alone(&self, beta: f64, pairs: bool) -> Result<[f64; 2], SiError> {
        self.shift_with(beta, |set| {
            let share = |mode: &Mode| {
                if pairs || mode.plane.is_none() {
                    1.0
                } else {
                    0.0
                }
            };
            Ok(set.modes.iter().map(share).collect())
        })
    }

    /// Frequency of the softest single mode that turns two groups of the molecule
    /// against each other. Such a turn can have other wells than that of the saddle.
    pub fn turn(&self) -> Option<f64> {
        self.turn
    }

    /// Whether a degenerate pair is among the modes.
    pub fn has_pair(&self) -> bool {
        self.modes.iter().any(|mode| mode.plane.is_some())
    }

    pub fn barrier_frequency(&self) -> f64 {
        self.omega
    }

    /// Curvature and mass-weighted direction of every mode, the unstable one among them.
    pub fn vibrations(&self) -> &Paired {
        &self.all
    }

    /// Every mode with its integral at `beta`, from the set of derivatives that
    /// [`Self::shift_alone`] takes.
    pub fn held(&self, beta: f64) -> Result<Vec<Held>, SiError> {
        let of = |set: &Self| -> Result<Vec<Held>, SiError> {
            (set.modes.iter())
                .map(|mode| {
                    let omega = mode.curvature.sqrt();
                    let first_order = match mode.plane {
                        Some(_) => pair_first_order(omega, mode.cubic, mode.quartic, beta),
                        None => own_first_order(omega, mode.cubic, mode.quartic, beta),
                    };
                    Ok(Held {
                        at: mode.at.iter().flatten().copied().collect(),
                        curvature: mode.curvature,
                        shift: finite(mode.quantum_shift(beta))?,
                        first_order: finite(first_order)?,
                    })
                })
                .collect()
        };
        let own = of(self)?;
        let Some(short) = &self.short else {
            return Ok(own);
        };
        let short = of(short)?;
        let size = |all: &[Held]| all.iter().map(|one| one.shift.abs()).sum::<f64>();
        Ok(if size(&short) > size(&own) {
            short
        } else {
            own
        })
    }

    /// Of two sets of derivatives it is the larger one, and the size then holds the
    /// other one too where it has the opposite sign.
    fn shift_with(
        &self,
        beta: f64,
        shares: impl Fn(&Self) -> Result<Vec<f64>, SiError>,
    ) -> Result<[f64; 2], SiError> {
        let of = |set: &Self| -> Result<[f64; 2], SiError> {
            let shares = shares(set)?;
            let held = set
                .modes
                .iter()
                .zip(shares)
                .filter(|(_, share)| *share != 0.0);
            let shifts = held.map(|(mode, share)| {
                let shift = share * mode.quantum_shift(beta);
                [shift, shift.abs()]
            });
            let [shift, size] = shifts.fold([0.0, 0.0], |a, b| [a[0] + b[0], a[1] + b[1]]);
            Ok([finite(shift)?, size])
        };
        let own = of(self)?;
        let Some(short) = &self.short else {
            return Ok(own);
        };
        let short = of(short)?;
        let apart = (own[0] - short[0]).abs();
        let [shift, size] = if short[1] > own[1] { short } else { own };
        Ok([shift, size.max(apart)])
    }

    /// How the vibrations move an integrated coordinate of gradient `slope`.
    fn beside(&self, slope: &[f64]) -> Result<Beside, SiError> {
        let moves: Vec<f64> = (self.all.values.iter().zip(&self.all.vectors))
            .map(|(value, vector)| {
                let parts = vector.iter().zip(slope).zip(&self.root);
                if *value > 0.0 {
                    parts.map(|((v, slope), root)| v * slope / root).sum()
                } else {
                    0.0
                }
            })
            .collect();
        let spreads: Vec<f64> = (moves.iter().zip(&self.all.values))
            .map(|(along, value)| along * along / value.abs())
            .collect();
        let whole: f64 = spreads.iter().sum();
        if !(whole > 0.0) {
            return Err(SiError::runtime(
                "no vibration moves the integrated coordinate",
            ));
        }
        let share = |mode: &Mode| {
            let own = mode.at.iter().flatten();
            let modes = own.clone().count() as f64;
            1.0 - own.map(|&k| spreads[k]).sum::<f64>() / whole / modes
        };
        let shares = self.modes.iter().map(share).collect();
        Ok(Beside {
            moves,
            whole,
            shares,
        })
    }

    /// Size 1 alone: what the potential of the modes and the rotations along them do
    /// to a rate without tunnelling.
    pub fn at_saddle(&self, beta: f64) -> Result<f64, SiError> {
        let part = |mode: &Mode| mode.shift(beta).abs() * mode.classical(beta);
        finite(self.modes.iter().map(part).sum())
    }

    /// Change of the uniform rate when a mode does not follow the path, which `taken`
    /// away from the `quartic` part of the barrier.
    fn of_path(&self, quartic: f64, taken: f64, beta: f64) -> Result<f64, SiError> {
        let ratio = (beta / self.beta_c).min(NEXT_TO_CROSSOVER);
        let inverse = |quartic: f64| quartic / self.quartic_scale();
        if inverse(taken) <= UNCOUPLED {
            return Ok(0.0);
        }
        if inverse(quartic) <= UNCOUPLED {
            return Err(SiError::runtime(
                "a soft mode that follows the path takes the whole quartic part of the barrier away",
            ));
        }
        let change = self.at_top(ratio, quartic)? - self.at_top(ratio, quartic + taken)?;
        Ok(change.abs())
    }

    /// `A` times the quartic part of the barrier.
    fn quartic_scale(&self) -> f64 {
        4.0 * self.beta_c * self.omega.powi(4)
    }

    /// `ln κ` of the quartic barrier along the path at and above the crossover.
    fn at_top(&self, ratio: f64, quartic: f64) -> Result<f64, SiError> {
        let a = self.quartic_scale() / quartic;
        let phi = (1.0 - ratio) * (a / ratio).sqrt();
        let pair = PI * ratio / (PI * ratio).sin() * PI.sqrt() * phi;
        Ok(pair.ln() + ln_erfcx(phi)?)
    }
}

/// Third derivatives along a direction twice and every mode once, and the fourth one
/// along it.
type Derivatives = (Vec<f64>, f64);

/// [`Derivatives`] from what the sum of the gradients on both sides and, last, the
/// curvature change over the square of the step.
fn split(mut changes: Vec<f64>) -> Derivatives {
    let fourth = 6.0 * changes.pop().unwrap_or(f64::NAN);
    (changes, fourth)
}

/// Third and fourth derivative of the potential along the single mode `k` with every
/// stiffer mode relaxed, from the longer steps and from the short one.
///
/// A softer mode stays where it is. Its own integral has this one relaxed, so what they
/// do to each other is there already. Relaxed here as well, a bend of 216 cm-1 gave the
/// stretch at 1608 cm-1 a potential that fell at once.
///
/// The path stays too. The rate has what it and the mode do to each other, and it does
/// not follow a mode that is nearly as fast. In D + CH4 a stretch at 1377 cm-1 beside a
/// barrier of 1487 cm-1 gave -0.4 in `ln κ` with the path relaxed and 0.1 without, and
/// the first order of all modes together is 0.06.
///
/// A turn takes the atoms along an arc, and the straight mode stretches the bonds. The
/// fourth derivative along it is then that of the bonds, and what the other modes take
/// off it leaves a small rest of two large numbers. For a rotation by a barrier of a
/// tenth of `kT` that rest was wrong by orders of magnitude. So these modes are
/// relaxed at each step here, by Newton steps with the curvatures of the saddle.
///
/// The derivatives are along the arc. The other modes move by `w q²` at a place `q` of
/// the straight one, so the arc is `q (1 + 2w²q²/3)` long, and the fourth derivative
/// along it is smaller by `16 w² λ`. A cosine gets its own fourth order that way.
fn valley<P: Pes>(
    pes: &mut P,
    saddle: &[f64],
    root: &[f64],
    modes: &Paired,
    k: usize,
    noisy: bool,
) -> Result<[[f64; 2]; 2], SiError> {
    let curvature = modes.values[k];
    let stiffer: Vec<usize> = (0..modes.values.len())
        .filter(|&mode| modes.values[mode] > curvature)
        .collect();
    // The force along the mode, and the square of how far the other ones moved.
    let mut force = |step: f64| -> Result<[f64; 2], SiError> {
        let mut moved = saddle.to_vec();
        let shift = |moved: &mut [f64], mode: usize, by: f64| {
            for ((x, v), root) in moved.iter_mut().zip(&modes.vectors[mode]).zip(root) {
                *x += by * v / root;
            }
        };
        shift(&mut moved, k, step);
        let mut last = f64::INFINITY;
        let mut aside = vec![0.0; modes.values.len()];
        for _ in 0..RELAXATIONS {
            let (_, slope) = pes.settled(&moved)?;
            let along = |mode: usize| -> f64 {
                let terms = modes.vectors[mode].iter().zip(&slope).zip(root);
                terms.map(|((v, g), root)| v * g / root).sum()
            };
            let own = along(k);
            if (own - last).abs() <= RELAXED * curvature * step.abs() {
                return Ok([own, aside.iter().map(|by| by * by).sum()]);
            }
            last = own;
            for &mode in &stiffer {
                let by = -along(mode) / modes.values[mode];
                shift(&mut moved, mode, by);
                aside[mode] += by;
            }
        }
        Err(SiError::runtime(
            "the modes across a soft mode do not relax",
        ))
    };
    let mut both = |action: f64| -> Result<(f64, Vec<f64>), SiError> {
        let step = (action / (PI * curvature.sqrt())).sqrt();
        let ([plus, there], [minus, here]) = (force(step)?, force(-step)?);
        let square = step * step;
        let aside = 0.5 * (there + here) / square;
        Ok((
            square,
            vec![plus + minus, (plus - minus) / (2.0 * step), aside],
        ))
    };
    let of = |third: f64, bent: f64, aside: f64| [third, 6.0 * bent - 16.0 * aside * curvature];
    let short = |square: f64, sums: &[f64]| {
        let bent = sums[1] - curvature;
        of(sums[0] / square, bent / square, sums[2] / square)
    };
    if !noisy {
        let (square, sums) = both(STEP)?;
        return Ok([short(square, &sums); 2]);
    }
    let mut levels = Vec::with_capacity(LADDER.len());
    for (level, action) in LADDER.into_iter().enumerate() {
        match both(action) {
            Ok(found) => levels.push(found),
            Err(error) if level < FEWEST => return Err(error),
            Err(_) => break,
        }
    }
    let long = settled(&levels);
    let (square, sums) = &levels[SHORT];
    Ok([of(long[0], long[1], long[2]), short(*square, sums)])
}

/// How each entry of `levels` grows with the square of the step, which comes first.
///
/// The change from one step to the next has no error of the saddle point and of its
/// curvature. The one after it, which is four times as long in the square of the step,
/// takes the next order out. The noise falls by four from step to step, and the higher
/// orders grow by sixteen. So it is right where it changes least.
fn settled(levels: &[(f64, Vec<f64>)]) -> Vec<f64> {
    let entries = levels.first().map_or(0, |(_, first)| first.len());
    (0..entries)
        .map(|i| {
            let changes: Vec<f64> = (levels.windows(2))
                .map(|pair| (pair[1].1[i] - pair[0].1[i]) / (pair[1].0 - pair[0].0))
                .collect();
            let estimates: Vec<f64> = (changes.windows(2))
                .map(|pair| (4.0 * pair[0] - pair[1]) / 3.0)
                .collect();
            (estimates.windows(2))
                .min_by(|a, b| (a[1] - a[0]).abs().total_cmp(&(b[1] - b[0]).abs()))
                .map_or(f64::NAN, |pair| pair[0])
        })
        .collect()
}

fn finite(sum: f64) -> Result<f64, SiError> {
    if sum.is_finite() {
        Ok(sum)
    } else {
        Err(SiError::runtime(
            "the integral over the potential of a soft mode is not finite",
        ))
    }
}

/// Curvatures along and across a direction at a point of a potential of fourth order,
/// over `kT` and in thermal widths, and the fourth derivatives along, mixed and across.
struct Local {
    curvature: [f64; 2],
    fourth: [f64; 3],
}

/// Mean square of the fluctuations about the centroid of a ring in a parabola of
/// `curvature`, and `ln (sinh x / x)` with `x²` = `curvature` times `quarter`.
fn fluctuations(curvature: f64, quarter: f64) -> [f64; 2] {
    let square = curvature * quarter;
    if square.abs() < 1e-4 {
        return [quarter / 3.0 * (1.0 - square / 15.0), square / 6.0];
    }
    let x = square.abs().sqrt();
    if square > 0.0 {
        let log = x + (-(-2.0 * x).exp_m1() / (2.0 * x)).ln();
        [(x / x.tanh() - 1.0) / curvature, log]
    } else {
        [(x / x.tan() - 1.0) / curvature, (x.sin() / x).ln()]
    }
}

impl Local {
    /// What the fluctuations add to the potential of a centroid over `kT`, in the best
    /// parabola for each direction. `quarter` is `(βω)²/4` of a mode of curvature one.
    fn smeared(&self, quarter: f64, directions: usize) -> f64 {
        let lowest = -(LAST_TURN * PI).powi(2) / quarter;
        let [along, mixed, across] = self.fourth;
        let fourth = [[along, mixed], [mixed, across]];
        let best = |spread: [f64; 2]| {
            [0, 1].map(|i| {
                let more = 0.5 * (fourth[i][0] * spread[0] + fourth[i][1] * spread[1]);
                (self.curvature[i] + more).max(lowest)
            })
        };
        let of = |curvature: [f64; 2]| {
            let mut spread = curvature.map(|curvature| fluctuations(curvature, quarter)[0]);
            spread[directions..].fill(0.0);
            spread
        };
        let mut spread = of(self.curvature.map(|curvature| curvature.max(lowest)));
        for _ in 0..ROUNDS {
            let next = of(best(spread));
            spread = [0, 1].map(|i| 0.5 * (spread[i] + next[i]));
        }
        let parabola = best(spread);
        let quartic: f64 = (0..2)
            .map(|i| spread[i] * (fourth[i][0] * spread[0] + fourth[i][1] * spread[1]))
            .sum();
        (0..directions)
            .map(|i| {
                0.5 * (self.curvature[i] - parabola[i]) * spread[i]
                    + fluctuations(parabola[i], quarter)[1]
            })
            .sum::<f64>()
            + quartic / 8.0
    }
}

impl Mode {
    /// Share of a size that is not zero-point motion, `x / sinh x`.
    fn classical(&self, beta: f64) -> f64 {
        let x = 0.5 * beta * self.curvature.sqrt();
        x / x.sinh()
    }

    /// `ln` of the integral over the mode over that of its parabola.
    fn shift(&self, beta: f64) -> f64 {
        self.over(beta, |_, _, _| 0.0)
    }

    /// The same with the zero-point motion: the integral over the centroid of a ring
    /// in the potential that its fluctuations smear.
    fn quantum_shift(&self, beta: f64) -> f64 {
        let quarter = 0.25 * beta * beta * self.curvature;
        let directions = if self.plane.is_some() { 2 } else { 1 };
        let harmonic = directions as f64 * fluctuations(1.0, quarter)[1];
        // `cos 3φ` and `cos 4φ` with their powers of the radius have no Laplacian.
        self.over(beta, |x, [third, fourth], ripple| {
            let at = Local {
                curvature: [
                    1.0 + x * (6.0 * third + 12.0 * x * (fourth + ripple)),
                    1.0 - x * (6.0 * third - x * (4.0 * fourth - 12.0 * ripple)),
                ],
                fourth: [
                    24.0 * (fourth + ripple),
                    8.0 * fourth - 24.0 * ripple,
                    24.0 * (fourth + ripple),
                ],
            };
            at.smeared(quarter, directions) - harmonic
        })
    }

    /// `shift` with what `more` adds to the potential over `kT` at a place in thermal
    /// widths, from the third and fourth order there and the part of the latter that
    /// goes with `cos 4φ`.
    fn over(&self, beta: f64, more: impl Fn(f64, [f64; 2], f64) -> f64) -> f64 {
        let width = (beta * self.curvature).sqrt();
        if let Some(plane) = &self.plane {
            let sum: f64 = (0..DIRECTIONS)
                .map(|i| {
                    let angle = 2.0 * PI * i as f64 / DIRECTIONS as f64;
                    let volume = self.volume.toward(&plane.volume, plane.start + angle);
                    let cubic = self.cubic * (3.0 * angle).cos();
                    let ripple = plane.ripple * (4.0 * angle).cos();
                    self.side(beta, [cubic, self.quartic, ripple], &more, |x| {
                        x * volume.at(x / width).max(0.0)
                    })
                })
                .sum();
            return (sum / DIRECTIONS as f64).ln();
        }
        let both: f64 = [1.0, -1.0]
            .iter()
            .map(|sign| {
                self.side(beta, [sign * self.cubic, self.quartic, 0.0], &more, |x| {
                    self.volume.at(sign * x / width).max(0.0)
                })
            })
            .sum();
        (both / (2.0 * PI).sqrt()).ln()
    }

    /// `∫ weight e^{-βV}` over one side of the mode, in thermal widths. It ends
    /// [`TOP`] above the saddle, or at the top of a potential that then falls for
    /// good: the molecule leaves the saddle there.
    fn side(
        &self,
        beta: f64,
        [cubic, quartic, ripple]: [f64; 3],
        more: impl Fn(f64, [f64; 2], f64) -> f64,
        weight: impl Fn(f64) -> f64,
    ) -> f64 {
        let thermal = beta * self.curvature;
        let third = beta * cubic / thermal.powf(1.5) / 6.0;
        let scale = beta / (thermal * thermal) / 24.0;
        let fourth = beta * (quartic + ripple) / (thermal * thermal) / 24.0;
        let energy = |x: f64| {
            let own = x * x * (0.5 + x * (third + x * fourth));
            own + more(x, [third, scale * quartic], scale * ripple)
        };
        // Narrow steps at the start, where a stiff quartic part ends the mode.
        let at = |i: usize| WIDEST * (i as f64 / POINTS as f64).powi(2);
        let levels: Vec<f64> = (0..=POINTS).map(|i| energy(at(i))).collect();
        let end = (levels.iter().position(|&level| level > levels[0] + TOP)).unwrap_or_else(|| {
            let highest = |a: &usize, b: &usize| levels[*a].total_cmp(&levels[*b]);
            (0..=POINTS).max_by(highest).unwrap_or(POINTS)
        });
        let value = |i: usize| weight(at(i)) * (-levels[i]).exp();
        (0..end)
            .map(|i| 0.5 * (value(i) + value(i + 1)) * (at(i + 1) - at(i)))
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cbe::saddle_modes;
    use crate::pes::PesDeriv;
    use crate::soft_mode::erfcx;
    use crate::spectral::projection_basis;

    /// `-ω²x²/2 + q x⁴/24 + λy²/2 + c y⁴/24 + k x² y/2`.
    #[derive(Clone, Copy)]
    struct Plane {
        omega: f64,
        q: f64,
        lambda: f64,
        c: f64,
        k: f64,
        /// Error of the forces.
        noise: f64,
        /// Whether the second product of a noisy surface fails.
        fails: bool,
        gradients: usize,
    }

    impl Pes for Plane {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, deriv: u8) -> PesDeriv {
            let (x, y) = (xs[0], xs[1]);
            let barrier = self.omega * self.omega;
            self.gradients += usize::from(deriv == 1);
            let noise = |i: f64| self.noise * (1e3 * (x + 1.7 * y) + i).sin();
            PesDeriv {
                energy: vec![
                    -0.5 * barrier * x * x
                        + self.q * x.powi(4) / 24.0
                        + 0.5 * self.lambda * y * y
                        + self.c * y.powi(4) / 24.0
                        + 0.5 * self.k * x * x * y,
                ],
                gradient: Some(vec![
                    -barrier * x + self.q * x.powi(3) / 6.0 + self.k * x * y + noise(1.0),
                    self.lambda * y + self.c * y.powi(3) / 6.0 + 0.5 * self.k * x * x + noise(2.0),
                ]),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let along = -self.omega * self.omega + 0.5 * self.q * x[0] * x[0] + self.k * x[1];
            let across = self.lambda + 0.5 * self.c * x[1] * x[1];
            let mixed = self.k * x[0];
            Ok(vec![
                along * v[0] + mixed * v[1],
                mixed * v[0] + across * v[1],
            ])
        }

        fn independent_product(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<Option<Vec<f64>>, SiError> {
            if self.fails {
                return Err(SiError::runtime("no answer"));
            }
            (self.noise != 0.0).then(|| self.product(x, v)).transpose()
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    const PLANE: Plane = Plane {
        omega: 7e-3,
        q: 2e-6,
        lambda: 2e-6,
        c: 0.0,
        k: 0.0,
        noise: 0.0,
        fails: false,
        gradients: 0,
    };

    fn modes(pes: &mut Plane) -> LooseModes {
        let system = ColdSystem {
            masses: &[1.0, 1.0],
            x_ts: &[0.0, 0.0],
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let motion = ExternalMotion::None;
        let modes = saddle_modes(pes, system.x_ts, system.masses, motion).expect("modes");
        LooseModes::new(pes, &system, &modes).expect("derivatives")
    }

    /// The noise is what 1e-3 eV/Å are for a hydrogen atom. Over one short step it is
    /// a fourth derivative several times that of the mode.
    #[test]
    fn noise_of_the_forces_is_no_anharmonic_mode() {
        for (c, k) in [(3e-9, 0.0), (3e-9, 1e-6), (0.0, 0.0)] {
            let model = Plane { c, k, ..PLANE };
            let still = modes(&mut Plane { ..model });
            let beta = 0.8 * still.beta_c;
            let exact = still.size(beta).expect("a size");
            for noise in [1e-12, 5e-8, 5e-7] {
                let own = modes(&mut Plane { noise, ..model });
                let size = own.size(beta).expect("a size");
                assert!(
                    (size - exact).abs() < 0.02 + 0.2 * exact,
                    "{c} {k} {noise}: {size} {exact}"
                );
                assert!((own.quartic / still.quartic - 1.0).abs() < 0.2, "{noise}");
            }
        }
    }

    /// With noise the short step gives half of this mode, or half as much again. The bar
    /// takes the larger size, and needs both.
    #[test]
    fn the_larger_size_of_noisy_derivatives_counts() {
        let model = Plane { c: 3e-9, ..PLANE };
        let still = modes(&mut Plane { ..model });
        assert!(still.short.is_none());
        let beta = 0.8 * still.beta_c;
        let size = |own: &LooseModes| own.size(beta);
        let exact = still.larger(&size).expect("a size");
        assert_eq!(exact, still.size(beta).expect("a size"));
        let mut less = 0;
        for noise in [1e-7, 3e-7, 5e-7, -1e-7, -3e-7, -5e-7] {
            let own = modes(&mut Plane { noise, ..model });
            let short = own.short.as_deref().expect("a short step");
            let (long, short) = (own.size(beta).unwrap(), short.size(beta).unwrap());
            let larger = own.larger(&size).expect("a size");
            assert_eq!(larger, long.max(short));
            assert!(larger > 0.75 * exact, "{noise}: {larger} {exact}");
            less += usize::from(short < 0.75 * exact);
        }
        assert!(less > 0);

        let mut lost = modes(&mut Plane {
            noise: 1e-7,
            ..model
        });
        lost.short.as_mut().expect("a short step").modes[0].quartic = f64::NAN;
        assert!(lost.larger(&size).is_err());
        assert!(lost.size(beta).is_ok());
    }

    #[test]
    fn a_failed_second_product_keeps_the_size() {
        let model = Plane {
            c: 3e-9,
            noise: 3e-7,
            ..PLANE
        };
        let known = modes(&mut Plane { ..model });
        let failed = modes(&mut Plane {
            fails: true,
            ..model
        });
        assert!(failed.short.is_some());
        let beta = 0.8 * known.beta_c;
        let size = |own: &LooseModes| own.larger(&|own| own.size(beta)).expect("a size");
        assert_eq!(size(&failed), size(&known));
    }

    /// An integral along `y` holds everything of the mode there, and one along `x`
    /// nothing of it. In between it is the part of the thermal motion.
    #[test]
    fn an_integral_over_a_coordinate_takes_its_mode_out() {
        let own = modes(&mut Plane { c: 3e-9, ..PLANE });
        let beta = 0.8 * own.beta_c;
        let size = own.size(beta).expect("a size");
        assert!(size > 1e-3);
        let beside = |slope: [f64; 2]| own.size_beside(beta, &slope, None);
        assert!(beside([0.3, 1.0]).expect("a size") < 1e-9 * size);
        assert!(beside([1.0, 0.0]).is_err());

        // The other mode moves the coordinate as much and is four times as soft.
        let mut two = own.clone();
        two.all.values = vec![0.25 * own.modes[0].curvature, own.modes[0].curvature];
        let left = two.size_beside(beta, &[1.0, 1.0], None).expect("a size");
        let whole = own.modes[0].quantum_shift(beta).abs();
        assert!((left - 0.8 * whole).abs() < 1e-9 * whole, "{left} {whole}");
        let [shift, size] = two.shift_beside(beta, &[1.0, 1.0]).expect("a shift");
        assert_eq!((shift, size), (-left, left));
        assert!(own.shift_beside(beta, &[1.0, 0.0]).is_err());
        let held = own.shift_beside(beta, &[0.0, 1.0]).expect("a shift");
        assert!(held[1] < 1e-9 * size);
    }

    /// A steeper mode takes from the rate and a flatter one adds to it. Shifts of
    /// opposite sign cancel in the rate and not in the bar. The same holds for the two
    /// sets of derivatives of a noisy surface, of which the larger one counts.
    #[test]
    fn the_shift_has_the_sign_of_the_potential() {
        let own = modes(&mut Plane { c: 3e-9, ..PLANE });
        let beta = 0.8 * own.beta_c;
        let with = |parts: &[f64]| {
            let mut set = own.clone();
            set.all.values = vec![-PLANE.omega.powi(2), PLANE.lambda];
            set.all.values.resize(2 + parts.len(), PLANE.lambda);
            set.all.vectors = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
            set.all.vectors.resize(2 + parts.len(), vec![0.0, 0.0]);
            set.pull = vec![0.0; 2 + parts.len()];
            set.modes = (parts.iter().enumerate())
                .map(|(i, part)| Mode {
                    at: [Some(2 + i), None],
                    quartic: part * own.modes[0].quartic,
                    ..own.modes[0].clone()
                })
                .collect();
            set
        };
        let of = |set: &LooseModes| set.shift_beside(beta, &[0.0, 1.0]).expect("a shift");
        let ([steep, _], [flat, _]) = (of(&with(&[1.0])), of(&with(&[-0.02])));
        assert!(steep < -1e-3 && flat > 0.0, "{steep} {flat}");
        let close = |found: [f64; 2], expected: [f64; 2]| {
            for (found, expected) in found.iter().zip(expected) {
                assert!((found - expected).abs() < 1e-12, "{found} {expected}");
            }
        };
        close(of(&with(&[1.0, -0.02])), [steep + flat, flat - steep]);

        for (long, short, expected) in [
            (1.0, 0.5, [steep, -steep]),
            (0.5, 1.0, [steep, -steep]),
            (1.0, -0.02, [steep, flat - steep]),
        ] {
            let mut noisy = with(&[long]);
            noisy.short = Some(Box::new(with(&[short])));
            close(of(&noisy), expected);
        }
    }

    /// The integral holds the mean of its coordinate. What a mode takes off the quartic
    /// part of the barrier by a shift of that mean stays there, for a stiff mode too.
    #[test]
    fn a_held_mode_leaves_the_quartic_part_of_the_barrier() {
        let barrier = PLANE.omega * PLANE.omega;
        let whole = 2.0 / PLANE.lambda + 1.0 / (PLANE.lambda + 4.0 * barrier);
        let pull = (1.2 * PLANE.q / whole).sqrt();
        let mut own = modes(&mut Plane {
            k: pull,
            c: 3e-9,
            ..PLANE
        });
        let beta = 0.8 * own.beta_c;
        assert!(own.quartic < 0.0 && own.size(beta).is_err());
        let alone = own.size_beside(beta, &[0.0, 1.0], None);
        assert_eq!(alone.expect("a size"), 0.0);

        // A second mode that follows the path as well has its part of the barrier that is
        // left, and one that takes the rest of it away still has no size.
        let held = own.modes[0].at[0].expect("a place");
        let mut second = own.modes[0].clone();
        second.at = [Some(own.all.values.len()), None];
        second.taken = 0.1 * PLANE.q;
        own.all.values.push(second.curvature);
        own.all.vectors.push(vec![0.0, 0.0]);
        own.pull.push((second.taken / whole).sqrt());
        own.quartic -= second.taken;
        own.modes.push(second);
        let part = |own: &LooseModes, back: f64| {
            let mode = own.modes.last().expect("a mode");
            let of_path = own.of_path(own.quartic + back, mode.taken, beta);
            mode.quantum_shift(beta).abs() + of_path.expect("a part") * mode.classical(beta)
        };
        let close = |own: &LooseModes, slope: [f64; 2], back: f64| {
            let (size, part) = (own.size_beside(beta, &slope, None), part(own, back));
            let size = size.expect("a size");
            assert!((size - part).abs() < 1e-5 * part, "{size} {part}");
        };
        close(&own, [0.0, 1.0], 2.0 * pull * pull / PLANE.lambda);

        // The same with a held mode that is stiffer than the barrier.
        let mut stiff = own.clone();
        stiff.modes.remove(0);
        stiff.all.values[held] = 2.0 * barrier;
        stiff.quartic = 0.2 * PLANE.q;
        close(&stiff, [0.0, 1.0], pull * pull / barrier);

        // Two such modes of one frequency have no directions of their own. Where they
        // shift the coordinate against each other, nothing is held.
        for angle in [0.0, 0.4, 1.1] {
            let (sin, cos) = f64::sin_cos(angle);
            let mut two = stiff.clone();
            two.all.values[..2].fill(2.0 * barrier);
            two.all.vectors[0] = vec![cos, sin];
            two.all.vectors[1] = vec![-sin, cos];
            two.pull[0] = pull * (0.6 * cos + 0.8 * sin);
            two.pull[1] = pull * (0.8 * cos - 0.6 * sin);
            close(&two, [0.6, 0.8], pull * pull / barrier);
            close(&two, [0.8, -0.6], 0.0);
        }

        // An orbit gives the quartic part of its path instead, up to what the mode takes.
        let of_orbit = |own: &LooseModes, ratio: f64, path: f64| {
            let drop = (ratio - 1.0).powi(2) / ratio * own.quartic_scale() / path;
            own.size_beside(ratio * own.beta_c, &[0.0, 1.0], Some(drop))
        };
        let alone = own.size_beside(1.5 * own.beta_c, &[0.0, 1.0], None);
        let beside = of_orbit(&own, 1.5, 5.0 * PLANE.q).expect("a size");
        assert_eq!(beside, alone.expect("a size"));
        own.quartic -= PLANE.q;
        own.modes[1].taken += PLANE.q;
        assert!(own.size_beside(beta, &[0.0, 1.0], None).is_err());
        assert!(of_orbit(&own, 0.8, PLANE.q).is_err());
        for (path, left) in [(0.5, 0.5), (5.0, 1.1)] {
            let (beta, mode) = (1.5 * own.beta_c, &own.modes[1]);
            let part = own
                .of_path(left * PLANE.q, mode.taken, beta)
                .expect("a part");
            let part = mode.quantum_shift(beta).abs() + part * mode.classical(beta);
            let size = of_orbit(&own, 1.5, path * PLANE.q).expect("a size");
            assert!((size - part).abs() < 1e-9 * part, "{size} {part}");
        }
    }

    /// Against the levels of each potential, from the cold to the classical side. The
    /// parabolas are too stiff by up to a thirtieth of the number.
    #[test]
    fn the_zero_point_motion_follows_the_exact_levels() {
        let beta = 1500.0_f64;
        // Frequency, quartic part at the thermal width, cubic part, part that goes with
        // `cos 4φ`, and `ln` of the partition function over the harmonic one.
        for (omega, size, cubic, ripple, pair, exact) in [
            (3e-4, 0.3, 0.0, 0.0, false, -0.2266),
            (1e-3, 0.3, 0.7, 0.0, false, -0.1488),
            (3e-3, 0.02, 0.7, 0.0, false, 0.0774),
            (3e-3, 2.0, 0.0, 0.0, false, -3.3964),
            (3e-4, 2.0, 0.0, 0.0, true, -1.2170),
            (1e-3, 0.3, 0.5, 0.0, true, -0.7139),
            (3e-3, 0.3, 0.0, 0.5, true, -2.8601),
        ] {
            let curvature: f64 = omega * omega;
            let quartic = 24.0 * size * curvature * curvature * beta * 0.6;
            let mode = Mode {
                at: [None; 2],
                curvature,
                cubic: cubic * (3.0 * curvature * quartic).sqrt(),
                quartic,
                taken: 0.0,
                plane: pair.then(|| super::Plane {
                    ripple: ripple * quartic,
                    start: 0.0,
                    volume: Volume(Vec::new()),
                }),
                volume: Volume(Vec::new()),
            };
            let found = mode.quantum_shift(beta);
            assert!(
                (found - exact).abs() < 0.035 * exact.abs() + 3e-4,
                "{found} {exact}"
            );
        }
    }

    /// `x / sinh x` of the mode at `ratio` times the crossover `β`.
    fn share(ratio: f64) -> f64 {
        let x = PI * ratio * PLANE.lambda.sqrt() / PLANE.omega;
        x / x.sinh()
    }

    #[test]
    fn a_harmonic_mode_adds_nothing() {
        let mut pes = PLANE;
        let own = modes(&mut pes);
        for ratio in [0.1, 0.9, 1.0, 1.3] {
            // The integral ends at `TOP` and has finite steps.
            assert!(own.size(ratio * own.beta_c).unwrap() < 2e-6);
        }
        assert_eq!(pes.gradients, 8);
        let mut stiff = Plane {
            lambda: 1e-4,
            c: 1e-6,
            ..PLANE
        };
        let own = modes(&mut stiff);
        assert_eq!(own.size(own.beta_c).unwrap(), 0.0);
        assert_eq!(stiff.gradients, 0);
    }

    /// A bond of length `BOND` about an axis, `K (r - BOND)²/2 + H (1 - cos φ)/2`, and a
    /// barrier.
    struct Turn {
        gradients: usize,
    }
    const BOND: f64 = 100.0;
    const HEIGHT: f64 = 2e-4;
    const STIFF: f64 = 3e-4;

    impl Turn {
        fn slope(&mut self, x: &[f64]) -> Vec<f64> {
            let r = x[0].hypot(x[1]);
            let (radial, angular) = (STIFF * (r - BOND), 0.5 * HEIGHT * x[1] / r);
            vec![
                radial * x[0] / r - angular * x[1] / (r * r),
                radial * x[1] / r + angular * x[0] / (r * r),
                -PLANE.omega.powi(2) * x[2] + PLANE.q * x[2].powi(3) / 6.0,
            ]
        }
    }

    impl Pes for Turn {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, deriv: u8) -> PesDeriv {
            self.gradients += usize::from(deriv == 1);
            let r = xs[0].hypot(xs[1]);
            PesDeriv {
                energy: vec![
                    0.5 * STIFF * (r - BOND).powi(2) + 0.5 * HEIGHT * (1.0 - xs[0] / r)
                        - 0.5 * (PLANE.omega * xs[2]).powi(2)
                        + PLANE.q * xs[2].powi(4) / 24.0,
                ],
                gradient: Some(self.slope(xs)),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let mut at = |step: f64| {
                let moved: Vec<f64> = x.iter().zip(v).map(|(x, v)| x + step * v).collect();
                self.slope(&moved)
            };
            let (plus, minus) = (at(1e-3), at(-1e-3));
            Ok((plus.iter().zip(&minus))
                .map(|(a, b)| (a - b) / 2e-3)
                .collect())
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// The straight mode stretches the bond, and what that does to its fourth order is a
    /// thousand times the cosine. Along the arc the cosine is left.
    #[test]
    fn a_turn_has_the_potential_along_its_arc() {
        let mut pes = Turn { gradients: 0 };
        let system = ColdSystem {
            masses: &[1.0; 3],
            x_ts: &[BOND, 0.0, 0.0],
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let motion = ExternalMotion::None;
        let modes = saddle_modes(&mut pes, system.x_ts, system.masses, motion).expect("modes");
        pes.gradients = 0;
        let own = LooseModes::new(&mut pes, &system, &modes).expect("derivatives");
        assert!(pes.gradients <= 4 + 2 * RELAXATIONS, "{}", pes.gradients);
        let [mode] = &own.modes[..] else {
            panic!("{:?}", own.modes)
        };
        let expected = -0.5 * HEIGHT / BOND.powi(4);
        assert!(
            (mode.quartic / expected - 1.0).abs() < 0.1,
            "{mode:?} {expected}"
        );
        assert!(mode.cubic.abs() * BOND < 1e-3 * mode.curvature, "{mode:?}");
        // A turn that is all but free has the whole circle in place of the parabola.
        let beta = 0.5 / HEIGHT;
        let circle: f64 = (0..3600)
            .map(|i| (-0.5 * beta * HEIGHT * (1.0 - (PI * f64::from(i) / 1800.0).cos())).exp())
            .sum();
        let exact = circle * PI / 1800.0 * (0.5 * beta * HEIGHT / (2.0 * PI)).sqrt();
        let [shift, size] = own.shift_alone(beta, true).expect("a shift");
        assert!((shift - exact.ln()).abs() < 0.3, "{shift} {}", exact.ln());
        assert_eq!(size, shift.abs());
    }

    /// `(-Ω²x² + λ y² + μ z² + a y z² + b x z²)/2 + q x⁴/24` with `λ < μ < Ω²`.
    struct Beside;
    const SOFT: f64 = 1e-6;
    const STIFFER: f64 = 2e-5;
    const TOGETHER: f64 = 3e-8;
    const WITH_PATH: f64 = 2e-7;

    impl Beside {
        fn slope(x: &[f64]) -> Vec<f64> {
            let half = 0.5 * x[2] * x[2];
            vec![
                -PLANE.omega.powi(2) * x[0] + PLANE.q * x[0].powi(3) / 6.0 + WITH_PATH * half,
                SOFT * x[1] + TOGETHER * half,
                (STIFFER + TOGETHER * x[1] + WITH_PATH * x[0]) * x[2],
            ]
        }
    }

    impl Pes for Beside {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            let own = SOFT * xs[1] * xs[1] - (PLANE.omega * xs[0]).powi(2);
            let across = STIFFER + TOGETHER * xs[1] + WITH_PATH * xs[0];
            PesDeriv {
                energy: vec![0.5 * (own + across * xs[2] * xs[2]) + PLANE.q * xs[0].powi(4) / 24.0],
                gradient: Some(Self::slope(xs)),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let at = |step: f64| -> Vec<f64> {
                Self::slope(
                    &x.iter()
                        .zip(v)
                        .map(|(x, v)| x + step * v)
                        .collect::<Vec<_>>(),
                )
            };
            Ok((at(1e-3).iter().zip(&at(-1e-3)))
                .map(|(a, b)| (a - b) / 2e-3)
                .collect())
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// A mode relaxes the stiffer ones. The softer one has the coupling in its own
    /// integral, and the rate has that to the path.
    #[test]
    fn a_softer_mode_and_the_path_stay_where_they_are() {
        let system = ColdSystem {
            masses: &[1.0; 3],
            x_ts: &[0.0; 3],
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let modes = saddle_modes(
            &mut Beside,
            system.x_ts,
            system.masses,
            ExternalMotion::None,
        )
        .expect("modes");
        let own = LooseModes::new(&mut Beside, &system, &modes).expect("derivatives");
        let [soft, stiff] = &own.modes[..] else {
            panic!("{:?}", own.modes)
        };
        assert!(soft.curvature < stiff.curvature);
        let relaxed = 3.0 * TOGETHER.powi(2) / SOFT;
        assert!(stiff.quartic.abs() < 1e-3 * relaxed, "{stiff:?} {relaxed}");
    }

    /// The two ends of hydrogen peroxide against each other, and a stretch and a bend.
    #[test]
    fn a_turn_of_two_groups_is_told_from_other_vibrations() {
        let root: Vec<f64> = [1.0, 16.0, 16.0, 1.0]
            .iter()
            .flat_map(|mass: &f64| [mass.sqrt(); 3])
            .collect();
        let bent = [1.8, 0.0, -0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 2.7, 0.7, 1.7, 3.1];
        let part = |x: &[f64], moves: [f64; 12]| {
            let mode: Vec<f64> = moves.iter().zip(&root).map(|(v, root)| v * root).collect();
            turning_part(x, &root, &mode)
        };
        let twist = [
            0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.92, -0.38, 0.0,
        ];
        assert!(part(&bent, twist) > 0.95, "{}", part(&bent, twist));
        let stretch = [0.0, 0.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        assert!(part(&bent, stretch) < TURN, "{}", part(&bent, stretch));
        let bend = [0.2, 0.0, 1.0, 0.0, 0.0, -0.06, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert!(part(&bent, bend) < TURN, "{}", part(&bent, bend));
    }

    #[test]
    fn a_quartic_mode_adds_its_integral() {
        let own = modes(&mut Plane { c: 3e-9, ..PLANE });
        for ratio in [0.3, 1.0, 1.2] {
            let beta = ratio * own.beta_c;
            let step = 1e-3 / (beta * PLANE.lambda).sqrt();
            let integral: f64 = (-9000..9000)
                .map(|i| {
                    let y = (f64::from(i) + 0.5) * step;
                    let energy = 0.5 * PLANE.lambda * y * y + 3e-9 * y.powi(4) / 24.0;
                    (-beta * energy).exp() * step
                })
                .sum();
            let expected = (integral / (2.0 * PI / (beta * PLANE.lambda)).sqrt()).ln();
            let found = own.size(beta).unwrap();
            assert!(
                (found + share(ratio) * expected).abs() < 1e-5,
                "{found} {expected}"
            );
            assert_eq!(own.at_saddle(beta).unwrap(), found);
        }
    }

    /// At the crossover `κ` is `√(πA)`, and `A` falls as the quartic part grows.
    #[test]
    fn a_mode_that_follows_the_path_adds_its_part_of_the_barrier() {
        let k = 9e-7;
        let own = modes(&mut Plane { k, ..PLANE });
        let barrier = PLANE.omega * PLANE.omega;
        let taken = k * k * (2.0 / PLANE.lambda + 1.0 / (PLANE.lambda + 4.0 * barrier));
        assert!((own.quartic - (PLANE.q - taken)).abs() < 1e-6 * PLANE.q);
        let expected = share(1.0) * 0.5 * (PLANE.q / (PLANE.q - taken)).ln();
        let found = own.size(own.beta_c).unwrap();
        assert!((found - expected).abs() < 1e-4, "{found} {expected}");
        let hot = own.size(0.3 * own.beta_c).unwrap();
        assert!(hot < 0.1 * found, "{hot}");
        let whole = modes(&mut Plane { k: 2e-6, ..PLANE });
        assert!(whole.size(whole.beta_c).is_err());
    }

    #[test]
    fn the_bend_of_a_linear_molecule_is_radial() {
        let mode = Mode {
            at: [None; 2],
            curvature: 2e-6,
            cubic: 0.0,
            quartic: 3e-9,
            taken: 0.0,
            plane: Some(super::Plane {
                ripple: 0.0,
                start: 0.0,
                volume: Volume(Vec::new()),
            }),
            volume: Volume(Vec::new()),
        };
        let beta = 900.0;
        let g = beta * mode.quartic / (24.0 * (beta * mode.curvature).powi(2));
        let expected = 0.5 * (PI / (4.0 * g)).sqrt() * erfcx(0.25 / g.sqrt());
        assert!((mode.shift(beta) - expected.ln()).abs() < 1e-4);
        let own = LooseModes {
            beta_c: beta,
            omega: 2.0 * PI / beta,
            quartic: 1e-6,
            modes: vec![mode],
            ..modes(&mut Plane { ..PLANE })
        };
        assert!(own.size(beta).unwrap() > 0.1);
    }

    #[test]
    fn a_potential_that_falls_ends_at_its_top() {
        let mode = Mode {
            at: [None; 2],
            curvature: 1e-6,
            cubic: 0.0,
            quartic: -4e-10,
            taken: 0.0,
            plane: None,
            volume: Volume(Vec::new()),
        };
        let shift = mode.shift(1000.0);
        assert!(shift.is_finite() && shift.abs() < 1.0, "{shift}");
    }

    /// The volume of the rotations is the root of the determinant of the inertia
    /// to first order.
    #[test]
    fn the_volume_follows_the_inertia() {
        let masses: Vec<f64> = [29000.0, 1837.0, 22000.0]
            .iter()
            .flat_map(|mass| [*mass; 3])
            .collect();
        let x = [-2.1, 0.6, 0.1, 0.0, -0.2, 0.0, 2.3, 0.5, -0.3];
        let motion = ExternalMotion::Molecule { linear: false };
        let (rigid, _, _) = projection_basis(&x, &masses, motion).unwrap();
        let k = rigid.len() / 9;
        let mut vector = vec![0.1, -0.4, 0.2, 0.7, 0.9, -0.3, 0.2, 0.1, 0.5];
        for c in 0..k {
            let part: f64 = (0..9).map(|i| rigid[i * k + c] * vector[i]).sum();
            for i in 0..9 {
                vector[i] -= part * rigid[i * k + c];
            }
        }
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x,
            e_ts: 0.0,
            molecule: true,
            periodic: false,
        };
        let volume = volumes(&system, motion, &[vector.clone()])
            .unwrap()
            .remove(0);
        assert!((volume.at(0.0) - 1.0).abs() < 1e-14);
        let root = |q: f64| -> f64 {
            let moved: Vec<f64> = (0..9)
                .map(|i| x[i] + q * vector[i] / masses[i].sqrt())
                .collect();
            let inertia = principal_inertia(&moved, &masses).unwrap();
            inertia.moments.iter().product::<f64>().sqrt()
        };
        let step = 0.1;
        let expected = (root(step) - root(-step)) / (2.0 * step * root(0.0));
        let found = (volume.at(step) - volume.at(-step)) / (2.0 * step);
        assert!(
            (found - expected).abs() < 1e-3 * expected.abs(),
            "{found} {expected}"
        );
    }

    /// Springs between every two atoms of a molecule, with a third and a fourth
    /// derivative. The one between the two atoms on the axis pushes them apart.
    struct Springs {
        lengths: Vec<f64>,
        gradients: usize,
    }

    impl Springs {
        fn new(x: &[f64]) -> Self {
            let atoms = x.len() / 3;
            Self {
                lengths: (0..atoms * atoms)
                    .map(|p| length(x, p / atoms, p % atoms))
                    .collect(),
                gradients: 0,
            }
        }

        fn slope(&self, x: &[f64]) -> (f64, Vec<f64>) {
            let atoms = x.len() / 3;
            let (mut energy, mut slope) = (0.0, vec![0.0; x.len()]);
            for a in 0..atoms {
                for b in 0..a {
                    let [k, c, q] = match (b, a) {
                        (0, 1) => [-0.1, 0.02, 0.6],
                        (0, _) => [0.3, -0.6, 1.0],
                        (1, _) => [0.02, 0.03, -0.01],
                        _ => [0.04, -0.05, 0.08],
                    };
                    let r = length(x, a, b);
                    let s = r - self.lengths[a * atoms + b];
                    energy += s * s * (k / 2.0 + s * (c / 6.0 + s * q / 24.0));
                    let pull = s * (k + s * (c / 2.0 + s * q / 6.0)) / r;
                    for i in 0..3 {
                        let part = pull * (x[3 * a + i] - x[3 * b + i]);
                        slope[3 * a + i] += part;
                        slope[3 * b + i] -= part;
                    }
                }
            }
            (energy, slope)
        }
    }

    fn length(x: &[f64], a: usize, b: usize) -> f64 {
        let square = |i: usize| (x[3 * a + i] - x[3 * b + i]).powi(2);
        (0..3).map(square).sum::<f64>().sqrt()
    }

    impl Pes for Springs {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, deriv: u8) -> PesDeriv {
            self.gradients += usize::from(deriv == 1);
            let (energy, slope) = self.slope(xs);
            PesDeriv {
                energy: vec![energy],
                gradient: Some(slope),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let step = 1e-4 / v.iter().map(|v| v * v).sum::<f64>().sqrt();
            let at = |sign: f64| -> Vec<f64> {
                let moved: Vec<f64> = x.iter().zip(v).map(|(x, v)| x + sign * step * v).collect();
                self.slope(&moved).1
            };
            let (plus, minus) = (at(1.0), at(-1.0));
            Ok((plus.iter().zip(&minus))
                .map(|(plus, minus)| (plus - minus) / (2.0 * step))
                .collect())
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// The directions of a degenerate pair follow the axes of the coordinates and
    /// the noise, and the part of the bar does not.
    #[test]
    fn a_molecule_that_is_turned_keeps_its_part_of_the_bar() {
        let motion = ExternalMotion::Molecule { linear: false };
        for positions in 3..=6 {
            let sizes: Vec<[f64; 2]> = [0.0, 0.1, 0.26, 0.4, 0.5]
                .iter()
                .map(|&angle| {
                    let (x, masses) = crate::degenerate_pair::tests::top(positions, angle);
                    let system = ColdSystem {
                        masses: &masses,
                        x_ts: &x,
                        e_ts: 0.0,
                        molecule: true,
                        periodic: false,
                    };
                    let mut pes = Springs::new(&x);
                    let modes = saddle_modes(&mut pes, &x, &masses, motion).expect("modes");
                    pes.gradients = 0;
                    let own = LooseModes::new(&mut pes, &system, &modes).expect("derivatives");
                    let pairs = own.modes.iter().filter(|mode| mode.plane.is_some()).count();
                    assert!(pairs > 0, "{positions} positions");
                    let single = own.modes.len() - pairs;
                    let each = [4, 6, 2, 2][positions - 3];
                    // The second bend about six positions has threefold symmetry.
                    assert!(pes.gradients >= 2 + 2 * single + each * pairs);
                    assert!(own
                        .modes
                        .iter()
                        .any(|mode| mode.shift(own.beta_c).abs() > 1e-3));
                    [0.7, 1.0].map(|ratio| own.size(ratio * own.beta_c).expect("a size"))
                })
                .collect();
            for size in &sizes {
                for (size, first) in size.iter().zip(&sizes[0]) {
                    assert!(
                        (size - first).abs() < 1e-3 * first,
                        "{positions}: {sizes:?}"
                    );
                }
            }
        }
    }

    /// The integral over the plane is the one on a grid of both modes.
    #[test]
    fn a_pair_is_integrated_over_its_plane() {
        for (cubic, ripple) in [(4e-9, 0.0), (0.0, 9e-12)] {
            let mode = Mode {
                at: [None; 2],
                curvature: 2e-6,
                cubic,
                quartic: 3e-11,
                taken: 0.0,
                plane: Some(super::Plane {
                    ripple,
                    start: 0.3,
                    volume: Volume(vec![-0.004, 0.0, 0.0, 0.001]),
                }),
                volume: Volume(vec![0.002, 0.0, 0.0, 0.003]),
            };
            let beta = 900.0;
            let step = 0.05 / (beta * mode.curvature).sqrt();
            let mut sum = 0.0;
            for i in -200..200 {
                for j in -200..200 {
                    let (a, b) = ((f64::from(i) + 0.5) * step, (f64::from(j) + 0.5) * step);
                    let (r, angle) = (a.hypot(b), b.atan2(a) - 0.3);
                    let energy = 0.5 * mode.curvature * r * r
                        + cubic * r.powi(3) * (3.0 * angle).cos() / 6.0
                        + (mode.quartic + ripple * (4.0 * angle).cos()) * r.powi(4) / 24.0;
                    let volume = (1.0 + 0.002 * a - 0.004 * b) * (1.0 + 0.003 * a + 0.001 * b);
                    if energy * beta < TOP {
                        sum += volume.max(0.0) * (-beta * energy).exp() * step * step;
                    }
                }
            }
            let expected = (sum * beta * mode.curvature / (2.0 * PI)).ln();
            let found = mode.shift(beta);
            assert!((found - expected).abs() < 1e-3, "{found} {expected}");
        }
    }
}
