//! Rate over the coupled channels of a soft bend, which holds the resonances
//! that no orbit has.
//!
//! The model is one path coordinate and one degenerate bend. The potential is
//! the one on the steepest-descent path with half the frequency of every other
//! mode, and the bend is quadratic plus quartic at each point. The lowest `n`
//! bend states of each angular momentum are the channels. They are coupled by
//! their overlaps from one grid point to the next, which conserves the flux for
//! every `n`.
//!
//! The curvature of the path is left out, so the rate is not better than the one
//! of the orbit. It shows how much of the rate one resonance carries.

use crate::bend::{dot, is_pair};
use crate::bend_parts::rigid_motions;
use crate::bend_states::{left_out_beside, states_left_out, Slice, HALF};
use crate::cbe;
use crate::cold::{system_motion, ColdSystem};
use crate::error::SiError;
use crate::linalg::eigh;
use crate::matched_molecule::ClampedSpline;
use crate::pes::Pes;
use crate::spectral::{self, ExternalMotion};
use rayon::prelude::*;
use rustfft::num_complex::Complex;
use serde::Serialize;
use std::f64::consts::PI;

/// Hartree per cm⁻¹.
const WAVENUMBER: f64 = 1.0 / 219_474.631_363_2;

/// Length of a step along the path, in `bohr √mₑ`.
const STATION: f64 = 8.0;
const FIRST_STATION: f64 = 2.0;
const MOST_STATIONS: usize = 160;
/// The path has the direction of steepest descent this far ahead, where the stiff
/// modes are at rest. On a level stretch the force that an error of the path leaves
/// in them is larger than the force along the path.
const AHEAD: f64 = 1.0;
/// A step that changes the energy by less than this is followed by a longer one.
const FLAT_STEP: f64 = 20.0 * WAVENUMBER;
/// Force below which the path goes straight on, until its frequencies are those of
/// the separated parts.
const VANISHING_FORCE: f64 = 1e-7;
const SETTLED: f64 = 0.25 * WAVENUMBER;
/// Rise of the energy that ends the path.
const RISE: f64 = WAVENUMBER;
/// Part of the former force that is left at a minimum.
const AT_MINIMUM: f64 = 0.05;
/// A bend below this frequency at an end of the path has become free motion.
const FREE_BEND: f64 = 50.0 * WAVENUMBER;
/// How well an end of the path is known to be the lowest level of its side. With a
/// mode below [`FREE_BEND`] the parts are separate, and there the path of H + CH4 ends
/// 28 cm⁻¹ above the two relaxed species.
const END_BAR: f64 = WAVENUMBER;
const SEPARATE_END_BAR: f64 = 30.0 * WAVENUMBER;
/// Modes below this do not relax along the bend.
const SLOW_MODE: f64 = 150.0 * WAVENUMBER;
/// Steps that bring the stiff modes to rest beside a displaced bend, and the part of the
/// displacement below which they are there.
const RELAXATIONS: usize = 20;
const AT_REST: f64 = 0.01;
/// Part of the bend that the two modes taken for it have to hold where it is displaced.
const STILL_THE_BEND: f64 = 0.5;
/// Part of the lowest pair of equal vibrations that moves the two reactants against each
/// other, below which it belongs to one reactant alone, and the part that makes a stiffer
/// pair the bend. The lowest pair has 0.000 where it deforms the ring of a rotor. Of the
/// pairs that are a bend the one of Mu + CH₄ has the least, 0.26.
const INSIDE_ONE: f64 = 0.1;
const BETWEEN_BOTH: f64 = 0.5;
/// Difference between the two sides of a path that is taken as symmetric.
const MIRRORED: f64 = WAVENUMBER;
/// Least quartic term that holds a bend with a negative force constant. One that is
/// less than zero by this much is negative.
const LEAST_QUARTIC: f64 = 1e-12;

/// Spacing of the grid along the path, in `bohr √mₑ`.
const GRID: f64 = 1.5;
/// Points of an orbit along the path, and the depths that are tried for its period.
const ORBIT_POINTS: usize = 4000;
const DEPTHS: usize = 80;
/// Radial functions of the bend for each angular momentum.
const RADIAL: usize = 26;
const LEAST_CHANNELS: usize = 3;
const MOST_CHANNELS: usize = 10;
const MOST_MOMENTA: usize = 12;
/// Largest change of `ln κ` by one more channel.
const CONVERGED: f64 = 0.05;
/// Part of the rate below which a further angular momentum is left out.
const LAST_MOMENTUM: f64 = 1e-3;

/// Lowest energy above a threshold, in cm⁻¹.
const FIRST_ENERGY: f64 = 1e-3;
/// Energies go this far above the barrier, in cm⁻¹.
const ABOVE_BARRIER: f64 = 3500.0;
const CLOSEST_ENERGIES: f64 = 3e-6;
const MOST_ENERGIES: usize = 6000;
const ENERGY_TOLERANCE: f64 = 3e-4;
/// Step of the resonant phase between two energies that can hide a resonance.
const HIDDEN_PHASE: f64 = 0.3;
const HIDDEN_PART: f64 = 1e-3;
/// Energies of the semiclassical count of one channel.
const COUNTED: usize = 4000;

/// Width of the energy window whose part of the rate is reported, in cm⁻¹.
pub(crate) const WINDOW: f64 = 2.0;

/// The rate over the channels at one temperature.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ChannelRate {
    pub ln_kappa: f64,
    /// Change of `ln_kappa` by the last channel.
    pub step: f64,
    /// Largest part of the rate in a window of [`WINDOW`].
    pub share: f64,
    /// Middle of that window above the lowest open channel, in cm⁻¹.
    pub energy: f64,
    pub channels: usize,
    /// `ln` of the rate over that of the same channels as separate semiclassical
    /// barriers, each open from the higher of its two ends up. It has what the wave
    /// does at that level and what the coupling does. The curvature of the path is in
    /// neither of the two rates.
    pub wave: f64,
}

/// The lowest level on one side of the barrier.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct PathEnd {
    /// Energy of the end with half the frequencies of all modes, on the scale of the
    /// surface.
    pub level_hartree: f64,
    pub level_bar_hartree: f64,
    /// Number of rotations of the saddle whose energy is there for the reaction. A
    /// rotation keeps its angular momentum. Its energy at the end of the path is lower
    /// by the ratio of the moments of inertia about its axis, and zero where the parts
    /// are separate.
    pub free_rotations: f64,
    /// Whether the end is the bottom of a well. The vibration along the path is not in
    /// the level then.
    pub well: bool,
}

/// One point of the path. Energies are relative to the saddle.
#[derive(Clone, Debug)]
struct Station {
    s: f64,
    energy: f64,
    slope: f64,
    /// Half the sum of the frequencies of all modes but the bend.
    others: f64,
    /// Squared frequency of the bend.
    bend: f64,
    quartic: f64,
    /// `None` where the bend is lost among the other modes when it is displaced.
    beside: Option<Beside>,
    /// Lowest squared frequency of all modes across the path.
    softest: f64,
    /// Lowest squared frequency of all modes, that along the path included.
    lowest: f64,
    turns: Turns,
}

/// Frequencies of all modes across the path but the bend, with the bend at rest and
/// displaced by `reach` to each side. Empty where the bend has become free motion.
#[derive(Clone, Debug, Default)]
struct Beside {
    rest: Vec<f64>,
    displaced: [Vec<f64>; 2],
    reach: f64,
}

impl Beside {
    /// Change of the free energy of these modes over the square of the bend. A mode below
    /// [`SLOW_MODE`] counts as one of that frequency, because a mode that becomes a
    /// rotation has no such limit.
    fn change(&self, beta: f64) -> f64 {
        if self.rest.is_empty() {
            return 0.0;
        }
        let free = |modes: &[f64]| -> f64 {
            (modes.iter().map(|mode| mode.max(SLOW_MODE)))
                .map(|mode| 0.5 * mode + (-(-beta * mode).exp()).ln_1p() / beta)
                .sum()
        };
        let [up, down] = self.displaced.each_ref().map(|modes| free(modes));
        (0.5 * (up + down) - free(&self.rest)) / self.reach.powi(2)
    }
}

/// Principal moments of inertia, the smallest first, and their axes.
#[derive(Clone, Copy, Debug)]
struct Turns {
    moments: [f64; 3],
    axes: [[f64; 3]; 3],
}

impl Turns {
    /// Number of rotations whose energy is released on the way to `end`. The angular
    /// momentum of each rotation has the same thermal energy at the saddle. The matrix has
    /// what is left of it at `end` taken from that, and its eigenvalues do not depend on
    /// how the axes of a symmetric saddle were chosen. The path does not turn the molecule,
    /// so both sets of axes are in one frame. A linear molecule has a moment of zero.
    fn released(&self, end: &Turns) -> Result<f64, SiError> {
        let least = self.least();
        let mut lost = [0.0; 9];
        for (i, (one, axis)) in self.moments.iter().zip(&self.axes).enumerate() {
            for (j, (two, other)) in self.moments.iter().zip(&self.axes).enumerate() {
                if one.min(*two) <= least {
                    continue;
                }
                let left: f64 = (end.moments.iter().zip(&end.axes))
                    .map(|(moment, own)| dot(axis, own) * dot(other, own) / moment.max(least))
                    .sum();
                let whole = if i == j { 1.0 } else { 0.0 };
                lost[i * 3 + j] = whole - (one * two).sqrt() * left;
            }
        }
        Ok(eigh(&lost, 3)?.0.iter().map(|share| share.max(0.0)).sum())
    }

    /// Two for a linear molecule, three for any other.
    fn count(&self) -> f64 {
        let turning = self.moments.iter().filter(|moment| **moment > self.least());
        turning.count() as f64
    }

    /// The largest moment that counts as that of a linear molecule about its own axis.
    fn least(&self) -> f64 {
        1.0e-6 * self.moments[2]
    }
}

/// The potential of the path and of the bend across it.
#[derive(Clone, Debug)]
pub(crate) struct BendPath {
    stations: Vec<Station>,
    crossover: f64,
    bend: f64,
    others: f64,
    ends: [PathEnd; 2],
    shapes: [Vec<f64>; 2],
}

/// Why there is no path, and the bend at the saddle where that is known.
#[derive(Debug)]
pub(crate) struct NoPath {
    pub error: SiError,
    pub saddle: Option<SaddleBend>,
}

impl From<SiError> for NoPath {
    fn from(error: SiError) -> Self {
        Self {
            error,
            saddle: None,
        }
    }
}

impl From<NoPath> for SiError {
    fn from(lost: NoPath) -> Self {
        lost.error
    }
}

/// How much higher `ln κ` is with the integral over the amplitude of the bend than with
/// its exact states.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StatesLeftOut {
    /// For the potential of the bend alone. At least zero.
    pub own: f64,
    /// What the change of the other modes along the bend adds. It is negative where they
    /// become softer, and `None` where it is not known.
    pub beside: Option<f64>,
}

/// The bend across the path at the saddle.
#[derive(Clone, Debug)]
pub(crate) struct SaddleBend {
    /// The inverse temperature of the crossover.
    pub crossover: f64,
    slice: Slice,
    beside: Option<Beside>,
}

impl SaddleBend {
    fn of(saddle: &Station, crossover: f64) -> Self {
        Self {
            crossover,
            slice: Slice {
                square: saddle.bend,
                quartic: saddle.quartic,
            },
            beside: saddle.beside.clone(),
        }
    }

    /// What [`BendPath::states_left_out`] gives without the path. `None` where the
    /// states are not known.
    pub(crate) fn states_left_out(&self, beta: f64) -> Option<StatesLeftOut> {
        let beside = self.beside.as_ref().map(|modes| [modes.change(beta); HALF]);
        let half = [raised(self.slice)?; HALF];
        part_of_states(beta, &half, beside.as_ref().map(|change| &change[..]))
    }
}

/// The first of the two equal bends among the modes of a saddle, whose curvatures `values`
/// ascend. That is the lowest pair, unless it lies within one of the two `reactants` and a
/// stiffer one moves them against each other.
pub(crate) fn bend_pair<'a>(
    system: &ColdSystem<'_>,
    reactants: Option<[&[usize]; 2]>,
    values: &[f64],
    mode: impl Fn(usize) -> &'a [f64],
) -> Option<usize> {
    let mut pairs = (1..values.len()).filter(|&i| values[i] > 0.0 && is_pair(values, i));
    let lowest = pairs.next();
    let (Some(first), Some(reactants)) = (lowest, reactants) else {
        return lowest;
    };
    let mut rigid = Vec::new();
    for atoms in reactants {
        let places: Vec<usize> = (atoms.iter())
            .flat_map(|atom| 3 * atom..3 * atom + 3)
            .collect();
        let roots: Vec<f64> = places.iter().map(|&i| system.masses[i].sqrt()).collect();
        let y: Vec<f64> = (places.iter().zip(&roots))
            .map(|(&i, root)| system.x_ts[i] * root)
            .collect();
        let Ok(motions) = rigid_motions(&y, &roots, None) else {
            return lowest;
        };
        rigid.extend(motions.into_iter().map(|motion| (places.clone(), motion)));
    }
    // The motion of the whole molecule is in `rigid` too, but in no vibration.
    let part = |first: usize| -> f64 {
        let of_one = |(places, motion): &(Vec<usize>, Vec<f64>), mode: &[f64]| {
            let along: f64 = places.iter().zip(motion).map(|(&i, m)| mode[i] * m).sum();
            along * along
        };
        let both =
            [first, first + 1].map(|k| rigid.iter().map(|r| of_one(r, mode(k))).sum::<f64>());
        0.5 * (both[0] + both[1])
    };
    if part(first) >= INSIDE_ONE {
        return lowest;
    }
    pairs
        .find(|&stiffer| part(stiffer) >= BETWEEN_BOTH)
        .or(lowest)
}

/// `None` where the saddle has no degenerate bend or `beta` is not below the
/// crossover temperature.
pub(crate) fn bend_path<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    reactants: Option<[&[usize]; 2]>,
    beta: f64,
) -> Result<Option<BendPath>, NoPath> {
    let motion = system_motion(system)?;
    let saddle = cbe::saddle_modes(pes, system.x_ts, system.masses, motion)?;
    let mut order: Vec<usize> = (0..saddle.values.len()).collect();
    order.sort_by(|&a, &b| saddle.values[a].total_cmp(&saddle.values[b]));
    let values: Vec<f64> = order.iter().map(|&i| saddle.values[i]).collect();
    let vector = |i: usize| saddle.vectors[order[i]].clone();
    let mode = |i: usize| &saddle.vectors[order[i]][..];
    let Some(first) = bend_pair(system, reactants, &values, mode) else {
        return Ok(None);
    };
    if !(values[0] < 0.0) {
        return Err(SiError::runtime("the saddle has no unstable mode").into());
    }
    let crossover = 2.0 * PI / (-values[0]).sqrt();
    if beta <= crossover {
        return Ok(None);
    }
    let pair = [vector(first), vector(first + 1)];
    let bend = values[first].sqrt();
    let mut walker = Walker {
        pes,
        masses: system.masses,
        roots: system.masses.iter().map(|m| m.sqrt()).collect(),
        motion,
        e_ts: system.e_ts,
        reach: 2.0 / bend.sqrt(),
    };
    let start: Vec<f64> = (system.x_ts.iter().zip(&walker.roots))
        .map(|(x, root)| x * root)
        .collect();
    let mode = vector(0);
    let hessian = walker.hessian(&start)?;
    let mut held = Some(pair.clone());
    let middle = walker.across(&start, &hessian, &mode, &mut held, bend)?;
    let others = middle.others;
    let lost = |error| NoPath {
        error,
        saddle: Some(SaddleBend::of(&middle, crossover)),
    };
    let mut stations = vec![Station {
        s: 0.0,
        energy: 0.0,
        slope: 0.0,
        ..middle.clone()
    }];
    let mut shapes = [Vec::new(), Vec::new()];
    for (sign, shape) in [-1.0, 1.0].into_iter().zip(&mut shapes) {
        let side;
        (side, *shape) = (walker.descend(&start, &mode, sign, pair.clone(), bend)).map_err(lost)?;
        stations.extend(side.into_iter().map(|station| Station {
            s: sign * station.s,
            slope: -sign * station.slope,
            ..station
        }));
    }
    stations.sort_by(|a, b| a.s.total_cmp(&b.s));
    let end = |station: &Station| path_end(station, system.e_ts, &middle.turns);
    let ends = [&stations[0], &stations[stations.len() - 1]].map(end);
    let [first, last] = ends;
    let ends = [first.map_err(lost)?, last.map_err(lost)?];
    Ok(Some(BendPath {
        stations,
        ends,
        shapes,
        crossover,
        bend,
        others,
    }))
}

fn path_end(end: &Station, e_ts: f64, of_saddle: &Turns) -> Result<PathEnd, SiError> {
    let separate = end.softest < FREE_BEND.powi(2);
    Ok(PathEnd {
        level_hartree: e_ts + end.energy + level(end).max(end.others),
        level_bar_hartree: if separate { SEPARATE_END_BAR } else { END_BAR },
        free_rotations: if separate {
            of_saddle.count()
        } else {
            of_saddle.released(&end.turns)?
        },
        well: end.lowest > FREE_BEND.powi(2),
    })
}

/// Follows the path in mass-weighted coordinates.
struct Walker<'a, P: Pes> {
    pes: &'a mut P,
    masses: &'a [f64],
    roots: Vec<f64>,
    motion: ExternalMotion,
    e_ts: f64,
    /// Displacement along the bend for its quartic.
    reach: f64,
}

type Pair = [Vec<f64>; 2];

impl<P: Pes> Walker<'_, P> {
    fn plain(&self, y: &[f64]) -> Vec<f64> {
        y.iter()
            .zip(&self.roots)
            .map(|(y, root)| y / root)
            .collect()
    }

    fn force(&mut self, y: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let x = self.plain(y);
        let point = self.pes.try_evaluate(&x, 1, x.len(), 1)?;
        let energy = point.energy.first().copied().unwrap_or(f64::NAN) - self.e_ts;
        let gradient = self.plain(&point.gradient.unwrap_or_default());
        if gradient.len() != x.len() || !gradient.iter().fold(energy, |a, g| a + g).is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("energy or gradient on the path"),
            });
        }
        Ok((energy, gradient))
    }

    fn product(&mut self, y: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let (x, v) = (self.plain(y), self.plain(v));
        let product = self.pes.product(&x, &v)?;
        Ok(self.plain(&product))
    }

    fn hessian(&mut self, y: &[f64]) -> Result<Vec<f64>, SiError> {
        let d = y.len();
        let x = self.plain(y);
        let mut h = match self.pes.whole_hessian(&x)? {
            Some(mut h) => {
                for i in 0..d {
                    for j in 0..d {
                        h[i * d + j] /= self.roots[i] * self.roots[j];
                    }
                }
                h
            }
            None => {
                let mut h = vec![0.0; d * d];
                for (j, row) in h.chunks_exact_mut(d).enumerate() {
                    let mut unit = vec![0.0; d];
                    unit[j] = 1.0;
                    row.copy_from_slice(&self.product(y, &unit)?);
                }
                h
            }
        };
        for i in 0..d {
            for j in 0..i {
                let mean = 0.5 * (h[i * d + j] + h[j * d + i]);
                h[i * d + j] = mean;
                h[j * d + i] = mean;
            }
        }
        Ok(h)
    }

    fn turns(&self, y: &[f64]) -> Result<Turns, SiError> {
        let mut turns = Turns {
            moments: [0.0; 3],
            axes: [[0.0; 3]; 3],
        };
        if matches!(self.motion, ExternalMotion::Molecule { .. }) {
            let found = spectral::principal_inertia(&self.plain(y), self.masses)?;
            let mut order: Vec<usize> = (0..found.moments.len()).collect();
            order.sort_by(|&a, &b| found.moments[a].total_cmp(&found.moments[b]));
            for (k, &from) in order.iter().enumerate() {
                turns.moments[k] = found.moments[from];
                turns.axes[k] = found.axes[from];
            }
        }
        Ok(turns)
    }

    /// Orthonormal rigid motions of the whole molecule.
    fn rigid(&self, y: &[f64]) -> Result<Vec<Vec<f64>>, SiError> {
        let d = y.len();
        let (q, _, _) = spectral::projection_basis(&self.plain(y), self.masses, self.motion)?;
        let rank = q.len() / d;
        Ok((0..rank)
            .map(|k| (0..d).map(|i| q[i * rank + k]).collect())
            .collect())
    }

    /// The modes across the path at `y`. `pair` is lost where the bend has become
    /// free motion.
    fn across(
        &mut self,
        y: &[f64],
        hessian: &[f64],
        tangent: &[f64],
        pair: &mut Option<Pair>,
        former: f64,
    ) -> Result<Station, SiError> {
        let d = y.len();
        let mut out = self.rigid(y)?;
        let lowest = eigh(&restricted(hessian, d, &out, true), d)?.0[0];
        add_orthonormal(&mut out, tangent);
        let kept = d - out.len();
        let (values, vectors) = eigh(&restricted(hessian, d, &out, true), d)?;
        let column = |k: usize| -> Vec<f64> { (0..d).map(|i| vectors[i * d + k]).collect() };
        let mut station = Station {
            s: 0.0,
            energy: 0.0,
            slope: 0.0,
            others: 0.0,
            bend: 0.0,
            quartic: 0.0,
            beside: Some(Beside::default()),
            softest: (values[..kept].iter()).fold(f64::INFINITY, |least, v| least.min(*v)),
            lowest,
            turns: self.turns(y)?,
        };
        let mut chosen = Vec::new();
        if let Some(held) = pair.take() {
            let weight = |k: usize| -> f64 {
                let v = column(k);
                held.iter().map(|p| dot(p, &v).powi(2)).sum()
            };
            let mut ranked: Vec<(usize, f64)> = (0..kept).map(|k| (k, weight(k))).collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            let gap = (values[ranked[0].0] - values[ranked[1].0]).abs();
            let mean = 0.5 * (values[ranked[0].0] + values[ranked[1].0]);
            let scale = mean.abs().max(FREE_BEND.powi(2));
            if ranked[0].1 + ranked[1].1 > 0.8 && gap < 0.02 * scale {
                chosen = vec![ranked[0].0, ranked[1].0];
                station.bend = mean;
            } else if former > 6.0 * FREE_BEND {
                return Err(SiError::runtime(
                    "the degenerate bend cannot be followed along the path",
                ));
            }
        }
        station.others = (0..kept)
            .filter(|k| !chosen.contains(k))
            .map(|k| 0.5 * values[k].max(0.0).sqrt())
            .sum();
        if let [a, b] = chosen[..] {
            let v = column(a);
            let moved = |r: f64| -> Vec<f64> { y.iter().zip(&v).map(|(y, v)| y + r * v).collect() };
            let (up, down) = (moved(self.reach), moved(-self.reach));
            let (up, down) = (self.product(&up, &v)?, self.product(&down, &v)?);
            let fourth = (dot(&up, &v) + dot(&down, &v) - 2.0 * values[a]) / self.reach.powi(2);
            let third: Vec<f64> = (up.iter().zip(&down))
                .map(|(up, down)| (up - down) / (2.0 * self.reach))
                .collect();
            let relaxed: f64 = (0..kept)
                .filter(|k| !chosen.contains(k) && values[*k] > SLOW_MODE.powi(2))
                .map(|k| dot(&column(k), &third).powi(2) / (8.0 * values[k]))
                .sum();
            station.quartic = fourth / 24.0 - relaxed;
            let stiff: Vec<(Vec<f64>, f64, f64)> = (0..kept)
                .filter(|k| !chosen.contains(k) && values[*k] > SLOW_MODE.powi(2))
                .map(|k| {
                    let mode = column(k);
                    // The mode follows the bend by this much of its square.
                    let follow = -0.5 * dot(&mode, &third) / values[k];
                    (mode, values[k], follow)
                })
                .collect();
            let bends = [v, column(b)];
            let rest = (0..kept).filter(|k| !chosen.contains(k));
            let rest = rest.map(|k| values[k].max(0.0).sqrt()).collect();
            // The width of the lowest state of the bend.
            let reach = 0.5 * self.reach;
            let mut displaced = |r: f64| -> Result<Option<Vec<f64>>, SiError> {
                let mut place: Vec<f64> = (y.iter().zip(&bends[0]))
                    .map(|(y, bend)| y + r * bend)
                    .collect();
                for (mode, _, follow) in &stiff {
                    let by = r * r * follow;
                    place.iter_mut().zip(mode).for_each(|(p, m)| *p += by * m);
                }
                if !self.relax(&mut place, &stiff)? {
                    return Ok(None);
                }
                self.modes_beside(&place, tangent, &bends)
            };
            station.beside = (displaced(reach)?.zip(displaced(-reach)?)).map(|(up, down)| Beside {
                rest,
                displaced: [up, down],
                reach,
            });
            *pair = Some(bends);
        }
        Ok(station)
    }

    /// Bring the `stiff` modes, each with its squared frequency, to rest at `y`. False
    /// where they do not get there.
    fn relax(&mut self, y: &mut [f64], stiff: &[(Vec<f64>, f64, f64)]) -> Result<bool, SiError> {
        let n = stiff.len();
        let along = |walker: &mut Self, y: &[f64]| -> Result<Vec<f64>, SiError> {
            let force = walker.force(y)?.1;
            Ok(stiff.iter().map(|(mode, ..)| dot(mode, &force)).collect())
        };
        // The inverse of the Hessian, which starts as that without the displacement. The
        // forces correct it, because a mode can be more than twice as stiff here.
        let mut inverse = vec![0.0; n * n];
        for (k, (_, square, _)) in stiff.iter().enumerate() {
            inverse[k * n + k] = 1.0 / square;
        }
        let mut force = along(self, y)?;
        for _ in 0..RELAXATIONS {
            let step: Vec<f64> = (inverse.chunks_exact(n))
                .map(|row| -dot(row, &force))
                .collect();
            for ((mode, ..), by) in stiff.iter().zip(&step) {
                y.iter_mut().zip(mode).for_each(|(y, m)| *y += by * m);
            }
            if dot(&step, &step).sqrt() < AT_REST * self.reach {
                return Ok(true);
            }
            let former = std::mem::replace(&mut force, along(self, y)?);
            let change: Vec<f64> = force.iter().zip(&former).map(|(a, b)| a - b).collect();
            let curve = dot(&step, &change);
            if curve <= 0.0 {
                continue;
            }
            let image: Vec<f64> = (inverse.chunks_exact(n))
                .map(|row| dot(row, &change))
                .collect();
            let whole = (1.0 + dot(&change, &image) / curve) / curve;
            for i in 0..n {
                for j in 0..n {
                    inverse[i * n + j] += whole * step[i] * step[j]
                        - (image[i] * step[j] + step[i] * image[j]) / curve;
                }
            }
        }
        Ok(false)
    }

    /// Frequencies of the modes across `tangent` at `y`, without the two that hold most
    /// of `bends`. `None` where these two hold too little of it.
    fn modes_beside(
        &mut self,
        y: &[f64],
        tangent: &[f64],
        bends: &Pair,
    ) -> Result<Option<Vec<f64>>, SiError> {
        let d = y.len();
        let hessian = self.hessian(y)?;
        let mut out = self.rigid(y)?;
        add_orthonormal(&mut out, tangent);
        let kept = d - out.len();
        let (values, vectors) = eigh(&restricted(&hessian, d, &out, true), d)?;
        let mut modes: Vec<(f64, f64)> = (0..kept)
            .map(|k| {
                let mode: Vec<f64> = (0..d).map(|i| vectors[i * d + k]).collect();
                let part = bends.iter().map(|bend| dot(bend, &mode).powi(2)).sum();
                (part, values[k].max(0.0).sqrt())
            })
            .collect();
        modes.sort_by(|a, b| b.0.total_cmp(&a.0));
        let held = 0.5 * (modes[0].0 + modes[1].0);
        let beside = modes[2..].iter().map(|(_, mode)| *mode).collect();
        Ok((held > STILL_THE_BEND).then_some(beside))
    }

    /// One side of the path, without the saddle. `slope` is the force and `s` the
    /// distance from the saddle.
    fn descend(
        &mut self,
        saddle: &[f64],
        mode: &[f64],
        sign: f64,
        pair: Pair,
        bend: f64,
    ) -> Result<(Vec<Station>, Vec<f64>), SiError> {
        let mut y: Vec<f64> = (saddle.iter().zip(mode))
            .map(|(y, v)| y + sign * FIRST_STATION * v)
            .collect();
        let mut s = FIRST_STATION;
        let mut next = STATION - FIRST_STATION;
        let mut pair = Some(pair);
        let mut former = bend;
        let mut side: Vec<Station> = Vec::new();
        let mut shape = Vec::new();
        let mut tangent: Vec<f64> = mode.iter().map(|v| -sign * v).collect();
        let (mut stopped, mut flat) = (false, false);
        loop {
            let (mut energy, mut gradient) = self.force(&y)?;
            let mut hessian = None;
            if flat {
                // The valley can have turned since the last point.
                let here = self.hessian(&y)?;
                let mut held = self.rigid(&y)?;
                for vector in pair.iter().flatten() {
                    add_orthonormal(&mut held, vector);
                }
                y = straight_on(&y, &gradient, &here, &mut held, &tangent, 0.0)?;
                (energy, gradient) = self.force(&y)?;
                hessian = Some(here);
            }
            if side
                .last()
                .is_some_and(|former| energy > former.energy + RISE)
            {
                break;
            }
            let hessian = match hessian {
                Some(hessian) => hessian,
                None => self.hessian(&y)?,
            };
            let mut held = self.rigid(&y)?;
            // On the path the bend is at rest. Without this a path along a ridge
            // falls off it.
            for vector in pair.iter().flatten() {
                add_orthonormal(&mut held, vector);
            }
            for vector in &held {
                let along = dot(vector, &gradient);
                gradient
                    .iter_mut()
                    .zip(vector)
                    .for_each(|(g, v)| *g -= along * v);
            }
            let mut force = dot(&gradient, &gradient).sqrt();
            let mut direction = tangent.clone();
            if force >= VANISHING_FORCE {
                direction = downhill(&y, &gradient, &hessian, &held, AHEAD)?.force;
                let size = dot(&direction, &direction).sqrt();
                direction.iter_mut().for_each(|g| *g /= size);
                force = dot(&gradient, &direction);
            }
            // The quadratic surface also has a minimum on a potential that levels
            // off, and there the force goes on.
            let left = dot(&gradient, &tangent);
            let ended = stopped
                && side
                    .last()
                    .is_some_and(|former| left < AT_MINIMUM * former.slope);
            flat |= force < VANISHING_FORCE;
            if !ended && !flat {
                tangent = direction;
            }
            let across = self.across(&y, &hessian, &tangent, &mut pair, former)?;
            former = across.bend.max(0.0).sqrt();
            shape = self.plain(&y);
            let settled = side
                .last()
                .is_some_and(|before| (level(before) - level(&across)).abs() < SETTLED);
            side.push(Station {
                s,
                energy,
                slope: if ended { 0.0 } else { dot(&gradient, &tangent) },
                ..across
            });
            if ended || (flat && settled) {
                break;
            }
            if side.len() == MOST_STATIONS {
                return Err(SiError::runtime(
                    "the steepest-descent path does not end within the longest one",
                ));
            }
            if flat {
                next = 2.0 * STATION;
                let moved = straight_on(&y, &gradient, &hessian, &mut held, &tangent, next)?;
                tangent = y.iter().zip(&moved).map(|(y, m)| (y - m) / next).collect();
                let length = dot(&tangent, &tangent).sqrt();
                tangent.iter_mut().for_each(|t| *t /= length);
                y = moved;
                s += next * length;
                stopped = false;
                continue;
            }
            let step = downhill(&y, &gradient, &hessian, &held, next)?;
            y = step.end;
            s += step.length;
            stopped = step.length < next;
            next = if force * STATION < FLAT_STEP {
                2.0 * STATION
            } else {
                STATION
            };
        }
        Ok((side, shape))
    }
}

/// Zero point of the modes across the path, negative for an unstable bend.
fn level(station: &Station) -> f64 {
    station.others + station.bend.signum() * station.bend.abs().sqrt()
}

/// The point `length` farther against `tangent`, with the stiff modes at rest.
fn straight_on(
    y: &[f64],
    gradient: &[f64],
    hessian: &[f64],
    held: &mut Vec<Vec<f64>>,
    tangent: &[f64],
    length: f64,
) -> Result<Vec<f64>, SiError> {
    let d = y.len();
    add_orthonormal(held, tangent);
    let (values, vectors) = eigh(&restricted(hessian, d, held, false), d)?;
    let mut moved: Vec<f64> = (y.iter().zip(tangent))
        .map(|(y, t)| y - length * t)
        .collect();
    for k in (0..d).filter(|&k| values[k] > SLOW_MODE.powi(2)) {
        let force: f64 = (0..d).map(|i| vectors[i * d + k] * gradient[i]).sum();
        for i in 0..d {
            moved[i] -= vectors[i * d + k] * force / values[k];
        }
    }
    Ok(moved)
}

struct Descent {
    end: Vec<f64>,
    /// Gradient there.
    force: Vec<f64>,
    /// Shorter than asked for where the surface has a minimum before.
    length: f64,
}

/// Steepest descent over `length` on the quadratic surface at `y`.
fn downhill(
    y: &[f64],
    gradient: &[f64],
    hessian: &[f64],
    held: &[Vec<f64>],
    length: f64,
) -> Result<Descent, SiError> {
    let d = y.len();
    let (values, vectors) = eigh(&restricted(hessian, d, held, false), d)?;
    let force: Vec<f64> = (0..d)
        .map(|k| (0..d).map(|i| vectors[i * d + k] * gradient[i]).sum())
        .collect();
    let size = dot(&force, &force).sqrt();
    let h = length / size / 400.0;
    let (mut time, mut covered) = (0.0, 0.0);
    while covered < length {
        let speed = (force.iter().zip(&values))
            .map(|(c, w)| (c * (-w * (time + 0.5 * h)).exp()).powi(2))
            .sum::<f64>()
            .sqrt();
        let piece = h * speed;
        let part = ((length - covered) / piece).min(1.0);
        time += h * part;
        covered += piece * part;
        if part == 1.0 && piece < 1e-7 * length {
            break;
        }
        if part < 1.0 {
            covered = length;
        }
    }
    let (mut end, mut rest) = (y.to_vec(), vec![0.0; d]);
    for k in 0..d {
        let left = force[k] * (-values[k] * time).exp();
        let reached = if (values[k] * time).abs() > 1e-9 {
            -(-values[k] * time).exp_m1() / values[k]
        } else {
            time
        };
        for i in 0..d {
            end[i] -= vectors[i * d + k] * force[k] * reached;
            rest[i] += vectors[i * d + k] * left;
        }
    }
    Ok(Descent {
        end,
        force: rest,
        length: covered,
    })
}

fn add_orthonormal(basis: &mut Vec<Vec<f64>>, v: &[f64]) {
    let mut v = v.to_vec();
    for _ in 0..2 {
        for b in basis.iter() {
            let along = dot(b, &v);
            v.iter_mut().zip(b).for_each(|(v, b)| *v -= along * b);
        }
    }
    let norm = dot(&v, &v).sqrt();
    if norm > 1e-6 {
        v.iter_mut().for_each(|v| *v /= norm);
        basis.push(v);
    }
}

/// `hessian` without the directions `out`, which get the largest eigenvalues if
/// `lifted` and zero otherwise.
fn restricted(hessian: &[f64], d: usize, out: &[Vec<f64>], lifted: bool) -> Vec<f64> {
    let mut h = hessian.to_vec();
    for b in out {
        let image: Vec<f64> = h.chunks_exact(d).map(|row| dot(row, b)).collect();
        let twice = dot(&image, b);
        for i in 0..d {
            for j in 0..d {
                h[i * d + j] += b[i] * b[j] * twice - image[i] * b[j] - b[i] * image[j];
            }
        }
    }
    if lifted {
        let size = 10.0 * dot(hessian, hessian).sqrt();
        for b in out {
            for i in 0..d {
                for j in 0..d {
                    h[i * d + j] += size * b[i] * b[j];
                }
            }
        }
    }
    h
}

/// The bend with a quartic term of at least zero. `None` where that term is negative or
/// does not hold a bend with a negative force constant.
fn bound(slice: Slice) -> Option<Slice> {
    let least = LEAST_QUARTIC.copysign(-slice.square);
    (slice.quartic >= least).then(|| Slice {
        quartic: slice.quartic.max(0.0),
        ..slice
    })
}

/// The bend with a negative quartic term raised to zero. To first order such a term makes
/// the integral over the amplitude too low and not too high. `None` where the force
/// constant is negative too, because nothing holds the bend then.
fn raised(slice: Slice) -> Option<Slice> {
    let quartic = slice.quartic.max(0.0);
    bound(Slice { quartic, ..slice })
}

/// `beside` is the change of the other modes along the bend in each slice.
fn part_of_states(beta: f64, half: &[Slice], beside: Option<&[f64]>) -> Option<StatesLeftOut> {
    let own = states_left_out(beta, half).ok()?.max(0.0);
    let beside = beside.and_then(|change| {
        let moved = half.iter().zip(change).map(|(slice, change)| {
            bound(Slice {
                square: slice.square + 2.0 * change,
                ..*slice
            })
        });
        let moved = moved.collect::<Option<Vec<Slice>>>()?;
        left_out_beside(beta, half, &moved, change).ok()
    });
    Some(StatesLeftOut { own, beside })
}

/// The path on an even grid.
struct Profile {
    /// Potential with half the frequencies of the other modes.
    potential: Vec<f64>,
    bend: Vec<f64>,
    quartic: Vec<f64>,
}

impl BendPath {
    /// The inverse temperature of the crossover.
    pub(crate) fn crossover(&self) -> f64 {
        self.crossover
    }

    pub(crate) fn ends(&self) -> [PathEnd; 2] {
        self.ends
    }

    /// The geometry at both ends in bohr.
    pub(crate) fn shapes(&self) -> &[Vec<f64>; 2] {
        &self.shapes
    }

    /// A spline through one value of every station.
    fn spline(&self, of: impl Fn(&Station) -> f64) -> Result<ClampedSpline, SiError> {
        let s: Vec<f64> = self.stations.iter().map(|p| p.s).collect();
        ClampedSpline::new(&s, &self.stations.iter().map(of).collect::<Vec<_>>())
    }

    /// `ln` of the integral over the amplitude of the bend less `ln` of the sum over its
    /// states, on the orbit of period `beta` of the potential along the path. Where that
    /// has no such orbit it is the value at the saddle. A negative quartic term counts as
    /// zero, which makes this an upper limit. `None` where the states are not known.
    pub(crate) fn states_left_out(&self, beta: f64) -> Option<StatesLeftOut> {
        let on_orbit = || {
            let bend = self.spline(|p| p.bend).ok()?;
            let quartic = self.spline(|p| p.quartic).ok()?;
            let change = |p: &Station| p.beside.as_ref().map(|modes| modes.change(beta));
            let changes = self.spline(|p| change(p).unwrap_or(0.0)).ok()?;
            let places = self.half_orbit(beta)?;
            let beside: Option<Vec<f64>> = (places.iter())
                .map(|&x| {
                    let piece = self.piece(x);
                    let known = self.stations[piece..=piece + 1]
                        .iter()
                        .all(|p| p.beside.is_some());
                    known.then(|| changes.eval(x).0)
                })
                .collect();
            let half: Option<Vec<Slice>> = (places.into_iter())
                .map(|x| {
                    let piece = self.piece(x);
                    let [one, two] = [&self.stations[piece], &self.stations[piece + 1]];
                    // The spline can swing below zero between two positive points.
                    let least = one.quartic.min(two.quartic);
                    raised(Slice {
                        square: bend.eval(x).0,
                        quartic: quartic.eval(x).0.max(least),
                    })
                })
                .collect();
            part_of_states(beta, &half?, beside.as_deref())
        };
        on_orbit().or_else(|| {
            let saddle = self.stations.iter().find(|station| station.s == 0.0)?;
            SaddleBend::of(saddle, self.crossover).states_left_out(beta)
        })
    }

    /// Index of the station before `x`.
    fn piece(&self, x: f64) -> usize {
        let after = self.stations.partition_point(|station| station.s < x);
        after.clamp(1, self.stations.len() - 1) - 1
    }

    fn energy(&self, x: f64) -> f64 {
        let piece = self.piece(x);
        hermite(&self.stations[piece], &self.stations[piece + 1], x)
    }

    /// Where the energy has fallen by `depth` on both sides of the saddle.
    fn turning_points(&self, depth: f64) -> Option<[f64; 2]> {
        let saddle = self.piece(0.0) + 1;
        let below = |station: &Station| station.energy < -depth;
        let left = (0..saddle).rev().find(|&i| below(&self.stations[i]))?;
        let right = (saddle + 1..self.stations.len()).find(|&i| below(&self.stations[i]))?;
        Some([(left, left + 1), (right, right - 1)].map(|(low, high)| {
            let (mut low, mut high) = (self.stations[low].s, self.stations[high].s);
            for _ in 0..60 {
                let middle = 0.5 * (low + high);
                if self.energy(middle) < -depth {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            0.5 * (low + high)
        }))
    }

    /// The places of the orbit whose energy lies `depth` below the saddle, and the time
    /// from one to the next. They are even in the angle `asin` of the place.
    fn course(&self, depth: f64) -> Option<Vec<(f64, f64)>> {
        let [left, right] = self.turning_points(depth)?;
        let (middle, reach) = (0.5 * (left + right), 0.5 * (right - left));
        let step = PI / ORBIT_POINTS as f64;
        let points = (0..ORBIT_POINTS).map(|k| {
            let angle = (k as f64 + 0.5) * step - 0.5 * PI;
            let x = middle + reach * angle.sin();
            let speed = (2.0 * (self.energy(x) + depth)).max(0.0).sqrt();
            (x, reach * angle.cos() * step / speed)
        });
        let points: Vec<(f64, f64)> = points.collect();
        points
            .iter()
            .all(|(_, time)| time.is_finite())
            .then_some(points)
    }

    /// Where the warmest orbit of period `beta` is in the middle of each of [`HALF`]
    /// time slices, from one turning point to the other.
    fn half_orbit(&self, beta: f64) -> Option<Vec<f64>> {
        let time = |course: &[(f64, f64)]| course.iter().map(|(_, time)| time).sum::<f64>();
        let last = self.stations.len() - 1;
        let floor = |side: &[Station]| side.iter().map(|p| -p.energy).fold(0.0, f64::max);
        let saddle = self.piece(0.0) + 1;
        let deepest = floor(&self.stations[..saddle]).min(floor(&self.stations[saddle..=last]));
        let is_long = |depth: f64| {
            let course = self.course(depth);
            course.is_some_and(|course| 2.0 * time(&course) >= beta)
        };
        let depth = |k: usize| deepest * (k as f64 / DEPTHS as f64).powi(2);
        let first = (1..DEPTHS).find(|&k| is_long(depth(k)))?;
        let (mut low, mut high) = (depth(first - 1), depth(first));
        for _ in 0..40 {
            let middle = 0.5 * (low + high);
            if is_long(middle) {
                high = middle;
            } else {
                low = middle;
            }
        }
        let course = self.course(high)?;
        let slice = time(&course) / HALF as f64;
        let mut places = Vec::with_capacity(HALF);
        let mut passed = 0.0;
        for (x, time) in &course {
            passed += time;
            while places.len() < HALF && passed > (places.len() as f64 + 0.5) * slice {
                places.push(*x);
            }
        }
        (places.len() == HALF).then_some(places)
    }

    fn profile(&self) -> Result<Profile, SiError> {
        let nodes = &self.stations;
        let s = [nodes[0].s, nodes[nodes.len() - 1].s];
        let others = self.spline(|p| p.others)?;
        let bend = self.spline(|p| p.bend)?;
        let quartic = self.spline(|p| p.quartic)?;
        // The saddle is a grid point, so that a symmetric path has a symmetric grid.
        let before = (-s[0] / GRID).floor() as usize;
        let after = (s[1] / GRID).floor() as usize;
        let points = before + 1 + after;
        let mut profile = Profile {
            potential: Vec::with_capacity(points),
            bend: Vec::with_capacity(points),
            quartic: Vec::with_capacity(points),
        };
        let mut piece = 0;
        for i in 0..points {
            let x = (i as f64 - before as f64) * GRID;
            while piece + 2 < nodes.len() && nodes[piece + 1].s < x {
                piece += 1;
            }
            let energy = hermite(&nodes[piece], &nodes[piece + 1], x);
            profile.potential.push(energy + others.eval(x).0);
            profile.bend.push(bend.eval(x).0);
            // The spline can swing below zero between two positive points.
            let least = nodes[piece].quartic.min(nodes[piece + 1].quartic);
            profile.quartic.push(quartic.eval(x).0.max(least));
        }
        profile.take_mirror(before);
        profile.settle_ends();
        for (&square, quartic) in profile.bend.iter().zip(&mut profile.quartic) {
            if !square.is_finite() || !quartic.is_finite() {
                return Err(SiError::NonFinite {
                    quantity: std::borrow::Cow::Borrowed("bend on the path"),
                });
            }
            let slice = Slice {
                square,
                quartic: *quartic,
            };
            let Some(slice) = bound(slice) else {
                return Err(SiError::runtime(
                    "the quartic term of the bend is negative on a part of the path, so its \
                     states are not known there",
                ));
            };
            *quartic = slice.quartic;
        }
        Ok(profile)
    }
}

impl Profile {
    /// Makes a path equal on both sides where it is so within [`MIRRORED`]. The
    /// two resonances of a symmetric path lie closer than the errors of its points
    /// and carry less where these errors tell the sides apart. They can also put one
    /// grid point more on one side, which is left out.
    fn take_mirror(&mut self, saddle: usize) {
        let after = self.potential.len() - 1 - saddle;
        let side = saddle.min(after);
        let frequency = |w2: f64| w2.signum() * w2.abs().sqrt();
        let same = (1..=side).all(|k| {
            let (i, j) = (saddle - k, saddle + k);
            (self.potential[i] - self.potential[j]).abs() < MIRRORED
                && (frequency(self.bend[i]) - frequency(self.bend[j])).abs() < MIRRORED
        });
        if !same || saddle.abs_diff(after) > 1 {
            return;
        }
        for values in [&mut self.potential, &mut self.bend, &mut self.quartic] {
            values.truncate(saddle + side + 1);
            values.drain(..saddle - side);
            for i in 0..side {
                let mean = 0.5 * (values[i] + values[2 * side - i]);
                values[i] = mean;
                values[2 * side - i] = mean;
            }
        }
    }

    /// A bend that becomes free at an end keeps the frequency [`FREE_BEND`] from
    /// there on, on a potential that leaves its lowest level where it was.
    fn settle_ends(&mut self) {
        let floor = FREE_BEND.powi(2);
        let n = self.bend.len();
        let free = |i: &usize| self.bend[*i].abs() < floor;
        let left = (0..n).take_while(free).count();
        let right = (0..n).rev().take_while(free).count();
        for i in (0..left).chain(n - right.min(n - left)..n) {
            let w2 = self.bend[i].max(0.0);
            self.potential[i] -= FREE_BEND - w2.sqrt();
            self.quartic[i] = self.quartic[i] * w2 / floor;
            self.bend[i] = floor;
        }
    }
}

/// Cubic through the energies and slopes of two stations.
fn hermite(a: &Station, b: &Station, x: f64) -> f64 {
    let h = b.s - a.s;
    let t = ((x - a.s) / h).clamp(0.0, 1.0);
    let u = 1.0 - t;
    a.energy * u * u * (1.0 + 2.0 * t)
        + b.energy * t * t * (1.0 + 2.0 * u)
        + h * t * u * (a.slope * u - b.slope * t)
}

/// The bend states of one angular momentum along the path.
struct Momentum {
    weight: f64,
    /// The lowest [`MOST_CHANNELS`] levels at each grid point.
    levels: Vec<[f64; MOST_CHANNELS]>,
    /// Overlaps of the states at a point with those at the point before.
    overlaps: Vec<[f64; MOST_CHANNELS * MOST_CHANNELS]>,
    /// Lowest energy that is open at both ends.
    threshold: f64,
}

impl Momentum {
    fn new(profile: &Profile, l: usize, scale: f64) -> Result<Self, SiError> {
        let n = RADIAL;
        let radial = Radial::new(l, scale, n);
        let states = (0..profile.potential.len())
            .into_par_iter()
            .map(|i| {
                eigh(
                    &radial.hamiltonian(0.5 * profile.bend[i], profile.quartic[i]),
                    n,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut overlaps = Vec::with_capacity(states.len());
        let mut levels = Vec::with_capacity(states.len());
        for (i, (values, vectors)) in states.iter().enumerate() {
            let mut level = [0.0; MOST_CHANNELS];
            level
                .iter_mut()
                .zip(values)
                .for_each(|(e, v)| *e = v + profile.potential[i]);
            levels.push(level);
            let former = &states[i.saturating_sub(1)].1;
            let mut overlap = [0.0; MOST_CHANNELS * MOST_CHANNELS];
            for a in 0..MOST_CHANNELS {
                for b in 0..MOST_CHANNELS {
                    overlap[a * MOST_CHANNELS + b] =
                        (0..n).map(|k| vectors[k * n + a] * former[k * n + b]).sum();
                }
            }
            overlaps.push(overlap);
        }
        let last = levels.len() - 1;
        Ok(Self {
            weight: if l == 0 { 1.0 } else { 2.0 },
            threshold: levels[0][0].max(levels[last][0]),
            levels,
            overlaps,
        })
    }

    /// `ln N` at `energy` over `n` channels, and the phase that a resonance changes
    /// by π. It is not reduced by multiples of 2π, because the two resonances of a
    /// symmetric path often lie within their width.
    fn transmission(&self, energy: f64, n: usize, work: &mut Work) -> (f64, f64) {
        let last = self.levels.len() - 1;
        let (left, right) = (&self.levels[0], &self.levels[last]);
        let zero = Complex::new(0.0, 0.0);
        let Work {
            green,
            carried,
            matrix,
            half,
        } = work;
        let mut ends = [[zero; MOST_CHANNELS]; 2];
        for a in 0..n {
            ends[0][a] = outgoing(energy - left[a]);
            ends[1][a] = outgoing(energy - right[a]);
        }
        green[..n * n].fill(zero);
        carried[..n * n].fill(zero);
        for a in 0..n {
            green[a * n + a] = ends[0][a];
            carried[a * n + a] = Complex::new(1.0, 0.0);
        }
        let (mut size, mut phase) = (0.0, 0.0);
        for i in 0..=last {
            let overlap = &self.overlaps[i];
            let o = |a: usize, b: usize| overlap[a * MOST_CHANNELS + b];
            // half = O g, matrix = u − O g Oᵀ
            for a in 0..n {
                for b in 0..n {
                    half[a * n + b] = (0..n).map(|k| green[k * n + b] * o(a, k)).sum();
                }
            }
            for a in 0..n {
                for b in 0..n {
                    matrix[a * n + b] = -(0..n)
                        .map(|k| half[a * n + k] * o(b, k))
                        .sum::<Complex<f64>>();
                }
                let u = numerov(energy - self.levels[i][a]);
                matrix[a * n + a] += u;
                if u.abs() < 2.0 {
                    phase += (0.5 * u).acos();
                }
                if i == last {
                    matrix[a * n + a] -= ends[1][a];
                }
            }
            for a in 0..n {
                for b in 0..n {
                    half[a * n + b] = (0..n).map(|k| carried[k * n + b] * o(a, k)).sum();
                }
            }
            phase += invert(matrix, green, n);
            let mut top = 0.0_f64;
            for a in 0..n {
                for b in 0..n {
                    let entry = (0..n)
                        .map(|k| green[a * n + k] * half[k * n + b])
                        .sum::<Complex<f64>>();
                    top = top.max(entry.norm_sqr());
                    carried[a * n + b] = entry;
                }
            }
            let top = top.sqrt();
            carried[..n * n].iter_mut().for_each(|q| *q /= top);
            size += top.ln();
        }
        let mut flux = 0.0;
        for a in 0..n {
            for b in 0..n {
                let open = |z: Complex<f64>| 2.0 * z.im;
                flux += carried[a * n + b].norm_sqr() * open(ends[1][a]) * open(ends[0][b]);
            }
        }
        ((self.weight * flux).max(1e-300).ln() + 2.0 * size, phase)
    }

    /// `ln` of the integral over the energies for each of `betas`, with the `n`
    /// channels as separate semiclassical barriers, up to `top` above the threshold.
    fn ln_semiclassical(&self, n: usize, betas: &[f64], top: f64) -> Vec<f64> {
        let last = self.levels.len() - 1;
        let of_channel = |a: usize| -> Vec<f64> {
            let start = self.levels[0][a].max(self.levels[last][a]);
            let step = (self.threshold + top * WAVENUMBER - start) / COUNTED as f64;
            if step.is_nan() || step <= 0.0 {
                return vec![f64::NEG_INFINITY; betas.len()];
            }
            let passed: Vec<(f64, f64)> = (0..COUNTED)
                .map(|i| {
                    let energy = start + (i as f64 + 0.5) * step;
                    let twice = 2.0 * self.action(a, energy);
                    (energy, -twice.exp().ln_1p())
                })
                .collect();
            (betas.iter())
                .map(|beta| ln_sum(passed.iter().map(|(e, ln)| ln - beta * e)) + step.ln())
                .collect()
        };
        let channels: Vec<Vec<f64>> = (0..n).into_par_iter().map(of_channel).collect();
        (0..betas.len())
            .map(|i| self.weight.ln() + ln_sum(channels.iter().map(|channel| channel[i])))
            .collect()
    }

    /// `∫ √(2(V - E)) ds` of channel `a` where it lies above `energy`, linear between
    /// the grid points.
    fn action(&self, a: usize, energy: f64) -> f64 {
        let area = |x: f64| (2.0 * x.max(0.0)).powf(1.5) / 3.0;
        (self.levels.windows(2))
            .map(|pair| {
                let (from, to) = (pair[0][a] - energy, pair[1][a] - energy);
                let (low, high) = (from.min(to), from.max(to));
                if high <= 0.0 {
                    0.0
                } else if high - low < 1.0e-9 * high {
                    GRID * (2.0 * high).sqrt()
                } else {
                    GRID * (area(high) - area(low)) / (high - low)
                }
            })
            .sum()
    }

    fn spectrum(
        &self,
        n: usize,
        betas: &[f64],
        top: f64,
        former: Option<&Spectrum>,
        known: &[f64],
    ) -> Spectrum {
        let ask = |x: &[f64]| -> Vec<(f64, f64)> {
            x.par_iter()
                .map_init(Work::default, |work, x| {
                    self.transmission(self.threshold + x * WAVENUMBER, n, work)
                })
                .collect()
        };
        let mut x = match former {
            Some(former) => former.x.clone(),
            None => first_energies(top),
        };
        let last = self.levels.len() - 1;
        for level in (self.levels[0][..n].iter()).chain(&self.levels[last][..n]) {
            let opens = (level - self.threshold) / WAVENUMBER;
            if opens > 0.0 {
                let below = geometric(2e-3, 30.0, 14);
                x.extend(below.into_iter().map(|part| opens - part));
            }
        }
        x.retain(|x| (FIRST_ENERGY..top).contains(x));
        x.sort_by(f64::total_cmp);
        x.dedup_by(|b, a| *b - *a < CLOSEST_ENERGIES);
        let answers = ask(&x);
        let mut points: Vec<(f64, f64, f64)> = (x.iter().zip(answers))
            .map(|(x, (ln_n, phase))| (*x, ln_n, phase))
            .collect();
        for _ in 0..60 {
            let split = self.unresolved(&points, betas, known);
            if split.is_empty() || points.len() > MOST_ENERGIES {
                break;
            }
            let answers = ask(&split);
            points.extend((split.iter().zip(answers)).map(|(x, (ln_n, phase))| (*x, ln_n, phase)));
            points.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
        Spectrum {
            threshold: self.threshold,
            x: points.iter().map(|p| p.0).collect(),
            ln_n: points.iter().map(|p| p.1).collect(),
        }
    }

    /// Middles of the intervals that are too wide for the rate. `known` has `ln` of
    /// the integral over the momenta before this one.
    fn unresolved(&self, points: &[(f64, f64, f64)], betas: &[f64], known: &[f64]) -> Vec<f64> {
        let count = points.len();
        let mut rest = vec![0.0_f64; count];
        let mut room = vec![0.0_f64; count - 1];
        for (i, &beta) in betas.iter().enumerate() {
            let shift = -beta * self.threshold;
            let log: Vec<f64> = (points.iter())
                .map(|p| p.1 - beta * p.0 * WAVENUMBER + shift)
                .collect();
            let x: Vec<f64> = points.iter().map(|p| p.0).collect();
            let total =
                ln_integral(&x, &log).max(known.get(i).copied().unwrap_or(f64::NEG_INFINITY));
            for j in 1..count - 1 {
                let part = (x[j + 1] - x[j]) / (x[j + 1] - x[j - 1]);
                let line = part * points[j - 1].1 + (1.0 - part) * points[j + 1].1;
                let off = (points[j].1 - line).abs().min(3.0);
                let width = 0.5 * (x[j + 1] - x[j - 1]) * WAVENUMBER;
                rest[j] = rest[j].max(off * width * (log[j] - total).exp());
            }
            for j in 0..count - 1 {
                let width = (x[j + 1] - x[j]) * WAVENUMBER;
                let most = -beta * x[j] * WAVENUMBER + shift - total;
                room[j] = room[j].max(self.weight * width * most.min(600.0).exp());
            }
        }
        (0..count - 1)
            .filter(|&j| points[j + 1].0 - points[j].0 > 2.0 * CLOSEST_ENERGIES)
            .filter(|&j| {
                let turn = points[j + 1].2 - points[j].2;
                rest[j].max(rest[j + 1]) > ENERGY_TOLERANCE
                    || (turn.abs() > HIDDEN_PHASE && room[j] > HIDDEN_PART)
            })
            .map(|j| 0.5 * (points[j].0 + points[j + 1].0))
            .collect()
    }
}

fn first_energies(top: f64) -> Vec<f64> {
    let mut x = geometric(FIRST_ENERGY, 3.0, 14);
    for (from, to, step) in [
        (4.0, 60.0, 3.0),
        (60.0, 1500.0, 15.0),
        (1500.0, 4000.0, 60.0),
        (4000.0, top, 250.0),
    ] {
        let mut at: f64 = from;
        while at < to {
            x.push(at);
            at += step;
        }
    }
    x
}

fn geometric(from: f64, to: f64, count: usize) -> Vec<f64> {
    (0..count)
        .map(|i| from * (to / from).powf(i as f64 / (count - 1) as f64))
        .collect()
}

fn numerov(kinetic: f64) -> f64 {
    12.0 / (1.0 + GRID * GRID / 6.0 * kinetic) - 10.0
}

/// Factor of the outgoing or decaying wave from one point to the next.
fn outgoing(kinetic: f64) -> Complex<f64> {
    let half = 0.5 * numerov(kinetic);
    if half.abs() < 1.0 {
        Complex::new(half, (1.0 - half * half).sqrt())
    } else {
        let root = (half * half - 1.0).sqrt();
        Complex::new(1.0 / (half + half.signum() * root), 0.0)
    }
}

struct Work {
    green: Vec<Complex<f64>>,
    carried: Vec<Complex<f64>>,
    matrix: Vec<Complex<f64>>,
    half: Vec<Complex<f64>>,
}

impl Default for Work {
    fn default() -> Self {
        let empty = || vec![Complex::new(0.0, 0.0); MOST_CHANNELS * MOST_CHANNELS];
        Self {
            green: empty(),
            carried: empty(),
            matrix: empty(),
            half: empty(),
        }
    }
}

/// Inverse of the leading `n × n` block of `a`, which is overwritten, and the
/// phase of its determinant.
///
/// The imaginary part of `a` is not positive for outgoing waves. Pivots from the
/// diagonal keep that, so the phase of each lies between −π and 0.
fn invert(a: &mut [Complex<f64>], inverse: &mut [Complex<f64>], n: usize) -> f64 {
    inverse[..n * n].fill(Complex::new(0.0, 0.0));
    for i in 0..n {
        inverse[i * n + i] = Complex::new(1.0, 0.0);
    }
    let mut phase = 0.0;
    let mut done = [false; MOST_CHANNELS];
    for _ in 0..n {
        let size = |k: usize| a[k * n + k].norm_sqr();
        let Some(k) = (0..n)
            .filter(|&k| !done[k])
            .max_by(|&i, &j| size(i).total_cmp(&size(j)))
        else {
            break;
        };
        done[k] = true;
        let pivot = a[k * n + k];
        phase += Complex::new(pivot.re, -pivot.im.abs()).arg();
        let scale = pivot.inv();
        for j in 0..n {
            a[k * n + j] *= scale;
            inverse[k * n + j] *= scale;
        }
        for i in (0..n).filter(|&i| i != k) {
            let factor = a[i * n + k];
            for j in 0..n {
                let (x, y) = (a[k * n + j], inverse[k * n + j]);
                a[i * n + j] -= factor * x;
                inverse[i * n + j] -= factor * y;
            }
        }
    }
    phase
}

/// Two-dimensional oscillator of one angular momentum in functions of frequency
/// `scale`.
pub(crate) struct Radial {
    kinetic: Vec<f64>,
    square: Vec<f64>,
    fourth: Vec<f64>,
}

impl Radial {
    /// The first `n` functions.
    pub(crate) fn new(l: usize, scale: f64, n: usize) -> Self {
        let entry = |i: usize, j: usize| -> f64 {
            if i == j {
                (2 * i + l + 1) as f64 / scale
            } else if i.abs_diff(j) == 1 {
                let k = i.max(j) as f64;
                -(k * (k + l as f64)).sqrt() / scale
            } else {
                0.0
            }
        };
        let mut out = Self {
            kinetic: vec![0.0; n * n],
            square: vec![0.0; n * n],
            fourth: vec![0.0; n * n],
        };
        for i in 0..n {
            for j in 0..n {
                out.square[i * n + j] = entry(i, j);
                out.fourth[i * n + j] = (i.saturating_sub(1)..=i + 1)
                    .map(|k| entry(i, k) * entry(k, j))
                    .sum();
                let level = if i == j {
                    scale * (2 * i + l + 1) as f64
                } else {
                    0.0
                };
                out.kinetic[i * n + j] = level - 0.5 * scale * scale * entry(i, j);
            }
        }
        out
    }

    pub(crate) fn hamiltonian(&self, square: f64, fourth: f64) -> Vec<f64> {
        (self.kinetic.iter().zip(&self.square).zip(&self.fourth))
            .map(|((t, r2), r4)| t + square * r2 + fourth * r4)
            .collect()
    }
}

/// `ln N` of one angular momentum over the energies `x` above its threshold, in
/// cm⁻¹.
struct Spectrum {
    threshold: f64,
    x: Vec<f64>,
    ln_n: Vec<f64>,
}

impl Spectrum {
    /// `ln ∫ N e^{−βE} dE`, `E` from the saddle.
    fn ln_integral(&self, beta: f64) -> f64 {
        let log: Vec<f64> = (self.x.iter().zip(&self.ln_n))
            .map(|(x, ln_n)| ln_n - beta * x * WAVENUMBER)
            .collect();
        ln_integral(&self.x, &log) - beta * self.threshold
    }
}

fn ln_sum(values: impl Iterator<Item = f64> + Clone) -> f64 {
    let top = values.clone().fold(f64::NEG_INFINITY, f64::max);
    top + values.map(|v| (v - top).exp()).sum::<f64>().ln()
}

/// `ln ∫ e^y dE` of a `y` that is linear between the points `x`, in cm⁻¹.
fn ln_integral(x: &[f64], y: &[f64]) -> f64 {
    let top = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = (x.windows(2).zip(y.windows(2)))
        .map(|(x, y)| {
            let rise = y[1] - y[0];
            let mean = if rise.abs() < 1e-8 {
                1.0
            } else {
                rise.exp_m1() / rise
            };
            (y[0] - top).exp() * mean * (x[1] - x[0]) * WAVENUMBER
        })
        .sum();
    top + sum.ln()
}

/// The largest part of the rate in a window of [`WINDOW`], and the middle of that
/// window above the lowest threshold.
fn richest_window(spectra: &[Spectrum], beta: f64) -> (f64, f64) {
    let lowest = (spectra.iter().map(|s| s.threshold)).fold(f64::INFINITY, f64::min);
    let mut x: Vec<f64> = (spectra.iter())
        .flat_map(|s| {
            let shift = (s.threshold - lowest) / WAVENUMBER;
            s.x.iter().map(move |x| x + shift)
        })
        .collect();
    x.sort_by(f64::total_cmp);
    x.dedup();
    let mut log: Vec<Vec<f64>> = Vec::with_capacity(spectra.len());
    for s in spectra {
        let shift = (s.threshold - lowest) / WAVENUMBER;
        let mut i = 0;
        log.push(
            x.iter()
                .map(|at| {
                    let at = at - shift;
                    if at < s.x[0] || at > s.x[s.x.len() - 1] {
                        return f64::NEG_INFINITY;
                    }
                    while i + 2 < s.x.len() && s.x[i + 1] < at {
                        i += 1;
                    }
                    let part = (at - s.x[i]) / (s.x[i + 1] - s.x[i]);
                    s.ln_n[i] * (1.0 - part) + s.ln_n[i + 1] * part
                })
                .collect(),
        );
    }
    let total: Vec<f64> = (0..x.len())
        .map(|i| {
            let open = log.iter().map(|l| l[i]).filter(|l| l.is_finite());
            ln_sum(open) - beta * x[i] * WAVENUMBER
        })
        .collect();
    let top = total.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = vec![0.0; x.len()];
    for i in 1..x.len() {
        let mean = 0.5 * ((total[i - 1] - top).exp() + (total[i] - top).exp());
        sum[i] = sum[i - 1] + mean * (x[i] - x[i - 1]);
    }
    let whole = sum[sum.len() - 1];
    let mut best = (0.0, 0.0);
    let mut end = 0;
    for start in 0..x.len() {
        let to = x[start] + WINDOW;
        while end + 1 < x.len() && x[end + 1] <= to {
            end += 1;
        }
        let beyond = match x.get(end + 1) {
            Some(next) => (sum[end + 1] - sum[end]) * (to - x[end]) / (next - x[end]),
            None => 0.0,
        };
        let part = (sum[end] + beyond - sum[start]) / whole;
        if part > best.0 {
            best = (part, x[start] + 0.5 * WINDOW);
        }
    }
    best
}

/// The rate over the channels of `path` at each of `betas`, with one more channel
/// until it no longer changes.
pub(crate) fn channel_rates(path: &BendPath, betas: &[f64]) -> Result<Vec<ChannelRate>, SiError> {
    let profile = path.profile()?;
    let mut momenta: Vec<Momentum> = Vec::new();
    let mut spectra: Vec<Spectrum> = Vec::new();
    let mut former: Option<Vec<f64>> = None;
    let mut steps = vec![f64::INFINITY; betas.len()];
    let highest = profile.potential.iter().zip(&profile.bend);
    let highest = highest
        .map(|(v, w2)| v + w2.max(0.0).sqrt())
        .fold(f64::NEG_INFINITY, f64::max);
    let mut channels = LEAST_CHANNELS;
    let values = loop {
        let mut sums = vec![f64::NEG_INFINITY; betas.len()];
        let mut found: Vec<Spectrum> = Vec::new();
        for l in 0..MOST_MOMENTA {
            if momenta.len() == l {
                momenta.push(Momentum::new(&profile, l, 0.55 * path.bend)?);
            }
            let momentum = &momenta[l];
            let top = top_above(momentum, highest);
            let spectrum = momentum.spectrum(channels, betas, top, spectra.get(l), &sums);
            let mut small = l > 0;
            for (sum, &beta) in sums.iter_mut().zip(betas) {
                let more = spectrum.ln_integral(beta);
                *sum = ln_sum([*sum, more].into_iter());
                small &= more - *sum < LAST_MOMENTUM.ln();
            }
            found.push(spectrum);
            if small {
                break;
            }
        }
        spectra = found;
        if sums.iter().any(|sum| !sum.is_finite()) {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("rate over the bend channels"),
            });
        }
        if let Some(former) = &former {
            steps = sums
                .iter()
                .zip(former)
                .map(|(a, b)| (a - b).abs())
                .collect();
        }
        let settled = steps.iter().all(|step| *step < CONVERGED);
        if channels == MOST_CHANNELS || (channels > LEAST_CHANNELS && settled) {
            break sums;
        }
        former = Some(sums);
        channels += 1;
    };
    let counts: Vec<Vec<f64>> = (momenta[..spectra.len()].iter())
        .map(|momentum| momentum.ln_semiclassical(channels, betas, top_above(momentum, highest)))
        .collect();
    Ok((betas.iter().zip(values).zip(steps))
        .enumerate()
        .map(|(i, ((&beta, value), step))| {
            let (share, energy) = richest_window(&spectra, beta);
            let bend = 2.0 * (2.0 * (0.5 * beta * path.bend).sinh()).ln();
            ChannelRate {
                ln_kappa: beta.ln() + value + beta * path.others + bend,
                step,
                share,
                energy,
                channels,
                wave: value - ln_sum(counts.iter().map(|count| count[i])),
            }
        })
        .collect())
}

/// Highest energy above the threshold of `momentum` that the rate needs, in cm⁻¹.
fn top_above(momentum: &Momentum, highest: f64) -> f64 {
    ((highest - momentum.threshold) / WAVENUMBER).max(0.0) + ABOVE_BARRIER
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pes::{DirectionalProduct, PesDeriv};

    const KELVIN: f64 = 3.166_811_563_455_6e-6;

    /// Moments about the given axes of the laboratory.
    fn about(moments: [f64; 3], axes: [usize; 3]) -> Turns {
        Turns {
            moments,
            axes: axes.map(|k| [0, 1, 2].map(|i| if i == k { 1.0 } else { 0.0 })),
        }
    }

    /// A path of 240 on both sides from its potential, the squared frequency of its
    /// bend and the quartic term.
    fn path(energy: impl Fn(f64) -> f64, bend: impl Fn(f64) -> (f64, f64)) -> BendPath {
        let stations: Vec<Station> = (-60..=60)
            .map(|k| {
                let s = 4.0 * k as f64;
                let (w2, quartic) = bend(s);
                Station {
                    s,
                    energy: energy(s) - energy(0.0),
                    slope: (energy(s + 1e-3) - energy(s - 1e-3)) / 2e-3,
                    others: 0.0,
                    bend: w2,
                    quartic,
                    beside: Some(Beside::default()),
                    softest: w2,
                    lowest: 0.0,
                    turns: about([1.0; 3], [0, 1, 2]),
                }
            })
            .collect();
        BendPath {
            crossover: 0.0,
            bend: bend(0.0).0.sqrt(),
            others: 0.0,
            ends: [&stations[0], &stations[stations.len() - 1]]
                .map(|end| path_end(end, energy(0.0), &about([1.0; 3], [0, 1, 2])).unwrap()),
            shapes: Default::default(),
            stations,
        }
    }

    #[test]
    fn a_resonance_of_the_bend_carries_the_exact_rate() -> Result<(), SiError> {
        // The bend is stiff beside the barrier, so that a level stands between two
        // barriers. The exact rates come from close-coupling with all channels.
        let path = path(
            |s| 0.018 * (-(s / 27.987_511_14).powi(2)).exp(),
            |s| {
                let t = (s / 44.780_017_82).tanh().powi(2);
                let half = 4.561_013_95e-6 - 1.217_066_19e-5 * t + 7.785_071_60e-6 * t * t;
                (2.0 * half, 1.5e-10 * (1.0 - t))
            },
        );
        let betas = [150.0, 60.0].map(|kelvin| 1.0 / (KELVIN * kelvin));
        let rates = channel_rates(&path, &betas)?;
        for (rate, exact) in rates.iter().zip([23.480, 83.880]) {
            assert!((rate.ln_kappa - exact).abs() < 0.1, "{rate:?} for {exact}");
            assert!(rate.share > 0.9, "{rate:?}");
            assert!(rate.step < CONVERGED, "{rate:?}");
        }
        Ok(())
    }

    #[test]
    fn the_orbit_along_the_path_is_that_of_the_barrier() {
        let (height, width) = (0.018, 30.0);
        let barrier = |s: f64| height / (s / width).cosh().powi(2);
        let path = path(barrier, |_| (1.0e-6, 0.0));
        // The energy of the orbit of period β of 1/cosh² is known, and so is its course.
        let beta = 1.0 / (KELVIN * 150.0);
        let energy = 2.0 * (PI * width / beta).powi(2);
        let top = (height / energy - 1.0).sqrt();
        let places = path.half_orbit(beta).expect("an orbit");
        for (j, place) in places.iter().enumerate() {
            let phase = PI * (j as f64 + 0.5) / HALF as f64;
            let exact = -width * (top * phase.cos()).asinh();
            assert!((place - exact).abs() < 0.1, "{j}: {place} for {exact}");
        }
        // The path ends before the orbit of a very low temperature does.
        assert!(path.half_orbit(1.0 / (KELVIN * 5.0)).is_none());
    }

    #[test]
    fn the_states_left_out_need_a_known_bend() {
        let barrier = |s: f64| 0.018 / (s / 30.0).cosh().powi(2);
        let beta = 1.0 / (KELVIN * 150.0);
        let part = |quartic: fn(f64) -> f64| {
            let path = path(barrier, |s| (1.8e-6, quartic(s)));
            path.states_left_out(beta).map(|part| part.own)
        };
        let along = part(|s| 3.0e-9 * (-(s / 40.0).powi(2)).exp()).expect("a part");
        let whole = part(|_| 3.0e-9).expect("a part");
        assert!(0.05 < along && along < whole, "{along} {whole}");
        // A negative quartic term has nothing that makes the rate too high.
        let beside = part(|s| if s.abs() < 20.0 { 3.0e-9 } else { -3.0e-9 });
        let near = beside.expect("a part");
        assert!(0.0 < near && near < whole, "{near} {whole}");
        assert!(part(|_| -3.0e-9).expect("a part") < 1e-3);
        // Nothing holds an unstable bend with such a term, and the saddle has the value.
        let unbound = path(barrier, |s| {
            let turned = s.abs() > 20.0;
            (
                if turned { -1.0e-6 } else { 1.8e-6 },
                if turned { -3.0e-9 } else { 3.0e-9 },
            )
        });
        let saddle = unbound.states_left_out(beta).expect("a part").own;
        assert!((saddle - whole).abs() < 1e-9);
    }

    #[test]
    fn a_bend_that_stays_the_same_leaves_the_rate_of_the_barrier() -> Result<(), SiError> {
        let (height, width) = (0.018, 30.0);
        let w2 = (300.0 * WAVENUMBER).powi(2);
        let path = path(|s| height / (s / width).cosh().powi(2), |_| (w2, 0.0));
        let beta = 1.0 / (KELVIN * 200.0);
        let rate = channel_rates(&path, &[beta])?[0];
        // Transmission of the barrier 1/cosh² at each energy.
        let shape = PI * (2.0 * height * width * width - 0.25).sqrt();
        let step = 1e-6;
        let integral: f64 = (1..60_000)
            .map(|k| {
                let energy = k as f64 * step;
                let free = (PI * width * (2.0 * energy).sqrt()).sinh().powi(2);
                free / (free + shape.cosh().powi(2)) * (-beta * (energy - height)).exp()
            })
            .sum();
        let exact = (beta * integral * step).ln();
        assert!((rate.ln_kappa - exact).abs() < 0.05, "{rate:?} for {exact}");
        assert!(rate.share < 0.05, "{rate:?}");
        // Channels without coupling differ from separate barriers by the wave alone,
        // here the known difference between the exact and the semiclassical barrier.
        let semiclassical: f64 = (1..60_000)
            .map(|k| {
                let energy = k as f64 * step;
                let action = 2.0 * PI * width * ((2.0 * height).sqrt() - (2.0 * energy).sqrt());
                (-beta * (energy - height)).exp() / (1.0 + action.exp())
            })
            .sum();
        let wave = exact - (beta * semiclassical * step).ln();
        assert!((rate.wave - wave).abs() < 0.01, "{rate:?} for {wave}");
        Ok(())
    }

    #[test]
    fn a_rotation_gives_its_energy_as_far_as_the_moment_grows() -> Result<(), SiError> {
        let end = |softest: f64, turns: Turns| {
            let station = Station {
                s: 0.0,
                energy: -0.02,
                slope: 0.0,
                others: 0.004,
                bend: 1.0e-6,
                quartic: 0.0,
                beside: None,
                softest,
                lowest: softest,
                turns,
            };
            path_end(&station, 0.1, &about([1.0, 2.0, 4.0], [0, 1, 2]))
        };
        let bound = end(1.0e-6, about([2.0, 2.0, 3.0], [0, 1, 2]))?;
        assert!((bound.level_hartree - 0.085).abs() < 1e-15, "{bound:?}");
        assert!((bound.free_rotations - 0.5).abs() < 1e-14, "{bound:?}");
        assert!(bound.well);
        assert_eq!(bound.level_bar_hartree, WAVENUMBER);
        let separate = end(1.0e-9, about([2.0, 1.0e4, 1.0e4], [0, 1, 2]))?;
        assert_eq!(separate.free_rotations, 3.0);
        assert!(!separate.well);
        assert_eq!(separate.level_bar_hartree, 30.0 * WAVENUMBER);
        // A linear saddle has two rotations.
        let station = &path(|_| 0.0, |_| (1.0e-6, 0.0)).stations[0];
        let linear = path_end(station, 0.0, &about([0.0, 1.0, 1.0], [0, 1, 2]))?;
        assert!(linear.free_rotations < 1e-14, "{linear:?}");
        // The moment about the first axis grows past the second, which stays.
        let crossed = end(1.0e-6, about([2.0, 4.0, 5.0], [1, 0, 2]))?;
        assert!((crossed.free_rotations - 0.95).abs() < 1e-14, "{crossed:?}");
        // No energy can turn a linear end about its own axis.
        let straight = end(1.0e-6, about([0.0, 4.0, 8.0], [0, 1, 2]))?;
        assert!((straight.free_rotations - 1.0).abs() < 1e-9, "{straight:?}");
        Ok(())
    }

    #[test]
    fn the_axes_of_a_symmetric_saddle_can_be_chosen_freely() -> Result<(), SiError> {
        for (moments, end, free) in [
            // One of the two equal moments grows and the other shrinks.
            ([1.0, 1.0, 2.0], [0.5, 2.0, 2.5], 0.5 + 0.2),
            ([0.0, 1.0, 1.0], [0.5, 2.0, 0.5], 0.5),
        ] {
            let at_end = about(end, [0, 1, 2]);
            for turn in [0.0_f64, 0.3, 0.8, 1.5] {
                let mut saddle = about(moments, [0, 1, 2]);
                let first = if moments[0] == moments[1] { 0 } else { 1 };
                saddle.axes[first] = [0.0; 3];
                saddle.axes[first + 1] = [0.0; 3];
                saddle.axes[first][first] = turn.cos();
                saddle.axes[first][first + 1] = turn.sin();
                saddle.axes[first + 1][first] = -turn.sin();
                saddle.axes[first + 1][first + 1] = turn.cos();
                let found = saddle.released(&at_end)?;
                assert!((found - free).abs() < 1e-13, "{moments:?} {turn}: {found}");
            }
        }
        Ok(())
    }

    #[test]
    fn a_quartic_between_two_positive_ones_is_positive() -> Result<(), SiError> {
        // Quartic and bend of H + CH4 beside the saddle.
        let mut path = path(|_| 0.0, |_| (1.0e-6, 1.1e-10));
        for (station, (quartic, bend)) in path.stations[53..].iter_mut().step_by(2).zip([
            (1.07e-10, -1.9e-6),
            (8.3e-12, 8.4e-7),
            (2.0e-11, 4.3e-6),
            (3.0e-10, 6.1e-6),
        ]) {
            (station.quartic, station.bend) = (quartic, bend);
        }
        path.stations = path.stations.iter().skip(1).step_by(2).cloned().collect();
        let profile = path.profile()?;
        assert!(profile.quartic.iter().all(|c| *c >= 8.3e-12));
        Ok(())
    }

    /// The errors of the points can end one side a grid point later.
    #[test]
    fn a_symmetric_path_stays_so_with_one_more_point_on_a_side() {
        let of = |bend: [f64; 5]| Profile {
            potential: vec![0.0, 2.0, 3.0, 2.0, 0.0],
            bend: bend.to_vec(),
            quartic: vec![1.0; 5],
        };
        let near = 1.0e-6 * (1.0 + 1.0e-6);
        let mut even = of([1.0e-6, 1.0e-6, 4.0e-6, near, 1.0e-6]);
        even.potential.insert(0, 0.0);
        even.bend.insert(0, 1.0e-6);
        even.quartic.insert(0, 1.0);
        even.take_mirror(3);
        assert_eq!(even.potential, [0.0, 2.0, 3.0, 2.0, 0.0]);
        assert_eq!(even.bend[1].to_bits(), even.bend[3].to_bits());
        assert_eq!(even.quartic.len(), 5);

        let mut odd = of([1.0e-6, 1.0e-6, 4.0e-6, 2.0e-6, 1.0e-6]);
        odd.take_mirror(2);
        assert_eq!(odd.bend[3], 2.0e-6);
    }

    #[test]
    fn a_negative_quartic_is_refused_with_its_reason() {
        let refusal = |w2: f64, dip: f64| {
            let path = path(
                |s| 0.018 / (s / 30.0).cosh().powi(2),
                |s| {
                    let near = (-((s - 60.0) / 20.0).powi(2)).exp();
                    (6.0e-6 + (w2 - 6.0e-6) * near, 1.5e-10 - dip * near)
                },
            );
            let rates = channel_rates(&path, &[1.0 / (KELVIN * 100.0)]);
            rates.err().map(|error| error.to_string())
        };
        assert_eq!(refusal(-1.0e-6, 0.0), None);
        for w2 in [-1.0e-6, 1.0e-6] {
            let reason = refusal(w2, 1.7e-10).expect("a refusal");
            assert!(reason.contains("quartic"), "{reason}");
        }
    }

    /// A barrier along `x[0]` whose valley leaves the axis by `17 sech²(x / 45)`,
    /// with a stiff mode across it and a bend that stays the same.
    struct CurvedValley;

    impl CurvedValley {
        const STIFF: f64 = 2500.0 * WAVENUMBER;
        const BEND: f64 = 400.0 * WAVENUMBER;

        /// `height sech²(x / width)` with two derivatives.
        fn hump(height: f64, width: f64, x: f64) -> [f64; 3] {
            let (t, f) = ((x / width).tanh(), height / (x / width).cosh().powi(2));
            let second = (6.0 * t * t - 2.0) * f / (width * width);
            [f, -2.0 * t * f / width, second]
        }
    }

    impl Pes for CurvedValley {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, _: u8) -> PesDeriv {
            assert_eq!((n_geom, n_dof), (1, 4));
            let (barrier, valley) = (
                Self::hump(0.024, 28.0, xs[0]),
                Self::hump(17.0, 45.0, xs[0]),
            );
            let (off, w2, b2) = (xs[1] - valley[0], Self::STIFF.powi(2), Self::BEND.powi(2));
            let across = 0.5 * w2 * off * off + 0.5 * b2 * (xs[2] * xs[2] + xs[3] * xs[3]);
            PesDeriv {
                energy: vec![barrier[0] + across],
                gradient: Some(vec![
                    barrier[1] - w2 * off * valley[1],
                    w2 * off,
                    b2 * xs[2],
                    b2 * xs[3],
                ]),
                hessian: None,
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let (barrier, valley) = (Self::hump(0.024, 28.0, x[0]), Self::hump(17.0, 45.0, x[0]));
            let (off, w2, b2) = (x[1] - valley[0], Self::STIFF.powi(2), Self::BEND.powi(2));
            let along = barrier[2] + w2 * (valley[1].powi(2) - off * valley[2]);
            Ok(DirectionalProduct {
                value: vec![
                    along * v[0] - w2 * valley[1] * v[1],
                    w2 * (v[1] - valley[1] * v[0]),
                    b2 * v[2],
                    b2 * v[3],
                ],
                cubic: vec![0.0; 4],
                quartic: vec![0.0; 4],
                ops: 4,
                scale: w2,
            })
        }
    }

    #[test]
    fn a_pair_within_one_reactant_is_not_the_bend() {
        // An atom above a ring of three. One pair deforms the ring, the other tilts it.
        let mut x = vec![0.0, 0.0, 3.0];
        let (mut deformed, mut tilted) = (
            [vec![0.0; 12], vec![0.0; 12]],
            [vec![0.0; 12], vec![0.0; 12]],
        );
        for atom in 1..4 {
            let (sin, cos) = (2.0 * PI * atom as f64 / 3.0).sin_cos();
            x.extend([cos, sin, 0.0]);
            deformed[0][3 * atom..3 * atom + 2].copy_from_slice(&[cos, -sin]);
            deformed[1][3 * atom..3 * atom + 2].copy_from_slice(&[sin, cos]);
            tilted[0][3 * atom + 2] = cos;
            tilted[1][3 * atom + 2] = sin;
        }
        let system = ColdSystem {
            masses: &[1_836.0; 12],
            x_ts: &x,
            e_ts: 0.0,
            molecule: true,
            periodic: false,
        };
        // The part of the tilt in the lower and in the stiffer pair.
        let found = |parts: [f64; 2], reactants: Option<[&[usize]; 2]>| {
            let mut modes = vec![vec![0.0; 12]];
            for part in parts {
                for (a, b) in deformed.iter().zip(&tilted) {
                    let unit = |v: &[f64], of: f64| (of / dot(v, v)).sqrt();
                    let (of_a, of_b) = (unit(a, 1.0 - part), unit(b, part));
                    modes.push(a.iter().zip(b).map(|(a, b)| of_a * a + of_b * b).collect());
                }
            }
            bend_pair(&system, reactants, &[-1.0, 1.0, 1.0, 2.0, 2.0], |k| {
                &modes[k]
            })
        };
        let named: Option<[&[usize]; 2]> = Some([&[0], &[1, 2, 3]]);
        assert_eq!(found([0.0, 1.0], named), Some(3));
        assert_eq!(found([0.0, 1.0], None), Some(1));
        assert_eq!(found([0.26, 0.74], named), Some(1));
        assert_eq!(found([0.0, 0.4], named), Some(1));
    }

    #[test]
    fn a_stiff_mode_keeps_its_zero_point_where_a_curved_path_is_level() -> Result<(), SiError> {
        let system = ColdSystem {
            masses: &[1.0; 4],
            x_ts: &[0.0, 17.0, 0.0, 0.0],
            e_ts: 0.024,
            molecule: false,
            periodic: false,
        };
        let beta = 1.0 / (KELVIN * 100.0);
        let path = bend_path(&mut CurvedValley, &system, None, beta)?.expect("a path");
        for station in &path.stations {
            let bent = station.others / (0.5 * CurvedValley::STIFF);
            assert!((0.99..1.06).contains(&bent), "{bent} at {}", station.s);
        }
        let ends = [&path.stations[0], &path.stations[path.stations.len() - 1]];
        assert!(ends.iter().all(|end| end.s.abs() > 150.0), "{ends:?}");
        let zero_point = 0.5 * CurvedValley::STIFF + CurvedValley::BEND;
        for end in path.ends() {
            let off = (end.level_hartree - zero_point) / WAVENUMBER;
            assert!(off.abs() < 2.0 && !end.well, "{off} {end:?}");
        }
        Ok(())
    }

    /// A barrier with a bend that takes a stiff bond along by `0.003` of its square and
    /// changes the squared frequency of the bond by `stiffer` times its square.
    struct BondAlongTheBend {
        stiffer: f64,
    }

    impl BondAlongTheBend {
        const BOND: f64 = 4000.0 * WAVENUMBER;
        const TAKEN: f64 = 0.003;

        fn gradient(&self, x: &[f64]) -> (f64, Vec<f64>) {
            let barrier = CurvedValley::hump(0.024, 28.0, x[0]);
            let square = x[2] * x[2] + x[3] * x[3];
            let off = x[1] - Self::TAKEN * square;
            let bond = Self::BOND.powi(2) * (1.0 + self.stiffer * square);
            let turn = CurvedValley::BEND.powi(2) + Self::BOND.powi(2) * self.stiffer * off * off
                - 2.0 * Self::TAKEN * bond * off;
            let energy =
                barrier[0] + 0.5 * bond * off * off + 0.5 * CurvedValley::BEND.powi(2) * square;
            let gradient = vec![barrier[1], bond * off, turn * x[2], turn * x[3]];
            (energy, gradient)
        }
    }

    impl Pes for BondAlongTheBend {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, _: u8) -> PesDeriv {
            assert_eq!((n_geom, n_dof), (1, 4));
            let (energy, gradient) = self.gradient(xs);
            PesDeriv {
                energy: vec![energy],
                gradient: Some(gradient),
                hessian: None,
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let step = 1e-3;
            let at = |part: f64| {
                let moved: Vec<f64> = x.iter().zip(v).map(|(x, v)| x + part * v).collect();
                self.gradient(&moved).1
            };
            let (up, down) = (at(step), at(-step));
            Ok(DirectionalProduct {
                value: (up.iter().zip(&down))
                    .map(|(up, down)| (up - down) / (2.0 * step))
                    .collect(),
                cubic: vec![0.0; 4],
                quartic: vec![0.0; 4],
                ops: 2,
                scale: Self::BOND.powi(2),
            })
        }
    }

    #[test]
    fn a_bond_that_changes_along_the_bend_is_seen_on_the_whole_path() -> Result<(), SiError> {
        let system = ColdSystem {
            masses: &[1.0; 4],
            x_ts: &[0.0; 4],
            e_ts: 0.024,
            molecule: false,
            periodic: false,
        };
        let beta = 1.0 / (KELVIN * 150.0);
        let part = |stiffer: f64| -> Result<f64, SiError> {
            let path = bend_path(&mut BondAlongTheBend { stiffer }, &system, None, beta)?;
            let path = path.expect("a path");
            // Half the change of the frequency is the energy of a cold bond, which also
            // turns with the bend.
            let known = (0.25 * stiffer + BondAlongTheBend::TAKEN.powi(2)) * BondAlongTheBend::BOND;
            for station in &path.stations {
                let change = station.beside.as_ref().expect("a bond").change(beta);
                assert!(
                    (change - known).abs() < 0.1 * known.abs() + 2e-8,
                    "{change:e} for {known:e} at {}",
                    station.s
                );
            }
            let left = path.states_left_out(beta).expect("a part");
            Ok(left.beside.expect("what the bond adds"))
        };
        let (softer, same, stiffer) = (part(-1.0e-4)?, part(0.0)?, part(1.0e-4)?);
        assert!(
            softer < -0.05 && same > 0.05 && stiffer > 2.0 * same,
            "{softer} {same} {stiffer}"
        );
        Ok(())
    }

    #[test]
    fn a_bend_that_is_lost_on_the_path_has_no_part_beside_it() {
        let barrier = |s: f64| 0.018 / (s / 30.0).cosh().powi(2);
        let beta = 1.0 / (KELVIN * 150.0);
        let mut path = path(barrier, |_| (1.8e-6, 3.0e-9));
        let known = path.states_left_out(beta).expect("a part");
        assert_eq!(known.beside, Some(0.0));
        for station in path.stations.iter_mut().filter(|p| p.s.abs() < 10.0) {
            station.beside = None;
        }
        let lost = path.states_left_out(beta).expect("a part");
        assert_eq!((lost.own, lost.beside), (known.own, None));
    }

    #[test]
    fn the_phase_of_a_determinant_is_counted_beyond_a_turn() {
        let n = 3;
        let at = |re: f64, im: f64| Complex::new(re, im);
        let matrix = [
            at(-2.0, -0.1),
            at(0.3, 0.0),
            at(0.1, -0.05),
            at(0.3, 0.0),
            at(-1.5, -0.2),
            at(0.2, 0.0),
            at(0.1, -0.05),
            at(0.2, 0.0),
            at(-1.0, -0.3),
        ];
        let mut work = matrix;
        let mut inverse = [at(0.0, 0.0); 9];
        let phase = invert(&mut work, &mut inverse, n);
        assert!((-3.0 * PI..-2.0 * PI).contains(&phase), "{phase}");
        for i in 0..n {
            for j in 0..n {
                let entry: Complex<f64> =
                    (0..n).map(|k| matrix[i * n + k] * inverse[k * n + j]).sum();
                let unit = if i == j { 1.0 } else { 0.0 };
                assert!((entry - unit).norm() < 1e-14, "{i} {j} {entry}");
            }
        }
    }
}
