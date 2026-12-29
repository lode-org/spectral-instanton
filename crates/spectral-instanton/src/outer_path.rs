//! The path from a saddle down to the separate species on either side.
//!
//! The orbit of a cold rate ends where the barrier has the energy of the
//! reactants. How a slow reactant gets there depends on the potential beyond:
//! shallow wells reflect and trap it. The path runs through them and ends where
//! the potential is flat.
//!
//! It goes down by steepest descent, which stops in a well. From there on it
//! moves the two species apart and lets everything else relax. A path that
//! leaves a ridge would not come back to it, so a mode of negative curvature
//! across the path stays where it is by symmetry.
//!
//! The potential of the motion along the path has the zero-point energy of the
//! modes across it. Far out, those that turn one species against the other
//! become free rotations. The harmonic zero-point energy `ω/2` of such a mode
//! falls too slowly there, and a free rotor has the mean of the potential over
//! its orientations instead. The lowest level lies below both.

use crate::error::SiError;
use crate::linalg::eigh;
use crate::pes::Pes;
use crate::spectral::{self, ExternalMotion};
use crate::ColdSystem;

/// Most stations of one side.
const MOST_STATIONS: usize = 90;
/// Largest miss of the quadratic model over one step, in quantum energies and as
/// a part of the height above the level. The path between two stations comes
/// from values, slopes and curvatures and is far closer than that.
const STEP_MISS: [f64; 2] = [0.1, 0.01];
/// What the potential may still change beyond the end, in quantum energies.
const FLAT: f64 = 0.01;
/// The longest bond between two species against the longest within one.
const APART: f64 = 1.5;
/// Quantum energies above the level from which on a rising path has left the
/// separate species for good.
const HIGH: f64 = 10.0;
/// Quantum energies below the level from which on no wave is reflected. Over the
/// width of the barrier the phase of the wave is the square root of this, and
/// the reflection falls with the exponential of `2π` times it.
const DEEP: f64 = 5.0;
/// Part of its last frequency below which a mode across the path counts as soft
/// beside the barrier.
const SOFTENS: f64 = 0.75;
/// Relaxations across the path at one distance.
const MOST_RELAXATIONS: usize = 12;

/// The path at one distance `s` from the saddle, in mass-weighted length.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Station {
    pub s: f64,
    pub energy: f64,
    pub slope: f64,
    pub curvature: f64,
    /// Zero-point energy across the path.
    pub zero_point: f64,
    /// The most that `zero_point` is known to.
    pub doubt: f64,
    /// What the zero-point energy gains when the modes that are soft beside the
    /// barrier keep at least their last frequency.
    pub held: f64,
    /// The same for all other modes. Here [`Station::zero_point`] is the best
    /// value, and this only shows what depends on it.
    pub dips: f64,
    /// `1/2I` of the whole system about an axis across its longest one. Zero
    /// where it cannot turn.
    pub rotation: f64,
}

impl Station {
    pub fn total(&self) -> f64 {
        self.energy + self.zero_point
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum End {
    /// Separate species, with the energy that the potential goes to.
    Flat(f64),
    /// So far below the level that a wave of that energy goes on as it is.
    Deep,
}

#[derive(Clone, Debug)]
pub(crate) struct Side {
    pub stations: Vec<Station>,
    pub end: End,
}

/// What sets the scale of the steps.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Scale {
    /// The lowest level of the reactants on the scale of the surface.
    pub level: f64,
    /// Energy below which the wave outside is not semiclassical.
    pub quantum: f64,
    /// Width of the barrier in mass-weighted length.
    pub width: f64,
}

/// A mode that softens beside the barrier makes a well of zero-point energy.
/// Its excited states have deeper wells, and the slow wave couples to them.
/// `frequencies` are in falling order at each station. Those at the bottom can
/// belong to turns that the last station has no frequency for.
fn hold(stations: &mut [Station], frequencies: &[Vec<f64>]) {
    let Some(last) = frequencies.last() else {
        return;
    };
    for (i, end) in last.iter().enumerate() {
        let at = |own: &Vec<f64>| own.get(i).copied().unwrap_or(0.0);
        let soft = frequencies.iter().any(|own| at(own) < SOFTENS * end);
        for (station, own) in stations.iter_mut().zip(frequencies) {
            let fall = 0.5 * (end - at(own)).max(0.0);
            if soft {
                station.held += fall;
            } else {
                station.dips += fall;
            }
        }
    }
}

struct Walker<'a, P> {
    pes: &'a mut P,
    masses: &'a [f64],
    root: Vec<f64>,
    motion: ExternalMotion,
    /// Of every station, see [`hold`].
    frequencies: Vec<Vec<f64>>,
    scale: Scale,
}

/// Energy, gradient and Hessian in mass-weighted coordinates without the rigid
/// motions.
struct Local {
    q: Vec<f64>,
    energy: f64,
    gradient: Vec<f64>,
    hessian: Vec<f64>,
}

/// The two species of a molecule that has come apart.
struct Pair {
    first: Vec<bool>,
    /// Unit vector in mass-weighted coordinates that moves them apart.
    apart: Vec<f64>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn normalized(mut v: Vec<f64>) -> Vec<f64> {
    let norm = dot(&v, &v).sqrt();
    for value in &mut v {
        *value /= norm;
    }
    v
}

fn apply(hessian: &[f64], v: &[f64]) -> Vec<f64> {
    hessian
        .chunks_exact(v.len())
        .map(|row| dot(row, v))
        .collect()
}

/// Take `directions`, orthonormal, out of a symmetric matrix.
fn without(hessian: &[f64], directions: &[Vec<f64>], d: usize) -> Vec<f64> {
    let mut out = hessian.to_vec();
    for v in directions {
        let image = apply(&out, v);
        let own = dot(v, &image);
        for i in 0..d {
            for j in 0..d {
                out[i * d + j] += v[i] * v[j] * own - v[i] * image[j] - image[i] * v[j];
            }
        }
    }
    out
}

/// `v` without the orthonormal `directions`.
fn clear(v: &mut [f64], directions: &[Vec<f64>]) {
    for _ in 0..2 {
        for w in directions {
            let part = dot(v, w);
            for (v, w) in v.iter_mut().zip(w) {
                *v -= part * w;
            }
        }
    }
}

/// The path from the saddle on the side that `along` points to, a unit vector in
/// mass-weighted coordinates along the unstable mode.
pub(crate) fn walk<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    motion: ExternalMotion,
    along: &[f64],
    scale: Scale,
) -> Result<Side, SiError> {
    let mut walker = Walker {
        pes,
        masses: system.masses,
        root: system.masses.iter().map(|m| m.sqrt()).collect(),
        motion,
        frequencies: Vec::new(),
        scale,
    };
    let mut side = walker.side(system.x_ts, along)?;
    walker.frequencies.truncate(side.stations.len());
    hold(&mut side.stations, &walker.frequencies);
    Ok(side)
}

/// A line on the surface.
#[derive(Clone, Debug, Default)]
pub(crate) struct Line {
    /// In mass-weighted coordinates, and so are the gradients.
    pub points: Vec<Vec<f64>>,
    pub energies: Vec<f64>,
    pub gradients: Vec<Vec<f64>>,
}

impl Line {
    fn push(&mut self, point: &Local) {
        self.points.push(point.q.clone());
        self.energies.push(point.energy);
        self.gradients.push(point.gradient.clone());
    }
}

/// A minimum of the surface beside the saddle.
#[derive(Clone, Debug)]
pub(crate) struct Dip {
    /// In mass-weighted coordinates.
    pub point: Vec<f64>,
    pub energy: f64,
    /// Its mode along the path, away from the saddle.
    pub direction: Vec<f64>,
    /// Frequency along the path.
    pub along: f64,
    /// Zero-point energy of the other modes.
    pub zero_point: f64,
}

/// Most Newton steps to the bottom of a dip.
const MOST_NEWTON_STEPS: usize = 20;
/// Energy that a Newton step may still gain at a minimum or a top, in the same quantum.
const SETTLED: f64 = 1.0e-6;
/// Longest step of a [`Line`], in widths of the barrier.
const LONGEST_STEP: f64 = 0.4;
/// Quantum energies above the saddle at which a rising line is given up.
const HOPELESS: f64 = 100.0;

/// Searches the line from the saddle through a dip beside it, over the next hill and
/// down to where the potential is flat or has a minimum.
pub(crate) struct Beyond<'a, P> {
    walker: Walker<'a, P>,
    saddle: Vec<f64>,
}

impl<'a, P: Pes> Beyond<'a, P> {
    pub fn new(
        pes: &'a mut P,
        system: &ColdSystem<'a>,
        motion: ExternalMotion,
        scale: Scale,
    ) -> Self {
        let root: Vec<f64> = system.masses.iter().map(|m| m.sqrt()).collect();
        let saddle = system.x_ts.iter().zip(&root).map(|(x, m)| x * m).collect();
        let walker = Walker {
            pes,
            masses: system.masses,
            root,
            motion,
            frequencies: Vec::new(),
            scale,
        };
        Self { walker, saddle }
    }

    /// The vibrations at a place, with their curvatures.
    fn modes(&mut self, here: &Local) -> Result<Vec<(f64, Vec<f64>)>, SiError> {
        let d = here.q.len();
        let (values, vectors) = eigh(&here.hessian, d)?;
        let rank = self.walker.rigid(&here.q)?.len();
        let mut order: Vec<usize> = (0..d).collect();
        order.sort_by(|a, b| values[*a].abs().total_cmp(&values[*b].abs()));
        Ok((order[rank..].iter())
            .map(|k| (values[*k], (0..d).map(|i| vectors[i * d + k]).collect()))
            .collect())
    }

    /// The minimum next to the point `from` in mass-weighted coordinates. `None` where
    /// Newton's method leaves the neighbourhood or ends elsewhere.
    pub fn dip(&mut self, from: &[f64]) -> Result<Option<Dip>, SiError> {
        let away: Vec<f64> = from.iter().zip(&self.saddle).map(|(a, b)| a - b).collect();
        let longest = dot(&away, &away).sqrt();
        let away = normalized(away);
        let mut q = from.to_vec();
        for _ in 0..MOST_NEWTON_STEPS {
            let here = self.walker.local(q.clone(), None)?;
            let modes = self.modes(&here)?;
            if modes.iter().any(|(value, _)| *value <= 0.0) {
                return Ok(None);
            }
            let mut change = vec![0.0; q.len()];
            let mut gain = 0.0;
            for (value, mode) in &modes {
                let part = dot(mode, &here.gradient);
                gain += part * part / (2.0 * value);
                for (change, mode) in change.iter_mut().zip(mode) {
                    *change -= part / value * mode;
                }
            }
            if gain < SETTLED * self.walker.scale.quantum {
                let along = nearest(&modes, &away);
                let side = dot(&modes[along].1, &away).signum();
                return Ok(Some(Dip {
                    energy: here.energy,
                    direction: modes[along].1.iter().map(|v| side * v).collect(),
                    along: modes[along].0.sqrt(),
                    zero_point: (modes.iter().enumerate())
                        .filter(|(k, _)| *k != along)
                        .map(|(_, (value, _))| 0.5 * value.sqrt())
                        .sum(),
                    point: q,
                }));
            }
            let size = dot(&change, &change).sqrt();
            let by = (0.5 * longest / size).min(1.0);
            for (q, change) in q.iter_mut().zip(&change) {
                *q += by * change;
            }
        }
        Ok(None)
    }

    /// The top of the next hill and the direction there, away from the dip. The climb goes
    /// up the mode that leads out of the dip and down all others.
    pub fn top(&mut self, dip: &Dip) -> Result<(Vec<f64>, Vec<f64>), SiError> {
        let scale = self.walker.scale;
        let longest = LONGEST_STEP * scale.width;
        let (mut q, mut along) = (dip.point.clone(), dip.direction.clone());
        for _ in 0..MOST_STATIONS {
            let here = self.walker.local(q.clone(), None)?;
            if here.energy > scale.level + HOPELESS * scale.quantum {
                return Err(SiError::runtime(
                    "the potential behind the dip rises without a top",
                ));
            }
            let modes = self.modes(&here)?;
            let up = nearest(&modes, &along);
            let side = dot(&modes[up].1, &along).signum();
            along = modes[up].1.iter().map(|v| side * v).collect();
            let mut gain = 0.0;
            let mut falls = 0;
            for (k, (value, mode)) in modes.iter().enumerate() {
                let part = dot(mode, &here.gradient);
                gain += part * part / (2.0 * value.abs());
                let by = if k != up {
                    -part / value.abs()
                } else if *value < 0.0 {
                    part / value.abs()
                } else {
                    side * longest
                };
                falls += usize::from(*value < 0.0);
                let by = by.clamp(-longest, longest);
                q.iter_mut().zip(mode).for_each(|(q, mode)| *q += by * mode);
            }
            if modes[up].0 < 0.0 && falls == 1 && gain < SETTLED * scale.quantum {
                return Ok((here.q, along));
            }
        }
        Err(SiError::runtime(
            "no top of the hill behind the dip was found",
        ))
    }

    /// From `q` down, first in the direction `along`.
    pub fn down(&mut self, q: Vec<f64>, along: &[f64]) -> Result<Line, SiError> {
        let scale = self.walker.scale;
        let mut here = self.walker.local(q, None)?;
        let mut line = Line::default();
        line.push(&here);
        let mut step = 0.1 * scale.width;
        while line.points.len() < MOST_STATIONS {
            let count = line.points.len();
            let (next, _) = self.walker.advance(&here, along, step, true, count)?;
            let change: Vec<f64> = next.0.iter().zip(&here.q).map(|(a, b)| a - b).collect();
            let model =
                dot(&here.gradient, &change) + 0.5 * dot(&change, &apply(&here.hessian, &change));
            let miss = (next.1 - here.energy - model).abs();
            let allowed = STEP_MISS[0] * scale.quantum;
            let better = (allowed / miss.max(1.0e-3 * allowed)).cbrt();
            if miss > 8.0 * allowed && step > 1.0e-3 * scale.width {
                step *= (0.8 * better).clamp(0.1, 0.5);
                continue;
            }
            if dot(&change, &change).sqrt() < 0.1 * step {
                return Ok(line);
            }
            here = self.walker.local(next.0, Some((next.1, next.2)))?;
            line.push(&here);
            let size = dot(&here.gradient, &here.gradient).sqrt();
            if size * scale.width < FLAT * scale.quantum || dot(&here.gradient, &change) >= 0.0 {
                return Ok(line);
            }
            step = (step * (0.9 * better).clamp(0.3, 2.0)).min(LONGEST_STEP * scale.width);
        }
        Ok(line)
    }

    /// Points on the straight line from `from` to `to`, without the first one.
    pub fn straight(&mut self, from: &[f64], to: &[f64]) -> Result<Line, SiError> {
        let whole: Vec<f64> = to.iter().zip(from).map(|(a, b)| a - b).collect();
        let step = 0.5 * LONGEST_STEP * self.walker.scale.width;
        let count = (dot(&whole, &whole).sqrt() / step).ceil().max(4.0) as usize;
        let mut line = Line::default();
        for i in 1..=count {
            let part = i as f64 / count as f64;
            let q: Vec<f64> = (from.iter().zip(&whole))
                .map(|(q, v)| q + part * v)
                .collect();
            let (energy, gradient) = self.walker.point(&q)?;
            line.points.push(q);
            line.energies.push(energy);
            line.gradients.push(gradient);
        }
        Ok(line)
    }
}

/// The mode that lies closest to the direction `along`.
fn nearest(modes: &[(f64, Vec<f64>)], along: &[f64]) -> usize {
    let part = |k: usize| dot(&modes[k].1, along).abs();
    (1..modes.len()).fold(0, |best, k| if part(k) > part(best) { k } else { best })
}

impl<P: Pes> Walker<'_, P> {
    fn cartesian(&self, q: &[f64]) -> Vec<f64> {
        q.iter().zip(&self.root).map(|(q, m)| q / m).collect()
    }

    fn rigid(&self, q: &[f64]) -> Result<Vec<Vec<f64>>, SiError> {
        let x = self.cartesian(q);
        let (basis, _, _) = spectral::projection_basis(&x, self.masses, self.motion)?;
        let (d, rank) = (q.len(), basis.len() / q.len());
        Ok((0..rank)
            .map(|k| (0..d).map(|i| basis[i * rank + k]).collect())
            .collect())
    }

    fn point(&mut self, q: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let x = self.cartesian(q);
        let (energy, gradient) = self.pes.settled(&x)?;
        let mut gradient: Vec<f64> = gradient
            .iter()
            .zip(&self.root)
            .map(|(g, m)| g / m)
            .collect();
        clear(&mut gradient, &self.rigid(q)?);
        Ok((energy, gradient))
    }

    fn hessian(&mut self, q: &[f64]) -> Result<Vec<f64>, SiError> {
        let (d, x) = (q.len(), self.cartesian(q));
        let mut hessian = match self.pes.whole_hessian(&x)? {
            Some(hessian) if hessian.len() == d * d => hessian,
            _ => {
                let mut directions = vec![0.0; d * d];
                for i in 0..d {
                    directions[i * d + i] = 1.0;
                }
                self.pes.products(&x, &directions, 1, d, d)?
            }
        };
        for i in 0..d {
            for j in 0..i {
                let mean = 0.5 * (hessian[i * d + j] + hessian[j * d + i]);
                hessian[i * d + j] = mean;
                hessian[j * d + i] = mean;
            }
        }
        for i in 0..d {
            for j in 0..d {
                hessian[i * d + j] /= self.root[i] * self.root[j];
            }
        }
        Ok(without(&hessian, &self.rigid(q)?, d))
    }

    fn local(&mut self, q: Vec<f64>, known: Option<(f64, Vec<f64>)>) -> Result<Local, SiError> {
        let (energy, gradient) = match known {
            Some(known) => known,
            None => self.point(&q)?,
        };
        let hessian = self.hessian(&q)?;
        Ok(Local {
            q,
            energy,
            gradient,
            hessian,
        })
    }

    /// The two species, where the longest link between atoms is long enough.
    fn pair(&self, q: &[f64]) -> Result<Option<Pair>, SiError> {
        if !matches!(self.motion, ExternalMotion::Molecule { .. }) {
            return Ok(None);
        }
        let x = self.cartesian(q);
        let atoms = x.len() / 3;
        let distance = |a: usize, b: usize| {
            (0..3)
                .map(|k| (x[3 * a + k] - x[3 * b + k]).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        // Prim's tree. Its longest link is the gap between the two species.
        let mut near: Vec<(f64, usize)> = (0..atoms).map(|a| (distance(0, a), 0)).collect();
        let mut inside = vec![false; atoms];
        inside[0] = true;
        let mut links = Vec::new();
        for _ in 1..atoms {
            let next = (0..atoms)
                .filter(|a| !inside[*a])
                .min_by(|a, b| near[*a].0.total_cmp(&near[*b].0));
            let Some(next) = next else { break };
            links.push((near[next].0, near[next].1, next));
            inside[next] = true;
            for a in 0..atoms {
                let to = distance(next, a);
                if to < near[a].0 {
                    near[a] = (to, next);
                }
            }
        }
        links.sort_by(|a, b| b.0.total_cmp(&a.0));
        let Some(longest) = links.first().copied() else {
            return Ok(None);
        };
        if links.get(1).is_some_and(|next| longest.0 < APART * next.0) {
            return Ok(None);
        }
        let mut first = vec![false; atoms];
        first[longest.1] = true;
        for _ in 0..atoms {
            for (_, a, b) in &links[1..] {
                if first[*a] || first[*b] {
                    first[*a] = true;
                    first[*b] = true;
                }
            }
        }
        let centre = |side: bool| {
            let mut sum = [0.0; 4];
            for a in (0..atoms).filter(|a| first[*a] == side) {
                let mass = self.masses[3 * a];
                sum[3] += mass;
                for k in 0..3 {
                    sum[k] += mass * x[3 * a + k];
                }
            }
            sum
        };
        let (one, other) = (centre(true), centre(false));
        let axis: Vec<f64> = (0..3)
            .map(|k| one[k] / one[3] - other[k] / other[3])
            .collect();
        let axis = normalized(axis);
        let mut apart = vec![0.0; x.len()];
        for a in 0..atoms {
            let push = if first[a] { other[3] } else { -one[3] };
            for k in 0..3 {
                apart[3 * a + k] = self.root[3 * a + k] * push * axis[k];
            }
        }
        clear(&mut apart, &self.rigid(q)?);
        Ok(Some(Pair {
            first,
            apart: normalized(apart),
        }))
    }

    /// The turns of each species about its own centre, orthonormal and without
    /// `taken`.
    fn turns(&self, q: &[f64], pair: &Pair, taken: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let x = self.cartesian(q);
        let mut found: Vec<Vec<f64>> = Vec::new();
        for side in [true, false] {
            let atoms: Vec<usize> = (0..pair.first.len())
                .filter(|a| pair.first[*a] == side)
                .collect();
            if atoms.len() < 2 {
                continue;
            }
            let mass: f64 = atoms.iter().map(|a| self.masses[3 * a]).sum();
            let centre: Vec<f64> = (0..3)
                .map(|k| {
                    atoms
                        .iter()
                        .map(|a| self.masses[3 * a] * x[3 * a + k])
                        .sum::<f64>()
                        / mass
                })
                .collect();
            let mut size = 0.0_f64;
            let mut turns = Vec::new();
            for axis in 0..3 {
                let (j, k) = ((axis + 1) % 3, (axis + 2) % 3);
                let mut turn = vec![0.0; x.len()];
                for a in &atoms {
                    turn[3 * a + k] = self.root[3 * a] * (x[3 * a + j] - centre[j]);
                    turn[3 * a + j] = -self.root[3 * a] * (x[3 * a + k] - centre[k]);
                }
                size = size.max(dot(&turn, &turn).sqrt());
                turns.push(turn);
            }
            for turn in turns {
                let mut turn: Vec<f64> = turn.iter().map(|value| value / size).collect();
                clear(&mut turn, taken);
                clear(&mut turn, &found);
                if dot(&turn, &turn) > 1.0e-4 {
                    found.push(normalized(turn));
                }
            }
        }
        found
    }

    /// Largest rotational constant of the two species across their axes.
    fn turning_constant(&self, q: &[f64], pair: &Pair) -> Result<f64, SiError> {
        let x = self.cartesian(q);
        let mut largest = 0.0_f64;
        for side in [true, false] {
            let atoms: Vec<usize> = (0..pair.first.len())
                .filter(|a| pair.first[*a] == side)
                .collect();
            if atoms.len() < 2 {
                continue;
            }
            let pick = |of: &[f64]| -> Vec<f64> {
                atoms
                    .iter()
                    .flat_map(|a| of[3 * a..3 * a + 3].iter().copied())
                    .collect()
            };
            largest = largest.max(rotation_across(&pick(&x), &pick(self.masses))?);
        }
        Ok(largest)
    }

    /// Mean and spread of the energy over the orientations of both species.
    /// The rotations of an icosahedron average every harmonic below the sixth.
    fn orientations(&mut self, q: &[f64], pair: &Pair) -> Result<[f64; 2], SiError> {
        let x = self.cartesian(q);
        let turns = icosahedral();
        let mut points = Vec::with_capacity(turns.len() * x.len());
        for i in 0..turns.len() {
            let mut turned = x.clone();
            for side in [true, false] {
                let atoms: Vec<usize> = (0..pair.first.len())
                    .filter(|a| pair.first[*a] == side)
                    .collect();
                if atoms.len() < 2 {
                    continue;
                }
                let turn = turns[if side { i } else { (7 * i + 3) % turns.len() }];
                let mass: f64 = atoms.iter().map(|a| self.masses[3 * a]).sum();
                let centre: [f64; 3] = std::array::from_fn(|k| {
                    atoms
                        .iter()
                        .map(|a| self.masses[3 * a] * x[3 * a + k])
                        .sum::<f64>()
                        / mass
                });
                for a in &atoms {
                    for k in 0..3 {
                        turned[3 * a + k] = centre[k]
                            + (0..3)
                                .map(|j| turn[k][j] * (x[3 * a + j] - centre[j]))
                                .sum::<f64>();
                    }
                }
            }
            points.extend(turned);
        }
        let energies = self
            .pes
            .try_evaluate(&points, turns.len(), x.len(), 0)?
            .energy;
        let count = energies.len() as f64;
        let mean = energies.iter().sum::<f64>() / count;
        let square = energies.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / count;
        Ok([mean, square.sqrt()])
    }

    fn station(&mut self, s: f64, local: &Local, along: &[f64]) -> Result<Station, SiError> {
        let d = local.q.len();
        let mut taken = self.rigid(&local.q)?;
        taken.push(along.to_vec());
        let across = without(&local.hessian, &taken[taken.len() - 1..], d);
        let frequencies = |hessian: &[f64], skip: usize| -> Result<Vec<f64>, SiError> {
            let mut values = eigh(hessian, d)?.0;
            // The directions that were taken out have the eigenvalue zero.
            values.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
            let mut found: Vec<f64> = (values[skip..].iter())
                .map(|value| value.max(0.0).sqrt())
                .collect();
            found.sort_by(|a, b| b.total_cmp(a));
            Ok(found)
        };
        let half_sum = |of: &[f64]| 0.5 * of.iter().sum::<f64>();
        let mut own = frequencies(&across, taken.len())?;
        let whole = half_sum(&own);
        let (mut zero_point, mut doubt) = (whole, 0.0);
        if let Some(pair) = self.pair(&local.q)? {
            let turns = self.turns(&local.q, &pair, &taken);
            let constant = self.turning_constant(&local.q, &pair)?;
            if !turns.is_empty() && constant > 0.0 {
                own = frequencies(&without(&across, &turns, d), taken.len() + turns.len())?;
                let stiff = half_sum(&own);
                let harmonic = (whole - stiff).max(0.0);
                let [mean, spread] = self.orientations(&local.q, &pair)?;
                let (soft, open) = hindered(harmonic, mean - local.energy, spread, constant);
                zero_point = stiff + soft;
                doubt = open;
            }
        }
        let rotation = if matches!(self.motion, ExternalMotion::Molecule { .. }) {
            rotation_across(&self.cartesian(&local.q), self.masses)?
        } else {
            0.0
        };
        self.frequencies.push(own);
        Ok(Station {
            s,
            energy: local.energy,
            slope: dot(&local.gradient, along),
            curvature: dot(along, &apply(&local.hessian, along)),
            zero_point,
            doubt,
            held: 0.0,
            dips: 0.0,
            rotation,
        })
    }

    fn side(&mut self, x_ts: &[f64], along: &[f64]) -> Result<Side, SiError> {
        let q: Vec<f64> = x_ts.iter().zip(&self.root).map(|(x, m)| x * m).collect();
        let mut along = along.to_vec();
        let mut here = self.local(q, None)?;
        let mut stations = vec![self.station(0.0, &here, &along)?];
        stations[0].slope = 0.0;
        let mut step = 0.15 * self.scale.width;
        let mut falling = true;
        let mut flat_before = false;
        while stations.len() < MOST_STATIONS {
            let last = stations[stations.len() - 1];
            let to_minimum = -last.slope / last.curvature;
            if stations.len() > 2
                && falling
                && last.curvature > 0.0
                && (last.slope >= 0.0 || to_minimum < 2.0 * step)
            {
                falling = false;
            }
            let (next, moved) = match self.advance(&here, &along, step, falling, stations.len()) {
                Ok(next) => next,
                Err(error) => return self.lost(stations, error),
            };
            let change: Vec<f64> = next.0.iter().zip(&here.q).map(|(a, b)| a - b).collect();
            let model =
                dot(&here.gradient, &change) + 0.5 * dot(&change, &apply(&here.hessian, &change));
            let miss = (next.1 - here.energy - model).abs();
            let height = (last.total() - self.scale.level).abs();
            let allowed = STEP_MISS[0] * self.scale.quantum + STEP_MISS[1] * height;
            let better = (allowed / miss.max(1.0e-3 * allowed)).cbrt();
            if miss > 8.0 * allowed && step > 1.0e-3 * self.scale.width {
                step *= (0.8 * better).clamp(0.1, 0.5);
                continue;
            }
            let length = dot(&change, &change).sqrt();
            here = match self.local(next.0, Some((next.1, next.2))) {
                Ok(local) => local,
                Err(error) => return self.lost(stations, error),
            };
            along = if falling && dot(&here.gradient, &here.gradient) > 0.0 {
                let down = normalized(here.gradient.iter().map(|g| -g).collect());
                // A noisy gradient in a flat region has no direction.
                if dot(&down, &normalized(change.clone())) > 0.5 {
                    down
                } else {
                    moved
                }
            } else {
                moved
            };
            let station = match self.station(last.s + length, &here, &along) {
                Ok(station) => station,
                Err(error) => return self.lost(stations, error),
            };
            stations.push(station);
            step *= (0.9 * better).clamp(0.3, 2.0);

            let reach = self.reach(&station);
            step = step.min(0.5 * reach.max(self.scale.width));
            let slope = station.slope + (station.zero_point - last.zero_point) / length;
            let bound = FLAT * self.scale.quantum;
            let flat = slope.abs() * reach < 3.0 * bound
                && station.curvature.abs() * reach * reach < 12.0 * bound
                && station.doubt < bound.max(0.3 * last.doubt);
            if flat && flat_before {
                return Ok(Side {
                    stations,
                    end: End::Flat(station.total() + slope * reach / 6.0),
                });
            }
            flat_before = flat;
            let rises = station.slope > 0.0;
            if rises && station.total() > self.scale.level + HIGH * self.scale.quantum {
                let reason = SiError::runtime(
                    "the potential rises again beyond the well beside the barrier, so there are no \
                     separate species on that side",
                );
                return self.lost(stations, reason);
            }
        }
        self.lost(
            stations,
            SiError::runtime("the potential beside the barrier does not become flat"),
        )
    }

    /// A path that could not go on still serves where it is deep enough.
    fn lost(&self, mut stations: Vec<Station>, reason: SiError) -> Result<Side, SiError> {
        let lowest = (0..stations.len())
            .min_by(|a, b| stations[*a].total().total_cmp(&stations[*b].total()))
            .unwrap_or(0);
        let depth = self.scale.level - stations[lowest].total();
        if depth < DEEP * self.scale.quantum || lowest < 2 {
            return Err(reason);
        }
        stations.truncate(lowest + 1);
        Ok(Side {
            stations,
            end: End::Deep,
        })
    }

    /// Distance over which a potential between the species changes.
    fn reach(&self, station: &Station) -> f64 {
        if station.rotation > 0.0 {
            (0.5 / station.rotation).sqrt()
        } else {
            station.s
        }
    }

    /// The next point with its energy and gradient, and the direction there.
    #[allow(clippy::type_complexity)]
    fn advance(
        &mut self,
        here: &Local,
        along: &[f64],
        step: f64,
        falling: bool,
        count: usize,
    ) -> Result<((Vec<f64>, f64, Vec<f64>), Vec<f64>), SiError> {
        if falling {
            let q = if count == 1 {
                here.q
                    .iter()
                    .zip(along)
                    .map(|(q, v)| q + step * v)
                    .collect()
            } else {
                descend(here, step)?
            };
            let (energy, gradient) = self.point(&q)?;
            return Ok(((q, energy, gradient), along.to_vec()));
        }
        let direction = match self.pair(&here.q)? {
            Some(pair) => pair.apart,
            None => along.to_vec(),
        };
        let mut q: Vec<f64> = here
            .q
            .iter()
            .zip(&direction)
            .map(|(q, v)| q + step * v)
            .collect();
        let d = q.len();
        let across = without(&here.hessian, std::slice::from_ref(&direction), d);
        let (values, vectors) = eigh(&across, d)?;
        let top = values.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        let modes: Vec<(f64, Vec<f64>)> = values
            .iter()
            .enumerate()
            .filter(|(_, value)| value.abs() > 1.0e-10 * top)
            .map(|(k, value)| (*value, (0..d).map(|i| vectors[i * d + k]).collect()))
            .collect();
        let mut left = f64::INFINITY;
        for _ in 0..MOST_RELAXATIONS {
            let (energy, gradient) = self.point(&q)?;
            let mut taken = self.rigid(&q)?;
            let mut apart = direction.clone();
            clear(&mut apart, &taken);
            taken.push(normalized(apart));
            let mut pull = gradient.clone();
            clear(&mut pull, &taken);
            let mut change = vec![0.0; d];
            let mut gain = 0.0;
            for (value, mode) in &modes {
                let part = dot(mode, &pull);
                gain += part * part / (2.0 * value.abs());
                let by = (-part / value).clamp(-0.5 * step, 0.5 * step);
                for (change, mode) in change.iter_mut().zip(mode) {
                    *change += by * mode;
                }
            }
            if gain < 1.0e-3 * self.scale.quantum || (gain >= 0.5 * left && gain < left) {
                let total: Vec<f64> = q.iter().zip(&here.q).map(|(a, b)| a - b).collect();
                let mut total = total;
                clear(&mut total, &self.rigid(&q)?);
                if gain > 0.05 * self.scale.quantum {
                    break;
                }
                return Ok(((q, energy, gradient), normalized(total)));
            }
            left = gain;
            for (q, change) in q.iter_mut().zip(&change) {
                *q += change;
            }
        }
        Err(SiError::runtime(
            "the modes across the path beside the barrier did not relax",
        ))
    }
}

/// Steepest descent over the length `step` on the quadratic model of a point.
fn descend(here: &Local, step: f64) -> Result<Vec<f64>, SiError> {
    let d = here.q.len();
    let (values, vectors) = eigh(&here.hessian, d)?;
    let parts: Vec<f64> = (0..d)
        .map(|k| (0..d).map(|i| vectors[i * d + k] * here.gradient[i]).sum())
        .collect();
    let speed = |t: f64| {
        parts
            .iter()
            .zip(&values)
            .map(|(g, value)| (g * (-value * t).exp()).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let (mut time, mut length) = (0.0, 0.0);
    // The model can have its minimum within the step.
    for _ in 0..20_000 {
        let now = speed(time);
        if !(now > 0.0) || length >= step {
            break;
        }
        let fast = values.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        let dt = (0.005 * step / now).min(if fast > 0.0 { 0.2 / fast } else { f64::MAX });
        let part = speed(time + 0.5 * dt) * dt;
        if part < 1.0e-9 * step {
            // Only the slowest mode is left.
            let slow = values
                .iter()
                .zip(&parts)
                .map(|(value, g)| (value, (g * (-value * time).exp()).abs()))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map_or(0.0, |(value, _)| *value);
            if slow > 0.0 {
                let rest = now / slow;
                let wanted = ((step - length) / rest).min(1.0 - 1.0e-6);
                time -= (-wanted).ln_1p() / slow;
            }
            break;
        }
        let share = ((step - length) / part).min(1.0);
        time += share * dt;
        length += share * part;
    }
    let mut q = here.q.clone();
    for k in 0..d {
        let by = if (values[k] * time).abs() > 1.0e-9 {
            parts[k] * (-values[k] * time).exp_m1() / values[k]
        } else {
            -parts[k] * time
        };
        for i in 0..d {
            q[i] += by * vectors[i * d + k];
        }
    }
    Ok(q)
}

/// Lowest level of the turns above the energy of the path, and the most that it
/// is known to. `harmonic` is their zero-point energy at a stiff bend, `mean`
/// the potential over all orientations.
fn hindered(harmonic: f64, mean: f64, spread: f64, constant: f64) -> (f64, f64) {
    if !mean.is_finite() || !spread.is_finite() {
        return (harmonic, 0.0);
    }
    // Second order in the potential for a rotor with one minimum.
    let second = spread * spread / (2.0 * constant);
    if mean <= 0.0 {
        return (mean, second.min(spread + mean.abs()));
    }
    let both = |power: f64| {
        if harmonic <= 0.0 {
            0.0
        } else {
            (harmonic.powf(-power) + mean.powf(-power)).powf(-1.0 / power)
        }
    };
    // For a linear rotor the exponent of 2 gives the lowest level of
    // `k (1 - P_n(cos θ))` within 4 % for n = 1 and 14 % for n = 3, at every `k`.
    let value = both(2.0);
    (
        value,
        (value - both(1.3)).max(0.0).min(second + 0.2 * value),
    )
}

/// `1/2I` for the mean of the two largest moments.
fn rotation_across(x: &[f64], masses: &[f64]) -> Result<f64, SiError> {
    let mut moments = spectral::principal_inertia(x, masses)?.moments;
    moments.sort_by(|a, b| b.total_cmp(a));
    let mean = 0.5 * (moments[0] + moments[1]);
    Ok(if mean > 0.0 { 0.5 / mean } else { 0.0 })
}

type Turn = [[f64; 3]; 3];

/// The 60 rotations of an icosahedron.
fn icosahedral() -> Vec<Turn> {
    let golden = 0.5 * (1.0 + 5.0_f64.sqrt());
    let [a, b] = [0.5 * golden, 0.5 / golden];
    let fifth: Turn = [[0.5, -a, b], [a, b, -0.5], [b, 0.5, a]];
    let third: Turn = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let half: Turn = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]];
    let times = |a: &Turn, b: &Turn| -> Turn {
        std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
    };
    let same = |a: &Turn, b: &Turn| {
        a.iter()
            .flatten()
            .zip(b.iter().flatten())
            .all(|(a, b)| (a - b).abs() < 1.0e-9)
    };
    let mut turns: Vec<Turn> = vec![[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]];
    let mut next = 0;
    while next < turns.len() && turns.len() <= 60 {
        for generator in [&fifth, &third, &half] {
            let turn = times(generator, &turns[next]);
            if !turns.iter().any(|known| same(known, &turn)) {
                turns.push(turn);
            }
        }
        next += 1;
    }
    turns
}

#[cfg(test)]
mod tests;
