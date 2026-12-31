//! The vibrations across a point at rest, solved on the surface.
//!
//! The first order in `ħ` holds the third and fourth derivatives at the point. What
//! it leaves out of `ln Z` is estimated from the levels of the vibrations, one at a
//! time and in pairs, with the others at rest. Of each such cut
//! `Δ = ln Z - ln Z_harmonic - (first order of the same cut)`, and `n` vibrations have
//!
//! ```text
//! Σ_pairs Δ - (n - 2) Σ_singles Δ.
//! ```
//!
//! In the dimensionless normal coordinates `q` a stretch gets longer when a bend moves
//! away from rest. A straight cut climbs out of that valley. So the cut follows an arc,
//!
//! ```text
//! X_l = q_l + Σ_i a_il c(q_i),   a_il = -k_iil / 2ω_l,   c(s) = 2S² (√(1 + s²/S²) - 1),
//! ```
//!
//! with the third derivatives `k`. `c` is `s²` near the point and a straight line far
//! from it. A vibration bends only those behind it in one order, so the change of
//! coordinates has volume one, and the kinetic energy is
//! `½ Σ_i ω_i (p_i - Σ_l a_il c'(q_i) p_l)²` with nothing left out. An arc inside a cut
//! changes no level of it. One of a vibration that is held changes its fourth
//! derivatives, and the first order that is taken off has them.
//!
//! See `docs/derivations/anharmonic-rate.md`.

use std::f64::consts::PI;

use crate::bend::{dot, Ring};
use crate::error::SiError;
use crate::path_derivatives::{contracted, PathDerivatives};
use crate::pes::Pes;
use crate::{linalg, ColdSystem};

/// Step and range of the grid in zero-point widths. A step of 0.38 changes `Δ` by less
/// than 0.001.
const STEP: f64 = 0.45;
const RANGE: f64 = 5.4;
/// Energy above the point at rest, in hartree, at which the surface is cut off.
const CAP: f64 = 0.15;
/// `S` of the arcs.
const STRAIGHT: f64 = 4.0;
/// Most points of the grid along one vibration. A mirror image that lies farther away
/// mixes with no level.
const MOST_POINTS: usize = 60;
/// Distance from the mirror, in mass-weighted atomic units, that is on it.
const ON_MIRROR: f64 = 1e-9;
/// How far below the point at rest a cut may go, in quanta of its softest vibration.
const LARGEST_HOLE: f64 = 0.25;

/// The plane through the saddle, across its path. Beyond it the energy is that of the
/// mirror image, so that a well has no neighbour with another depth, and a level counts
/// with its probability on the near side.
#[derive(Clone, Debug)]
pub(crate) struct Mirror {
    /// Mass-weighted.
    pub at: Vec<f64>,
    pub normal: Vec<f64>,
}

impl Mirror {
    fn height(&self, y: &[f64]) -> f64 {
        let (at, y) = (dot(&self.normal, &self.at), dot(&self.normal, y));
        y - at
    }

    fn image(&self, y: &[f64]) -> Vec<f64> {
        let twice = 2.0 * self.height(y);
        (y.iter().zip(&self.normal))
            .map(|(y, n)| y - twice * n)
            .collect()
    }

    /// The plane turned and moved so that the saddle lies as close as it can to `well`,
    /// which has the atoms of the saddle in the order `atoms`.
    pub fn onto(&self, atoms: &[usize], well: &ColdSystem<'_>) -> Result<Self, SiError> {
        let per_atom = self.at.len() / atoms.len();
        if well.masses.len() != self.at.len() || !matches!(per_atom, 1 | 3) {
            return Err(SiError::runtime(
                "the reactant does not have the coordinates of the saddle",
            ));
        }
        let ordered = |v: &[f64]| -> Vec<f64> {
            (atoms.iter())
                .flat_map(|atom| v[per_atom * atom..per_atom * (atom + 1)].iter().copied())
                .collect()
        };
        let root: Vec<f64> = well.masses.iter().map(|m| m.sqrt()).collect();
        let y: Vec<f64> = well.x_ts.iter().zip(&root).map(|(x, r)| x * r).collect();
        let centred = |y: &[f64]| -> (Vec<f64>, Vec<f64>) {
            let total: f64 = root.iter().step_by(per_atom).map(|r| r * r).sum();
            let centre: Vec<f64> = (0..per_atom)
                .map(|axis| {
                    let own = y.iter().zip(&root).skip(axis).step_by(per_atom);
                    own.map(|(y, r)| y * r).sum::<f64>() / total
                })
                .collect();
            let shift: Vec<f64> = (root.iter().enumerate())
                .map(|(i, r)| r * centre[i % per_atom])
                .collect();
            (y.iter().zip(&shift).map(|(y, s)| y - s).collect(), shift)
        };
        let ((from, _), (onto, shift)) = (centred(&ordered(&self.at)), centred(&y));
        let turn = if per_atom == 3 {
            rotation(&from, &onto)?
        } else {
            linalg::eye(per_atom)
        };
        let turned = |v: &[f64]| -> Vec<f64> {
            v.chunks_exact(per_atom)
                .flat_map(|atom| turn.chunks_exact(per_atom).map(move |row| dot(row, atom)))
                .collect()
        };
        Ok(Self {
            at: (turned(&from).iter().zip(&shift))
                .map(|(y, s)| y + s)
                .collect(),
            normal: turned(&ordered(&self.normal)),
        })
    }
}

/// The rotation that brings `from` closest to `onto`, by the largest eigenvector of
/// Horn's matrix (doi:10.1364/JOSAA.4.000629).
fn rotation(from: &[f64], onto: &[f64]) -> Result<Vec<f64>, SiError> {
    let mut s = [[0.0; 3]; 3];
    for (a, b) in from.chunks_exact(3).zip(onto.chunks_exact(3)) {
        for (row, a) in s.iter_mut().zip(a) {
            for (value, b) in row.iter_mut().zip(b) {
                *value += a * b;
            }
        }
    }
    let [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = s;
    #[rustfmt::skip]
    let matrix = [
        xx + yy + zz, yz - zy,      zx - xz,       xy - yx,
        yz - zy,      xx - yy - zz, xy + yx,       zx + xz,
        zx - xz,      xy + yx,      -xx + yy - zz, yz + zy,
        xy - yx,      zx + xz,      yz + zy,       -xx - yy + zz,
    ];
    let (_, vectors) = linalg::eigh(&matrix, 4)?;
    let [w, x, y, z] = std::array::from_fn(|i| vectors[4 * i + 3]);
    #[rustfmt::skip]
    let turn = vec![
        w * w + x * x - y * y - z * z, 2.0 * (x * y - w * z), 2.0 * (x * z + w * y),
        2.0 * (x * y + w * z), w * w - x * x + y * y - z * z, 2.0 * (y * z - w * x),
        2.0 * (x * z - w * y), 2.0 * (y * z + w * x), w * w - x * x - y * y + z * z,
    ];
    Ok(turn)
}

/// One vibration or two, with the others at rest on their arcs.
#[derive(Clone, Debug)]
struct Cut {
    frequencies: Vec<f64>,
    /// `k_ijk` and `k_iijj` of the cut, by its own places.
    cubic: Vec<f64>,
    quartic: Vec<f64>,
    /// Levels above the point at rest, each with its probability on the near side.
    levels: Vec<(f64, f64)>,
}

impl Cut {
    /// `ln Z` less the harmonic one and less the first order.
    fn beyond(&self, beta: f64) -> f64 {
        let sum: f64 = (self.levels.iter())
            .map(|(level, near)| near * (-beta * (level - self.levels[0].0)).exp())
            .sum();
        let harmonic: f64 = (self.frequencies.iter())
            .map(|w| 0.5 * beta * w + (-(-beta * w).exp_m1()).ln())
            .sum();
        sum.ln() - beta * self.levels[0].0 + harmonic - self.first(beta)
    }

    /// The first order of `ln Z`: the figure eight, the dumbbell and the melon.
    fn first(&self, beta: f64) -> f64 {
        let w = &self.frequencies;
        let n = w.len();
        let own: Vec<f64> = w.iter().map(|w| 0.5 / (0.5 * beta * w).tanh()).collect();
        let mut sum = 0.0;
        for i in 0..n {
            for j in 0..n {
                sum -= beta / 8.0 * own[i] * self.quartic[i * n + j] * own[j];
                for k in 0..n {
                    let cubic = self.cubic[(i * n + j) * n + k];
                    sum += beta / 12.0 * cubic * cubic * melon([w[i], w[j], w[k]], beta);
                }
            }
            let force: f64 = (0..n)
                .map(|j| self.cubic[(j * n + j) * n + i] * own[j])
                .sum();
            sum += beta / 8.0 * force * force / w[i];
        }
        sum
    }
}

/// `∫ dτ` over `β` of three propagators `cosh ω(β/2 - τ) / 2 sinh(βω/2)`.
fn melon(w: [f64; 3], beta: f64) -> f64 {
    let ends: f64 = w.iter().map(|w| -(-beta * w).exp_m1()).product();
    let total: f64 = w.iter().sum();
    let terms = [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)].map(|(b, c)| {
        let sum = (w[0] + b * w[1] + c * w[2]).abs();
        let length = if beta * sum < 1e-8 {
            beta
        } else {
            -(-beta * sum).exp_m1() / sum
        };
        (0.5 * beta * (sum - total)).exp() * length
    });
    0.25 * terms.iter().sum::<f64>() / ends
}

/// What the vibrations across a point at rest add to `ln Z` beyond first order.
#[derive(Clone, Debug, Default)]
pub(crate) struct Vibrations {
    count: usize,
    singles: Vec<Cut>,
    pairs: Vec<Cut>,
    /// Energies and products that the surface was asked for.
    pub energies: u64,
    pub hvps: u64,
}

/// The arc `c(s)` and its slope.
fn arc(s: f64) -> f64 {
    let far = (s / STRAIGHT).powi(2);
    2.0 * STRAIGHT * STRAIGHT * far / (1.0 + (1.0 + far).sqrt())
}

fn slope_of_arc(s: f64) -> f64 {
    2.0 * s / (1.0 + (s / STRAIGHT).powi(2)).sqrt()
}

/// Which vibration bends which, by how much, and the order in which they do.
struct Arcs {
    n: usize,
    bends: Vec<f64>,
    order: Vec<usize>,
}

impl Arcs {
    /// The one that bends the others most comes first.
    fn new(w: &[f64], cubic: &[f64]) -> Self {
        let n = w.len();
        let raw = |i: usize, l: usize| {
            if i == l {
                0.0
            } else {
                -0.5 * cubic[i * n + l] / w[l]
            }
        };
        let gives: Vec<f64> = (0..n)
            .map(|i| (0..n).map(|l| raw(i, l).powi(2) - raw(l, i).powi(2)).sum())
            .collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|a, b| gives[*b].total_cmp(&gives[*a]));
        let mut bends = vec![0.0; n * n];
        for (place, i) in order.iter().enumerate() {
            for l in &order[place + 1..] {
                bends[i * n + l] = raw(*i, *l);
            }
        }
        Self { n, bends, order }
    }

    fn bend(&self, i: usize, l: usize) -> f64 {
        self.bends[i * self.n + l]
    }

    /// Normal coordinates of the point at `q` along the arcs.
    fn along(&self, q: &[(usize, f64)]) -> Vec<f64> {
        let mut out = vec![0.0; self.n];
        for (i, value) in q {
            out[*i] += value;
            for (l, out) in out.iter_mut().enumerate() {
                *out += self.bend(*i, l) * arc(*value);
            }
        }
        out
    }

    /// The inverse of [`Self::along`].
    fn back(&self, mut q: Vec<f64>) -> Vec<f64> {
        for (place, l) in self.order.iter().enumerate() {
            for i in &self.order[..place] {
                q[*l] -= self.bend(*i, *l) * arc(q[*i]);
            }
        }
        q
    }
}

/// `p²/2` for `n` points at equal steps, without the frequency.
fn kinetic(n: usize) -> impl Fn(usize, usize) -> f64 {
    move |i, j| {
        debug_assert!(i < n && j < n);
        let gap = i as f64 - j as f64;
        let value = if i == j {
            PI * PI / 3.0
        } else {
            2.0 / (gap * gap)
        };
        0.5 * sign(i, j) * value / (STEP * STEP)
    }
}

/// The first derivative at the same points.
fn derivative(i: usize, j: usize) -> f64 {
    if i == j {
        0.0
    } else {
        sign(i, j) / (i as f64 - j as f64) / STEP
    }
}

fn sign(i: usize, j: usize) -> f64 {
    if (i + j) % 2 == 0 {
        1.0
    } else {
        -1.0
    }
}

impl Vibrations {
    /// Of the point at rest `system.x_ts`, whose derivatives are in `along`. At a
    /// saddle the vibration of the least curvature is the path and is left out. The
    /// `mirror` is in the frame of the point.
    pub(crate) fn new<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        along: &mut PathDerivatives<'_>,
        saddle: bool,
        mirror: Option<&Mirror>,
    ) -> Result<Self, SiError> {
        let root: Vec<f64> = system.masses.iter().map(|m| m.sqrt()).collect();
        // The derivatives at one point need no ring. Its beads count for nothing.
        let mut ring = Ring::new(pes, system, 1.0, 1);
        let (mut curvatures, mut modes) = along.modes_at_rest(&mut ring)?;
        if saddle {
            curvatures.remove(0);
            modes.remove(0);
        }
        if curvatures.iter().any(|value| !(*value > 0.0)) {
            return Err(SiError::runtime(
                "a vibration has no restoring force where it is at rest",
            ));
        }
        let n = curvatures.len();
        let w: Vec<f64> = curvatures.iter().map(|value| value.sqrt()).collect();
        // Displacements by one unit of the dimensionless coordinates.
        let units: Vec<Vec<f64>> = (modes.iter().zip(&w))
            .map(|(mode, w)| mode.iter().map(|v| v / w.sqrt()).collect())
            .collect();
        if n == 0 {
            return Ok(Self {
                count: 0,
                singles: Vec::new(),
                pairs: Vec::new(),
                energies: 0,
                hvps: ring.hvps,
            });
        }
        let third = along
            .third(0)
            .first()
            .ok_or_else(|| SiError::runtime("the third derivatives are missing"))?
            .to_vec();
        let mut cubic = Vec::with_capacity(n * n);
        for unit in &units {
            let twice = contracted(&third, unit, unit);
            cubic.extend(units.iter().map(|other| dot(&twice, other)));
        }
        let quartic = along
            .fourth_of_vectors(&mut ring, std::slice::from_ref(&units))?
            .swap_remove(0);
        let hvps = ring.hvps;
        let mut grid = Grid {
            y: system.x_ts.iter().zip(&root).map(|(x, r)| x * r).collect(),
            arcs: Arcs::new(&w, &cubic),
            range: vec![(-RANGE, RANGE); n],
            energy: system.e_ts,
            mirror,
            root,
            units,
            w,
            cubic,
            quartic,
            energies: 0,
        };
        grid.reach_the_image(&modes);
        let singles = (0..n)
            .map(|i| grid.cut(pes, &[i]))
            .collect::<Result<_, _>>()?;
        let mut pairs = Vec::with_capacity(n * (n - 1) / 2);
        for i in 0..n {
            for j in i + 1..n {
                pairs.push(grid.cut(pes, &[i, j])?);
            }
        }
        Ok(Self {
            count: n,
            singles,
            pairs,
            energies: grid.energies,
            hvps,
        })
    }

    pub(crate) fn beyond_first_order(&self, beta: f64) -> f64 {
        let sum = |cuts: &[Cut]| cuts.iter().map(|cut| cut.beyond(beta)).sum::<f64>();
        // An atom has none, and an empty sum is negative zero.
        0.0 + sum(&self.pairs) - (self.count as f64 - 2.0) * sum(&self.singles)
    }
}

struct Grid<'m> {
    y: Vec<f64>,
    root: Vec<f64>,
    units: Vec<Vec<f64>>,
    w: Vec<f64>,
    /// `k_iil` and `k_iill`, row by row.
    cubic: Vec<f64>,
    quartic: Vec<f64>,
    arcs: Arcs,
    range: Vec<(f64, f64)>,
    energy: f64,
    mirror: Option<&'m Mirror>,
    energies: u64,
}

impl Grid<'_> {
    /// Let the grid go on past the mirror image of the point.
    fn reach_the_image(&mut self, modes: &[Vec<f64>]) {
        let Some(mirror) = self.mirror else {
            return;
        };
        let away: Vec<f64> = (mirror.image(&self.y).iter().zip(&self.y))
            .map(|(image, y)| image - y)
            .collect();
        let image = (modes.iter().zip(&self.w))
            .map(|(mode, w)| w.sqrt() * dot(mode, &away))
            .collect();
        let room = STEP * MOST_POINTS as f64 - 2.0 * RANGE;
        for ((low, high), image) in self.range.iter_mut().zip(self.arcs.back(image)) {
            if image.abs() < room {
                *low += image.min(0.0);
                *high += image.max(0.0);
            }
        }
    }

    fn cut<P: Pes>(&mut self, pes: &mut P, modes: &[usize]) -> Result<Cut, SiError> {
        let axes: Vec<Vec<f64>> = (modes.iter())
            .map(|i| {
                let (low, high) = self.range[*i];
                let count = ((high - low) / STEP + 0.5 + 1e-9).floor() as usize + 1;
                (0..count).map(|k| low + STEP * k as f64).collect()
            })
            .collect();
        let (first, second) = (&axes[0], axes.get(1).map_or(&[0.0][..], |axis| &axis[..]));
        let (rows, columns) = (first.len(), second.len());
        let size = rows * columns;
        let mut points = Vec::with_capacity(size * self.y.len());
        let mut near = vec![1.0; size];
        for a in 0..rows {
            for step in 0..columns {
                // Every point is next to the one before it, as on a path.
                let b = if a % 2 == 0 { step } else { columns - 1 - step };
                let mut at = vec![(modes[0], first[a])];
                at.extend(modes.get(1).map(|i| (*i, second[b])));
                let mut y = self.y.clone();
                for (unit, value) in self.units.iter().zip(self.arcs.along(&at)) {
                    y.iter_mut().zip(unit).for_each(|(y, u)| *y += value * u);
                }
                if let Some(mirror) = self.mirror {
                    let height = mirror.height(&y) * mirror.height(&self.y).signum();
                    if height.abs() <= ON_MIRROR {
                        near[a * columns + b] = 0.5;
                    } else if height < 0.0 {
                        near[a * columns + b] = 0.0;
                        y = mirror.image(&y);
                    }
                }
                points.extend(y.iter().zip(&self.root).map(|(y, r)| y / r));
            }
        }
        let mut energies = pes.evaluate(&points, size, self.y.len(), 0).energy;
        self.energies += size as u64;
        if energies.len() != size || energies.iter().any(|value| value.is_nan()) {
            return Err(SiError::runtime(
                "the surface returned no energy where a vibration is far from rest",
            ));
        }
        for row in energies.chunks_exact_mut(columns).skip(1).step_by(2) {
            row.reverse();
        }
        let hole = energies.iter().fold(f64::INFINITY, |low, e| low.min(*e)) - self.energy;
        let softest = modes
            .iter()
            .map(|i| self.w[*i])
            .fold(f64::INFINITY, f64::min);
        if hole < -LARGEST_HOLE * softest {
            return Err(SiError::runtime(format!(
                "a vibration leads to a place {:.1e} hartree below the one where it is at rest",
                -hole
            )));
        }
        let mut matrix = vec![0.0; size * size];
        let w: Vec<f64> = modes.iter().map(|i| self.w[*i]).collect();
        let [of_first, of_second] = [kinetic(rows), kinetic(columns)];
        for a in 0..rows {
            for c in 0..rows {
                for b in 0..columns {
                    matrix[(a * columns + b) * size + c * columns + b] += w[0] * of_first(a, c);
                }
            }
        }
        if let Some(w) = w.get(1) {
            for a in 0..rows {
                for b in 0..columns {
                    for d in 0..columns {
                        matrix[(a * columns + b) * size + a * columns + d] += w * of_second(b, d);
                    }
                }
            }
            self.add_the_arc_inside(&mut matrix, modes, first, second);
        }
        for (at, energy) in energies.iter().enumerate() {
            matrix[at * size + at] += (energy - self.energy).min(CAP);
        }
        let levels = if self.mirror.is_some() {
            let (values, vectors) = linalg::eigh(&matrix, size)?;
            let mut share = vec![0.0; size];
            for (row, near) in vectors.chunks_exact(size).zip(&near) {
                (share.iter_mut().zip(row)).for_each(|(share, v)| *share += near * v * v);
            }
            values.into_iter().zip(share).collect()
        } else {
            (linalg::eigvalsh(&matrix, size)?.into_iter())
                .map(|value| (value, 1.0))
                .collect()
        };
        let (cubic, quartic) = self.derivatives(modes);
        Ok(Cut {
            frequencies: w,
            cubic,
            quartic,
            levels,
        })
    }

    /// The kinetic energy that couples the two vibrations of a pair of which one bends
    /// the other.
    fn add_the_arc_inside(
        &self,
        matrix: &mut [f64],
        modes: &[usize],
        first: &[f64],
        second: &[f64],
    ) {
        let (columns, size) = (second.len(), first.len() * second.len());
        let forward = self.arcs.bend(modes[0], modes[1]);
        let backward = self.arcs.bend(modes[1], modes[0]);
        let (bend, w, bends, axis) = if forward != 0.0 {
            (forward, self.w[modes[0]], true, first)
        } else if backward != 0.0 {
            (backward, self.w[modes[1]], false, second)
        } else {
            return;
        };
        let slopes: Vec<f64> = axis.iter().map(|s| bend * slope_of_arc(*s)).collect();
        let of_square = kinetic(first.len().max(columns));
        for (at, row) in matrix.chunks_exact_mut(size).enumerate() {
            for (other, value) in row.iter_mut().enumerate() {
                let (a, b) = (at / columns, at % columns);
                let (c, d) = (other / columns, other % columns);
                // The vibration that bends, and then the one that is bent.
                let ((i, j), (k, l)) = if bends {
                    ((a, c), (b, d))
                } else {
                    ((b, d), (a, c))
                };
                *value += 0.5 * w * derivative(i, j) * (slopes[i] + slopes[j]) * derivative(k, l);
                if i == j {
                    *value += w * slopes[i] * slopes[i] * of_square(k, l);
                }
            }
        }
    }

    /// Third and fourth derivatives of the cut. The arcs of the vibrations that are
    /// held add to the fourth ones.
    fn derivatives(&self, modes: &[usize]) -> (Vec<f64>, Vec<f64>) {
        let (n, p) = (self.w.len(), modes.len());
        let cubic_of = |i: usize, l: usize| self.cubic[i * n + l];
        let mut cubic = vec![0.0; p * p * p];
        for (at, value) in cubic.iter_mut().enumerate() {
            let [i, j, k] = [at / p / p, at / p % p, at % p].map(|own| modes[own]);
            // Of three legs on two vibrations, two are on the same one.
            *value = if i == j {
                cubic_of(i, k)
            } else if i == k {
                cubic_of(i, j)
            } else {
                cubic_of(j, i)
            };
        }
        let mut quartic = vec![0.0; p * p];
        for (s, i) in modes.iter().enumerate() {
            for (t, j) in modes.iter().enumerate() {
                // The coefficient of `q_i² q_j²` from the vibrations that are held.
                let mut held = 0.0;
                for l in (0..n).filter(|l| !modes.contains(l)) {
                    let (one, other) = (self.arcs.bend(*i, l), self.arcs.bend(*j, l));
                    held += 0.5 * self.w[l] * one * other;
                    held += 0.25 * (cubic_of(*i, l) * other + cubic_of(*j, l) * one);
                }
                let legs = if i == j { 24.0 } else { 8.0 };
                quartic[s * p + t] = self.quartic[i * n + j] + legs * held;
            }
        }
        (cubic, quartic)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anharmonic::{path_sum_with, Path, PathSettings};
    use crate::pes::{DirectionalProduct, PesDeriv};

    /// Springs along the columns of a rotation, each a Morse oscillator or a double well.
    struct Apart {
        turn: [[f64; 3]; 3],
        springs: [Spring; 3],
    }

    #[derive(Clone, Copy)]
    enum Spring {
        /// Depth and range.
        Morse(f64, f64),
        /// Height of the barrier between two minima at `±distance`.
        Double(f64, f64),
    }

    impl Spring {
        /// Energy and its first two derivatives.
        fn at(self, x: f64) -> [f64; 3] {
            match self {
                Self::Morse(depth, range) => {
                    let e = (-range * x).exp();
                    [
                        depth * (1.0 - e).powi(2),
                        2.0 * depth * range * e * (1.0 - e),
                        2.0 * depth * range * range * e * (2.0 * e - 1.0),
                    ]
                }
                Self::Double(height, distance) => {
                    let q = x / distance;
                    [
                        height * (q * q - 1.0).powi(2),
                        4.0 * height * q * (q * q - 1.0) / distance,
                        4.0 * height * (3.0 * q * q - 1.0) / distance.powi(2),
                    ]
                }
            }
        }
    }

    impl Apart {
        fn new(springs: [Spring; 3]) -> Self {
            let (s, c) = 0.7_f64.sin_cos();
            let (t, d) = 0.4_f64.sin_cos();
            Self {
                turn: [[c, s, 0.0], [-s * d, c * d, t], [s * t, -c * t, d]],
                springs,
            }
        }

        fn parts(&self, x: &[f64]) -> [[f64; 3]; 3] {
            std::array::from_fn(|i| self.springs[i].at(dot(&self.turn[i], x)))
        }

        fn joined(&self, along: [f64; 3]) -> Vec<f64> {
            (0..3)
                .map(|axis| (0..3).map(|i| self.turn[i][axis] * along[i]).sum())
                .collect()
        }
    }

    impl Pes for Apart {
        fn evaluate(&mut self, xs: &[f64], _: usize, d: usize, _: u8) -> PesDeriv {
            let parts: Vec<_> = xs.chunks_exact(d).map(|x| self.parts(x)).collect();
            PesDeriv {
                energy: (parts.iter())
                    .map(|p| p.iter().map(|own| own[0]).sum())
                    .collect(),
                gradient: Some(
                    (parts.iter())
                        .flat_map(|p| self.joined(p.map(|own| own[1])))
                        .collect(),
                ),
                hessian: None,
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let parts = self.parts(x);
            Ok(DirectionalProduct {
                value: self.joined(std::array::from_fn(|i| parts[i][2] * dot(&self.turn[i], v))),
                cubic: Vec::new(),
                quartic: Vec::new(),
                ops: 1,
                scale: 1.0,
            })
        }
    }

    const MASS: f64 = 1_822.888_486_209;

    fn vibrations<P: Pes>(
        pes: &mut P,
        x: &[f64],
        mirror: Option<&Mirror>,
    ) -> Result<Vibrations, SiError> {
        let masses = [MASS; 3];
        let system = ColdSystem {
            masses: &masses,
            x_ts: x,
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let root = masses.iter().map(|m| m.sqrt()).collect();
        let mut along = PathDerivatives::at_rest(x, root, &[]);
        // The sum of first order measures the third derivatives.
        let (path, settings) = (Path::Rest(x), PathSettings::default());
        path_sum_with(
            pes,
            &system,
            beta(300.0),
            0.02,
            &[],
            &path,
            &settings,
            &mut along,
        )?;
        Vibrations::new(pes, &system, &mut along, false, mirror)
    }

    fn beta(kelvin: f64) -> f64 {
        1.0 / (crate::KB_DEFAULT * kelvin)
    }

    /// The levels of a Morse oscillator are known, and so is its first order. Three
    /// that are independent add up, in pairs as well.
    #[test]
    fn independent_morse_oscillators_have_the_sum_of_their_known_levels() {
        let morse = [(0.05, 0.9), (0.04, 0.7), (0.03, 0.8)];
        let mut pes = Apart::new(morse.map(|(depth, range)| Spring::Morse(depth, range)));
        let found = vibrations(&mut pes, &[0.0; 3], None).unwrap();
        assert_eq!((found.singles.len(), found.pairs.len()), (3, 3));
        for kelvin in [500.0, 300.0, 150.0] {
            let beta = beta(kelvin);
            let known: f64 = (morse.iter())
                .map(|(depth, range)| {
                    let w = range * (2.0 * depth / MASS).sqrt();
                    let shift = w * w / (4.0 * depth);
                    let last = (2.0 * depth / w - 0.5) as usize;
                    let sum: f64 = (0..=last)
                        .map(|n| n as f64 + 0.5)
                        .map(|n| (-beta * (w * n - shift * n * n)).exp())
                        .sum();
                    // `⟨(n + ½)²⟩` of the harmonic levels.
                    let coth = 1.0 / (0.5 * beta * w).tanh();
                    let first = beta * shift * (0.5 * coth * coth - 0.25);
                    sum.ln() + (2.0 * (0.5 * beta * w).sinh()).ln() - first
                })
                .sum();
            let own = found.beyond_first_order(beta);
            println!("{kelvin} {own} {known}");
            assert!((own - known).abs() < 3e-3, "{kelvin}: {own} {known}");
        }
    }

    /// With the mirror half way between two equal wells each has half of all levels.
    #[test]
    fn a_well_has_half_of_the_levels_that_it_shares_with_its_image() {
        let (height, distance) = (0.012, 0.75);
        let springs = [
            Spring::Double(height, distance),
            Spring::Morse(0.17, 1.0),
            Spring::Morse(0.15, 0.8),
        ];
        let mut pes = Apart::new(springs);
        let normal = pes.turn[0].to_vec();
        let x: Vec<f64> = normal.iter().map(|n| distance * n).collect();
        let mirror = Mirror {
            at: vec![0.0; 3],
            normal,
        };
        let found = vibrations(&mut pes, &x, Some(&mirror)).unwrap();
        let kelvin = 250.0;
        let at = (found.singles.iter())
            .position(|cut| {
                cut.levels
                    .iter()
                    .take(2)
                    .any(|(_, near)| (near - 0.5).abs() < 0.05)
            })
            .expect("the levels of both wells");
        let w = found.singles[at].frequencies[0];
        assert!((w - (8.0 * height / MASS).sqrt() / distance).abs() < 1e-6 * w);
        // A finer and wider grid over both wells.
        let (n, reach) = (301, 2.2);
        let step = 2.0 * reach / (n - 1) as f64;
        let mut matrix = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                matrix[i * n + j] = kinetic(n)(i, j) * (STEP / step).powi(2) / MASS;
            }
            matrix[i * n + i] += springs[0].at(-reach + step * i as f64)[0];
        }
        let beta = beta(kelvin);
        let both: f64 = (linalg::eigvalsh(&matrix, n).unwrap().iter())
            .map(|level| (-beta * level).exp())
            .sum();
        let own: f64 = (found.singles[at].levels.iter())
            .map(|(level, near)| near * (-beta * level).exp())
            .sum();
        println!("{} {}", own, 0.5 * both);
        assert!((own / (0.5 * both)).ln().abs() < 2e-3);
    }

    #[test]
    fn a_deeper_place_within_reach_is_refused() {
        let springs = [
            Spring::Double(0.012, 0.75),
            Spring::Morse(0.17, 1.0),
            Spring::Morse(0.15, 0.8),
        ];
        let mut pes = Apart::new(springs);
        // A slope towards the other well.
        struct Tilted(Apart);
        impl Pes for Tilted {
            fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
                let mut out = self.0.evaluate(xs, n, d, deriv);
                for (energy, x) in out.energy.iter_mut().zip(xs.chunks_exact(d)) {
                    if dot(&self.0.turn[0], x) < 0.0 {
                        *energy -= 0.01;
                    }
                }
                out
            }

            fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
                self.0.directional(x, v)
            }
        }
        let x: Vec<f64> = pes.turn[0].iter().map(|n| 0.75 * n).collect();
        assert!(vibrations(&mut pes, &x, None).is_ok());
        let refused = vibrations(&mut Tilted(pes), &x, None);
        assert!(refused.unwrap_err().to_string().contains("below the one"));
    }

    #[test]
    fn the_melon_is_the_integral_of_three_propagators() {
        let (w, beta) = ([0.3, 0.5, 1.1], 7.0);
        let n = 20_000;
        let propagator =
            |w: f64, t: f64| (w * (0.5 * beta - t)).cosh() / (2.0 * (0.5 * beta * w).sinh());
        let sum: f64 = (0..n)
            .map(|k| (k as f64 + 0.5) * beta / n as f64)
            .map(|t| w.iter().map(|w| propagator(*w, t)).product::<f64>())
            .sum();
        assert!((sum * beta / n as f64 - melon(w, beta)).abs() < 1e-6);
        // Two that add up to the third.
        assert!((melon([0.3, 0.8, 0.5], beta) - melon([0.3, 0.8, 0.5 + 1e-9], beta)).abs() < 1e-7);
    }

    #[test]
    fn an_arc_follows_the_valley_and_can_be_turned_back() {
        // The first vibration stretches the second one: `V = 2 (X_1 - 0.1 X_0²)²`.
        let (w, bend) = ([1.0, 4.0], 0.1);
        let cubic = [0.0, -2.0 * w[1] * bend, 0.0, 0.0];
        let arcs = Arcs::new(&w, &cubic);
        assert_eq!(arcs.order, [0, 1]);
        assert!((arcs.bend(0, 1) - bend).abs() < 1e-15 && arcs.bend(1, 0) == 0.0);
        let near = arcs.along(&[(0, 0.05)]);
        assert!((near[1] - bend * 0.05 * 0.05).abs() < 1e-7);
        let back = arcs.back(arcs.along(&[(0, 3.0), (1, -1.2)]));
        assert!((back[0] - 3.0).abs() < 1e-12 && (back[1] + 1.2).abs() < 1e-12);
        let slope = (arc(2.0 + 1e-5) - arc(2.0 - 1e-5)) / 2e-5;
        assert!((slope - slope_of_arc(2.0)).abs() < 1e-8);
    }

    /// The saddle in another frame and with its atoms in another order.
    #[test]
    fn the_mirror_is_turned_onto_the_well() {
        let masses: Vec<f64> = vec![12.0, 12.0, 12.0, 16.0, 16.0, 16.0, 1.0, 1.0, 1.0];
        let x = [0.0, 0.1, 0.0, 2.5, 0.0, 0.3, 1.1, 0.9, -0.4];
        let normal = [0.1, 0.0, 0.2, -0.3, 0.1, 0.0, 0.8, 0.4, -0.2];
        let weighted: Vec<f64> = x.iter().zip(&masses).map(|(x, m)| x * m.sqrt()).collect();
        let saddle = Mirror {
            at: weighted,
            normal: normal.to_vec(),
        };
        // The well has the atoms 1, 2, 0 of the saddle, turned about an axis and moved.
        let atoms = [1, 2, 0];
        let turn = {
            let (w, v) = (0.6_f64.cos(), [0.36, 0.48, 0.8].map(|a| a * 0.6_f64.sin()));
            move |a: &[f64]| -> Vec<f64> {
                let cross = |a: &[f64], b: &[f64]| -> Vec<f64> {
                    (0..3)
                        .map(|i| {
                            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                            a[j] * b[k] - a[k] * b[j]
                        })
                        .collect()
                };
                let once = cross(&v, a);
                let twice = cross(&v, &once);
                (0..3)
                    .map(|i| a[i] + 2.0 * (w * once[i] + twice[i]))
                    .collect()
            }
        };
        let moved = |v: &[f64], shift: f64| -> Vec<f64> {
            (atoms.iter())
                .flat_map(|a| turn(&v[3 * a..3 * a + 3]))
                .map(|x| x + shift)
                .collect()
        };
        let own: Vec<f64> = atoms
            .iter()
            .flat_map(|a| masses[3 * a..3 * a + 3].to_vec())
            .collect();
        let well = moved(&x, 0.7);
        let system = ColdSystem {
            masses: &own,
            x_ts: &well,
            e_ts: 0.0,
            molecule: true,
            periodic: false,
        };
        let found = saddle.onto(&atoms, &system).unwrap();
        for ((at, x), m) in found.at.iter().zip(&well).zip(&own) {
            assert!((at - x * m.sqrt()).abs() < 1e-9);
        }
        for (found, known) in found.normal.iter().zip(moved(&normal, 0.0)) {
            assert!((found - known).abs() < 1e-9);
        }
        let image = found.image(&found.at);
        assert!(image
            .iter()
            .zip(&found.at)
            .all(|(a, b)| (a - b).abs() < 1e-9));
    }
}
