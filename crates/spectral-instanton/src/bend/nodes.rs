//! Hessians of a ring from a few points of its path.
//!
//! The Hessian of a bead depends on its place on the path only, and it is smooth
//! in the mass-weighted length of the path. It is measured at Chebyshev-Lobatto
//! points of that length and interpolated to the beads. On H + CH4 at 100 K, 17
//! points give the determinant that 64 beads give to `4e-4` in its logarithm.
//! Points at equal imaginary times need more than 33, because the path crosses
//! the barrier in a small part of the time.
//!
//! The six rigid motions of a free molecule need no product. The energy does not
//! change under them, so the Hessian along each follows from the gradient.

use std::f64::consts::PI;

use super::{gram, Ring, RIGID};
use crate::error::SiError;
use crate::interpolated::{chebyshev_lobatto, lengths_along, HessianTable};
use crate::linalg;
use crate::pes::Pes;

/// Samples of the path that measure its length.
const SAMPLES: usize = 1024;
/// Largest part of a product along a rigid motion that may differ from what the
/// gradient gives. A surface that is not invariant is measured along every
/// coordinate.
const INVARIANT: f64 = 1e-3;

/// A ring as a cosine series in the imaginary time, with its length.
#[derive(Clone)]
struct Path {
    d: usize,
    cosines: Vec<f64>,
    /// Place on the length at equal times, from -1 to 1.
    places: Vec<f64>,
}

impl Path {
    /// `None` for a ring that rests at one point.
    fn new(y: &[f64], d: usize) -> Option<Self> {
        let n = y.len() / d;
        let mut cosines = vec![0.0; n * d];
        for (k, row) in cosines.chunks_exact_mut(d).enumerate() {
            let scale = if k == 0 { 1.0 } else { 2.0 } / n as f64;
            for (j, bead) in y.chunks_exact(d).enumerate() {
                let c = scale * (PI * k as f64 * (j as f64 + 0.5) / n as f64).cos();
                for (out, v) in row.iter_mut().zip(bead) {
                    *out += c * v;
                }
            }
        }
        let mut path = Self {
            d,
            cosines,
            places: Vec::new(),
        };
        let lengths =
            lengths_along((0..=SAMPLES).map(|i| path.position(PI * i as f64 / SAMPLES as f64)));
        let total = lengths[SAMPLES];
        if !(total.is_finite() && total > 0.0) {
            return None;
        }
        path.places = lengths.iter().map(|l| 2.0 * l / total - 1.0).collect();
        Some(path)
    }

    fn position(&self, angle: f64) -> Vec<f64> {
        let mut out = vec![0.0; self.d];
        let twice = 2.0 * angle.cos();
        let (mut before, mut now) = (angle.cos(), 1.0);
        for row in self.cosines.chunks_exact(self.d) {
            for (o, c) in out.iter_mut().zip(row) {
                *o += now * c;
            }
            (before, now) = (now, twice * now - before);
        }
        out
    }

    fn place(&self, angle: f64) -> f64 {
        let at = angle / PI * SAMPLES as f64;
        let below = (at as usize).min(SAMPLES - 1);
        let part = at - below as f64;
        self.places[below] + part * (self.places[below + 1] - self.places[below])
    }

    fn angle(&self, place: f64) -> f64 {
        let above = self.places.partition_point(|p| *p < place);
        let below = above.clamp(1, SAMPLES) - 1;
        let step = self.places[below + 1] - self.places[below];
        let part = if step > 0.0 {
            ((place - self.places[below]) / step).clamp(0.0, 1.0)
        } else {
            0.0
        };
        PI * (below as f64 + part) / SAMPLES as f64
    }
}

/// Mass-weighted Hessians along a ring.
pub(super) enum Along {
    /// At every bead.
    Beads(Vec<Vec<f64>>),
    /// At points of the path length.
    Points {
        path: Box<PathTable>,
        hessians: Vec<Vec<f64>>,
    },
}

pub(super) struct PathTable {
    path: Path,
    table: HessianTable,
}

impl Along {
    /// `hessians` at Chebyshev-Lobatto points of the length of `path`.
    fn on(path: Path, hessians: Vec<Vec<f64>>) -> Result<Self, SiError> {
        let measured: Vec<&[f64]> = hessians.iter().map(Vec::as_slice).collect();
        let table = HessianTable::new(chebyshev_lobatto(hessians.len()), &measured)?;
        Ok(Self::Points {
            path: Box::new(PathTable { path, table }),
            hessians,
        })
    }

    /// How many points these are, or `None` at the beads.
    pub(super) fn points(&self) -> Option<usize> {
        match self {
            Self::Beads(_) => None,
            Self::Points { hessians, .. } => Some(hessians.len()),
        }
    }

    /// From every second point, or `None` for less than five of them.
    pub(super) fn thinned(&self) -> Result<Option<Self>, SiError> {
        match self {
            Self::Points { path, hessians } if hessians.len() >= 9 => {
                let kept = hessians.iter().step_by(2).cloned().collect();
                Self::on(path.path.clone(), kept).map(Some)
            }
            _ => Ok(None),
        }
    }

    /// Hessians at the beads of an even ring of `n` beads on the same path.
    pub(super) fn at_beads(&self, n: usize) -> Result<Vec<Vec<f64>>, SiError> {
        match self {
            Self::Beads(blocks) if blocks.len() == n => Ok(blocks.clone()),
            Self::Beads(blocks) => {
                let width = blocks[0].len();
                let fine = super::refine(&blocks.concat(), blocks.len(), width);
                Ok(fine.chunks_exact(width).map(<[f64]>::to_vec).collect())
            }
            Self::Points { path, .. } => (0..n)
                .map(|j| {
                    let place = path.path.place(PI * (j as f64 + 0.5) / n as f64);
                    path.table.at(place)
                })
                .collect(),
        }
    }
}

/// The rigid motions at one geometry, what the Hessian does to them, and the
/// directions across them. All in mass-weighted coordinates.
struct RigidFrame {
    /// `d × 6`, orthonormal.
    rigid: Vec<f64>,
    /// The Hessian times `rigid`.
    turned: Vec<f64>,
    /// `d × (d - 6)`, orthonormal.
    across: Vec<f64>,
    /// Makes each direction across a unit vector in Cartesian coordinates.
    scale: Vec<f64>,
}

impl RigidFrame {
    /// `None` for atoms on a line, which have five rigid motions.
    fn new(x: &[f64], g: &[f64], root: &[f64]) -> Result<Option<Self>, SiError> {
        let d = x.len();
        let mut centre = [0.0; 3];
        let mut total = 0.0;
        for (i, (v, r)) in x.iter().zip(root).enumerate() {
            centre[i % 3] += r * r * v;
            total += r * r;
        }
        for c in &mut centre {
            *c *= 3.0 / total;
        }
        let mut motions = vec![0.0; d * RIGID];
        let mut images = vec![0.0; d * RIGID];
        for a in 0..d {
            let axis = a % 3;
            let first = a - axis;
            let (next, last) = ((axis + 1) % 3, (axis + 2) % 3);
            let motion = &mut motions[a * RIGID..][..RIGID];
            motion[axis] = root[a];
            motion[3 + next] = root[a] * (x[first + last] - centre[last]);
            motion[3 + last] = -root[a] * (x[first + next] - centre[next]);
            // The gradient turns with the molecule.
            let image = &mut images[a * RIGID..][..RIGID];
            image[3 + next] = g[first + last] / root[a];
            image[3 + last] = -g[first + next] / root[a];
        }
        let (rigid, rank) = linalg::orthonormal_span(&motions, d, RIGID)?;
        if rank != RIGID {
            return Ok(None);
        }
        // `motions = rigid · mix`, so `turned · mix = images`.
        let mix = gram(&rigid, RIGID, &motions, RIGID);
        let transposed = |m: &[f64], rows: usize, columns: usize| -> Vec<f64> {
            (0..columns)
                .flat_map(|c| (0..rows).map(move |r| m[r * columns + c]))
                .collect()
        };
        let turned = linalg::solve_columns(
            &transposed(&mix, RIGID, RIGID),
            RIGID,
            &transposed(&images, d, RIGID),
            d,
        )?;
        let turned = transposed(&turned, RIGID, d);
        let across = linalg::orthonormal_complement(&rigid, d, RIGID)?;
        let width = d - RIGID;
        if across.len() != d * width {
            return Ok(None);
        }
        let scale = (0..width)
            .map(|c| {
                let squares = (0..d).map(|a| (across[a * width + c] / root[a]).powi(2));
                1.0 / squares.sum::<f64>().sqrt()
            })
            .collect();
        Ok(Some(Self {
            rigid,
            turned,
            across,
            scale,
        }))
    }

    /// The Hessian from its products `measured` along the directions across, or
    /// `None` when these do not agree with the rigid motions.
    fn hessian(&self, measured: &[f64]) -> Option<Vec<f64>> {
        let d = self.rigid.len() / RIGID;
        let width = d - RIGID;
        let mixed = gram(&self.turned, RIGID, &self.across, width);
        let seen = gram(&self.rigid, RIGID, measured, width);
        let largest = measured.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        if (mixed.iter().zip(&seen)).any(|(a, b)| !((a - b).abs() <= INVARIANT * largest)) {
            return None;
        }
        let inner = gram(&self.across, width, measured, width);
        let still = gram(&self.rigid, RIGID, &self.turned, RIGID);
        // `[rigid, across] · block · [rigid, across]ᵀ`
        let mut block = vec![0.0; d * d];
        for i in 0..RIGID {
            for j in 0..RIGID {
                block[i * d + j] = 0.5 * (still[i * RIGID + j] + still[j * RIGID + i]);
            }
            for c in 0..width {
                block[i * d + RIGID + c] = mixed[i * width + c];
                block[(RIGID + c) * d + i] = mixed[i * width + c];
            }
        }
        for b in 0..width {
            for c in 0..width {
                block[(RIGID + b) * d + RIGID + c] =
                    0.5 * (inner[b * width + c] + inner[c * width + b]);
            }
        }
        let basis = super::beside(&self.rigid, RIGID, &self.across, width);
        let half = super::combine(&basis, d, &block, d);
        let mut out = vec![0.0; d * d];
        for a in 0..d {
            for b in 0..=a {
                let v = super::dot(&half[a * d..(a + 1) * d], &basis[b * d..(b + 1) * d]);
                out[a * d + b] = v;
                out[b * d + a] = v;
            }
        }
        Some(out)
    }
}

impl<P: Pes> Ring<'_, P> {
    /// Hessians along the ring `y` from `count` points of its path, or from its
    /// beads when these are not more. The points of `known`, which has about half
    /// of them, are not measured again.
    pub(super) fn along(
        &mut self,
        y: &[f64],
        count: usize,
        known: Option<&Along>,
    ) -> Result<Along, SiError> {
        let path = if count < self.n {
            Path::new(y, self.d)
        } else {
            None
        };
        let Some(path) = path else {
            return Ok(Along::Beads(self.curvatures(&self.cartesian(y), self.n)?));
        };
        let nodes = chebyshev_lobatto(count);
        let kept: &[Vec<f64>] = match known {
            Some(Along::Points { hessians, .. }) if 2 * hessians.len() == count + 1 => hessians,
            _ => &[],
        };
        let is_known = |j: usize| !kept.is_empty() && j % 2 == 0;
        let missing: Vec<f64> = (nodes.iter().enumerate())
            .filter(|(j, _)| !is_known(*j))
            .flat_map(|(_, &node)| path.position(path.angle(node)))
            .collect();
        let points = self.cartesian(&missing);
        let mut fresh = self
            .curvatures(&points, missing.len() / self.d)?
            .into_iter();
        let mut kept = kept.iter().cloned();
        let hessians = (0..count)
            .filter_map(|j| {
                if is_known(j) {
                    kept.next()
                } else {
                    fresh.next()
                }
            })
            .collect();
        Along::on(path, hessians)
    }

    /// Mass-weighted Hessians at `n` Cartesian points, without products along the
    /// rigid motions.
    fn curvatures(&mut self, x: &[f64], n: usize) -> Result<Vec<Vec<f64>>, SiError> {
        let d = self.d;
        if !self.invariant || d <= RIGID {
            return self.hessians(x, n);
        }
        let gradient = self
            .pes
            .try_evaluate(x, n, d, 1)?
            .gradient
            .ok_or_else(|| SiError::runtime("the surface returned no gradient"))?;
        self.forces += n as u64;
        let mut frames = Vec::with_capacity(n);
        for (point, g) in x.chunks_exact(d).zip(gradient.chunks_exact(d)) {
            let Some(frame) = RigidFrame::new(point, g, &self.root)? else {
                return self.hessians(x, n);
            };
            frames.push(frame);
        }
        let across = d - RIGID;
        let mut directions = vec![0.0; across * n * d];
        for c in 0..across {
            for (j, frame) in frames.iter().enumerate() {
                for a in 0..d {
                    directions[(c * n + j) * d + a] =
                        frame.across[a * across + c] * frame.scale[c] / self.root[a];
                }
            }
        }
        let columns = self.pes.products(x, &directions, n, d, across)?;
        self.hvps += (n * across) as u64;
        let mut out = Vec::with_capacity(n);
        for (j, frame) in frames.iter().enumerate() {
            let mut measured = vec![0.0; d * across];
            for c in 0..across {
                for a in 0..d {
                    measured[a * across + c] =
                        columns[(c * n + j) * d + a] / (frame.scale[c] * self.root[a]);
                }
            }
            match frame.hessian(&measured) {
                Some(hessian) => out.push(hessian),
                None => {
                    self.invariant = false;
                    return self.hessians(x, n);
                }
            }
        }
        Ok(out)
    }
}
