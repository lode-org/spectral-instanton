//! The size of a soft vibration from its levels in the real potential.
//!
//! The third and fourth derivative at the saddle do not tell how a vibration ends that
//! softens away from it, and can give a size that is too small or none. Energies and
//! slopes at places along the vibration give its potential, and the levels there the
//! partition function. The places go outwards until the motion is inside them, and get
//! twice as close until the size stays, both to [`TOLERANCE`].
//!
//! The other vibrations give way with the square of the displacement `q`, by
//! `-V‴ q²/2λ`. So the places lie on a parabola, with the energy that the surface has
//! there. This is exact up to the fourth order. A force of the others at a place on the
//! straight line would tell the same there, but `g²/2λ` is soon more than the whole
//! energy further out. The unstable mode does not give way: its parabola leaves the ridge.
//!
//! The potential of a degenerate pair is `a(r) + b(r) cos nφ` in its plane, with `n`
//! equal directions. Both sides of a line along `φ = 0` give both for `n = 3`, and two
//! lines for `n = 4`. With more directions `b` is small and left out.

use super::{LooseModes, Mode, DIRECTIONS};
use crate::bend::single::cubic;
use crate::cold::ColdSystem;
use crate::error::SiError;
use crate::linalg;
use crate::pes::{Pes, Phase};
use crate::quad::gauss_legendre_rule;
use std::collections::BTreeMap;
use std::f64::consts::PI;

/// Largest part of the motion beyond the places, and change of the size with places twice
/// as close. The bars are printed with two digits.
const TOLERANCE: f64 = 0.01;
/// Places on each side at the start, a width of the harmonic motion apart.
const FIRST: usize = 2;
/// Widths of the harmonic motion after which nothing holds it.
const FARTHEST: usize = 12;
/// Most places within a width.
const FINEST: usize = 64;
/// Widths that the potential goes on beyond the last place.
const BEYOND: f64 = 4.0;
/// Energy over `kT` that the motion does not reach.
const HIGH: f64 = 45.0;
/// Points that look for where the potential is below [`HIGH`].
const LOOKS: usize = 4000;
/// Points for the levels of one vibration, and the part of its range on each side of it.
const GRID: usize = 241;
const MARGIN: f64 = 0.15;
/// Quanta of the oscillator functions for a pair, their radial points, and the range over
/// that of the potential.
const SHELLS: usize = 30;
const RADII: usize = 120;
const WIDER: f64 = 1.7;
const HARTREE_TO_WAVENUMBER: f64 = 219_474.631_363_2;

/// Why the other vibrations have no part of the bar.
pub(crate) enum Missing {
    /// One of them has no size.
    Size(String),
    Other(String),
}

/// A line of places, by its part along each vibration and what this gives way with `q²`.
struct Line {
    along: Vec<f64>,
    bend: Vec<f64>,
}

/// Places at one distance from each other from the saddle outwards, with the energy over
/// it and the slope outwards. Both are without the parabola of the vibration.
struct Side {
    step: f64,
    rest: Vec<(f64, f64)>,
}

impl Side {
    fn end(&self) -> f64 {
        (self.rest.len() - 1) as f64 * self.step
    }

    /// Beyond the last place it goes on with the slope there.
    fn at(&self, r: f64) -> f64 {
        let place = r.min(self.end()) / self.step;
        let i = (place as usize).min(self.rest.len() - 2);
        let slope = self.rest[self.rest.len() - 1].1;
        cubic(self.rest[i], self.rest[i + 1], self.step, place - i as f64)
            + slope * (r - self.end()).max(0.0)
    }
}

/// `ln` of the partition function of `modes` harmonic modes, with its sign reversed.
fn harmonic(beta: f64, curvature: f64, modes: f64) -> f64 {
    let x = 0.5 * beta * curvature.sqrt();
    modes * (x + (-(-2.0 * x).exp_m1()).ln())
}

/// Where `energy` is less than [`HIGH`] over its lowest value between `from` and `to`, with
/// one look more on each side.
fn range(energy: impl Fn(f64) -> f64, from: f64, to: f64, beta: f64) -> [f64; 2] {
    let at = |i: usize| from + (to - from) * i as f64 / LOOKS as f64;
    let levels: Vec<f64> = (0..=LOOKS).map(|i| energy(at(i))).collect();
    let top = levels.iter().copied().fold(f64::INFINITY, f64::min) + HIGH / beta;
    let first = levels.iter().position(|level| *level <= top);
    let last = levels.iter().rposition(|level| *level <= top);
    let first = first.map_or(0, |i| i.saturating_sub(1));
    let last = last.map_or(LOOKS, |i| (i + 1).min(LOOKS));
    [first, last].map(at)
}

/// `ln` of the sum over the levels between two sides over the harmonic one, with the mean
/// of `volume`, and the part of the density beyond the places.
fn on_a_line(
    [plus, minus]: [&Side; 2],
    beta: f64,
    curvature: f64,
    volume: impl Fn(f64) -> f64,
) -> Result<(f64, f64), SiError> {
    let energy = |q: f64| {
        let side = if q < 0.0 { minus } else { plus };
        0.5 * curvature * q * q + side.at(q.abs())
    };
    let wide = plus.end() + BEYOND * width(beta, curvature);
    let [low, high] = range(energy, -wide, wide, beta);
    let more = MARGIN * (high - low);
    let spacing = (high - low + 2.0 * more) / (GRID - 1) as f64;
    let at = |i: usize| low - more + spacing * i as f64;
    let mut matrix = vec![0.0; GRID * GRID];
    for i in 0..GRID {
        for j in 0..GRID {
            let apart = i.abs_diff(j);
            let sign = if apart % 2 == 0 { 1.0 } else { -1.0 };
            matrix[i * GRID + j] = match apart {
                0 => PI * PI / 6.0 / spacing.powi(2) + energy(at(i)),
                _ => sign / (apart as f64 * spacing).powi(2),
            };
        }
    }
    let (levels, states) = linalg::eigh(&matrix, GRID)?;
    let weights: Vec<f64> = (levels.iter())
        .map(|level| (-beta * (level - levels[0])).exp())
        .collect();
    let sum: f64 = weights.iter().sum();
    let (mut mean, mut beyond) = (0.0, 0.0);
    for i in 0..GRID {
        let density = (weights.iter().enumerate())
            .map(|(k, weight)| weight * states[i * GRID + k].powi(2))
            .sum::<f64>()
            / sum;
        mean += density * volume(at(i)).max(0.0);
        if at(i).abs() > plus.end() {
            beyond += density;
        }
    }
    let size = sum.ln() - beta * levels[0] + harmonic(beta, curvature, 1.0) + mean.ln();
    Ok((size, beyond))
}

/// Radial functions of the oscillator of frequency one in a plane with angular momentum
/// `m` at each of `radii`, by the number of their nodes.
fn radial(m: usize, radii: &[f64]) -> Vec<Vec<f64>> {
    let ln_norm = 0.5 * (2f64.ln() - (1..=m).map(|i| (i as f64).ln()).sum::<f64>());
    let lowest = |x: &f64| (ln_norm + m as f64 * x.ln() - 0.5 * x * x).exp();
    let mut out: Vec<Vec<f64>> = vec![radii.iter().map(lowest).collect()];
    for n in 0..(SHELLS - m) / 2 {
        let (k, l) = (n as f64, m as f64);
        let next = (radii.iter().enumerate())
            .map(|(p, x)| {
                let before = if n > 0 { out[n - 1][p] } else { 0.0 };
                let own = (2.0 * k + 1.0 + l - x * x) * out[n][p];
                (own - (k * (k + l)).sqrt() * before) / ((k + 1.0) * (k + 1.0 + l)).sqrt()
            })
            .collect();
        out.push(next);
    }
    out
}

/// The same as [`on_a_line`] in the plane of a pair with the potential
/// `λr²/2 + a(r) + b(r) cos nφ`. `volume` is the mean over the directions.
fn in_a_plane(
    [a, b]: [&dyn Fn(f64) -> f64; 2],
    (fold, end): (usize, f64),
    beta: f64,
    curvature: f64,
    volume: impl Fn(f64) -> f64,
) -> Result<(f64, f64), SiError> {
    let lowest = |r: f64| 0.5 * curvature * r * r + a(r) - b(r).abs();
    let far = end + BEYOND * width(beta, curvature);
    let reach = WIDER * range(lowest, 0.0, far, beta)[1];
    let omega = 1.2 * SHELLS as f64 / (reach * reach);
    let far = (2.6 * SHELLS as f64 / omega).sqrt();
    let rule = gauss_legendre_rule(RADII)?;
    let radii: Vec<f64> = rule.nodes.iter().map(|x| 0.5 * far * (x + 1.0)).collect();
    let areas: Vec<f64> = (rule.weights.iter().zip(&radii))
        .map(|(weight, r)| 0.5 * far * weight * r)
        .collect();
    let scaled: Vec<f64> = radii.iter().map(|r| r * omega.sqrt()).collect();
    let functions: Vec<Vec<Vec<f64>>> = (0..=SHELLS).map(|m| radial(m, &scaled)).collect();
    // The functions have the norm of the scaled radius.
    let weighted = |of: &dyn Fn(f64) -> f64| -> Vec<f64> {
        let values = radii.iter().zip(&areas);
        values.map(|(r, area)| omega * area * of(*r)).collect()
    };
    let mean = weighted(&|r| 0.5 * (curvature - omega * omega) * r * r + a(r));
    let ripple = weighted(&|r| 0.5 * b(r));
    let element = |f: &[f64], g: &[f64], of: &[f64]| -> f64 {
        f.iter().zip(g).zip(of).map(|((f, g), of)| f * g * of).sum()
    };
    let most = SHELLS as i64;
    let mut blocks = Vec::with_capacity(fold);
    for block in 0..fold as i64 {
        let states: Vec<(i64, usize)> = (-most..=most)
            .filter(|m| m.rem_euclid(fold as i64) == block)
            .flat_map(|m| (0..functions[m.unsigned_abs() as usize].len()).map(move |n| (m, n)))
            .collect();
        let of = |(m, n): (i64, usize)| &functions[m.unsigned_abs() as usize][n][..];
        let size = states.len();
        let mut matrix = vec![0.0; size * size];
        for (i, &left) in states.iter().enumerate() {
            for (j, &right) in states.iter().enumerate() {
                let turn = (left.0 - right.0).unsigned_abs() as usize;
                matrix[i * size + j] = match turn {
                    0 => element(of(left), of(right), &mean),
                    turn if turn == fold => element(of(left), of(right), &ripple),
                    _ => 0.0,
                };
            }
            let quanta = 2 * left.1 + left.0.unsigned_abs() as usize + 1;
            matrix[i * size + i] += omega * quanta as f64;
        }
        let (levels, vectors) = linalg::eigh(&matrix, size)?;
        blocks.push((states, levels, vectors));
    }
    let lowest = (blocks.iter()).fold(f64::INFINITY, |low, (_, levels, _)| low.min(levels[0]));
    let mut sum = 0.0;
    let mut density = vec![0.0; RADII];
    for (states, levels, vectors) in &blocks {
        let size = states.len();
        for (k, level) in levels.iter().enumerate() {
            let weight = (-beta * (level - lowest)).exp();
            sum += weight;
            if weight < 1e-10 {
                continue;
            }
            for m in states.chunk_by(|a, b| a.0 == b.0) {
                let first = states.iter().position(|state| *state == m[0]).unwrap_or(0);
                let functions = &functions[m[0].0.unsigned_abs() as usize];
                for (p, density) in density.iter_mut().enumerate() {
                    let value: f64 = (functions.iter().enumerate())
                        .map(|(n, function)| function[p] * vectors[(first + n) * size + k])
                        .sum();
                    *density += weight * value * value;
                }
            }
        }
    }
    let (mut mean, mut beyond) = (0.0, 0.0);
    for ((r, area), density) in radii.iter().zip(&areas).zip(&density) {
        let part = omega * area * density / sum;
        mean += part * volume(*r);
        if *r > end {
            beyond += part;
        }
    }
    let size = sum.ln() - beta * lowest + harmonic(beta, curvature, 2.0) + mean.ln();
    Ok((size, beyond))
}

/// Width of the harmonic motion along a mode.
fn width(beta: f64, curvature: f64) -> f64 {
    let omega = curvature.sqrt();
    (0.5 / (omega * (0.5 * beta * omega).tanh())).sqrt()
}

/// The size of a vibration of this `width` with enough places on each of `sides`. `place`
/// gives a side the energy and the slope outwards at a distance, without the parabola.
fn settle(
    width: f64,
    sides: usize,
    mut place: impl FnMut(usize, f64) -> Result<(f64, f64), SiError>,
    size: impl Fn(&[Side]) -> Result<(f64, f64), SiError>,
) -> Result<f64, SiError> {
    let mut known = vec![BTreeMap::from([(0, (0.0, 0.0))]); sides];
    let (mut widths, mut parts, mut last) = (FIRST, 1, None);
    loop {
        let mut all = Vec::with_capacity(sides);
        for (side, known) in known.iter_mut().enumerate() {
            let step = width / parts as f64;
            let mut rest = Vec::with_capacity(widths * parts + 1);
            for i in 0..=widths * parts {
                let key = i * (FINEST / parts);
                let found = match known.get(&key) {
                    Some(found) => *found,
                    None => place(side, i as f64 * step)?,
                };
                known.insert(key, found);
                rest.push(found);
            }
            all.push(Side { step, rest });
        }
        let (found, beyond) = size(&all)?;
        if !(found.is_finite() && beyond <= TOLERANCE) {
            (widths, last) = (widths + 1, None);
            if widths > FARTHEST {
                return Err(SiError::runtime(format!(
                    "it is not held within {FARTHEST} widths of its harmonic motion"
                )));
            }
            continue;
        }
        if last.is_some_and(|last: f64| (found - last).abs() <= TOLERANCE) {
            return Ok(found);
        }
        if parts == FINEST {
            return Err(SiError::runtime(format!(
                "it still changes with {FINEST} places in a width of its harmonic motion"
            )));
        }
        (last, parts) = (Some(found), 2 * parts);
    }
}

impl LooseModes {
    /// [`Self::size_beside`] with both sets of derivatives and the size of each vibration
    /// from its levels. That takes about ten to thirty gradients for each, and at most
    /// `2 · FARTHEST · FINEST`.
    pub fn measured_beside<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
        slope: &[f64],
        drop: Option<f64>,
    ) -> Result<f64, Missing> {
        let mut known: Vec<([Option<usize>; 2], f64)> = Vec::new();
        let mut without = false;
        let mut part = |own: &Self| {
            own.size_beside_with(beta, slope, drop, &mut |mode| {
                if let Some((_, size)) = known.iter().find(|(at, _)| *at == mode.at) {
                    return Ok(*size);
                }
                let size = self.measured(pes, system, mode, beta);
                without |= size.is_err();
                known.push((mode.at, *size.as_ref().unwrap_or(&f64::NAN)));
                size
            })
        };
        let size = part(self).and_then(|size| match &self.short {
            Some(short) => Ok(size.max(part(short)?)),
            None => Ok(size),
        });
        size.map_err(|error| {
            if without {
                Missing::Size(error.to_string())
            } else {
                Missing::Other(error.to_string())
            }
        })
    }

    fn measured<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        mode: &Mode,
        beta: f64,
    ) -> Result<f64, SiError> {
        pes.set_phase(Phase::Saddle);
        let size = match (mode.at, &mode.plane) {
            ([Some(k), None], None) => {
                let line = self.line(&[(k, 1.0)], &mode.second);
                settle(
                    width(beta, mode.curvature),
                    2,
                    |side, r| {
                        let sign = [1.0, -1.0][side];
                        self.beside_parabola(pes, system, (&line, sign), mode.curvature, r)
                    },
                    |sides| {
                        let sides = [&sides[0], &sides[1]];
                        on_a_line(sides, beta, mode.curvature, |q| mode.volume.at(q))
                    },
                )
            }
            ([Some(k), Some(other)], Some(plane)) => {
                self.measured_pair(pes, system, (mode, plane), [k, other], beta)
            }
            _ => Err(SiError::runtime("it has no place among the vibrations")),
        };
        size.map_err(|error| {
            let name = mode.curvature.sqrt() * HARTREE_TO_WAVENUMBER;
            let what = if mode.plane.is_some() {
                "pair of vibrations"
            } else {
                "vibration"
            };
            SiError::runtime(format!("the {what} of {name:.0} cm-1 has no size: {error}"))
        })
    }

    fn measured_pair<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        (mode, plane): (&Mode, &super::Plane),
        [k, other]: [usize; 2],
        beta: f64,
    ) -> Result<f64, SiError> {
        let mut toward = |angle: f64| -> Result<Line, SiError> {
            let direction = [(k, angle.cos()), (other, angle.sin())];
            if angle == 0.0 {
                return Ok(self.line(&direction, &mode.second));
            }
            let ((second, _), _) =
                self.derivatives(pes, system, &direction, self.short.is_some())?;
            Ok(self.line(&direction, &second))
        };
        let first = toward(plane.start)?;
        let across = match plane.fold {
            4 => Some(toward(plane.start + 0.25 * PI)?),
            _ => None,
        };
        let lines = match &across {
            Some(across) => [(&first, 1.0), (across, 1.0)],
            None => [(&first, 1.0), (&first, -1.0)],
        };
        let volume = |r: f64| -> f64 {
            let of = |i: usize| {
                let angle = 2.0 * PI * i as f64 / DIRECTIONS as f64;
                let volume = mode.volume.toward(&plane.volume, angle);
                volume.at(r).max(0.0)
            };
            (0..DIRECTIONS).map(of).sum::<f64>() / DIRECTIONS as f64
        };
        settle(
            width(beta, mode.curvature),
            lines.len(),
            |side, r| self.beside_parabola(pes, system, lines[side], mode.curvature, r),
            |sides| {
                let (one, two) = (&sides[0], &sides[1]);
                let turned = if plane.fold > 4 { 0.0 } else { 0.5 };
                let mean = |r: f64| 0.5 * (one.at(r) + two.at(r));
                let ripple = |r: f64| turned * (one.at(r) - two.at(r));
                let plane = (plane.fold, one.end());
                in_a_plane([&mean, &ripple], plane, beta, mode.curvature, volume)
            },
        )
    }

    /// Places along `direction` with the other stable vibrations where the forces of third
    /// order, `second`, move them.
    fn line(&self, direction: &[(usize, f64)], second: &[f64]) -> Line {
        let mut along = vec![0.0; second.len()];
        for (k, part) in direction {
            along[*k] = *part;
        }
        let bend = (self.all.values.iter().zip(second).enumerate())
            .map(|(l, (value, second))| {
                let gives_way = *value > 0.0 && direction.iter().all(|(k, _)| *k != l);
                if gives_way {
                    -0.5 * second / value
                } else {
                    0.0
                }
            })
            .collect();
        Line { along, bend }
    }

    /// Energy over the saddle and slope outwards at `r` on one side of a line, without the
    /// parabola of `curvature`.
    fn beside_parabola<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        (line, sign): (&Line, f64),
        curvature: f64,
        r: f64,
    ) -> Result<(f64, f64), SiError> {
        let mut moved = system.x_ts.to_vec();
        for ((along, bend), vector) in line.along.iter().zip(&line.bend).zip(&self.all.vectors) {
            let part = r * (sign * along + r * bend);
            for ((x, v), root) in moved.iter_mut().zip(vector).zip(&self.root) {
                *x += part * v / root;
            }
        }
        let (energy, gradient) = pes.settled(&moved)?;
        let slope: f64 = (self.by_modes(&gradient).iter())
            .zip(line.along.iter().zip(&line.bend))
            .map(|(force, (along, bend))| force * (sign * along + 2.0 * r * bend))
            .sum();
        Ok((
            energy - system.e_ts - 0.5 * curvature * r * r,
            slope - curvature * r,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::super::Volume;
    use super::*;
    use crate::cbe::saddle_modes;
    use crate::pes::PesDeriv;
    use crate::spectral::ExternalMotion;

    /// `-ω²x²/2 + λy²/2 + f y⁴ + h y⁶ + Λw²/2 + k y² w/2`.
    #[derive(Clone, Copy)]
    struct Softens {
        f: f64,
        h: f64,
        k: f64,
        noise: f64,
        gradients: usize,
    }

    const BARRIER: f64 = 3.6e-5;
    /// That of 0.02 hartree/bohr² for a proton.
    const SOFT: f64 = 1.1e-5;
    const STIFF: f64 = 3e-4;
    const BETA: f64 = 2105.2;

    impl Pes for Softens {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, deriv: u8) -> PesDeriv {
            let (x, y, w) = (xs[0], xs[1], xs[2]);
            self.gradients += usize::from(deriv == 1);
            let noise = self.noise * (1e3 * (x + 1.7 * y)).sin();
            PesDeriv {
                energy: vec![
                    -0.5 * BARRIER * x * x
                        + 0.5 * SOFT * y * y
                        + self.f * y.powi(4)
                        + self.h * y.powi(6)
                        + 0.5 * STIFF * w * w
                        + 0.5 * self.k * y * y * w,
                ],
                gradient: Some(vec![
                    -BARRIER * x,
                    SOFT * y
                        + 4.0 * self.f * y.powi(3)
                        + 6.0 * self.h * y.powi(5)
                        + self.k * y * w
                        + noise,
                    STIFF * w + 0.5 * self.k * y * y,
                ]),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let own = SOFT + 12.0 * self.f * x[1].powi(2) + 30.0 * self.h * x[1].powi(4);
            let mixed = self.k * x[1];
            Ok(vec![
                -BARRIER * v[0],
                (own + self.k * x[2]) * v[1] + mixed * v[2],
                mixed * v[1] + STIFF * v[2],
            ])
        }

        fn independent_product(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<Option<Vec<f64>>, SiError> {
            (self.noise != 0.0).then(|| self.product(x, v)).transpose()
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    const HELD: Softens = Softens {
        f: -9.03e-9,
        h: 7.43e-12,
        k: 0.0,
        noise: 0.0,
        gradients: 0,
    };

    const SYSTEM: ColdSystem<'_> = ColdSystem {
        masses: &[1.0; 3],
        x_ts: &[0.0; 3],
        e_ts: 0.0,
        molecule: false,
        periodic: false,
    };

    fn modes(pes: &mut Softens) -> LooseModes {
        let modes = saddle_modes(pes, SYSTEM.x_ts, SYSTEM.masses, ExternalMotion::None);
        let own = LooseModes::new(pes, &SYSTEM, &modes.expect("modes")).expect("derivatives");
        pes.gradients = 0;
        own
    }

    /// Beside an integral over the stiff mode, which does not take the soft one.
    fn size(own: &LooseModes, pes: &mut Softens) -> Result<f64, Missing> {
        own.measured_beside(pes, &SYSTEM, BETA, &[0.0, 0.0, 1.0], None)
    }

    #[test]
    fn a_vibration_that_softens_at_the_saddle_gets_its_size_from_energies() {
        // From the levels of the whole potential on a wide grid. The derivatives give the
        // first two no size and the others 0.33.
        for (f, h, exact) in [
            (HELD.f, 7.43e-12, 0.5738),
            (HELD.f, 1.5e-11, 0.0113),
            (0.4 * HELD.f, 1.2e-12, 0.4795),
            (0.4 * HELD.f, 5e-12, 0.0369),
        ] {
            let mut pes = Softens { f, h, ..HELD };
            let own = modes(&mut pes);
            let found = size(&own, &mut pes).ok().expect("a size");
            assert!((found - exact).abs() < TOLERANCE, "{found} {exact}");
            assert!((12..=64).contains(&pes.gradients), "{}", pes.gradients);
        }
    }

    #[test]
    fn a_vibration_that_nothing_holds_has_no_size_and_is_named() {
        let mut pes = Softens { h: 0.0, ..HELD };
        let own = modes(&mut pes);
        let Err(Missing::Size(reason)) = size(&own, &mut pes) else {
            panic!("a size");
        };
        assert!(
            reason.contains("728 cm-1 has no size: it is not held within 12 widths"),
            "{reason}"
        );
        assert_eq!(pes.gradients, 2 * FARTHEST);
        let mut pes = Softens {
            f: f64::NAN,
            ..HELD
        };
        assert!(matches!(size(&own, &mut pes), Err(Missing::Size(_))));
        // On one side only, and so steeply that all but its end is far above the lowest.
        for fall in [0.1, 1.0, 10.0] {
            let place = |side: usize, r: f64| {
                let part = [fall, -fall][side] * SOFT / width(BETA, SOFT);
                Ok((part * r.powi(3), 3.0 * part * r * r))
            };
            let error = settle(width(BETA, SOFT), 2, place, |sides| {
                on_a_line([&sides[0], &sides[1]], BETA, SOFT, |_| 1.0)
            });
            let reason = error.expect_err("a size").to_string();
            assert!(reason.contains("not held within 12 widths"), "{reason}");
        }
    }

    /// More places and more widths change none of these by more than the tolerance.
    #[test]
    fn a_size_has_settled_when_it_is_taken() {
        let omega = SOFT.sqrt();
        let size = |place: &dyn Fn(f64) -> (f64, f64)| {
            let sides = |sides: &[Side]| on_a_line([&sides[0], &sides[1]], BETA, SOFT, |_| 1.0);
            settle(width(BETA, SOFT), 2, |_, r| Ok(place(r)), sides).expect("a size")
        };
        let whole = |place: &dyn Fn(f64) -> (f64, f64)| {
            let step = width(BETA, SOFT) / 32.0;
            let rest = || (0..=192).map(|i| place(f64::from(i) * step)).collect();
            let sides = [Side { step, rest: rest() }, Side { step, rest: rest() }];
            let found = on_a_line([&sides[0], &sides[1]], BETA, SOFT, |_| 1.0);
            found.expect("a size").0
        };
        for high in [0.7, 2.0, 5.0] {
            // A bump on the saddle, and a well with steep walls.
            let bump = |r: f64| {
                let top = high * omega * (-r * r * omega).exp();
                (top - high * omega, -2.0 * r * omega * top)
            };
            let wall = |r: f64| {
                let part = high * omega * (r * omega.sqrt() / 2.0).powi(8);
                (part, if r > 0.0 { 8.0 * part / r } else { 0.0 })
            };
            for place in [&bump as &dyn Fn(f64) -> (f64, f64), &wall] {
                let (found, exact) = (size(place), whole(place));
                assert!((found - exact).abs() < 3.0 * TOLERANCE, "{found} {exact}");
            }
        }
        let mut calls = 0;
        let place = |_: usize, _: f64| {
            calls += 1;
            Ok((0.0, 0.0))
        };
        let found = settle(width(BETA, SOFT), 1, place, |sides| {
            Ok((sides[0].rest.len() as f64, 0.0))
        });
        assert!(found.is_err_and(|error| error.to_string().contains("still changes")));
        assert_eq!(calls, FIRST * FINEST);
    }

    /// Against the levels on a grid of the whole plane.
    #[test]
    fn the_levels_in_the_plane_of_a_pair_are_exact() {
        let s = width(BETA, SOFT);
        let parts: [(usize, [f64; 3], f64); 4] = [
            (5, [0.0, 0.0, 0.0], 0.0),
            (5, [0.0, 1.0, 0.0], -7.3978),
            (3, [0.0, 0.05, 0.12], -0.9806),
            (4, [-0.8, 0.06, 0.03], 4.5900),
        ];
        for (fold, [square, fourth, turned], exact) in parts {
            let power = if fold == 3 { 3 } else { 4 };
            let mean = |r: f64| SOFT * (square * r * r + fourth * r.powi(4) / (s * s));
            let ripple = |r: f64| SOFT * turned * r.powi(power) * s.powi(2 - power);
            let plane = (fold, 5.0 * s);
            let (found, beyond) =
                in_a_plane([&mean, &ripple], plane, BETA, SOFT, |_| 1.0).expect("levels");
            assert!((found - exact).abs() < 1e-3, "{fold}: {found} {exact}");
            assert!(beyond < TOLERANCE, "{beyond}");
            let (twice, _) =
                in_a_plane([&mean, &ripple], plane, BETA, SOFT, |_| 2.0).expect("levels");
            assert!((twice - found - 2f64.ln()).abs() < 1e-9);
        }
    }

    #[test]
    fn the_other_vibrations_are_relaxed_at_each_place() {
        let k = 1.5e-6;
        let mut bent = Softens { k, ..HELD };
        let mut straight = Softens {
            f: HELD.f - k * k / (8.0 * STIFF),
            ..HELD
        };
        let (own, other) = (modes(&mut bent), modes(&mut straight));
        let sizes = [size(&own, &mut bent), size(&other, &mut straight)];
        let [bent, straight] = sizes.map(|size| size.ok().expect("a size"));
        assert!((bent - straight).abs() < 1e-6, "{bent} {straight}");
        let without = size(&modes(&mut HELD.clone()), &mut HELD.clone());
        assert!(bent > 0.1 + without.ok().expect("a size"));
    }

    #[test]
    fn a_surface_with_noise_is_measured_once() {
        let mut pes = Softens {
            noise: 1e-9,
            ..HELD
        };
        let own = modes(&mut pes);
        assert!(own.short.is_some());
        size(&own, &mut pes).ok().expect("a size");
        let mut quiet = HELD;
        size(&modes(&mut quiet), &mut quiet).ok().expect("a size");
        assert_eq!(pes.gradients, quiet.gradients);
    }

    #[test]
    fn the_rotations_count_over_the_whole_motion() {
        let mut pes = Softens {
            f: 0.0,
            h: 0.0,
            ..HELD
        };
        let own = modes(&mut pes);
        let mut mode = own.modes[0].clone();
        let omega = SOFT.sqrt();
        let square = 0.5 / (omega * (0.5 * BETA * omega).tanh());
        let part = 0.1 / square.sqrt();
        mode.volume = Volume(vec![part, 0.0, 0.0, part]);
        let found = own
            .measured(&mut pes, &SYSTEM, &mode, BETA)
            .expect("a size");
        assert!((found - 1.01_f64.ln()).abs() < 1e-6, "{found}");
    }
}
