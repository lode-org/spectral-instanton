//! Where the path over any barrier ends, from forces and few Hessians.
//!
//! The states of a bend need the Hessian at every point of the path, and the level of a
//! side only at its end. On the way there each force corrects the Hessian of the point
//! before.

use super::{downhill, path_end, Saddle, Side, Station, Walker};
use super::{BendPath, PathEnd, FIRST_STATION, FREE_BEND, RISE, SETTLED, STATION, WAVENUMBER};
use crate::bend::dot;
use crate::cold::ColdSystem;
use crate::error::SiError;
use crate::linalg::eigh;
use crate::pes::Pes;

/// Most points of one side, and most of its Hessians.
const MOST_POINTS: usize = 300;
const MOST_HESSIANS: usize = 12;
/// Longest step where the energy hardly changes, and its part of the way so far. A
/// potential can level off as slowly as a power of the distance.
const LONGEST: f64 = 16.0 * STATION;
const LONGEST_PART: f64 = 0.5;
/// A step over which the energy falls by less than this is followed by a longer one.
const LITTLE: f64 = 20.0 * WAVENUMBER;
/// What the energy can still fall at an end.
const AT_REST: f64 = 0.1 * WAVENUMBER;
/// What the energy can still fall across the way out of a well, and the most corrections of
/// one step to that.
const ACROSS: f64 = WAVENUMBER;
const MOST_CORRECTIONS: usize = 6;
/// Displacement off a ridge along its unstable mode, and how often.
const ASIDE: f64 = 4.0;
const MOST_RIDGES: usize = 3;

/// Both ends of the path over a barrier.
#[derive(Clone, Debug)]
pub(crate) struct PathEnds {
    pub ends: [PathEnd; 2],
    /// The geometry at both ends in bohr.
    pub shapes: [Vec<f64>; 2],
    /// Half the frequencies of the saddle across the path.
    pub zero_point: f64,
    /// Number of rotations of the saddle.
    pub rotations: f64,
}

impl BendPath {
    pub(crate) fn both_ends(&self) -> PathEnds {
        PathEnds {
            ends: self.ends,
            shapes: self.shapes.clone(),
            zero_point: self.others + self.bend,
            rotations: self.rotations,
        }
    }
}

/// Follow the path to both sides.
pub(crate) fn path_ends<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    saddle: &Saddle,
) -> Result<PathEnds, SiError> {
    let mut walker = Walker::new(pes, system, 0.0)?;
    let start = walker.weighted(system.x_ts);
    let (mode, hessian) = (saddle.vector(0), saddle.hessian());
    let middle = walker.across(&start, &hessian, &mode, &mut None, 0.0)?;
    let mut ends = Vec::with_capacity(2);
    let mut shapes = [Vec::new(), Vec::new()];
    for (shape, sign) in shapes.iter_mut().zip([-1.0, 1.0]) {
        let along: Vec<f64> = mode.iter().map(|v| sign * v).collect();
        let side = walker.end_of(&start, &along, &hessian, middle.others)?;
        *shape = side.shape;
        ends.push(path_end(
            &side.stations[0],
            system.e_ts,
            &middle.turns,
            side.free,
        )?);
    }
    Ok(PathEnds {
        ends: [ends[0], ends[1]],
        shapes,
        zero_point: middle.others,
        rotations: middle.turns.count(),
    })
}

/// A point of the path with its gradient. The gradient has no rigid motion in it.
#[derive(Clone)]
struct Point {
    y: Vec<f64>,
    energy: f64,
    gradient: Vec<f64>,
}

impl<P: Pes> Walker<'_, P> {
    fn point(&mut self, y: Vec<f64>) -> Result<Point, SiError> {
        let (energy, mut gradient) = self.force(&y)?;
        for vector in self.rigid(&y)? {
            let along = dot(&vector, &gradient);
            (gradient.iter_mut().zip(&vector)).for_each(|(g, v)| *g -= along * v);
        }
        Ok(Point {
            y,
            energy,
            gradient,
        })
    }

    /// The end of the path from `saddle` towards `along`, with one station. Levels above
    /// `top` are not looked for behind a well.
    fn end_of(
        &mut self,
        saddle: &[f64],
        along: &[f64],
        hessian: &[f64],
        top: f64,
    ) -> Result<Side, SiError> {
        let mut last = Point {
            y: saddle.to_vec(),
            energy: 0.0,
            gradient: vec![0.0; saddle.len()],
        };
        let mut hessian = hessian.to_vec();
        let (mut hessians, mut ridges) = (0, 0);
        let mut tangent: Vec<f64> = along.iter().map(|v| -v).collect();
        let mut next = moved(saddle, along, FIRST_STATION);
        let (mut s, mut step) = (0.0, STATION - FIRST_STATION);
        let mut settled: Option<Station> = None;
        for _ in 0..MOST_POINTS {
            let here = self.point(next)?;
            let change = less(&here.y, &last.y);
            let length = dot(&change, &change).sqrt();
            corrected(&mut hessian, &change, &less(&here.gradient, &last.gradient));
            if here.energy > last.energy + RISE && length > FIRST_STATION {
                // The step was too long for the quadratic surface.
                step = 0.25 * length;
                next = match dot(&last.gradient, &last.gradient) > 0.0 {
                    true => self.down(&last, &hessian, &tangent, step)?,
                    false => moved(saddle, along, step),
                };
                continue;
            }
            let fell = last.energy - here.energy;
            // Whether `hessian` is that of the surface at the last point.
            let mut exact = false;
            s += length;
            if length >= FIRST_STATION {
                tangent = change.iter().map(|c| -c / length).collect();
            }
            last = here;
            while still_falls(&last.gradient, &hessian, s)? < AT_REST {
                if !exact {
                    if hessians == MOST_HESSIANS {
                        return Err(SiError::runtime("the end of the path is not found"));
                    }
                    hessian = self.hessian(&last.y)?;
                    hessians += 1;
                    exact = true;
                    continue;
                }
                let mut end = self.across(&last.y, &hessian, &tangent, &mut None, 0.0)?;
                end.energy = last.energy;
                if end.lowest < -FREE_BEND.powi(2) && ridges < MOST_RIDGES {
                    ridges += 1;
                    let aside = self.lowest_mode(&last.y, &hessian)?;
                    last = self.off_the_ridge(&last, &aside)?;
                    settled = None;
                    exact = false;
                    continue;
                }
                let curved: Vec<f64> = (hessian.chunks(last.y.len()))
                    .map(|row| dot(row, &tangent))
                    .collect();
                // Two parts of a molecule are taken apart from any geometry.
                let free = !self.is_molecule() && dot(&curved, &tangent) < FREE_BEND.powi(2);
                let level = |of: &Station| of.energy + of.others;
                let rests =
                    settled.is_some_and(|before| (level(&before) - level(&end)).abs() < SETTLED);
                if !free && !self.is_molecule() {
                    let mut out = self.lowest_mode(&last.y, &hessian)?;
                    if dot(&out, &less(&last.y, saddle)) < 0.0 {
                        out.iter_mut().for_each(|v| *v = -*v);
                    }
                    let ceiling = top - end.others;
                    if let Some(side) = self.out_of_the_well(&last, out, &hessian, s, ceiling)? {
                        return Ok(side);
                    }
                }
                if !free || rests {
                    return Ok(Side {
                        stations: vec![end],
                        shape: self.plain(&last.y),
                        free,
                    });
                }
                settled = Some(end);
                break;
            }
            if settled.is_some() && exact {
                // Nothing pulls any more, and only the frequencies can still change.
                step = s;
                next = moved(&last.y, &tangent, -step);
                continue;
            }
            step = if fell.abs() < LITTLE && length > 0.5 * step {
                (2.0 * step).min(LONGEST.max(LONGEST_PART * s))
            } else {
                STATION
            };
            next = self.down(&last, &hessian, &tangent, step)?;
        }
        Err(SiError::runtime(
            "the path does not end within the longest one",
        ))
    }

    /// The next point down. On a ridge where the energy hardly falls the quadratic surface has
    /// no end of a step, and the force or the way so far gives the direction.
    fn down(
        &self,
        from: &Point,
        hessian: &[f64],
        tangent: &[f64],
        step: f64,
    ) -> Result<Vec<f64>, SiError> {
        let held = self.rigid(&from.y)?;
        let end = downhill(&from.y, &from.gradient, hessian, &held, step)?.end;
        if end.iter().all(|v| v.is_finite()) {
            return Ok(end);
        }
        let size = dot(&from.gradient, &from.gradient).sqrt();
        Ok(if size > 0.0 {
            moved(&from.y, &from.gradient, -step / size)
        } else {
            moved(&from.y, tangent, -step)
        })
    }

    /// Where the valley that leaves the well at `well` along `out` becomes free, or `None`
    /// where it climbs above `ceiling` or over a barrier: then the well is what counts.
    fn out_of_the_well(
        &mut self,
        well: &Point,
        mut out: Vec<f64>,
        hessian: &[f64],
        mut s: f64,
        ceiling: f64,
    ) -> Result<Option<Side>, SiError> {
        let mut hessian = hessian.to_vec();
        let mut last = well.clone();
        let (mut step, mut hessians) = (STATION, 0);
        let mut settled: Option<Station> = None;
        for _ in 0..MOST_POINTS {
            let mut next = moved(&last.y, &out, step);
            let mut found = None;
            for _ in 0..MOST_CORRECTIONS {
                let here = self.point(next)?;
                let before = found.as_ref().unwrap_or(&last);
                let (change, turned) = (
                    less(&here.y, &before.y),
                    less(&here.gradient, &before.gradient),
                );
                corrected(&mut hessian, &change, &turned);
                let (aside, falls) = self.across_the_way(&here, &hessian, &out)?;
                next = moved(&here.y, &aside, 1.0);
                found = Some(here);
                if falls < ACROSS {
                    break;
                }
                if dot(&aside, &aside).sqrt() > step {
                    found = None;
                    break;
                }
            }
            let Some(here) = found else {
                step *= 0.25;
                if step < 0.1 * FIRST_STATION {
                    return Ok(None);
                }
                continue;
            };
            let rise = here.energy - last.energy;
            if here.energy > ceiling || rise < -RISE {
                return Ok(None);
            }
            let change = less(&here.y, &last.y);
            let length = dot(&change, &change).sqrt();
            out = change.iter().map(|c| c / length).collect();
            s += length;
            last = here;
            if dot(&last.gradient, &out).abs() * s < AT_REST {
                if hessians == MOST_HESSIANS {
                    return Ok(None);
                }
                hessian = self.hessian(&last.y)?;
                hessians += 1;
                let curved: Vec<f64> = (hessian.chunks(last.y.len()))
                    .map(|row| dot(row, &out))
                    .collect();
                if dot(&curved, &out).abs() < FREE_BEND.powi(2) {
                    let back: Vec<f64> = out.iter().map(|v| -v).collect();
                    let mut end = self.across(&last.y, &hessian, &back, &mut None, 0.0)?;
                    end.energy = last.energy;
                    let level = |of: &Station| of.energy + of.others;
                    if settled.is_some_and(|before| (level(&before) - level(&end)).abs() < SETTLED)
                    {
                        return Ok(Some(Side {
                            stations: vec![end],
                            shape: self.plain(&last.y),
                            free: true,
                        }));
                    }
                    settled = Some(end);
                    step = s;
                    continue;
                }
            }
            step = if rise.abs() < LITTLE && length > 0.5 * step {
                (2.0 * step).min(LONGEST.max(LONGEST_PART * s))
            } else {
                STATION
            };
        }
        Ok(None)
    }

    /// The way from `at` to the lowest point across `along`, and how far that lies below.
    fn across_the_way(
        &self,
        at: &Point,
        hessian: &[f64],
        along: &[f64],
    ) -> Result<(Vec<f64>, f64), SiError> {
        let d = at.y.len();
        let mut held = self.rigid(&at.y)?;
        super::add_orthonormal(&mut held, along);
        let (values, vectors) = eigh(&super::restricted(hessian, d, &held, true), d)?;
        let (mut way, mut falls) = (vec![0.0; d], 0.0);
        for k in 0..d - held.len() {
            let force: f64 = (0..d).map(|i| vectors[i * d + k] * at.gradient[i]).sum();
            let stiffness = values[k].abs().max(FREE_BEND.powi(2));
            falls += 0.5 * force * force / stiffness;
            (way.iter_mut().enumerate())
                .for_each(|(i, w)| *w -= force / stiffness * vectors[i * d + k]);
        }
        Ok((way, falls))
    }

    fn lowest_mode(&self, y: &[f64], hessian: &[f64]) -> Result<Vec<f64>, SiError> {
        let d = y.len();
        let (_, vectors) = eigh(&super::restricted(hessian, d, &self.rigid(y)?, true), d)?;
        Ok((0..d).map(|i| vectors[i * d]).collect())
    }

    /// The lower of the two sides of a ridge.
    fn off_the_ridge(&mut self, on: &Point, aside: &[f64]) -> Result<Point, SiError> {
        let one = self.point(moved(&on.y, aside, ASIDE))?;
        let other = self.point(moved(&on.y, aside, -ASIDE))?;
        Ok(if one.energy <= other.energy {
            one
        } else {
            other
        })
    }
}

fn moved(y: &[f64], along: &[f64], length: f64) -> Vec<f64> {
    y.iter().zip(along).map(|(y, v)| y + length * v).collect()
}

fn less(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

/// What the energy can fall from here: to the minimum of each mode, or where that is far
/// away or there is none, by the force over the way so far. A potential that levels off as
/// a power of the distance falls by less than that.
fn still_falls(gradient: &[f64], hessian: &[f64], s: f64) -> Result<f64, SiError> {
    let d = gradient.len();
    let (values, vectors) = eigh(hessian, d)?;
    Ok((0..d)
        .map(|k| {
            let force: f64 = (0..d).map(|i| vectors[i * d + k] * gradient[i]).sum();
            let far = force.abs() * s;
            if values[k] > 0.0 {
                far.min(0.5 * force * force / values[k])
            } else {
                far
            }
        })
        .sum())
}

/// The Hessian after a step that changed the gradient by `turned`, after Bofill, which
/// keeps the unstable modes.
fn corrected(hessian: &mut [f64], step: &[f64], turned: &[f64]) {
    let d = step.len();
    let square = dot(step, step);
    let missed: Vec<f64> = (hessian.chunks_exact(d).zip(turned))
        .map(|(row, turned)| turned - dot(row, step))
        .collect();
    let (along, size) = (dot(&missed, step), dot(&missed, &missed));
    if square == 0.0 || size == 0.0 {
        return;
    }
    let share = along * along / (size * square);
    for i in 0..d {
        for j in 0..d {
            let rank_one = share * missed[i] * missed[j] / along;
            let powell = (missed[i] * step[j] + step[i] * missed[j]) / square
                - along * step[i] * step[j] / (square * square);
            hessian[i * d + j] += (1.0 - share) * powell + if share > 0.0 { rank_one } else { 0.0 };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DirectionalProduct;
    use crate::pes::PesDeriv;

    /// `height sech²(x/WIDTH) + products (1 + tanh(x/WIDTH))/2 + rise x²/(x² + FAR²)` along
    /// `x`, and `k y²/2 + QUARTIC y⁴` across it with `k = STIFF² (1 - lost tanh²(x/WIDTH))`.
    #[derive(Clone, Copy, Default)]
    struct Valley {
        products: f64,
        rise: f64,
        lost: f64,
    }

    impl Valley {
        const HEIGHT: f64 = 0.02;
        const WIDTH: f64 = 25.0;
        const FAR: f64 = 60.0;
        const STIFF: f64 = 1000.0 * WAVENUMBER;
        const QUARTIC: f64 = 1.0e-9;

        fn energy(&self, x: f64, y: f64) -> f64 {
            let t = (x / Self::WIDTH).tanh();
            let k = Self::STIFF.powi(2) * (1.0 - self.lost * t * t);
            Self::HEIGHT * (1.0 - t * t)
                + 0.5 * self.products * (1.0 + t)
                + self.rise * x * x / (x * x + Self::FAR.powi(2))
                + 0.5 * k * y * y
                + Self::QUARTIC * y.powi(4)
        }

        fn force(&self, x: f64, y: f64) -> [f64; 2] {
            let t = (x / Self::WIDTH).tanh();
            let turned = (1.0 - t * t) / Self::WIDTH;
            let square = Self::STIFF.powi(2);
            let far = Self::FAR.powi(2);
            [
                (0.5 * self.products - 2.0 * Self::HEIGHT * t) * turned
                    + self.rise * 2.0 * x * far / (x * x + far).powi(2)
                    - square * self.lost * t * turned * y * y,
                square * (1.0 - self.lost * t * t) * y + 4.0 * Self::QUARTIC * y.powi(3),
            ]
        }

        fn ends(mut self) -> Result<[PathEnd; 2], SiError> {
            let (mut low, mut high) = (-Self::WIDTH, Self::WIDTH);
            for _ in 0..80 {
                let middle = 0.5 * (low + high);
                match self.force(middle, 0.0)[0] > 0.0 {
                    true => low = middle,
                    false => high = middle,
                }
            }
            let system = ColdSystem {
                masses: &[1.0; 2],
                x_ts: &[low, 0.0],
                e_ts: self.energy(low, 0.0),
                molecule: false,
                periodic: false,
            };
            let saddle = Saddle::of(&mut self, &system)?;
            let mut ends = path_ends(&mut self, &system, &saddle)?.ends;
            ends.sort_by(|a, b| a.level_hartree.total_cmp(&b.level_hartree));
            Ok(ends)
        }
    }

    impl Pes for Valley {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, _: u8) -> PesDeriv {
            assert_eq!((n_geom, n_dof), (1, 2));
            PesDeriv {
                energy: vec![self.energy(xs[0], xs[1])],
                gradient: Some(self.force(xs[0], xs[1]).to_vec()),
                hessian: None,
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let h = 1.0e-3;
            let at = |sign: f64| self.force(x[0] + sign * h * v[0], x[1] + sign * h * v[1]);
            let (up, down) = (at(1.0), at(-1.0));
            Ok(DirectionalProduct {
                value: (0..2).map(|i| (up[i] - down[i]) / (2.0 * h)).collect(),
                cubic: vec![0.0; 2],
                quartic: vec![0.0; 2],
                ops: 4,
                scale: Self::STIFF.powi(2),
            })
        }
    }

    fn off(end: &PathEnd, expected: f64) -> f64 {
        (end.level_hartree - expected).abs() / WAVENUMBER
    }

    #[test]
    fn the_products_can_be_the_higher_end() -> Result<(), SiError> {
        let products = 0.008;
        let [lower, higher] = Valley {
            products,
            ..Default::default()
        }
        .ends()?;
        let rest = 0.5 * Valley::STIFF;
        assert!(off(&lower, rest) < 1.0 && !lower.well, "{lower:?}");
        assert!(
            off(&higher, products + rest) < 1.0 && !higher.well,
            "{higher:?}"
        );
        Ok(())
    }

    #[test]
    fn a_level_behind_a_well_counts_only_near_or_below_the_saddle() -> Result<(), SiError> {
        for (rise, free) in [(0.012, true), (0.06, false)] {
            let valley = Valley {
                rise,
                ..Default::default()
            };
            for end in valley.ends()? {
                assert_eq!(end.well, !free, "{rise} {end:?}");
                let far = off(&end, rise + 0.5 * Valley::STIFF);
                assert_eq!(far < 1.5, free, "{rise} {far} {end:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn the_path_leaves_a_ridge_for_the_valley_beside_it() -> Result<(), SiError> {
        let lost = 1.5;
        let valley = Valley {
            lost,
            ..Default::default()
        };
        let k = Valley::STIFF.powi(2) * (1.0 - lost);
        let depth = k * k / (16.0 * Valley::QUARTIC);
        let expected = 0.5 * (-2.0 * k).sqrt() - depth;
        for end in valley.ends()? {
            assert!(end.level_bar_hartree.is_some(), "{end:?}");
            assert!(off(&end, expected) < 1.5, "{end:?} {expected}");
        }
        Ok(())
    }
}
