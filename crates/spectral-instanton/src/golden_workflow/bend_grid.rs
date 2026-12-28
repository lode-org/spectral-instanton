//! The trace of the bends that a product holds further out, from their levels on a grid.
//!
//! At the crossing such a bend curves down on the product and has no force. The quadratic
//! surface falls along it for ever, so only energies further out say where the molecule turns.
//! The energies and slopes at a few points give a polynomial for each state. Its levels are taken
//! on a grid of sinc functions, and the trace over both states is a sum over pairs of levels.

use std::f64::consts::PI;

use faer::c64;
use rgsafemath_core::{exact_dot_f64, exact_sum_f64, ln_certified};

use crate::error::SiError;
use crate::linalg;

/// Points along each direction for one and for two directions, and the degree of the polynomial
/// through their energies and slopes.
const NODES: [usize; 2] = [9, 7];
const DEGREES: [usize; 2] = [12, 10];
/// Degree by which a second polynomial is lower, for the error.
const LOWER: usize = 2;
/// First step along a direction in the search for the place where the energy is high enough, in
/// mass-weighted atomic units, the growth from one step to the next, and the most steps.
const STEP: f64 = 6.0;
const GROWTH: f64 = 1.3;
const MOST_STEPS: usize = 20;
/// Energy at the ends of a box over the ceiling, and the most calls to get there.
const ENDS: std::ops::Range<f64> = 0.9..1.3;
const MOST_HALVINGS: usize = 8;
/// Levels go up to this many times the ceiling of the box. In the inverted regime the time on the
/// product is negative, and there its high levels count more in the trace than in the integral.
const LEVELS: f64 = 1.3;
/// Largest kinetic energy on the grid, and largest potential energy of its points, over that of
/// the highest level.
const KINETIC: f64 = 2.0;
const POTENTIAL: f64 = 1.4;
/// How far the grid goes in all directions, over the reach of the boxes.
const REACH: f64 = 1.3;
/// Highest level of a second and coarser calculation, over that of the first one.
const COARSER: f64 = 0.85;
/// Most points of a grid.
const MOST_POINTS: usize = 2500;

/// Energy and slopes of a state at a place in the bends.
type Place = (f64, Vec<f64>);

/// Energy of one state along the bends, from its value at their origin.
#[derive(Clone, Debug)]
pub(super) struct BendSurface {
    /// The directions of the box as rows, in the shared coordinates of the bends.
    axes: Vec<Vec<f64>>,
    middle: Vec<f64>,
    half: Vec<f64>,
    /// Powers of the Chebyshev polynomials of each term.
    powers: Vec<Vec<usize>>,
    /// Coefficients of the full and of the lower degree.
    coefficients: [Vec<f64>; 2],
    /// Curvature of the energy outside of the box.
    stiffness: f64,
}

/// Value and slope of the Chebyshev polynomials up to `degree`.
fn chebyshev(x: f64, degree: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut values, mut slopes) = (vec![1.0, x], vec![0.0, 1.0]);
    for k in 2..=degree {
        values.push(2.0 * x * values[k - 1] - values[k - 2]);
        slopes.push(2.0 * values[k - 1] + 2.0 * x * slopes[k - 1] - slopes[k - 2]);
    }
    (values, slopes)
}

/// All rows of `count` whole numbers from 0 to `most`.
fn products(count: usize, most: usize) -> Vec<Vec<usize>> {
    (0..count).fold(vec![vec![]], |rows, _| {
        let longer = |row: Vec<usize>| {
            (0..=most).map(move |k| row.iter().copied().chain([k]).collect::<Vec<_>>())
        };
        rows.into_iter().flat_map(longer).collect()
    })
}

impl BendSurface {
    /// Follows each of the axes from the origin to both sides until the energy is about `ceiling`
    /// above the lowest one, and takes the energies in the box between these ends. `None` where
    /// the energy does not get that high.
    pub fn new(
        axes: Vec<Vec<f64>>,
        ceiling: f64,
        mut at: impl FnMut(&[f64]) -> Result<Place, SiError>,
    ) -> Result<Option<Self>, SiError> {
        let origin = at(&vec![0.0; axes.len()])?.0;
        let mut ends = Vec::with_capacity(axes.len());
        for axis in &axes {
            let mut lowest = 0.0_f64;
            let mut reach = [0.0; 2];
            for (reach, side) in reach.iter_mut().zip([-1.0, 1.0]) {
                let mut height = |way: f64| -> Result<f64, SiError> {
                    let place: Vec<f64> = axis.iter().map(|part| part * side * way).collect();
                    let energy = at(&place)?.0 - origin;
                    lowest = lowest.min(energy);
                    Ok((energy - lowest) / ceiling)
                };
                let (mut inside, mut outside) = (0.0, None);
                let mut step = STEP;
                for _ in 0..MOST_STEPS {
                    let found = height(inside + step)?;
                    if found >= ENDS.start {
                        outside = Some((inside + step, found));
                        break;
                    }
                    inside += step;
                    step *= GROWTH;
                }
                let Some((mut end, mut found)) = outside else {
                    return Ok(None);
                };
                for _ in 0..MOST_HALVINGS {
                    if ENDS.contains(&found) {
                        break;
                    }
                    let middle = 0.5 * (inside + end);
                    let next = height(middle)?;
                    if next < ENDS.start {
                        inside = middle;
                    } else {
                        (end, found) = (middle, next);
                    }
                }
                *reach = side * end;
            }
            ends.push(reach);
        }
        let middle: Vec<f64> = ends.iter().map(|[a, b]| 0.5 * (a + b)).collect();
        let half: Vec<f64> = ends.iter().map(|[a, b]| 0.5 * (b - a)).collect();
        Self::in_box(axes, middle, half, ceiling, at).map(Some)
    }

    /// The same box for another place of the other vibrations.
    pub fn moved(
        &self,
        ceiling: f64,
        at: impl FnMut(&[f64]) -> Result<Place, SiError>,
    ) -> Result<Self, SiError> {
        let (axes, middle, half) = (self.axes.clone(), self.middle.clone(), self.half.clone());
        Self::in_box(axes, middle, half, ceiling, at)
    }

    fn in_box(
        axes: Vec<Vec<f64>>,
        middle: Vec<f64>,
        half: Vec<f64>,
        ceiling: f64,
        mut at: impl FnMut(&[f64]) -> Result<Place, SiError>,
    ) -> Result<Self, SiError> {
        let count = axes.len();
        let (nodes, degree) = (NODES[count - 1], DEGREES[count - 1]);
        let powers: Vec<Vec<usize>> = products(count, degree)
            .into_iter()
            .filter(|row| row.iter().sum::<usize>() <= degree)
            .collect();
        let node = |k: usize| (PI * (k as f64 + 0.5) / nodes as f64).cos();
        let mut rows: Vec<(Vec<f64>, f64)> = Vec::new();
        for place in products(count, nodes - 1) {
            let x: Vec<f64> = place.iter().map(|k| node(*k)).collect();
            let shared: Vec<f64> = (0..count)
                .map(|i| {
                    (0..count)
                        .map(|a| axes[a][i] * (middle[a] + half[a] * x[a]))
                        .sum()
                })
                .collect();
            let (energy, slopes) = at(&shared)?;
            let parts: Vec<_> = x.iter().map(|x| chebyshev(*x, degree)).collect();
            let row = |along: Option<usize>| -> Vec<f64> {
                let term = |powers: &Vec<usize>| -> f64 {
                    let factors = powers.iter().enumerate().map(|(a, k)| match along {
                        Some(along) if along == a => parts[a].1[*k],
                        _ => parts[a].0[*k],
                    });
                    factors.product()
                };
                powers.iter().map(term).collect()
            };
            rows.push((row(None), energy));
            for (a, axis) in axes.iter().enumerate() {
                rows.push((row(Some(a)), half[a] * exact_dot_f64(axis, &slopes)));
            }
        }
        let fit = |degree: usize| -> Result<Vec<f64>, SiError> {
            let kept: Vec<usize> = (0..powers.len())
                .filter(|k| powers[*k].iter().sum::<usize>() <= degree)
                .collect();
            let sum = |of: &dyn Fn(&(Vec<f64>, f64)) -> f64| {
                exact_sum_f64(&rows.iter().map(of).collect::<Vec<_>>())
            };
            let cells = kept.iter().flat_map(|a| kept.iter().map(move |b| (*a, *b)));
            let matrix: Vec<f64> = cells
                .map(|(a, b)| sum(&|(row, _)| row[a] * row[b]))
                .collect();
            let values: Vec<f64> = kept.iter().map(|a| sum(&|(row, y)| row[*a] * y)).collect();
            let found = linalg::solve(&matrix, kept.len(), &values)?;
            let mut all = vec![0.0; powers.len()];
            for (k, value) in kept.into_iter().zip(found) {
                all[k] = value;
            }
            Ok(all)
        };
        let coefficients = [fit(degree)?, fit(degree - LOWER)?];
        let shortest = half.iter().copied().fold(f64::INFINITY, f64::min);
        let mut surface = Self {
            axes,
            middle,
            half,
            powers,
            coefficients,
            stiffness: 2.0 * ceiling / (shortest * shortest),
        };
        let origin = [0, 1].map(|fit| surface.value(&vec![0.0; count], fit));
        for (coefficients, origin) in surface.coefficients.iter_mut().zip(origin) {
            coefficients[0] -= origin;
        }
        Ok(surface)
    }

    /// The energy at a place in the shared coordinates. Outside of the box it goes on from the
    /// nearest place in it with the slope there, unless this falls, and with a curvature.
    fn value(&self, shared: &[f64], fit: usize) -> f64 {
        let count = self.axes.len();
        let mut outside = vec![0.0; count];
        let parts: Vec<_> = (0..count)
            .map(|a| {
                let way = (exact_dot_f64(&self.axes[a], shared) - self.middle[a]) / self.half[a];
                let inside = way.clamp(-1.0, 1.0);
                outside[a] = way - inside;
                chebyshev(inside, DEGREES[count - 1])
            })
            .collect();
        let sum = |along: Option<usize>| -> f64 {
            let term = |powers: &Vec<usize>| -> f64 {
                let factors = powers.iter().enumerate().map(|(a, k)| match along {
                    Some(along) if along == a => parts[a].1[*k],
                    _ => parts[a].0[*k],
                });
                factors.product()
            };
            let terms: Vec<f64> = self.powers.iter().map(term).collect();
            exact_dot_f64(&terms, &self.coefficients[fit])
        };
        let beyond = outside.iter().enumerate().filter(|(_, way)| **way != 0.0);
        let rise: f64 = beyond
            .map(|(a, way)| {
                let far = way * self.half[a];
                (way * sum(Some(a))).max(0.0) + 0.5 * self.stiffness * far * far
            })
            .sum();
        sum(None) + rise
    }

    /// Largest distance from the origin along a shared coordinate that the box reaches.
    fn extent(&self, coordinate: usize) -> [f64; 2] {
        let mut ends = [0.0; 2];
        for (axis, (middle, half)) in self.axes.iter().zip(self.middle.iter().zip(&self.half)) {
            let part = axis[coordinate];
            ends[0] += (part * (middle - half)).min(part * (middle + half));
            ends[1] += (part * (middle - half)).max(part * (middle + half));
        }
        ends
    }
}

/// Levels of both states and the squared overlaps between them.
#[derive(Clone, Debug)]
pub(super) struct BendLevels {
    levels: [Vec<f64>; 2],
    /// A row for each level of the reactant.
    weights: Vec<f64>,
    /// Where the product is lowest, in the shared coordinates.
    pub bottom: Vec<f64>,
}

/// How a set of levels is calculated.
#[derive(Clone, Copy, Debug)]
pub(super) enum Quality {
    Full,
    /// With a wider grid and fewer levels.
    Coarse,
    /// With the lower degree of the polynomials.
    LowerDegree,
}

impl BendLevels {
    /// `ceiling` is that of the boxes. `None` where the grid has too many points.
    pub fn new(
        surfaces: &[BendSurface; 2],
        ceiling: f64,
        quality: Quality,
    ) -> Result<Option<Self>, SiError> {
        let fit = usize::from(matches!(quality, Quality::LowerDegree));
        let ceiling = match quality {
            Quality::Coarse => COARSER * LEVELS * ceiling,
            _ => LEVELS * ceiling,
        };
        let count = surfaces[0].axes.len();
        let step = PI / (2.0 * KINETIC * ceiling).sqrt();
        let lines: Vec<Vec<f64>> = (0..count)
            .map(|i| {
                let ends = surfaces.each_ref().map(|surface| surface.extent(i));
                let low = REACH * ends[0][0].min(ends[1][0]) - 2.0 * step;
                let high = REACH * ends[0][1].max(ends[1][1]) + 2.0 * step;
                let places = ((high - low) / step).ceil() as usize;
                (0..=places).map(|k| low + k as f64 * step).collect()
            })
            .collect();
        let all = products(count, lines.iter().map(Vec::len).max().unwrap_or(1) - 1);
        let inside = |row: &Vec<usize>| row.iter().zip(&lines).all(|(k, line)| *k < line.len());
        let places: Vec<Vec<usize>> = all.into_iter().filter(inside).collect();
        let shared = |row: &[usize]| -> Vec<f64> {
            row.iter().zip(&lines).map(|(k, line)| line[*k]).collect()
        };
        let energies: Vec<[f64; 2]> = places
            .iter()
            .map(|row| {
                let place = shared(row);
                surfaces
                    .each_ref()
                    .map(|surface| surface.value(&place, fit))
            })
            .collect();
        let lowest = [0, 1].map(|state| {
            let states = energies.iter().map(|both| both[state]);
            states.fold(f64::INFINITY, f64::min)
        });
        let kept: Vec<usize> = (0..places.len())
            .filter(|k| {
                (0..2).any(|state| energies[*k][state] - lowest[state] < POTENTIAL * ceiling)
            })
            .collect();
        let n = kept.len();
        if n > MOST_POINTS {
            return Ok(None);
        }
        let kinetic = |a: usize, b: usize| -> f64 {
            let apart = |i: usize| places[a][i].abs_diff(places[b][i]);
            let along = |i: usize| match apart(i) {
                0 => PI * PI / 3.0,
                k if k % 2 == 0 => 2.0 / (k * k) as f64,
                k => -2.0 / (k * k) as f64,
            };
            let part = |i: usize| match (0..count).all(|j| j == i || apart(j) == 0) {
                true => along(i),
                false => 0.0,
            };
            (0..count).map(part).sum::<f64>() / (2.0 * step * step)
        };
        let solve = |state: usize| -> Result<(Vec<f64>, Vec<Vec<f64>>), SiError> {
            let mut matrix: Vec<f64> = kept
                .iter()
                .flat_map(|a| kept.iter().map(|b| kinetic(*a, *b)))
                .collect();
            for (k, place) in kept.iter().enumerate() {
                let energy = energies[*place][state];
                matrix[k * n + k] += energy.min(lowest[state] + 2.0 * POTENTIAL * ceiling);
            }
            let (levels, columns) = linalg::eigh(&matrix, n)?;
            let open = levels
                .iter()
                .filter(|level| **level < lowest[state] + ceiling)
                .count();
            let vector = |k: usize| columns.iter().skip(k).step_by(n).copied().collect();
            Ok((levels[..open].to_vec(), (0..open).map(vector).collect()))
        };
        let [(from, before), (to, after)] = [solve(0)?, solve(1)?];
        let overlaps = before
            .iter()
            .flat_map(|a| after.iter().map(|b| exact_dot_f64(a, b).powi(2)));
        let weights = overlaps.collect();
        let deepest = |a: &&usize, b: &&usize| energies[**a][1].total_cmp(&energies[**b][1]);
        let bottom = kept.iter().min_by(deepest).map(|k| shared(&places[*k]));
        Ok(bottom
            .filter(|_| !from.is_empty() && !to.is_empty())
            .map(|bottom| Self {
                levels: [from, to],
                weights,
                bottom,
            }))
    }

    /// The trace for these times on the reactant and on the product.
    pub fn trace(&self, times: [c64; 2]) -> c64 {
        let [before, after] = [0, 1].map(|state| -> Vec<c64> {
            let time = times[state];
            self.levels[state]
                .iter()
                .map(|level| (-time * *level).exp())
                .collect()
        });
        let rows = self.weights.chunks_exact(after.len());
        let rows = rows.zip(&before).map(|(row, before)| {
            let sum = |sum: c64, (weight, after): (&f64, &c64)| sum + *after * *weight;
            *before * row.iter().zip(&after).fold(c64::new(0.0, 0.0), sum)
        });
        rows.fold(c64::new(0.0, 0.0), |sum, row| sum + row)
    }

    /// The logarithm of [`Self::trace`] for real times.
    ///
    /// With a negative time on the product its high levels count more and more, and behind a
    /// quartic wall their sum has no end. The value then depends on the ceiling: by 0.01 at -0.3
    /// of the whole time and by 0.1 at -0.4 for a bend of 1400 cm⁻¹ at 1000 K, and by ten times
    /// as much at -0.3 for one of 2100 cm⁻¹. [`Quality::Coarse`] does not always show this.
    pub fn log_trace(&self, times: [f64; 2]) -> f64 {
        ln_certified(self.trace(times.map(|time| c64::new(time, 0.0))).re)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CEILING: f64 = 0.06;

    fn close(found: f64, expected: f64, error: f64) {
        assert!((found - expected).abs() < error, "{found} and {expected}");
    }

    /// Two harmonic states with axes that are turned against each other and with a force on one
    /// of them. The trace has a closed form, which the correlation function has too.
    #[test]
    fn the_levels_of_harmonic_bends_have_the_trace_in_closed_form() {
        let (sine, cosine) = 0.4_f64.sin_cos();
        let turned = vec![vec![cosine, sine], vec![-sine, cosine]];
        let straight = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let states = [
            (straight, [0.006_f64, 0.012], [0.0, 0.0]),
            (turned, [0.008, 0.010], [2e-4, -1e-4]),
        ];
        let surfaces = states.clone().map(|(axes, frequencies, slopes)| {
            let along =
                |x: &[f64]| -> Vec<f64> { axes.iter().map(|a| exact_dot_f64(a, x)).collect() };
            let found = BendSurface::new(axes.clone(), CEILING, |x| {
                let y = along(x);
                let part = |k: usize| 0.5 * (frequencies[k] * y[k]).powi(2) + slopes[k] * y[k];
                let slope = |k: usize| frequencies[k].powi(2) * y[k] + slopes[k];
                let slopes = (0..2)
                    .map(|i| (0..2).map(|k| axes[k][i] * slope(k)).sum())
                    .collect();
                Ok((3.0 + part(0) + part(1), slopes))
            });
            found.unwrap().unwrap()
        });
        let found = BendLevels::new(&surfaces, CEILING, Quality::Full)
            .unwrap()
            .unwrap();
        let parts = states.map(|(axes, frequencies, slopes)| {
            let cell = |i: usize, j: usize| -> f64 {
                (0..2)
                    .map(|k| axes[k][i] * axes[k][j] * frequencies[k].powi(2))
                    .sum()
            };
            let slope = |i: usize| -> f64 { (0..2).map(|k| axes[k][i] * slopes[k]).sum() };
            let hessian = vec![cell(0, 0), cell(0, 1), cell(1, 0), cell(1, 1)];
            (0.0, vec![slope(0), slope(1)], hessian)
        });
        let beta = 400.0;
        let parts = parts.each_ref().map(|(e, g, h)| (*e, &g[..], &h[..]));
        let closed = super::super::correlation::Correlation::new(parts, beta).unwrap();
        for (time, error) in [
            (0.1, 1e-6),
            (0.5, 1e-6),
            (0.8, 1e-6),
            (-0.1, 1e-4),
            (-0.2, 1e-3),
        ] {
            let time = time * beta;
            close(
                found.log_trace([beta - time, time]),
                closed.log_start(time).unwrap(),
                error,
            );
        }
    }

    /// A path in the inverted regime has a negative time on the product. The levels at the top of
    /// the grid then count, and a higher grid shows how much they still miss.
    #[test]
    fn a_held_bend_has_its_trace_at_a_negative_time() {
        let beta = 315.775;
        let (own, downward, wall) = (0.0128_f64, 0.0064_f64, 6e-9_f64);
        let ceiling = 18.0 / beta + 0.5 * own;
        let levels = |ceiling: f64| {
            let surface = |curvature: f64, wall: f64| {
                let found = BendSurface::new(vec![vec![1.0]], ceiling, |x| {
                    let x = x[0];
                    let energy = 0.5 * curvature * x * x + wall * x.powi(4);
                    Ok((energy, vec![curvature * x + 4.0 * wall * x.powi(3)]))
                });
                found.unwrap().unwrap()
            };
            let both = [surface(own * own, 0.0), surface(-downward * downward, wall)];
            BendLevels::new(&both, ceiling, Quality::Full)
                .unwrap()
                .unwrap()
        };
        let (found, higher) = (levels(ceiling), levels(1.8 * ceiling));
        // From the levels of a grid with 401 points and an energy of 0.15 hartree.
        for (share, expected, error) in [
            (-0.1, -2.11460, 1e-3),
            (-0.2, -2.17674, 3e-3),
            (-0.3, -2.14872, 2e-2),
        ] {
            let times = [(1.0 - share) * beta, share * beta];
            close(found.log_trace(times), expected, error);
            close(higher.log_trace(times), expected, 0.3 * error);
        }
    }

    /// The two lowest levels of `-x^2 / 2 a + x^4 b` with a deep well on each side.
    #[test]
    fn a_bend_with_a_well_on_both_sides_has_pairs_of_levels() {
        let (curvature, wall) = (3e-5_f64, 6e-9_f64);
        let axes = vec![vec![1.0]];
        let double = BendSurface::new(axes, CEILING, |x| {
            let x = x[0];
            let energy = -0.5 * curvature * x * x + wall * x.powi(4);
            Ok((energy, vec![-curvature * x + 4.0 * wall * x.powi(3)]))
        });
        let double = double.unwrap().unwrap();
        let both = [double.clone(), double];
        let found = BendLevels::new(&both, CEILING, Quality::Full)
            .unwrap()
            .unwrap();
        let depth = curvature * curvature / (16.0 * wall);
        let levels = &found.levels[1];
        assert!(
            levels[1] - levels[0] < 0.1 * (levels[2] - levels[1]),
            "{levels:?}"
        );
        // The curvature at the bottom is twice that at the top.
        close(levels[0] + depth, 0.5 * (2.0 * curvature).sqrt(), 5e-4);
        close(
            found.bottom[0].abs(),
            (curvature / (4.0 * wall)).sqrt(),
            5.0,
        );
        for quality in [Quality::Coarse, Quality::LowerDegree] {
            let other = BendLevels::new(&both, CEILING, quality).unwrap().unwrap();
            close(
                other.log_trace([150.0; 2]),
                found.log_trace([150.0; 2]),
                1e-3,
            );
        }
    }

    #[test]
    fn a_bend_that_falls_for_ever_has_no_levels() {
        let axes = vec![vec![1.0]];
        let found = BendSurface::new(axes, CEILING, |x| {
            Ok((-1.5e-5 * x[0] * x[0], vec![-3e-5 * x[0]]))
        });
        assert!(found.unwrap().is_none());
    }
}
