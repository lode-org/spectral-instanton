//! What comes back to a crossing after the first decay of the correlation function.
//!
//! The rate ends the integral over the time with the first decay. Later parts belong to a
//! molecule that comes back, and a quadratic pair does not show all of them. Here the
//! correlation function is computed from levels on a grid in two directions: that of the two
//! forces against each other, and that into which they turn it. The other directions have the
//! function of the quadratic pair. The parts have no reliable phase, so they are an error.

use std::f64::consts::PI;

use faer::{c64, Col, Mat, Side};

use super::quadratic::{failed, Expansion, Frame, Quadratic, Surfaces};
use super::reference::Reference;
use super::ring::Shape;
use crate::error::SiError;

/// Step of the time, over the width of the decay.
pub(super) const TIME_STEP: f64 = 0.12;
/// Half a window of energies has died out after this many widths of it.
pub(super) const WINDOW_END: f64 = 3.6;
/// Most steps of the time.
pub(super) const MOST_TIMES: usize = 1500;
/// Most points of the grid.
const MOST_POINTS: usize = 1400;
const MOST_ON_LINE: usize = 800;
/// Least part of the curvature that turns the forces, for a second direction.
const TURNING: f64 = 3e-3;
/// Energy of a point without one, in hartree.
const HIGH: f64 = 1e3;

/// What the later times do at one crossing.
#[derive(Clone, Copy, Debug)]
pub(super) struct Later {
    /// Change of `ln k` with half the window of energies, with the window and with twice of it.
    pub changes: [f64; 3],
    /// How much they can change `ln k` when their phase is left open.
    pub size: f64,
}

/// A correlation function over its first value, at times that are `step` apart.
struct Decay {
    time: f64,
    step: f64,
    values: Vec<c64>,
}

/// The times after the first decay at the crossing `structure`.
pub(super) fn later(
    frame: &Frame,
    surfaces: &impl Surfaces,
    reference: &Reference,
    structure: &[f64],
    window: f64,
) -> Result<Later, SiError> {
    let cut = Cut::at(frame, surfaces, reference, structure, window)?;
    for second in [cut.second.as_ref(), None] {
        let decay = match second {
            Some(_) => cut.plane(),
            None => cut.line(),
        };
        let Ok(mut decay) = decay else {
            continue;
        };
        let across = across(reference, &cut.point, &cut.along, second, &decay)?;
        for (value, across) in decay.values.iter_mut().zip(across) {
            *value *= across;
        }
        let changes = [0.5, 1.0, 2.0].map(|part| returned(&decay, part * window));
        if let [Some(half), Some(one), Some(two)] = changes {
            return Ok(Later {
                changes: [half, one, two],
                size: size(&decay.values, decay.step, window),
            });
        }
    }
    Err(failed("what comes back to a crossing"))
}

/// Places on the grid of [`later`] where the energy of a state counts, and those next to them.
pub(super) fn low_places(
    frame: &Frame,
    surfaces: &impl Surfaces,
    reference: &Reference,
    structure: &[f64],
    window: f64,
) -> Result<[Vec<f64>; 2], SiError> {
    let cut = Cut::at(frame, surfaces, reference, structure, window)?;
    Ok(cut.low_places())
}

/// The direction into which the curvatures turn the forces along `along`.
fn turned_to(
    along: &Col<f64>,
    expansions: &[Expansion; 2],
    reference: &Reference,
) -> Option<Col<f64>> {
    let [reactant, product] = [0, 1].map(|state| &expansions[state].curvature * along);
    let whole = reactant.norm_l2() + product.norm_l2();
    let mut pulls = [&product - &reactant, product, reactant];
    for pull in &mut pulls {
        let part = along.transpose() * &*pull;
        *pull -= along * faer::Scale(part);
        if let Some(turns) = &reference.shape.turns {
            let part = &turns.directions * &*pull;
            *pull -= turns.directions.transpose() * part;
        }
    }
    let size = along.nrows();
    let squares = Mat::from_fn(size, size, |i, j| {
        pulls.iter().map(|pull| pull[i] * pull[j]).sum::<f64>()
    });
    let eigen = squares.self_adjoint_eigen(Side::Lower).ok()?;
    let largest = eigen.S()[size - 1];
    (largest > (TURNING * whole).powi(2)).then(|| eigen.U().col(size - 1).to_owned())
}

/// The function of the quadratic pair in all directions across the grid, at its times.
fn across(
    reference: &Reference,
    point: &Col<f64>,
    along: &Col<f64>,
    second: Option<&Col<f64>>,
    decay: &Decay,
) -> Result<Vec<c64>, SiError> {
    let d = along.nrows();
    let on_grid = |i: usize, j: usize| {
        along[i] * along[j] + second.map_or(0.0, |second| second[i] * second[j])
    };
    let left = Mat::from_fn(d, d, |i, j| f64::from(u8::from(i == j)) - on_grid(i, j));
    let eigen = left
        .self_adjoint_eigen(Side::Lower)
        .map_err(|_| failed("the directions across a crossing"))?;
    let taken = 1 + usize::from(second.is_some());
    if d == taken {
        return Ok(vec![c64::new(1.0, 0.0); decay.values.len()]);
    }
    let basis = eigen.U().subcols(taken, d - taken).to_owned();
    let states = reference.shape.states.iter().map(|state| {
        let slope = basis.transpose() * state.slope(point.as_ref());
        Quadratic::new(0.0, slope, basis.transpose() * &state.curvature * &basis)
    });
    let shape = Shape {
        states: states.collect::<Result<_, _>>()?,
        turns: reference
            .shape
            .turns
            .as_ref()
            .map(|turns| turns.within(&basis)),
        beta: reference.shape.beta,
    };
    let logs = shape.along(decay.time, 1.0 / decay.step, 1.0, decay.values.len());
    Ok(logs.into_iter().map(c64::exp).collect())
}

/// The surfaces along one or two directions from a crossing.
struct Cut<'a, S> {
    frame: &'a Frame,
    surfaces: &'a S,
    point: Col<f64>,
    along: Col<f64>,
    second: Option<Col<f64>>,
    beta: f64,
    window: f64,
    start: f64,
}

/// Points of a grid with the energies of both states.
struct Grid {
    x: Vec<f64>,
    z: Vec<f64>,
    energies: [Vec<f64>; 2],
}

struct Coarse {
    grid: Grid,
    /// Energy of the reactant at the crossing, the highest one that counts, and that of the
    /// product.
    hop: f64,
    top: f64,
    open: f64,
}

impl Grid {
    fn holds_at_edges(&self, holds: impl Fn(usize) -> bool) -> [bool; 4] {
        let (rows, columns) = (self.x.len(), self.z.len());
        let row = |i: usize| (0..columns).any(|j| holds(i * columns + j));
        let column = |j: usize| (0..rows).any(|i| holds(i * columns + j));
        [row(0), row(rows - 1), column(0), column(columns - 1)]
    }
}

fn steps([from, to]: [f64; 2], step: f64) -> Vec<f64> {
    let count = ((to - from) / step - 1e-9).ceil() as usize + 1;
    (0..count).map(|k| from + k as f64 * step).collect()
}

fn least(values: impl Iterator<Item = f64>) -> f64 {
    values.fold(f64::INFINITY, f64::min)
}

impl<'a, S: Surfaces> Cut<'a, S> {
    fn at(
        frame: &'a Frame,
        surfaces: &'a S,
        reference: &Reference,
        structure: &[f64],
        window: f64,
    ) -> Result<Self, SiError> {
        let point = frame.coordinates(structure);
        let expansions = [
            Expansion::at(frame, surfaces, 0, point.as_ref())?,
            Expansion::at(frame, surfaces, 1, point.as_ref())?,
        ];
        let apart = &expansions[0].gradient - &expansions[1].gradient;
        let along = &apart * faer::Scale(1.0 / apart.norm_l2());
        Ok(Self {
            frame,
            surfaces,
            point,
            second: turned_to(&along, &expansions, reference),
            along,
            beta: reference.shape.beta,
            window,
            start: reference.time,
        })
    }

    fn grid(&self, x: Vec<f64>, z: Vec<f64>) -> Grid {
        let d = self.along.nrows();
        let mut points = Vec::with_capacity(x.len() * z.len() * d);
        for x in &x {
            for z in &z {
                points.extend(self.at_grid(*x, *z));
            }
        }
        let energies = [0, 1].map(|state| {
            let mut energies = self.frame.energies(self.surfaces, state, &points);
            for energy in &mut energies {
                if !energy.is_finite() {
                    *energy = HIGH;
                }
            }
            energies
        });
        Grid { x, z, energies }
    }

    fn on_line(&self, x: Vec<f64>) -> Grid {
        self.grid(x, vec![0.0])
    }

    /// A grid with wide steps that holds the reactant and the way of the product within the
    /// window.
    fn coarse(&self) -> Coarse {
        let heat = 1.0 / self.beta;
        let hop = self.on_line(vec![0.0]).energies[0][0];
        let top = hop + 16.0 * heat + 0.008;
        let step = 0.35 / (hop.max(0.0) + heat).sqrt();
        let sides = |reach: [i32; 4]| {
            let side = |low: i32, high: i32| -> Vec<f64> {
                (-low..=high).map(|k| f64::from(k) * step).collect()
            };
            let z = match self.second {
                Some(_) => side(reach[2], reach[3]),
                None => vec![0.0],
            };
            (side(reach[0], reach[1]), z)
        };
        let mut reach = [8_i32; 4];
        for _ in 0..12 {
            let (x, z) = sides(reach);
            let grid = self.grid(x, z);
            let mut low = grid.holds_at_edges(|k| grid.energies[0][k] < top);
            if self.second.is_none() {
                (low[2], low[3]) = (false, false);
            }
            if low == [false; 4] {
                break;
            }
            for (reach, low) in reach.iter_mut().zip(low) {
                *reach += if low { 6 } else { 0 };
            }
        }
        // A molecule that leaves with this energy does not come back within the window.
        let far = (16.0 * heat).sqrt() * WINDOW_END / self.window / step * 0.5;
        let far = far.clamp(2.0, 60.0).ceil() as i32;
        let (x, z) = sides(reach.map(|reach| reach + far));
        Coarse {
            grid: self.grid(x, z),
            hop,
            top,
            open: hop + 10.0 * heat + 0.004,
        }
    }

    fn low_places(&self) -> [Vec<f64>; 2] {
        let coarse = self.coarse();
        let grid = &coarse.grid;
        let (rows, columns) = (grid.x.len(), grid.z.len());
        [0, 1].map(|state| {
            let low = |k: usize| {
                let [reactant, product] = [0, 1].map(|state| grid.energies[state][k]);
                reactant < coarse.top || (state == 1 && product < coarse.open)
            };
            let near = |k: usize| {
                let (i, j) = (k / columns, k % columns);
                (i.saturating_sub(2)..=(i + 2).min(rows - 1)).any(|a| {
                    let left = 2 - i.abs_diff(a);
                    let across = j.saturating_sub(left)..=(j + left).min(columns - 1);
                    across.into_iter().any(|b| low(a * columns + b))
                })
            };
            let taken = (0..rows * columns).filter(|k| near(*k));
            let points: Vec<f64> = taken
                .flat_map(|k| self.at_grid(grid.x[k / columns], grid.z[k % columns]))
                .collect();
            self.frame.places(&points)
        })
    }

    fn at_grid(&self, x: f64, z: f64) -> impl Iterator<Item = f64> + '_ {
        (0..self.along.nrows()).map(move |k| {
            let more = self.second.as_ref().map_or(0.0, |second| z * second[k]);
            self.point[k] + x * self.along[k] + more
        })
    }

    fn plane(&self) -> Result<Decay, SiError> {
        let heat = 1.0 / self.beta;
        let coarse = self.coarse();
        let (hop, top, open) = (coarse.hop, coarse.top, coarse.open);
        let grid = coarse.grid;
        let ends = [&grid.x, &grid.z].map(|side| [side[0], side[side.len() - 1]]);
        let [reactant, product] = &grid.energies;
        let near = reactant.iter().zip(product).filter(|(r, _)| **r < top);
        let low = least(near.map(|(r, p)| r.min(*p)));

        let widest = PI / (2.0 * (hop + 9.0 * heat + 0.004 - low)).sqrt();
        let mut step = 0.5 * widest;
        let (grid, mut taken) = loop {
            let grid = self.grid(steps(ends[0], step), steps(ends[1], step));
            let [reactant, product] = &grid.energies;
            let taken: Vec<bool> = reactant
                .iter()
                .zip(product)
                .map(|(r, p)| *r < top || *p < open)
                .collect();
            let count = taken.iter().filter(|taken| **taken).count();
            if count <= MOST_POINTS || step > widest {
                break (grid, taken);
            }
            step *= (count as f64 / MOST_POINTS as f64).powf(0.25).max(1.02);
        };
        let columns = grid.z.len();
        let place = |k: usize| (grid.x[k / columns], grid.z[k % columns]);
        let [reactant, product] = &grid.energies;
        if taken.iter().filter(|taken| **taken).count() > MOST_POINTS {
            // The reactant stays whole, and the product loses what is farthest away.
            let away = |k: usize| {
                let (x, z) = place(k);
                if reactant[k] < top {
                    0.0
                } else {
                    x * x + z * z
                }
            };
            let mut order: Vec<usize> = (0..taken.len()).filter(|k| taken[*k]).collect();
            order.sort_by(|a, b| away(*a).total_cmp(&away(*b)));
            for k in &order[MOST_POINTS..] {
                taken[*k] = false;
            }
        }

        // The product goes on where a low point has a low neighbour that is not on the grid.
        let goes_on = |i: i64, j: i64| {
            let inside = (0..grid.x.len() as i64).contains(&i) && (0..columns as i64).contains(&j);
            let k = (i * columns as i64 + j) as usize;
            !inside || (product[k] < open && !taken[k])
        };
        let points: Vec<usize> = (0..taken.len()).filter(|k| taken[*k]).collect();
        let rim: Vec<(f64, f64)> = points
            .iter()
            .filter(|k| {
                let (i, j) = ((**k / columns) as i64, (**k % columns) as i64);
                let around = [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)];
                product[**k] < hop + 5.0 * heat && around.iter().any(|(i, j)| goes_on(*i, *j))
            })
            .map(|k| place(*k))
            .collect();
        let extent = |of: &dyn Fn(usize) -> f64| {
            let most = points.iter().map(|k| of(*k)).fold(f64::MIN, f64::max);
            most - least(points.iter().map(|k| of(*k)))
        };
        let width = extent(&|k| place(k).0).max(extent(&|k| place(k).1));
        let width = (5.0 * step).max(0.12 * width);
        let loss: Vec<f64> = points
            .iter()
            .map(|k| {
                let (x, z) = place(*k);
                let apart = least(rim.iter().map(|(a, b)| (x - a).hypot(z - b)));
                if reactant[*k] < hop + 3.0 * heat {
                    0.0
                } else {
                    (1.0 - apart / width).max(0.0).powi(2)
                }
            })
            .collect();
        let speed = (2.0 * (hop - low).max(heat)).sqrt();
        let loss: Vec<f64> = loss.iter().map(|part| 3.0 * speed / width * part).collect();
        let motion = Mat::from_fn(points.len(), points.len(), |a, b| {
            let (i, j) = (points[a] / columns, points[a] % columns);
            let (k, l) = (points[b] / columns, points[b] % columns);
            let along = if j == l { kinetic(i, k, step) } else { 0.0 };
            along + if i == k { kinetic(j, l, step) } else { 0.0 }
        });
        let of = |energies: &[f64]| -> Vec<f64> { points.iter().map(|k| energies[*k]).collect() };
        let levels = Levels::of(
            &motion,
            [of(reactant), of(product)],
            &loss,
            hop,
            top + 20.0 * heat,
            self.beta,
        )?;
        self.decay(&levels)
    }

    fn line(&self) -> Result<Decay, SiError> {
        const COUNT: usize = 899;
        let heat = 1.0 / self.beta;
        let hop = self.on_line(vec![0.0]).energies[0][0];
        let top = hop + 32.0 * heat;
        let step = 0.05 / (hop.max(0.0) + heat).sqrt();
        let mut ends = [0.0; 2];
        let mut own = [0.0; 2];
        for (side, sign) in [-1.0, 1.0].into_iter().enumerate() {
            let x = (1..=COUNT).map(|k| sign * k as f64 * step).collect();
            let [reactant, product] = self.on_line(x).energies;
            let above = |energies: &[f64], from: usize| {
                let first = energies[from..].iter().position(|energy| *energy > top);
                first.map_or(COUNT - 1, |k| from + k)
            };
            let stops = above(&reactant, 0);
            let ends_at = above(&product, stops);
            let low = least(product[..=ends_at].iter().copied());
            let far = (2.0 * (hop + 5.0 * heat - low).max(heat)).sqrt() * WINDOW_END * 1.2;
            let far = ((far / self.window / step) as usize + 1).max(stops);
            ends[side] = (ends_at.min(far) + 1) as f64 * step;
            own[side] = (stops + 1) as f64 * step;
        }
        let even = |ends: [f64; 2], count: usize| -> Vec<f64> {
            let step = (ends[0] + ends[1]) / (count - 1) as f64;
            (0..count).map(|k| k as f64 * step - ends[0]).collect()
        };
        let rough = self.on_line(even(ends, 600));
        let low = least(rough.energies.iter().flatten().copied());
        let step = 0.62 * PI / (2.0 * (hop + 12.0 * heat - low)).sqrt();
        let count = ((ends[0] + ends[1]) / step) as usize + 1;
        if count > MOST_ON_LINE {
            let more = ends[0] - own[0] + ends[1] - own[1];
            let room = MOST_ON_LINE as f64 * step - own[0] - own[1];
            let share = (room / more.max(1e-9)).clamp(0.0, 1.0);
            ends = [0, 1].map(|side| own[side] + share * (ends[side] - own[side]));
        }
        let count = count.clamp(120, MOST_ON_LINE);
        let grid = self.on_line(even(ends, count));
        let step = grid.x[1] - grid.x[0];
        let [reactant, product] = grid.energies;
        let edge = [product[0], product[count - 1]].map(|energy| energy < hop + 5.0 * heat);
        let edge = edge.map(|open| f64::from(u8::from(open)));
        let speed = (2.0 * (hop - least(product.iter().copied())).max(heat)).sqrt();
        let width = 0.15 * count as f64 * step;
        let loss: Vec<f64> = (0..count)
            .map(|k| {
                let at = k as f64 / (count - 1) as f64;
                let part = (0.15 - at).max(0.0) * edge[0] + (at - 0.85).max(0.0) * edge[1];
                if reactant[k] < hop + 3.0 * heat {
                    0.0
                } else {
                    3.0 * speed / width * (part / 0.15).powi(2)
                }
            })
            .collect();
        let motion = Mat::from_fn(count, count, |i, j| kinetic(i, j, step));
        let top = top + 20.0 * heat;
        let levels = Levels::of(&motion, [reactant, product], &loss, hop, top, self.beta)?;
        self.decay(&levels)
    }

    /// The function from its smallest value next to the start on.
    fn decay(&self, levels: &Levels) -> Result<Decay, SiError> {
        // The function at a complex time is never larger than at the real one. Overlaps below
        // the rounding of the levels break that, and are left out until it holds.
        for noise in [0.0, 1e-16, 1e-14, 1e-12, 1e-10, 1e-8] {
            let shares = Mat::from_fn(levels.shares.nrows(), levels.shares.ncols(), |i, j| {
                let share = levels.shares[(i, j)];
                if share.norm() < noise {
                    c64::new(0.0, 0.0)
                } else {
                    share
                }
            });
            let value = |time: c64| levels.value(&shares, time, self.beta);
            let log = |time: f64| value(c64::new(time, 0.0)).norm().max(1e-300).ln();
            let time = smallest(log, self.start, 0.15 * self.beta);
            let apart = 0.02 * self.beta;
            let bend = log(time - apart) + log(time + apart) - 2.0 * log(time);
            let width = (bend / (apart * apart)).max(1e-12).sqrt();
            let step = TIME_STEP / width;
            let end = 2.0 * WINDOW_END / self.window / step;
            let count = end.min(MOST_TIMES as f64) as usize + 2;
            let mut values: Vec<c64> = (0..count)
                .map(|k| value(c64::new(time, k as f64 * step)))
                .collect();
            let first = values[0].re;
            for value in &mut values {
                *value /= first;
            }
            let largest = values.iter().map(|value| value.norm()).fold(0.0, f64::max);
            if largest < 1.03 && values[0].im.abs() < 0.1 {
                return Ok(Decay { time, step, values });
            }
        }
        Err(failed("the correlation function on a grid"))
    }
}

/// Kinetic energy between two points of an even grid, for the mass one.
fn kinetic(i: usize, j: usize, step: f64) -> f64 {
    let apart = i.abs_diff(j);
    let part = if apart == 0 {
        PI * PI / 3.0
    } else {
        let sign = if apart % 2 == 0 { 2.0 } else { -2.0 };
        sign / (apart * apart) as f64
    };
    part / (2.0 * step * step)
}

/// Levels of both states, and the squares of their overlaps.
struct Levels {
    reactant: Vec<f64>,
    product: Vec<c64>,
    shares: Mat<c64>,
}

impl Levels {
    fn of(
        motion: &Mat<f64>,
        [reactant, product]: [Vec<f64>; 2],
        loss: &[f64],
        hop: f64,
        top: f64,
        beta: f64,
    ) -> Result<Self, SiError> {
        let count = motion.nrows();
        let solved = |energies: &[f64]| {
            let mut matrix = motion.clone();
            for (k, energy) in energies.iter().enumerate() {
                matrix[(k, k)] += energy.min(top);
            }
            let eigen = matrix.self_adjoint_eigen(Side::Lower);
            eigen.map_err(|_| failed("the levels on a grid"))
        };
        let own = solved(&reactant)?;
        let lowest = own.S()[0];
        let kept = (0..count)
            .take_while(|k| (own.S()[*k] - lowest) * beta < 40.0)
            .count();
        let own_states = own.U().subcols(0, kept);

        let other = solved(&product)?;
        let largest = loss.iter().copied().fold(0.0, f64::max);
        // The states far above do not mix with those that count.
        let enough = hop + 60.0 / beta + 6.0 * largest;
        let low = (0..count)
            .take_while(|k| other.S()[*k] < enough)
            .count()
            .max(1);
        let states = other.U().subcols(0, low);
        let overlaps = own_states.transpose() * states;
        let highest = hop + 25.0 / beta;
        let reactant = (0..kept).map(|k| own.S()[k]).collect();
        if largest == 0.0 {
            let low = (0..low).take_while(|k| other.S()[*k] < highest).count();
            return Ok(Self {
                reactant,
                product: (0..low).map(|k| c64::new(other.S()[k], 0.0)).collect(),
                shares: Mat::from_fn(kept, low, |i, j| {
                    c64::new(overlaps[(i, j)] * overlaps[(i, j)], 0.0)
                }),
            });
        }
        let lossy = Mat::from_fn(count, low, |i, j| loss[i] * states[(i, j)]);
        let lossy = states.transpose() * lossy;
        let matrix = Mat::from_fn(low, low, |i, j| {
            let level = if i == j { other.S()[i] } else { 0.0 };
            c64::new(level, -lossy[(i, j)])
        });
        let eigen = matrix
            .eigen()
            .map_err(|_| failed("the levels on a grid with an open end"))?;
        let kept_product: Vec<usize> = (0..low).filter(|k| eigen.S()[*k].re < highest).collect();
        let modes = Mat::from_fn(low, kept_product.len(), |i, j| {
            eigen.U()[(i, kept_product[j])]
        });
        let overlaps = Mat::from_fn(kept, low, |i, j| c64::new(overlaps[(i, j)], 0.0)) * &modes;
        let sizes: Vec<c64> = modes
            .col_iter()
            .map(|mode| {
                mode.iter()
                    .fold(c64::new(0.0, 0.0), |sum, part| sum + part * part)
            })
            .collect();
        Ok(Self {
            reactant,
            product: kept_product.iter().map(|k| eigen.S()[*k]).collect(),
            shares: Mat::from_fn(kept, kept_product.len(), |i, j| {
                overlaps[(i, j)] * overlaps[(i, j)] / sizes[j]
            }),
        })
    }

    fn value(&self, shares: &Mat<c64>, time: c64, beta: f64) -> c64 {
        let lowest = self.reactant[0];
        let left: Vec<c64> = self
            .reactant
            .iter()
            .map(|level| ((time - beta) * (level - lowest)).exp())
            .collect();
        let mut sum = c64::new(0.0, 0.0);
        for (level, column) in self.product.iter().zip(shares.col_iter()) {
            let parts = column.iter().zip(&left).map(|(share, left)| share * left);
            let part = parts.fold(c64::new(0.0, 0.0), |sum, part| sum + part);
            sum += part * (-time * (level - lowest)).exp();
        }
        sum
    }
}

/// Where a function that bends up is smallest, within `reach` of `start`.
fn smallest(value: impl Fn(f64) -> f64, start: f64, reach: f64) -> f64 {
    let points: Vec<f64> = (0..41)
        .map(|k| start + reach * (f64::from(k) / 20.0 - 1.0))
        .collect();
    let values: Vec<f64> = points.iter().map(|time| value(*time)).collect();
    let at = (0..41)
        .min_by(|a, b| values[*a].total_cmp(&values[*b]))
        .expect("there are points");
    let (mut low, mut high) = (points[at.saturating_sub(1)], points[(at + 1).min(40)]);
    for _ in 0..45 {
        let (a, b) = (low + 0.382 * (high - low), low + 0.618 * (high - low));
        if value(a) < value(b) {
            high = b;
        } else {
            low = a;
        }
    }
    0.5 * (low + high)
}

/// The last time of the first decay.
pub(super) fn first_decay(sizes: impl Iterator<Item = f64>) -> usize {
    let mut before = 1.0;
    let mut last = 0;
    for (k, size) in sizes.enumerate() {
        if k > 2 && (size < 1e-6 || (size > before && before < 0.4)) {
            return k - 1;
        }
        before = size;
        last = k;
    }
    last
}

/// The integrand with a window of energies.
fn windowed(values: &[c64], step: f64, window: f64) -> Vec<c64> {
    let part = |k: usize| (-0.5 * (window * k as f64 * step).powi(2)).exp();
    let values = values.iter().enumerate();
    values.map(|(k, value)| value * part(k)).collect()
}

fn trapezoid(values: &[c64]) -> f64 {
    let ends = values[0].re + values[values.len() - 1].re;
    values.iter().map(|value| value.re).sum::<f64>() - 0.5 * ends
}

/// Change of the logarithm of the integral by the times after the first decay.
fn returned(decay: &Decay, window: f64) -> Option<f64> {
    let first = first_decay(decay.values.iter().map(|value| value.norm()));
    let values = windowed(&decay.values, decay.step, window);
    let (all, own) = (trapezoid(&values), trapezoid(&values[..=first]));
    (all > 0.0 && own > 0.0).then(|| (all / own).ln())
}

/// Half of what lies in `ln k` between later times that add in full and ones that take away in
/// full. `values` are `step` apart.
pub(super) fn size(values: &[c64], step: f64, window: f64) -> f64 {
    let first = first_decay(values.iter().map(|value| value.norm()));
    let values = windowed(values, step, window);
    let own = trapezoid(&values[..=first]);
    if own.is_nan() || own <= 0.0 {
        return 9.0;
    }
    let later: f64 = values[first + 1..].iter().map(|value| value.norm()).sum();
    (later / own).min(0.99).atanh()
}

/// The same for a quadratic pair.
pub(super) fn size_of_pair(reference: &Reference, window: f64) -> f64 {
    let step = TIME_STEP / reference.width;
    let end = 2.0 * WINDOW_END / window / step;
    let count = end.min(MOST_TIMES as f64) as usize + 2;
    let logs = reference
        .shape
        .along(reference.time, reference.width, TIME_STEP, count);
    let values: Vec<c64> = logs
        .into_iter()
        .map(|log| c64::new(log.re.min(3.0), log.im).exp())
        .collect();
    size(&values, step, window)
}
