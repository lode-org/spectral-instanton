//! What comes back to a crossing after the first decay of the correlation function.
//!
//! The paths do not reach the times when a molecule comes back, and a quadratic pair does not
//! show all of these returns. Here the
//! correlation function is computed from waves on a grid in two directions: that of the two
//! forces against each other, and that into which they turn it. The other directions have the
//! function of the quadratic pair. The parts have no reliable phase, so they are an error.

use faer::{c64, Col, Mat, Side};

use super::quadratic::{failed, Expansion, Frame, Quadratic, Surfaces};
use super::reference::Reference;
use super::ring::Shape;
use super::waves::{correlation, Decay, Region, Until};
use crate::error::SiError;

/// Step of the time, over the width of the decay.
pub(super) const TIME_STEP: f64 = 0.12;
/// Half a window of energies has died out after this many widths of it.
pub(super) const WINDOW_END: f64 = 3.6;
/// Most steps of the time.
pub(super) const MOST_TIMES: usize = 1500;
/// Step of the grid over the longest one that holds the fastest wave. The one with wide steps
/// shows what the grid changes.
pub(super) const SPACING: f64 = 0.75;
pub(super) const WIDE_SPACING: f64 = 0.95;
/// Least part of the curvature that turns the forces, for a second direction.
const TURNING: f64 = 3e-3;
/// Largest part of an integral that can be taken away from it in an error.
pub(super) const MOST_CHANGE: f64 = 0.99;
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

/// The times after the first decay at the crossing `structure`, on a grid with this spacing.
pub(super) fn later(
    frame: &Frame,
    surfaces: &impl Surfaces,
    reference: &Reference,
    structure: &[f64],
    window: f64,
    spacing: f64,
) -> Result<Later, SiError> {
    let cut = Cut::at(frame, surfaces, reference, structure, window)?;
    for second in [cut.second.as_ref(), None] {
        let Ok(mut decay) = cut.decay(second.is_some(), spacing) else {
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
                size: size(&decay, window),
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

    /// Ends of the smallest grid with all points that `holds` takes, and two steps more.
    fn ends(&self, holds: impl Fn(usize) -> bool) -> [[f64; 2]; 2] {
        let columns = self.z.len();
        let mut ends = [[f64::INFINITY, f64::NEG_INFINITY]; 2];
        for k in (0..self.energies[0].len()).filter(|k| holds(*k)) {
            for (end, at) in ends
                .iter_mut()
                .zip([self.x[k / columns], self.z[k % columns]])
            {
                *end = [end[0].min(at), end[1].max(at)];
            }
        }
        let more = 2.0 * (self.x[1] - self.x[0]);
        let [x, z] = ends;
        let z_more = if columns > 1 { more } else { 0.0 };
        [[x[0] - more, x[1] + more], [z[0] - z_more, z[1] + z_more]]
    }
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
    fn coarse(&self, second: bool) -> Coarse {
        let heat = 1.0 / self.beta;
        let hop = self.on_line(vec![0.0]).energies[0][0];
        let top = hop + 16.0 * heat + 0.008;
        let step = 0.35 / (hop.max(0.0) + heat).sqrt();
        let sides = |reach: [i32; 4]| {
            let side = |low: i32, high: i32| -> Vec<f64> {
                (-low..=high).map(|k| f64::from(k) * step).collect()
            };
            let z = if second {
                side(reach[2], reach[3])
            } else {
                vec![0.0]
            };
            (side(reach[0], reach[1]), z)
        };
        let mut reach = [8_i32; 4];
        for _ in 0..12 {
            let (x, z) = sides(reach);
            let grid = self.grid(x, z);
            let mut low = grid.holds_at_edges(|k| grid.energies[0][k] < top);
            if !second {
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
        let coarse = self.coarse(self.second.is_some());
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

    /// The function in the first direction, or in both.
    fn decay(&self, second: bool, spacing: f64) -> Result<Decay, SiError> {
        let coarse = self.coarse(second);
        let grid = &coarse.grid;
        let [reactant, product] = &grid.energies;
        let of_reactant = |k: usize| reactant[k] < coarse.top;
        let counts = |k: usize| of_reactant(k) || product[k] < coarse.open;
        let all = 0..reactant.len();
        let low = all
            .filter(|k| counts(*k))
            .map(|k| reactant[k].min(product[k]));
        let region = Region {
            energies: &|x, z| self.grid(x.to_vec(), z.to_vec()).energies,
            own: grid.ends(of_reactant),
            ends: grid.ends(counts),
            hop: coarse.hop,
            low: least(low),
            top: coarse.top,
            beta: self.beta,
            start: self.start,
        };
        let until = Until {
            step: TIME_STEP,
            most: MOST_TIMES,
            window: self.window,
            end: WINDOW_END,
        };
        correlation(&region, spacing, until)
    }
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
/// full.
fn size(decay: &Decay, window: f64) -> f64 {
    let first = first_decay(decay.values.iter().map(|value| value.norm()));
    let values = windowed(&decay.values, decay.step, window);
    let own = trapezoid(&values[..=first]);
    if own.is_nan() || own <= 0.0 {
        return 9.0;
    }
    let later: f64 = values[first + 1..].iter().map(|value| value.norm()).sum();
    let end = (2.0 * WINDOW_END / window / decay.step) as usize;
    let in_window = |k: usize| (-0.5 * (window * k as f64 * decay.step).powi(2)).exp();
    let later = later + decay.left * (values.len()..end).map(in_window).sum::<f64>();
    (later / own).min(MOST_CHANGE).atanh()
}
