//! The barrier that closes a product in two or three coordinates.
//!
//! The straight line through the hop does not show it when the coordinates are coupled: it leaves
//! the valley of the product and rises for good. Here water rises in the well that the product has
//! behind the hop, on a grid, until it finds a way out. The highest point that it had to reach is
//! the pass.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};

use rgsafemath_core::blue_norm2;

use crate::diabatic_states::Polynomial;
use crate::linalg::eigh;
use crate::nonadiabatic_lobatto::{mass_weighted, per_root_mass, row_major};

/// Cell of the grid by the width of the reactant, for two and for three coordinates. The pass
/// itself is found without the grid.
const CELL: [f64; 2] = [0.25, 0.5];
/// Most cells that are looked at.
const MOST_CELLS: usize = 400_000;
/// Distance from where a product that still falls is open, by that of the hop.
const WAY_OUT: f64 = 1e4;
/// Largest step on the way down, by the distance so far, where that is more than a cell.
const GROWTH: f64 = 0.02;
const MOST_STEPS: usize = 5_000;
const MOST_STEPS_TO_PASS: usize = 50;
/// Largest distance of the pass from the highest cell, in cells.
const NEAR: f64 = 4.0;
/// Rise of the product over the width of a zero-point level, by that of a harmonic vibration. Outside
/// of it the vibration has no harmonic zero-point energy.
const HARMONIC: std::ops::RangeInclusive<f64> = 0.5..=2.0;

/// The product in mass-weighted coordinates.
pub(super) struct Product<'a> {
    pub surface: &'a Polynomial,
    pub masses: &'a [f64],
    /// Width of the reactant along each coordinate, mass-weighted.
    pub widths: Vec<f64>,
}

/// How the product leaves the crossing.
#[derive(Clone, Copy, Debug)]
pub(super) enum WayOut {
    /// It falls from the hop for good.
    Open,
    Behind(Pass),
    /// There is no way out below the highest energy that was looked at.
    NotFound,
}

/// The pass with its vibrations.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pass {
    pub energy: f64,
    /// Zero-point energy of the vibrations across it.
    pub across: f64,
}

/// The surface at one point, with the gradient along its normal vibrations.
struct Local {
    energy: f64,
    gradient: Vec<f64>,
    curvatures: Vec<f64>,
    /// Row-major, with a column for each vibration.
    vectors: Vec<f64>,
}

type Place = [i32; 3];

struct Cell {
    energy: f64,
    place: Place,
    /// Whether it is lower than the cell before it, and nobody has followed the way down yet.
    falls: bool,
    is_followed: bool,
}

impl Ord for Cell {
    /// The lowest cell is the largest one, which the heap gives first.
    fn cmp(&self, other: &Self) -> Ordering {
        let energy = other.energy.total_cmp(&self.energy);
        energy.then_with(|| other.place.cmp(&self.place))
    }
}

impl PartialOrd for Cell {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Cell {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Cell {}

impl Product<'_> {
    /// The way out from `hop`, over the lowest pass of the product. It is looked for up to the energy
    /// `ceiling`. `minimum` is that of the reactant.
    pub fn way_out(&self, minimum: &[f64], hop: &[f64], ceiling: f64) -> WayOut {
        let start = self.weighted(hop);
        let length = distance(&start, &self.weighted(minimum));
        let Some(well) = self.follow_down(&start, length) else {
            return WayOut::Open;
        };
        let cells = CELL[usize::from(well.len() > 2)];
        let cells: Vec<f64> = self.widths.iter().map(|width| cells * width).collect();
        let at = |place: &Place| -> Vec<f64> {
            let steps = place.iter().zip(&cells);
            let steps = steps.map(|(count, cell)| f64::from(*count) * cell);
            well.iter().zip(steps).map(|(x, step)| x + step).collect()
        };
        let neighbours = neighbours(well.len());

        let mut heap = BinaryHeap::from([Cell {
            energy: self.energy(&well),
            place: [0; 3],
            falls: false,
            is_followed: false,
        }]);
        let mut seen = HashSet::from([[0; 3]]);
        let (mut level, mut top) = (f64::NEG_INFINITY, [0; 3]);
        while seen.len() < MOST_CELLS {
            let Some(cell) = heap.pop().filter(|cell| cell.energy <= ceiling) else {
                break;
            };
            if cell.energy > level {
                (level, top) = (cell.energy, cell.place);
            }
            let follows = cell.falls && !cell.is_followed;
            if follows && self.follow_down(&at(&cell.place), length).is_none() {
                let highest = at(&top);
                let pass = self.pass_near(&highest, level, blue_norm2(&cells));
                return WayOut::Behind(pass.unwrap_or(Pass {
                    energy: level,
                    across: 0.0,
                }));
            }
            for step in &neighbours {
                let place = [0, 1, 2].map(|i| cell.place[i] + step[i]);
                if !seen.insert(place) {
                    continue;
                }
                let energy = self.energy(&at(&place));
                let falls = energy < cell.energy;
                heap.push(Cell {
                    energy,
                    place,
                    falls,
                    is_followed: falls && cell.falls,
                });
            }
        }
        WayOut::NotFound
    }

    fn weighted(&self, x: &[f64]) -> Vec<f64> {
        let own = x.iter().zip(self.masses);
        own.map(|(x, mass)| x * mass.sqrt()).collect()
    }

    fn energy(&self, q: &[f64]) -> f64 {
        self.surface.energy(&per_root_mass(q, self.masses))
    }

    fn local(&self, q: &[f64]) -> Option<Local> {
        let local = self.surface.local(&per_root_mass(q, self.masses));
        let hessian = row_major(&mass_weighted(&local.hessian, self.masses).ok()?);
        let gradient = per_root_mass(&local.gradient, self.masses);
        let (curvatures, vectors) = eigh(&hessian, q.len()).ok()?;
        let along = |k: usize| -> f64 {
            let parts = gradient.iter().enumerate();
            parts.map(|(i, own)| own * vectors[i * q.len() + k]).sum()
        };
        Some(Local {
            energy: local.energy,
            gradient: (0..q.len()).map(along).collect(),
            curvatures,
            vectors,
        })
    }

    /// The minimum below `start`, or `None` when the way down has no end.
    fn follow_down(&self, start: &[f64], length: f64) -> Option<Vec<f64>> {
        let cell = CELL[0] * self.widths.iter().copied().fold(f64::INFINITY, f64::min);
        let mut q = start.to_vec();
        let mut part = 1.0;
        for _ in 0..MOST_STEPS {
            let away = distance(&q, start);
            if away > WAY_OUT * length {
                return None;
            }
            let Some(local) = self.local(&q) else {
                return Some(q);
            };
            let longest = part * cell.max(GROWTH * away);
            let (step, is_newton) = local.step_down(longest);
            let next = local.moved(&q, &step);
            let size = blue_norm2(&step);
            if is_newton && size < 1e-3 * cell {
                return Some(next);
            }
            if self.energy(&next) < local.energy {
                q = next;
                part = 1.0;
            } else if size < 1e-6 * cell {
                return Some(q);
            } else {
                part *= 0.25;
            }
        }
        Some(q)
    }

    /// The pass next to the highest cell of the way, whose energy is `level`. Two cells of the way are
    /// at most `diagonal` apart, and the pass can be higher than both.
    fn pass_near(&self, highest: &[f64], level: f64, diagonal: f64) -> Option<Pass> {
        let widest = self.widths.iter().copied().fold(0.0, f64::max);
        let cell = CELL[usize::from(highest.len() > 2)] * widest;
        let mut q = highest.to_vec();
        for _ in 0..MOST_STEPS_TO_PASS {
            let local = self.local(&q)?;
            // Up along the lowest curvature and down along the others.
            let mut step: Vec<f64> = (local.gradient.iter().zip(&local.curvatures))
                .map(|(slope, curvature)| -slope / curvature.abs())
                .collect();
            step[0] = -step[0];
            let size = blue_norm2(&step);
            if !size.is_finite() {
                return None;
            }
            if size > cell {
                step.iter_mut().for_each(|part| *part *= cell / size);
            }
            q = local.moved(&q, &step);
            if distance(&q, highest) > NEAR * cell {
                return None;
            }
            if size < 1e-6 * cell {
                let local = self.local(&q)?;
                let between = -0.125 * local.curvatures[0] * diagonal * diagonal;
                let is_pass = between > 0.0 && local.energy <= level + between;
                return is_pass.then(|| Pass {
                    energy: local.energy,
                    across: self.across(&q, &local),
                });
            }
        }
        None
    }

    /// Zero-point energy of all vibrations at the pass `q` but the lowest one. One that is not
    /// harmonic over the width of its lowest level has none here.
    fn across(&self, q: &[f64], local: &Local) -> f64 {
        let zero_point = |k: usize| {
            let frequency = local.curvatures[k].max(0.0).sqrt();
            if frequency == 0.0 {
                return 0.0;
            }
            let mut step = vec![0.0; q.len()];
            step[k] = 1.0 / frequency.sqrt();
            let sides = [1.0, -1.0].map(|sign| {
                let step: Vec<f64> = step.iter().map(|part| sign * part).collect();
                self.energy(&local.moved(q, &step))
            });
            let rise = 0.5 * (sides[0] + sides[1]) - local.energy;
            let is_harmonic = HARMONIC.contains(&(rise / (0.5 * frequency)));
            if is_harmonic {
                0.5 * frequency
            } else {
                0.0
            }
        };
        (1..q.len()).map(zero_point).sum()
    }
}

impl Local {
    /// The step to the lowest point of the quadratic surface within `longest`, and whether that is its
    /// minimum.
    fn step_down(&self, longest: f64) -> (Vec<f64>, bool) {
        let with = |shift: f64| -> Vec<f64> {
            let parts = self.gradient.iter().zip(&self.curvatures);
            parts
                .map(|(slope, curvature)| match *slope {
                    0.0 => 0.0,
                    slope => -slope / (curvature + shift),
                })
                .collect()
        };
        if self.curvatures[0] > 0.0 {
            let step = with(0.0);
            if blue_norm2(&step) <= longest {
                return (step, true);
            }
        }
        let mut low = (-self.curvatures[0]).max(0.0);
        let mut high = low + blue_norm2(&self.gradient) / longest;
        for _ in 0..40 {
            let middle = 0.5 * (low + high);
            match blue_norm2(&with(middle)) <= longest {
                true => high = middle,
                false => low = middle,
            }
        }
        (with(high), false)
    }

    /// `q` after a `step` along the vibrations.
    fn moved(&self, q: &[f64], step: &[f64]) -> Vec<f64> {
        let rows = self.vectors.chunks(q.len());
        let moves = rows.map(|row| -> f64 { row.iter().zip(step).map(|(v, s)| v * s).sum() });
        q.iter().zip(moves).map(|(x, own)| x + own).collect()
    }
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    let parts = a.iter().zip(b).map(|(a, b)| a - b);
    blue_norm2(&parts.collect::<Vec<_>>())
}

/// Steps to all cells around one, along the first `coordinates` of three.
fn neighbours(coordinates: usize) -> Vec<Place> {
    let mut steps = vec![[0; 3]];
    for i in 0..coordinates {
        let with = |own: &Place, sign: i32| {
            let mut step = *own;
            step[i] = sign;
            step
        };
        steps = (steps.iter())
            .flat_map(|own| [-1, 0, 1].map(|sign| with(own, sign)))
            .collect();
    }
    steps.retain(|step| *step != [0; 3]);
    steps
}

#[cfg(test)]
mod tests {
    use super::*;

    const STIFF: f64 = 4.0;

    /// `along` in `x`, with the valley on the parabola `y = bend x^2` and `across` in `y` from there.
    fn valley(along: &[f64], bend: f64, quartic: f64) -> Polynomial {
        let along = (0..).zip(along).map(|(k, c)| (*c, vec![(0, k)]));
        let across = [
            (0.5 * STIFF, vec![(1, 2)]),
            (-STIFF * bend, vec![(0, 2), (1, 1)]),
            (0.5 * STIFF * bend * bend, vec![(0, 4)]),
            (quartic, vec![(1, 4)]),
        ];
        Polynomial::of_terms(&along.chain(across).collect::<Vec<_>>())
    }

    fn way_out(surface: &Polynomial, masses: [f64; 2]) -> WayOut {
        let product = Product {
            surface,
            masses: &masses,
            widths: vec![0.7, 0.7],
        };
        product.way_out(&[-1.0, 0.0], &[-0.4, 0.3], 1e3)
    }

    fn pass(surface: &Polynomial, masses: [f64; 2]) -> Pass {
        behind(way_out(surface, masses))
    }

    fn behind(found: WayOut) -> Pass {
        match found {
            WayOut::Behind(pass) => pass,
            other => panic!("{other:?}"),
        }
    }

    /// `3 x^2 - x^3` has its well at 0 and its top of 4 at 2. On the line along `x` the bent product
    /// rises for good.
    #[test]
    fn the_pass_is_found_where_the_valley_bends() {
        let mass = 1.7_f64;
        let bend = 0.4;
        let surface = valley(&[0.0, 0.0, 3.0, -1.0], bend, 0.0);
        assert!(surface.energy(&[9.0, 0.0]) > surface.energy(&[2.0, 0.0]));
        let found = pass(&surface, [mass, 1.0]);
        assert!((found.energy - 4.0).abs() < 1e-9, "{found:?}");
        // The Hessian at the pass (2, 1.6), mass-weighted.
        let slope = 2.0 * bend * 2.0;
        let own = [
            (-6.0 + STIFF * slope * slope) / mass,
            -STIFF * slope / mass.sqrt(),
            STIFF,
        ];
        let half = 0.5 * (own[0] - own[2]);
        let largest = 0.5 * (own[0] + own[2]) + half.hypot(own[1]);
        assert!(
            (found.across - 0.5 * largest.sqrt()).abs() < 1e-6,
            "{found:?}"
        );
    }

    #[test]
    fn a_product_without_a_barrier_or_without_a_way_out_has_no_pass() {
        let of = |along: &[f64], bend: f64| way_out(&valley(along, bend, 0.0), [1.0; 2]);
        assert!(matches!(of(&[0.0, -1.0], 0.4), WayOut::Open));
        assert!(matches!(of(&[0.0, 0.0, 1.0], 0.4), WayOut::NotFound));
        // The second one is above the highest energy.
        let found = behind(of(&[0.0, 0.0, 300.0, -100.0], 0.0));
        assert!((found.energy - 400.0).abs() < 1e-6, "{found:?}");
        let found = of(&[0.0, 0.0, 900.0, -300.0], 0.0);
        assert!(matches!(found, WayOut::NotFound));
    }

    /// The quartic term is most of the rise over the width of the lowest level.
    #[test]
    fn a_vibration_that_is_not_harmonic_has_no_zero_point_energy_at_the_pass() {
        let along = [0.0, 0.0, 3.0, -1.0];
        let harmonic = pass(&valley(&along, 0.0, 0.1), [1.0; 2]);
        assert!((harmonic.across - 1.0).abs() < 1e-9, "{harmonic:?}");
        let other = pass(&valley(&along, 0.0, 40.0), [1.0; 2]);
        assert!((other.energy - 4.0).abs() < 1e-9, "{other:?}");
        assert_eq!(other.across, 0.0);
    }

    #[test]
    fn three_coordinates_have_a_pass_too() {
        let terms = [
            (3.0, vec![(0, 2)]),
            (-1.0, vec![(0, 3)]),
            (2.0, vec![(1, 2)]),
            (1.0, vec![(2, 2)]),
            (-1.0, vec![(0, 1), (2, 1)]),
        ];
        let surface = Polynomial::of_terms(&terms);
        let product = Product {
            surface: &surface,
            masses: &[1.0; 3],
            widths: vec![0.7; 3],
        };
        let found = product.way_out(&[-1.0, 0.0, 0.0], &[-0.4, 0.1, 0.0], 1e3);
        // With `z = x / 2` the product is `11/4 x^2 - x^3`.
        let top = 11.0_f64 / 6.0;
        let energy = 2.75 * top * top - top.powi(3);
        let found = behind(found);
        assert!((found.energy - energy).abs() < 1e-9, "{found:?}");
        assert!(found.across > 1.0, "{found:?}");
    }
}
