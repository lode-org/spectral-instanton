//! The bend of three atoms over all its angles, from one straight line to the other.
//!
//! The partition function of a free molecule of three atoms is an integral over two bonds `a` and
//! `b` from one atom and the cosine `z` of the angle between them, with the weight `a^2 b^2`. The
//! rotation and the masses are factors in front of it. A harmonic bend takes `z` or the angle to
//! infinity, or has the turn about the long axis twice for a molecule close to its line. Here `z`
//! stays where it belongs, and at every `z` the bonds are relaxed and harmonic:
//!
//! ```text
//! int dz a^2 b^2 exp(-beta E) / sqrt(D)
//! ```
//!
//! `E` is the energy with relaxed bonds and `D` the determinant of its second derivatives in the
//! bonds. In the crossing of two states the bonds relax where both have one energy, with a
//! multiplier, and `D` has the gradient of the gap at its border. The factor of a structure is
//! this integral over the same one with the second derivatives of the structure alone. It depends
//! on no mass, so it is that of a classical bend.
//!
//! The energies and slopes along `z` do not depend on the temperature. They stay for the next one,
//! which adds only the places that it lacks.

use std::f64::consts::PI;

use rgsafemath_core::{blue_norm2, exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};

use super::molecule::State;
use super::near_line::AlmostStraight;
use super::INVERSE_CM;
use crate::error::SiError;
use crate::linalg;
use crate::quad::gauss_legendre_rule;

/// Energy above the structure, in `k_B T`, where the integral ends.
const HIGHEST: f64 = 14.0;
/// The same where the bonds have no minimum further out.
const LOWEST_END: f64 = 7.0;
/// Energy between two places on the way out, in `k_B T`, and the largest one that stays without a
/// place between them for a colder temperature.
const RISE: f64 = 2.8;
const LARGEST_RISE: f64 = 4.5;
/// Force constant over `k_B T` of the bend that a path has in place of a flat one.
const STIFF: f64 = 1.0;
/// Largest step of the cosine.
const LARGEST_STEP: f64 = 0.25;
const MOST_PLACES: usize = 80;
/// Largest step of a bond, in bohr, that the harmonic bonds take without another gradient.
const CLOSE: f64 = 5e-3;
/// Largest way of a bond in one step, in bohr. A valley that ends has a longer one.
const FARTHEST: f64 = 0.4;
const MOST_STEPS: usize = 12;
/// Steps with the same second derivatives.
const SAME_STIFFNESS: usize = 3;
/// Displacement of a bond for its second derivatives, in bohr.
const BOND_STEP: f64 = 0.02;
/// The same for the third and fourth ones, which are smaller against the noise of an engine.
const ORDER_STEP: f64 = 0.06;
/// Distance of the cosine from a line where the slope of the line is taken.
const OFF_LINE: f64 = 2e-3;
/// Points of the integral between two places.
const POINTS: usize = 16;
/// Part of the change with half of the places that is left. The cubic between two places has an
/// error of the fourth order in their distance.
const LEFT: f64 = 1.0 / 8.0;
/// Smallest error of the integral at one structure.
const SMALLEST_ERROR: f64 = 0.01;
/// Error of the harmonic bonds over their next order.
const HARMONIC_BONDS: f64 = 1.3;

/// Energy and gradient of the reactant (0) or the product (1) at a geometry.
pub(super) type Look<'a> = &'a dyn Fn(usize, &[f64]) -> Result<(f64, Vec<f64>), SiError>;

/// A state, or the crossing of two, at the bonds and the cosine.
struct Point {
    energy: f64,
    slope: [f64; 3],
    /// Difference of the two states and its slope.
    gap: Option<(f64, [f64; 3])>,
}

impl Point {
    /// Slope of the energy with the multiplier `along` of the gap.
    fn pulled(&self, along: f64) -> [f64; 3] {
        let gap = self.gap.map_or([0.0; 3], |(_, slope)| slope);
        [0, 1, 2].map(|k| self.slope[k] + along * gap[k])
    }

    fn height(&self, along: f64) -> f64 {
        self.energy + along * self.gap.map_or(0.0, |(gap, _)| gap)
    }
}

/// Relaxed bonds at one cosine.
#[derive(Clone, Copy, Debug)]
struct Place {
    cosine: f64,
    bonds: [f64; 2],
    multiplier: f64,
    /// Second derivatives in the bonds: `aa`, `ab` and `bb`.
    stiffness: [f64; 3],
    energy: f64,
    slope: f64,
    log_weight: f64,
}

/// What the harmonic bonds leave out, in the powers of the temperature that it has.
#[derive(Clone, Copy, Debug, Default)]
struct NextOrder {
    first: f64,
}

impl NextOrder {
    fn at(self, beta: f64) -> f64 {
        self.first / beta
    }
}

/// The way along the bend of one structure.
#[derive(Clone, Debug)]
pub(super) struct BendIntegral {
    /// The atoms with that of the angle in the middle.
    order: [usize; 3],
    states: usize,
    /// Of the places, where the structure is.
    start: usize,
    /// In the order of the cosine.
    places: Vec<Place>,
    /// Whether the bonds have no minimum beyond the first and beyond the last place.
    ended: [bool; 2],
    /// Second derivative of the energy in the cosine at the structure.
    curvature: f64,
    /// Logarithm of the harmonic integral without its power of `beta`, which is one for a straight
    /// structure and one half for a bent one.
    log_harmonic: f64,
    is_straight: bool,
    /// Force constant of the harmonic bend of a straight structure, and its frequency.
    bend: Option<f64>,
    quantum: Option<f64>,
    next_order: NextOrder,
}

/// What a rate has for the vibrations of a structure in place of its bend integral.
pub(super) struct Vibrating<'a> {
    pub x: &'a [f64],
    /// Its state, or both of a crossing.
    pub states: &'a [State],
    /// Of the reactant in the second derivatives of a crossing.
    pub share: f64,
    /// Force constant of the angle of a straight structure.
    pub bend: Option<f64>,
    /// Of the coordinates.
    pub masses: &'a [f64],
    /// Of the harmonic partition function that the rate has. The second derivatives of a flat bend
    /// are smaller than their own errors, which cancel only with the same frequencies.
    pub frequencies: Option<&'a [f64]>,
}

/// Inverse kinetic energy matrix in both bonds and the angle, with the atom of the angle last.
fn inverse_masses([first, last, middle]: [f64; 3], [a, b]: [f64; 2], cosine: f64) -> [f64; 9] {
    let sine = (1.0 - cosine * cosine).max(0.0).sqrt();
    let mixed = cosine / middle;
    let [turn_a, turn_b] = [b, a].map(|other| -sine / (middle * other));
    let turn = 1.0 / (first * a * a)
        + 1.0 / (last * b * b)
        + (1.0 / (a * a) + 1.0 / (b * b) - 2.0 * cosine / (a * b)) / middle;
    [
        1.0 / first + 1.0 / middle,
        mixed,
        turn_a,
        mixed,
        1.0 / last + 1.0 / middle,
        turn_b,
        turn_a,
        turn_b,
        turn,
    ]
}

fn valley_ends() -> SiError {
    SiError::value("the bonds have no minimum along the bend")
}

/// Determinant by elimination with the largest pivot.
fn determinant(mut matrix: Vec<f64>, n: usize) -> f64 {
    let mut product = 1.0;
    for k in 0..n {
        let pivot = (k..n)
            .max_by(|&i, &j| (matrix[i * n + k].abs()).total_cmp(&matrix[j * n + k].abs()))
            .unwrap_or(k);
        if pivot != k {
            (0..n).for_each(|j| matrix.swap(k * n + j, pivot * n + j));
            product = -product;
        }
        let own = matrix[k * n + k];
        product *= own;
        if own == 0.0 {
            return 0.0;
        }
        for i in k + 1..n {
            let share = matrix[i * n + k] / own;
            for j in k..n {
                matrix[i * n + j] -= share * matrix[k * n + j];
            }
        }
    }
    product
}

/// The symmetric matrix with the gradient of the gap at its border, which leaves the directions in
/// the crossing.
fn bordered(matrix: &[f64], gap: Option<&[f64]>) -> (Vec<f64>, usize) {
    let Some(gap) = gap else {
        return (matrix.to_vec(), (matrix.len() as f64).sqrt() as usize);
    };
    let n = gap.len();
    let mut all = Vec::with_capacity((n + 1) * (n + 1));
    for i in 0..n {
        all.extend_from_slice(&matrix[i * n..(i + 1) * n]);
        all.push(gap[i]);
    }
    all.extend_from_slice(gap);
    all.push(0.0);
    (all, n + 1)
}

/// Logarithm of the determinant in the free directions, times the square of the gradient of the
/// gap. `None` where one of the directions falls.
fn log_determinant(matrix: &[f64], gap: Option<&[f64]>) -> Option<f64> {
    // Every leading block has to be positive, those with a border negative.
    let n = gap.map_or((matrix.len() as f64).sqrt() as usize, <[f64]>::len);
    let of = |size: usize| {
        let block: Vec<f64> = (0..size * size)
            .map(|k| matrix[(k / size) * n + k % size])
            .collect();
        let (all, m) = bordered(&block, gap.map(|gap| &gap[..size]));
        let sign = if gap.is_some() { -1.0 } else { 1.0 };
        sign * determinant(all, m)
    };
    let first = if gap.is_some() { 2 } else { 1 };
    let stable = (first..=n).all(|size| of(size) > 0.0);
    stable.then(|| ln_certified(of(n)))
}

impl BendIntegral {
    /// Of a structure of three atoms.
    pub fn new(structure: &Vibrating<'_>, look: Look<'_>) -> Result<Self, SiError> {
        let Vibrating {
            x,
            states,
            share,
            bend,
            masses,
            frequencies,
        } = *structure;
        let atom = |k: usize| [x[3 * k], x[3 * k + 1], x[3 * k + 2]];
        let to = |i: usize, j: usize| -> [f64; 3] {
            let (from, to) = (atom(i), atom(j));
            [0, 1, 2].map(|k| to[k] - from[k])
        };
        // The angle is opposite to the longest side.
        let order = [[1, 0, 2], [0, 1, 2], [0, 2, 1]]
            .into_iter()
            .max_by(|a, b| {
                let side = |order: &[usize; 3]| blue_norm2(&to(order[0], order[2]));
                side(a).total_cmp(&side(b))
            })
            .unwrap_or([0, 1, 2]);
        let sides = [to(order[1], order[0]), to(order[1], order[2])];
        let bonds = sides.each_ref().map(|side| blue_norm2(side));
        let [first, second] = [0, 1].map(|k| sides[k].map(|part| part / bonds[k]));
        let cosine = match bend {
            Some(_) => -1.0,
            None => exact_dot_f64(&first, &second).clamp(-1.0, 1.0),
        };
        let sine = (1.0 - cosine * cosine).max(0.0).sqrt();
        // Steps of the bonds and of the angle.
        let mut steps = vec![(order[0], first), (order[2], second)];
        if bend.is_none() {
            let off = [0, 1, 2].map(|k| (first[k] - cosine * second[k]) / sine);
            let turn = [0, 1, 2].map(|k| bonds[0] * (cosine * off[k] - sine * second[k]));
            steps.push((order[0], turn));
        }
        let n = steps.len();
        let along = |gradient: &[f64], (atom, step): &(usize, [f64; 3])| {
            exact_dot_f64(&gradient[3 * atom..3 * atom + 3], step)
        };
        let shares = [share, 1.0 - share];
        let hessian = |i: usize, j: usize| -> f64 {
            let shares = &shares[..states.len()];
            let parts = states.iter().zip(shares).flat_map(|(state, share)| {
                let ((p, u), (q, v)) = (steps[i], steps[j]);
                (0..9).map(move |k| {
                    let (a, b) = (k / 3, k % 3);
                    share * u[a] * v[b] * state.hessian[(3 * p + a) * 9 + 3 * q + b]
                })
            });
            exact_sum_f64(&parts.collect::<Vec<_>>())
        };
        let matrix: Vec<f64> = (0..n * n)
            .map(|k| 0.5 * (hessian(k / n, k % n) + hessian(k % n, k / n)))
            .collect();
        let gap: Option<Vec<f64>> = match states {
            [reactant, product] => {
                let of = |step| along(&reactant.gradient, step) - along(&product.gradient, step);
                Some(steps.iter().map(of).collect())
            }
            _ => None,
        };
        let falls = || SiError::value("the structure falls along one of its vibrations");
        let atoms = [order[0], order[2], order[1]].map(|atom| masses[3 * atom]);
        let kinetic = inverse_masses(atoms, bonds, cosine);
        let of_vibrations = frequencies.map(|frequencies| {
            let logs: Vec<f64> = frequencies.iter().map(|w| 2.0 * ln_certified(*w)).collect();
            exact_sum_f64(&logs)
        });
        let of_all = log_determinant(&matrix, gap.as_deref()).ok_or_else(falls)?;
        // The vibrations of a crossing have no motion along the gradient of the gap.
        let of_gap = gap.as_ref().map_or(0.0, |gap| {
            let parts = (0..n * n).map(|k| gap[k / n] * kinetic[3 * (k / n) + k % n] * gap[k % n]);
            ln_certified(exact_sum_f64(&parts.collect::<Vec<_>>()))
        });
        let (of_all, bend) = match (of_vibrations, bend) {
            (Some(log), Some(_)) => {
                let [aa, ab, _, _, bb, ..] = kinetic;
                // A pair of bends has the square of one.
                let pair = log + of_gap - of_all - ln_certified(aa * bb - ab * ab);
                (of_all, Some(exp_certified(0.5 * pair) / kinetic[8]))
            }
            (Some(log), None) => {
                let of_masses = determinant(kinetic.to_vec(), 3);
                (log + of_gap - ln_certified(of_masses), None)
            }
            (None, bend) => (of_all, bend),
        };
        let of_bonds = 2.0 * ln_certified(bonds[0] * bonds[1]) - 0.5 * of_all;
        let (log_harmonic, curvature) = match bend {
            Some(bend) if bend > 0.0 => (of_bonds - ln_certified(bend), 0.0),
            Some(_) => return Err(falls()),
            None => {
                let block = [matrix[0], matrix[1], matrix[3], matrix[4]];
                let relaxed = log_determinant(&block, gap.as_ref().map(|gap| &gap[..2]))
                    .map_or(matrix[8], |part| exp_certified(of_all - part));
                (
                    of_bonds + ln_certified(sine) + 0.5 * ln_certified(2.0 * PI),
                    relaxed / (sine * sine),
                )
            }
        };
        let mut way = Self {
            order,
            states: states.len(),
            start: 0,
            places: Vec::new(),
            ended: [false; 2],
            curvature,
            log_harmonic,
            is_straight: bend.is_some(),
            bend,
            quantum: bend.map(|bend| (bend * kinetic[8]).sqrt()),
            next_order: NextOrder::default(),
        };
        let guess = Place {
            cosine,
            bonds,
            multiplier: share - 1.0,
            stiffness: [matrix[0], matrix[1], matrix[n + 1]],
            energy: 0.0,
            slope: 0.0,
            log_weight: 0.0,
        };
        let start = way.place(cosine, &guess, look)?;
        way.next_order = way.order_of_bonds(&start, look)?;
        way.places.push(start);
        Ok(way)
    }

    fn at(&self, [a, b, z]: [f64; 3], look: Look<'_>) -> Result<Point, SiError> {
        let sine = (1.0 - z * z).max(0.0).sqrt();
        let [first, _, last] = self.order;
        let mut x = vec![0.0; 9];
        x[3 * first] = a * sine;
        x[3 * first + 2] = a * z;
        x[3 * last + 2] = b;
        let state = |which: usize| -> Result<(f64, [f64; 3]), SiError> {
            let (energy, gradient) = look(which, &x)?;
            let [across, along] = [gradient[3 * first], gradient[3 * first + 2]];
            // On a line the slope in the cosine has no value from one geometry.
            let turn = a * (along - z / sine * across);
            let slope = [
                sine * across + z * along,
                gradient[3 * last + 2],
                if sine > 0.0 { turn } else { 0.0 },
            ];
            if !(energy.is_finite() && slope.iter().all(|part| part.is_finite())) {
                return Err(SiError::runtime("the energy along the bend is not finite"));
            }
            Ok((energy, slope))
        };
        let (energy, slope) = state(0)?;
        let gap = match self.states {
            1 => None,
            _ => {
                let (other, slopes) = state(1)?;
                Some((energy - other, [0, 1, 2].map(|k| slope[k] - slopes[k])))
            }
        };
        Ok(Point { energy, slope, gap })
    }

    /// Step of the bonds to their minimum, or to that in the crossing with its multiplier.
    fn newton(point: &Point, [aa, ab, bb]: [f64; 3]) -> Result<([f64; 2], f64), SiError> {
        let gap = point.gap.as_ref();
        let (matrix, n) = bordered(&[aa, ab, ab, bb], gap.map(|(_, slope)| &slope[..2]));
        let mut force = vec![-point.slope[0], -point.slope[1]];
        force.extend(gap.map(|(gap, _)| -gap));
        let step = linalg::solve(&matrix, n, &force)?;
        Ok(([step[0], step[1]], step.get(2).copied().unwrap_or(0.0)))
    }

    /// Second derivatives in the bonds, from the slopes on both sides.
    fn stiffness(
        &self,
        bonds: [f64; 2],
        cosine: f64,
        multiplier: f64,
        look: Look<'_>,
    ) -> Result<[f64; 3], SiError> {
        let mut rows = [[0.0; 2]; 2];
        for (k, row) in rows.iter_mut().enumerate() {
            let mut sides = [[0.0; 3]; 2];
            for (side, sign) in sides.iter_mut().zip([1.0, -1.0]) {
                let mut moved = [bonds[0], bonds[1], cosine];
                moved[k] += sign * BOND_STEP;
                *side = self.at(moved, look)?.pulled(multiplier);
            }
            *row = [0, 1].map(|j| (sides[0][j] - sides[1][j]) / (2.0 * BOND_STEP));
        }
        Ok([rows[0][0], 0.5 * (rows[0][1] + rows[1][0]), rows[1][1]])
    }

    fn place(&self, cosine: f64, guess: &Place, look: Look<'_>) -> Result<Place, SiError> {
        let mut bonds = guess.bonds;
        let mut stiffness = guess.stiffness;
        let mut multiplier = guess.multiplier;
        let mut found = None;
        for step in 1..=MOST_STEPS {
            let point = self.at([bonds[0], bonds[1], cosine], look)?;
            let (change, pull) = Self::newton(&point, stiffness)?;
            multiplier = pull;
            let farthest = change[0].abs().max(change[1].abs());
            if !(farthest < FARTHEST) {
                return Err(valley_ends());
            }
            if farthest < CLOSE {
                found = Some(point);
                break;
            }
            bonds = [0, 1].map(|k| bonds[k] + change[k]);
            // The second derivatives of the last place can be too far away.
            if step % SAME_STIFFNESS == 0 {
                stiffness = self.stiffness(bonds, cosine, multiplier, look)?;
            }
        }
        let point = found.ok_or_else(valley_ends)?;
        let stiffness = self.stiffness(bonds, cosine, multiplier, look)?;
        let (step, multiplier) = Self::newton(&point, stiffness)?;
        let [aa, ab, bb] = stiffness;
        let matrix = [aa, ab, ab, bb];
        let gap = point.gap.as_ref().map(|(_, slope)| &slope[..2]);
        let log_determinant = log_determinant(&matrix, gap).ok_or_else(valley_ends)?;
        let bent = aa * step[0] * step[0] + 2.0 * ab * step[0] * step[1] + bb * step[1] * step[1];
        let bonds = [0, 1].map(|k| bonds[k] + step[k]);
        let slope = if cosine.abs() < 1.0 {
            point.pulled(multiplier)[2]
        } else {
            let off = cosine - cosine.signum() * OFF_LINE;
            self.at([bonds[0], bonds[1], off], look)?.pulled(multiplier)[2]
        };
        Ok(Place {
            cosine,
            bonds,
            multiplier,
            stiffness,
            energy: point.height(multiplier) - 0.5 * bent,
            slope,
            log_weight: 2.0 * ln_certified(bonds[0] * bonds[1]) - 0.5 * log_determinant,
        })
    }

    /// The next order of the bonds at the structure, from the third and fourth derivatives and the
    /// weight `a^2 b^2`, over `k_B T`.
    fn order_of_bonds(&self, start: &Place, look: Look<'_>) -> Result<NextOrder, SiError> {
        let h = ORDER_STEP;
        let z = start.cosine;
        let [aa, ab, bb] = start.stiffness;
        let sides = [h, -h, 2.0 * h, -2.0 * h];
        let center = self.at([start.bonds[0], start.bonds[1], z], look)?;
        if let Some((_, gap)) = center.gap {
            let size = blue_norm2(&gap[..2]);
            let normal = [gap[0] / size, gap[1] / size];
            let way = [-normal[1], normal[0]];
            // Energy and logarithm of the weight on the crossing beside the structure.
            let beside = |point: &Point, bonds: [f64; 2]| -> (f64, f64) {
                let (gap, slope) = point.gap.unwrap_or_default();
                let steep = slope[0] * normal[0] + slope[1] * normal[1];
                let back = [0, 1].map(|k| -gap / steep * normal[k]);
                let pull = point.pulled(start.multiplier);
                let bent =
                    aa * back[0] * back[0] + 2.0 * ab * back[0] * back[1] + bb * back[1] * back[1];
                let energy = point.height(start.multiplier)
                    + pull[0] * back[0]
                    + pull[1] * back[1]
                    + 0.5 * bent;
                let weight = (bonds[0] + back[0]) * (bonds[1] + back[1]);
                (
                    energy,
                    2.0 * ln_certified(weight) - ln_certified(steep.abs()),
                )
            };
            let mut near = [(0.0, 0.0); 4];
            for (near, side) in near.iter_mut().zip(sides) {
                let bonds = [0, 1].map(|k| start.bonds[k] + side * way[k]);
                *near = beside(&self.at([bonds[0], bonds[1], z], look)?, bonds);
            }
            let own = beside(&center, start.bonds);
            let stiff = aa * way[0] * way[0] + 2.0 * ab * way[0] * way[1] + bb * way[1] * way[1];
            let [one, back, two, far] = near;
            let third = (two.0 - 2.0 * one.0 + 2.0 * back.0 - far.0) / (2.0 * h.powi(3));
            let fourth = (two.0 - 4.0 * one.0 + 6.0 * own.0 - 4.0 * back.0 + far.0) / h.powi(4);
            let tilt = (one.1 - back.1) / (2.0 * h);
            let bow = (one.1 - 2.0 * own.1 + back.1) / (h * h);
            let width = 1.0 / stiff;
            return Ok(NextOrder {
                first: -fourth * width * width / 8.0
                    + 5.0 / 24.0 * third * third * width.powi(3)
                    + 0.5 * width * (tilt * tilt + bow)
                    - 0.5 * tilt * third * width * width,
            });
        }
        // Row `k` has the derivatives of the slope along both bonds in the bond `k`.
        let (mut third, mut fourth) = ([[0.0; 2]; 2], [[0.0; 2]; 2]);
        for k in 0..2 {
            let mut slopes = [[0.0; 3]; 4];
            for (slope, side) in slopes.iter_mut().zip(sides) {
                let mut moved = [start.bonds[0], start.bonds[1], z];
                moved[k] += side;
                *slope = self.at(moved, look)?.slope;
            }
            let [one, back, two, far] = slopes;
            third[k] = [0, 1].map(|j| (one[j] + back[j] - 2.0 * center.slope[j]) / (h * h));
            fourth[k] = [0, 1]
                .map(|j| (two[j] - 2.0 * one[j] + 2.0 * back[j] - far[j]) / (2.0 * h.powi(3)));
        }
        // Sums over a grid in the units of the thermal width, which are exact for a polynomial
        // times a Gaussian.
        let along = aa.sqrt();
        let share = ab / along;
        let across = (bb - share * share).sqrt();
        let [a, b] = start.bonds;
        let (mut sum, mut all) = (Vec::new(), Vec::new());
        for i in -14..=14 {
            for j in -14..=14 {
                let [u, v] = [f64::from(i) / 2.0, f64::from(j) / 2.0];
                let gauss = exp_certified(-0.5 * (u * u + v * v));
                let y = v / across;
                let x = (u - share * y) / along;
                let cubic = (third[0][0] * x.powi(3) + third[1][1] * y.powi(3)) / 6.0
                    + 0.5 * x * y * (third[0][1] * x + third[1][0] * y);
                let quartic = (fourth[0][0] * x.powi(4) + fourth[1][1] * y.powi(4)) / 24.0
                    + x * y * (fourth[0][1] * x * x + fourth[1][0] * y * y) / 6.0;
                let weight = 2.0 * (x / a + y / b) - cubic;
                let bow = (x / a).powi(2) + (y / b).powi(2);
                sum.push(gauss * (0.5 * weight * weight - quartic - bow));
                all.push(gauss);
            }
        }
        Ok(NextOrder {
            first: exact_sum_f64(&sum) / exact_sum_f64(&all),
        })
    }

    /// A place between or behind the known ones, from the bonds of the next two.
    fn add(&mut self, cosine: f64, look: Look<'_>) -> Result<(), SiError> {
        let place = |k: usize| self.places[k];
        let behind = self.places.partition_point(|place| place.cosine < cosine);
        let last = self.places.len() - 1;
        let (near, other) = match behind {
            0 => (0, 1.min(last)),
            k if k > last => (last, last.saturating_sub(1)),
            k if cosine - place(k - 1).cosine < place(k).cosine - cosine => (k - 1, k),
            k => (k, k - 1),
        };
        let mut guess = place(near);
        if near != other {
            let other = place(other);
            let share = (cosine - guess.cosine) / (other.cosine - guess.cosine);
            guess.bonds =
                [0, 1].map(|k| guess.bonds[k] + share * (other.bonds[k] - guess.bonds[k]));
        }
        let found = self.place(cosine, &guess, look)?;
        self.places.insert(behind, found);
        self.start += usize::from(behind <= self.start);
        if self.places.len() > MOST_PLACES {
            return Err(SiError::value("the way along the bend has too many places"));
        }
        Ok(())
    }

    /// The next place on the way out, at `next` or closer to the `last` one.
    fn closer(&mut self, last: f64, next: f64, look: Look<'_>) -> Result<(), SiError> {
        let mut found = self.add(next, look);
        for part in [0.5, 0.25] {
            if found.is_ok() {
                break;
            }
            found = self.add(last + part * (next - last), look);
        }
        found
    }

    /// The way until the energy is high enough on both sides, with places that are close enough
    /// for this temperature.
    fn reach(&mut self, beta: f64, look: Look<'_>) -> Result<(), SiError> {
        let zero = self.places[self.start].energy;
        for (end, side) in [-1.0, 1.0].into_iter().enumerate() {
            loop {
                let mut outer = self.places.iter().copied();
                let (last, before) = if side < 0.0 {
                    let last = outer.next();
                    (last, outer.next())
                } else {
                    let last = outer.next_back();
                    (last, outer.next_back())
                };
                let last = last.ok_or_else(valley_ends)?;
                let left = 1.0 - side * last.cosine;
                let height = beta * (last.energy - zero);
                if left <= 0.0 || height > HIGHEST {
                    break;
                }
                if self.ended[end] {
                    if height < LOWEST_END {
                        return Err(valley_ends());
                    }
                    break;
                }
                let known = self.places[self.start].cosine != last.cosine;
                let bow = before.filter(|_| known).map_or(self.curvature, |before| {
                    (last.slope - before.slope) / (last.cosine - before.cosine)
                });
                let (steep, rise) = (side * last.slope, RISE / beta);
                let root = (steep * steep + 2.0 * bow.max(0.0) * rise).sqrt();
                let step = 2.0 * rise / (steep + root);
                let step = if step > 0.0 {
                    step.min(LARGEST_STEP)
                } else {
                    LARGEST_STEP
                };
                let next = if left < 1.3 * step {
                    side
                } else {
                    last.cosine + side * step
                };
                if let Err(error) = self.closer(last.cosine, next, look) {
                    self.ended[end] = true;
                    if beta * (last.energy - zero) < LOWEST_END {
                        return Err(error);
                    }
                }
            }
        }
        loop {
            let wide = self.places.windows(2).find(|pair| {
                let [low, high] = [0, 1].map(|k| beta * (pair[k].energy - zero));
                low.min(high) < HIGHEST && (high - low).abs() > LARGEST_RISE
            });
            // A part of the way that is far above this temperature has no need of it.
            let Some([low, high]) = wide else {
                return Ok(());
            };
            let middle = 0.5 * (low.cosine + high.cosine);
            self.add(middle, look)?;
        }
    }

    /// Logarithm of the integral over the places, or over every second one.
    fn log_integral(&self, beta: f64, every: usize) -> Result<f64, SiError> {
        let zero = self.places[self.start].energy;
        let last = self.places.len() - 1;
        let places: Vec<&Place> = (self.places.iter().enumerate())
            .filter(|(k, _)| k.abs_diff(self.start) % every == 0 || *k == 0 || *k == last)
            .map(|(_, place)| place)
            .collect();
        let steps: Vec<(f64, f64)> = (places.windows(2))
            .map(|pair| {
                let step = pair[1].cosine - pair[0].cosine;
                (step, (pair[1].log_weight - pair[0].log_weight) / step)
            })
            .collect();
        // Slope of the weight from the parabola through three places.
        let of_weight = |k: usize| match (k.checked_sub(1).map(|k| steps[k]), steps.get(k)) {
            (Some((h, s)), Some((next, t))) => (s * next + t * h) / (h + next),
            (Some((_, s)), None) => s,
            (None, Some((_, t))) => *t,
            (None, None) => 0.0,
        };
        let rule = gauss_legendre_rule(POINTS)?;
        let mut parts = Vec::new();
        for (k, pair) in places.windows(2).enumerate() {
            let [low, high] = [pair[0], pair[1]];
            let step = high.cosine - low.cosine;
            let cubic = |t: f64, [y0, y1]: [f64; 2], [s0, s1]: [f64; 2]| {
                let (r, u) = (1.0 - t, t);
                r * r * (1.0 + 2.0 * u) * y0
                    + u * u * (1.0 + 2.0 * r) * y1
                    + step * u * r * (r * s0 - u * s1)
            };
            for (node, weight) in rule.nodes.iter().zip(&rule.weights) {
                let t = 0.5 * (1.0 + node);
                let energy = cubic(t, [low.energy, high.energy], [low.slope, high.slope]);
                let log = cubic(
                    t,
                    [low.log_weight, high.log_weight],
                    [of_weight(k), of_weight(k + 1)],
                );
                parts.push(0.5 * step * weight * exp_certified(log - beta * (energy - zero)));
            }
        }
        let sum = exact_sum_f64(&parts);
        if !(sum > 0.0 && sum.is_finite()) {
            return Err(SiError::runtime("the integral over the bend is not finite"));
        }
        Ok(ln_certified(sum))
    }

    fn ln_factor(&self, beta: f64, every: usize) -> Result<f64, SiError> {
        let power = if self.is_straight { 1.0 } else { 0.5 };
        Ok(self.log_integral(beta, every)? - self.log_harmonic + power * ln_certified(beta))
    }

    /// What can be behind the ends of the way over the integral, with the energy of the ends.
    fn behind_the_ends(&self, beta: f64) -> Result<f64, SiError> {
        let zero = self.places[self.start].energy;
        let log = self.log_integral(beta, 1)?;
        let behind = |place: &Place| {
            let weight = place.log_weight - beta * (place.energy - zero) - log;
            (1.0 - place.cosine.abs()) * exp_certified(weight)
        };
        let ends = self.places.first().into_iter().chain(self.places.last());
        Ok(exact_sum_f64(&ends.map(behind).collect::<Vec<_>>()))
    }

    /// The atoms with that of the angle in the middle, and the smallest and the largest angle in
    /// radians that the integral has.
    pub fn angles(&self) -> ([usize; 3], [f64; 2]) {
        let [first, middle, last] = self.order;
        let angle = |place: Option<&Place>| place.map_or(PI, |place| place.cosine.acos());
        let range = [angle(self.places.last()), angle(self.places.first())];
        ([first, middle, last], range)
    }

    /// Energy of the line above the structure where the way reaches it.
    fn barrier(&self) -> f64 {
        let first = &self.places[0];
        if first.cosine > -1.0 {
            return f64::NAN;
        }
        first.energy - self.places[self.start].energy
    }

    /// Change of the logarithm of the factor of a straight crossing on a path, and what it leaves
    /// open. The second derivatives of a flat bend along the path are not those in the lowest
    /// crossing: they have the times on both states and errors of their own, and both can be more
    /// than the bend has. A bend that is stiffer by the same amount everywhere hides this.
    /// `stiffer` has the change of the logarithm of the rate with such a bend.
    pub fn along_path(
        &self,
        beta: f64,
        stiffer: &mut dyn FnMut(&dyn Fn(&[f64]) -> Vec<f64>) -> Result<f64, SiError>,
    ) -> Result<[f64; 2], SiError> {
        let own = match self.bend {
            Some(bend) if beta * bend < 2.0 * STIFF => beta * bend,
            _ => return Ok([0.0; 2]),
        };
        let mut to = |stiffness: f64| -> Result<f64, SiError> {
            let more = (stiffness - own).max(0.0);
            if more == 0.0 {
                return Ok(0.0);
            }
            let bend = |x: &[f64]| self.bend_at(x, more / beta);
            Ok(stiffer(&bend)? + ln_certified(1.0 + more / own))
        };
        let change = to(STIFF)?;
        Ok([change, (to(2.0 * STIFF)? - change).abs()])
    }

    /// Second derivatives of the energy `force * (1 + z)` at a straight geometry.
    fn bend_at(&self, x: &[f64], force: f64) -> Vec<f64> {
        let [first, middle, last] = self.order;
        let to = |atom: usize| [0, 1, 2].map(|k| x[3 * atom + k] - x[3 * middle + k]);
        let [a, b] = [first, last].map(|atom| blue_norm2(&to(atom)));
        let axis = to(last).map(|part| part / b);
        let mut angle = [0.0; 3];
        angle[first] = 1.0 / a;
        angle[last] = 1.0 / b;
        angle[middle] = -1.0 / a - 1.0 / b;
        let part = |k: usize| {
            let ((p, i), (q, j)) = ((k / 27, k / 9 % 3), (k % 9 / 3, k % 3));
            let off = f64::from(u8::from(i == j)) - axis[i] * axis[j];
            force * angle[p] * angle[q] * off
        };
        (0..81).map(part).collect()
    }

    /// The factor over the harmonic bend and the turn at `beta`. `quantum` is that of the harmonic
    /// bend of a bent structure, and what a bend with the width of its quantum changes goes into the error.
    pub fn factor(
        &mut self,
        beta: f64,
        quantum: Option<f64>,
        look: Look<'_>,
    ) -> Result<AlmostStraight, SiError> {
        self.reach(beta, look)?;
        let ln_factor = self.ln_factor(beta, 1)?;
        let steps = LEFT * (self.ln_factor(beta, 2)? - ln_factor).abs();
        let behind = self.behind_the_ends(beta)?;
        let bonds = HARMONIC_BONDS * self.next_order.at(beta);
        let width = match self.quantum.or(quantum) {
            Some(quantum) => {
                let hotter = 2.0 / quantum * (0.5 * beta * quantum).tanh();
                self.ln_factor(hotter, 1)? - ln_factor
            }
            None => 0.0,
        };
        Ok(AlmostStraight {
            barrier_cm1: self.barrier() / INVERSE_CM,
            ln_factor,
            ln_error: blue_norm2(&[SMALLEST_ERROR + steps + behind, bonds, width]),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Slopes and curvatures of the two bonds and the cosine around a place, and a product of the
    /// first bond with the cosine.
    #[derive(Clone, Copy)]
    struct Surface {
        energy: f64,
        at: [f64; 3],
        slope: [f64; 3],
        curvature: [f64; 3],
        mixed: f64,
    }

    impl Surface {
        fn look(&self, q: [f64; 3]) -> (f64, [f64; 3]) {
            let d = [0, 1, 2].map(|k| q[k] - self.at[k]);
            let part = |k: usize| d[k] * (self.slope[k] + 0.5 * self.curvature[k] * d[k]);
            let energy = self.energy + part(0) + part(1) + part(2) + self.mixed * d[0] * d[2];
            let mut slope = [0, 1, 2].map(|k| self.slope[k] + self.curvature[k] * d[k]);
            slope[0] += self.mixed * d[2];
            slope[2] += self.mixed * d[0];
            (energy, slope)
        }

        /// In space, with the atom of the angle in the middle of the list.
        fn at(&self, x: &[f64]) -> (f64, Vec<f64>) {
            let side = |i: usize| [0, 1, 2].map(|k| x[3 * i + k] - x[3 + k]);
            let sides = [side(0), side(2)];
            let [a, b] = sides.each_ref().map(|side| blue_norm2(side));
            let z = exact_dot_f64(&sides[0], &sides[1]) / (a * b);
            let (energy, [of_a, of_b, of_z]) = self.look([a, b, z]);
            let mut gradient = vec![0.0; 9];
            for k in 0..3 {
                let [u, v] = [sides[0][k] / a, sides[1][k] / b];
                gradient[k] = of_a * u + of_z * (v - z * u) / a;
                gradient[6 + k] = of_b * v + of_z * (u - z * v) / b;
                gradient[3 + k] = -gradient[k] - gradient[6 + k];
            }
            (energy, gradient)
        }

        fn state(&self, x: &[f64]) -> State {
            let (energy, gradient) = self.at(x);
            let h = 1e-4;
            let mut hessian = Vec::new();
            for i in 0..9 {
                let side = |sign: f64| {
                    let mut moved = x.to_vec();
                    moved[i] += sign * h;
                    self.at(&moved).1
                };
                let (up, down) = (side(1.0), side(-1.0));
                hessian.extend((0..9).map(|j| (up[j] - down[j]) / (2.0 * h)));
            }
            State {
                energy,
                gradient,
                hessian,
            }
        }
    }

    const MASSES: [f64; 3] = [2.0e3, 2.2e4, 2.9e4];
    const BETA: f64 = 300.0;

    fn place([a, b, z]: [f64; 3]) -> Vec<f64> {
        let across = a * (1.0 - z * z).max(0.0).sqrt();
        vec![across, 0.0, a * z, 0.0, 0.0, 0.0, 0.0, 0.0, b]
    }

    fn factor(surfaces: &[Surface], q: [f64; 3], share: f64, bend: Option<f64>) -> AlmostStraight {
        let x = place(q);
        let states: Vec<State> = surfaces.iter().map(|surface| surface.state(&x)).collect();
        let masses: Vec<f64> = (0..9).map(|k| MASSES[k / 3]).collect();
        let look = |which: usize, x: &[f64]| Ok(surfaces[which].at(x));
        let structure = Vibrating {
            x: &x,
            states: &states,
            share,
            bend,
            masses: &masses,
            frequencies: None,
        };
        let mut way = BendIntegral::new(&structure, &look).unwrap();
        way.factor(BETA, None, &look).unwrap()
    }

    /// The sum over both bonds and the cosine.
    fn partition(surface: &Surface) -> f64 {
        let (bonds, cosines) = (64, 500);
        let mut parts = Vec::new();
        for k in 0..cosines {
            let z = -1.0 + 2.0 * (f64::from(k) + 0.5) / f64::from(cosines);
            for i in 0..bonds * bonds {
                let bond = |n: i32| 1.2 + 2.0 * (f64::from(n) + 0.5) / f64::from(bonds);
                let [a, b] = [bond(i / bonds), bond(i % bonds)];
                let weight = 2.0 / f64::from(cosines) * (2.0 / f64::from(bonds)).powi(2);
                parts.push(weight * (a * b).powi(2) * (-BETA * surface.look([a, b, z]).0).exp());
            }
        }
        exact_sum_f64(&parts)
    }

    /// Without a coupling of the bend to stiff bonds the integral of a straight molecule is
    /// `(1 - exp(-2 beta k)) / (beta k)`, also where the harmonic bend is wider than the sphere.
    #[test]
    fn a_straight_molecule_has_the_integral_over_the_sphere() {
        for stiffness in [1e-4, 0.3, 2.0, 5.0, 40.0] {
            let bend = stiffness / BETA;
            let surface = Surface {
                energy: 0.0,
                at: [2.1, 2.3, -1.0],
                slope: [0.0, 0.0, bend],
                curvature: [40.0, 50.0, 0.0],
                mixed: 0.0,
            };
            let found = factor(&[surface], surface.at, 1.0, Some(bend));
            let exact = (1.0 - (-2.0 * stiffness).exp()).ln();
            assert!(
                (found.ln_factor - exact).abs() < 2e-3,
                "{stiffness}: {found:?} {exact}"
            );
            assert!(found.ln_error >= SMALLEST_ERROR);
        }
    }

    /// A reactant with bonds that change along the bend, straight and bent, against the sum.
    #[test]
    fn the_error_holds_what_the_harmonic_bonds_leave_out() {
        for (cosine, slope, curvature) in [(-1.0, 0.002, 0.03), (-0.97, 0.0, 0.05)] {
            let surface = Surface {
                energy: 0.0,
                at: [2.1, 2.3, cosine],
                slope: [0.0, 0.0, slope],
                curvature: [0.45, 0.5, curvature],
                mixed: 0.03,
            };
            let straight = cosine == -1.0;
            let bend = straight.then_some(slope);
            let found = factor(&[surface], surface.at, 1.0, bend);
            // The harmonic integrals are over the angle on a plane or over the cosine on a line.
            let weight = (surface.at[0] * surface.at[1]).powi(2);
            let bonds = 2.0 * PI / BETA / (0.45_f64 * 0.5).sqrt();
            let harmonic = if straight {
                weight * bonds / (BETA * slope)
            } else {
                let relaxed = curvature - 0.03 * 0.03 / 0.45;
                weight * bonds * (2.0 * PI / (BETA * relaxed)).sqrt()
            };
            let exact = (partition(&surface) / harmonic).ln();
            let off = (found.ln_factor - exact).abs();
            assert!(
                off < found.ln_error && found.ln_error < 0.05,
                "{cosine}: {off} {found:?} {exact}"
            );
        }
    }

    /// The crossing of two states whose gap has no bond in its second derivatives. Its first bond
    /// follows from the other two numbers, and the rest is a sum.
    #[test]
    fn a_crossing_has_the_integral_over_its_own_bonds() {
        let share = 0.4;
        for (cosine, bend) in [(-1.0, 0.004), (-0.95, 0.0)] {
            let at = [2.2, 2.3, cosine];
            let reactant = Surface {
                energy: 0.01,
                at,
                slope: [0.05, 0.02, bend],
                curvature: [0.45, 0.5, 0.04],
                mixed: 0.0,
            };
            // The multiplier takes the slopes of both states to zero in the crossing.
            let pull = share / (1.0 - share);
            let product = Surface {
                slope: [-0.05 * pull, -0.02 * pull, bend],
                ..reactant
            };
            let straight = cosine == -1.0;
            let found = factor(&[reactant, product], at, share, straight.then_some(bend));
            // The gap falls in both bonds, so the crossing is a straight line between them.
            let [along, other] = [0.05, 0.02].map(|slope| slope * (1.0 + pull));
            let stiff = 0.45 * (other / along).powi(2) + 0.5;
            let (n, wide) = (2000, 1.0);
            let mut parts = Vec::new();
            for k in 0..n {
                let d = wide * (2.0 * (f64::from(k) + 0.5) / f64::from(n) - 1.0);
                let weight = ((at[0] - other / along * d) * (at[1] + d)).powi(2);
                parts.push(weight * (-0.5 * BETA * stiff * d * d).exp());
            }
            let of_bonds = exact_sum_f64(&parts) * 2.0 * wide
                / f64::from(n)
                / ((at[0] * at[1]).powi(2) * (2.0 * PI / (BETA * stiff)).sqrt());
            let mut of_bend = Vec::new();
            for k in 0..n {
                let z = -1.0 + 2.0 * (f64::from(k) + 0.5) / f64::from(n);
                let d = z - cosine;
                of_bend.push((-BETA * d * (bend + 0.02 * d)).exp() * 2.0 / f64::from(n));
            }
            let harmonic = if straight {
                1.0 / (BETA * bend)
            } else {
                (2.0 * PI / (BETA * 0.04)).sqrt()
            };
            let exact = (of_bonds * exact_sum_f64(&of_bend) / harmonic).ln();
            let off = (found.ln_factor - exact).abs();
            assert!(
                off < found.ln_error && found.ln_error < 0.05,
                "{cosine}: {off} {found:?} {exact}"
            );
        }
    }

    /// The masses are not in the integral, and the frequencies have only the force constants for it.
    #[test]
    fn frequencies_and_second_derivatives_give_one_factor() {
        for cosine in [-1.0, -0.8] {
            let bend = 0.01;
            let slope = if cosine == -1.0 { bend } else { 0.0 };
            let surface = Surface {
                energy: 0.0,
                at: [2.1, 2.3, cosine],
                slope: [0.0, 0.0, slope],
                curvature: [0.45, 0.5, 0.05],
                mixed: 0.0,
            };
            let x = place(surface.at);
            let state = surface.state(&x);
            let masses: Vec<f64> = (0..9).map(|k| MASSES[k / 3]).collect();
            let weighted: Vec<f64> = (0..81)
                .map(|k| state.hessian[k] / (masses[k / 9] * masses[k % 9]).sqrt())
                .collect();
            let (squares, _) = linalg::eigh(&weighted, 9).unwrap();
            let rigid = if cosine == -1.0 { 5 } else { 6 };
            let mut squares: Vec<f64> = squares.to_vec();
            squares.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
            let frequencies: Vec<f64> = squares[rigid..].iter().map(|w| w.sqrt()).collect();
            let look = |_: usize, x: &[f64]| Ok(surface.at(x));
            let [with, without] = [Some(&frequencies[..]), None].map(|frequencies| {
                let structure = Vibrating {
                    x: &x,
                    states: std::slice::from_ref(&state),
                    share: 1.0,
                    bend: (cosine == -1.0).then_some(bend),
                    masses: &masses,
                    frequencies,
                };
                let mut way = BendIntegral::new(&structure, &look).unwrap();
                way.factor(BETA, None, &look).unwrap().ln_factor
            });
            assert!((with - without).abs() < 1e-5, "{cosine}: {with} {without}");
        }
    }

    /// A colder temperature takes the places of the hotter one and adds its own.
    #[test]
    fn the_order_of_the_temperatures_changes_nothing() {
        let surface = Surface {
            energy: 0.0,
            at: [2.1, 2.3, -1.0],
            slope: [0.0, 0.0, 0.004],
            curvature: [0.45, 0.5, 0.03],
            mixed: 0.0,
        };
        let x = place(surface.at);
        let states = [surface.state(&x)];
        let calls = std::cell::Cell::new(0);
        let look = |_: usize, x: &[f64]| {
            calls.set(calls.get() + 1);
            Ok(surface.at(x))
        };
        let structure = Vibrating {
            x: &x,
            states: &states,
            share: 1.0,
            bend: Some(0.004),
            masses: &[1.0; 9],
            frequencies: None,
        };
        let of = |order: &[f64]| -> f64 {
            let mut way = BendIntegral::new(&structure, &look).unwrap();
            let last = order.iter().map(|beta| way.factor(*beta, None, &look));
            last.last().unwrap().unwrap().ln_factor
        };
        let alone = of(&[1000.0]);
        assert!((of(&[150.0, 1000.0]) - alone).abs() < 1e-3);
        let mut way = BendIntegral::new(&structure, &look).unwrap();
        way.factor(1000.0, None, &look).unwrap();
        let before = calls.get();
        way.factor(1000.0, None, &look).unwrap();
        assert_eq!(calls.get(), before);
    }

    /// The stiffer bend is that of an energy, and a path whose harmonic bend is off by a part of
    /// its own gets that part back.
    #[test]
    fn a_path_has_its_own_flat_bend() {
        let bend = 0.01 / BETA;
        let surface = Surface {
            energy: 0.0,
            at: [2.1, 2.3, -1.0],
            slope: [0.0, 0.0, bend],
            curvature: [0.0; 3],
            mixed: 0.0,
        };
        let x = place(surface.at);
        let states = [surface.state(&x)];
        let look = |_: usize, x: &[f64]| {
            let bonds = Surface {
                curvature: [0.45, 0.5, 0.03],
                ..surface
            };
            Ok(bonds.at(x))
        };
        let with_bonds = Surface {
            curvature: [0.45, 0.5, 0.03],
            ..surface
        };
        let structure = Vibrating {
            x: &x,
            states: &[with_bonds.state(&x)],
            share: 1.0,
            bend: Some(bend),
            masses: &[1.0; 9],
            frequencies: None,
        };
        let way = BendIntegral::new(&structure, &look).unwrap();
        for (own, expected) in way.bend_at(&x, bend).iter().zip(&states[0].hessian) {
            assert!((own - expected).abs() < 1e-7 * bend, "{own} {expected}");
        }
        // The path has 0.013 where the crossing has 0.010.
        let trace = way.bend_at(&x, 1.0 / BETA).iter().step_by(10).sum::<f64>();
        let mut stiffer = |bend: &dyn Fn(&[f64]) -> Vec<f64>| {
            let more = bend(&x).iter().step_by(10).sum::<f64>() / trace;
            Ok(-((0.013 + more) / 0.013).ln())
        };
        let [change, open] = way.along_path(BETA, &mut stiffer).unwrap();
        assert!((change - 1.3_f64.ln()).abs() < 5e-3, "{change}");
        assert!(open < 5e-3, "{open}");
    }

    /// A bond that breaks along the way gives no integral.
    #[test]
    fn a_valley_that_ends_has_no_integral() {
        let surface = Surface {
            energy: 0.0,
            at: [2.1, 2.3, -1.0],
            slope: [0.0, 0.0, 1e-4],
            curvature: [0.02, 0.5, 0.0],
            mixed: -0.05,
        };
        let x = place(surface.at);
        let states = [surface.state(&x)];
        // The first bond pulls with at most 0.005, and a tenth of the cosine takes as much.
        let look = |_: usize, x: &[f64]| {
            let (energy, mut gradient) = surface.at(x);
            let side = [0, 1, 2].map(|k| x[k] - x[3 + k]);
            let bond = blue_norm2(&side);
            let longer = bond - surface.at[0];
            for k in 0..3 {
                let softer = -0.02 * longer * longer * side[k] / bond;
                gradient[k] += softer;
                gradient[3 + k] -= softer;
            }
            Ok((energy - 0.02 / 3.0 * longer.powi(3), gradient))
        };
        let structure = Vibrating {
            x: &x,
            states: &states,
            share: 1.0,
            bend: Some(1e-4),
            masses: &[1.0; 9],
            frequencies: None,
        };
        let way = BendIntegral::new(&structure, &look);
        let found = way.and_then(|mut way| way.factor(BETA, None, &look));
        assert!(found.is_err(), "{found:?}");
    }
}
