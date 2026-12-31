//! Golden-rule rate of three atoms from the quantum states of both surfaces.
//!
//! The coordinates are those of Jacobi: the distance `r` of two atoms, the distance `R` of the
//! third one from their centre of mass, and the angle between both. The states of the two
//! stretches at fixed angles are the basis of the bend and of the rotation. The rate is the sum
//! over all pairs of states at the same energy, with the coupling at every geometry, so a
//! coupling that changes its sign and a molecule that bends far have nothing left out.
//!
//! The projections `K` of the angular momentum on `R` are coupled where the levels of all of them
//! fit into one matrix. In a larger molecule or at a higher temperature `K` is kept, and a factor
//! at each geometry puts the classical average of the coupling in. The partition function of the
//! reactant is that of its own levels where all its minima are the given one and its images by
//! swaps of equal atoms. Any other reactant has the harmonic one, as for the instanton, and the
//! error has the difference.

use ndarray::{s, Array2, Axis};
use rayon::prelude::*;
use rgsafemath_core::{exact_sum_f64, exp_certified, ln_certified, log_sum_exp_certified};
use serde::Serialize;

use super::molecule::DOUBTFUL_FACTOR;
use super::near_line::AlmostStraight;
use crate::dft::AU_TIME_S;
use crate::linalg;
use crate::quad::gauss_legendre_rule;
use crate::units::EV_TO_HARTREE;
use crate::SiError;

/// Standard deviations of the Gaussian that stands for the equal energy of two states. The
/// logarithm of the flux is taken to the width zero along the square of the width, from three of
/// them that follow each other. In a box that ends soon behind the hop the levels of a light atom
/// are further apart than the narrow ones.
const WINDOWS: [f64; 7] = [
    0.015 * EV_TO_HARTREE,
    0.025 * EV_TO_HARTREE,
    0.035 * EV_TO_HARTREE,
    0.05 * EV_TO_HARTREE,
    0.07 * EV_TO_HARTREE,
    0.105 * EV_TO_HARTREE,
    0.14 * EV_TO_HARTREE,
];
/// Threes of [`WINDOWS`] that follow each other.
const LIMITS: usize = WINDOWS.len() - 2;
/// Pairs of states further apart than this many widths add nothing.
const WINDOW_REACH: f64 = 7.0;
/// Share of [`Resolution::wall`] up to which the states of one stretch are kept.
const CONTRACTION: f64 = 0.7;
/// Largest number of stretch states, of both surfaces together, in one calculation.
const LARGEST_BASIS: usize = 5500;
/// Classical count of stretch states over [`LARGEST_BASIS`] above which they are not calculated.
const HOPELESS: f64 = 1.5;
/// The states of the basis miss some energy levels this close to the cutoff.
const DEPLETED: f64 = 0.2 * EV_TO_HARTREE;
/// Part of the classical estimate of the rate above the highest complete level that is its error.
const TAIL_ERROR: f64 = 0.25;
/// Largest number of geometries in one calculation.
const LARGEST_GRID: usize = 3_000_000;
/// Atoms closer than this, in bohr, need no call of the surface.
const CLOSEST: f64 = 0.35;
/// Projections of the angular momentum that are calculated. The others lie between them.
const PROJECTIONS: [usize; 15] = [0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 26, 34, 44, 57, 74];
/// Total angular momenta that are calculated with the coupling of the projections.
const MOMENTA: [usize; 18] = [
    0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 26, 34, 44, 57, 74, 96, 125, 160,
];
/// Largest number of stretch states with the coupling of the projections, and of levels of one
/// surface in all projections together.
const COUPLED_BASIS: usize = 2200;
const COUPLED_LEVELS: usize = 2400;
/// The same for the comparison of the factor with that coupling in a larger molecule.
const COMPARED_BASIS: usize = 1300;
/// Least [`Top::above`] of a sum with the coupling of the projections.
const LEAST_COUPLED: f64 = 4.0;
/// Share of the last projections below which there are enough of them. Any smaller part of the
/// flux counts as nothing.
const LAST_SHARE: f64 = 2e-3;
/// Largest `ln` error of a rate that is not approximate.
const SURE: f64 = 0.3;
/// Error of every rate, for what no change of the calculation shows.
const LEAST_ERROR: f64 = 0.05;
/// [`Limit::spread`] up to which a rate needs no longer grid.
const STEADY: f64 = 0.1;
/// Lengths in bohr that the grid gets beyond [`Resolution::margin`] where the rate still moves.
const LONGER: [f64; 2] = [2.0, 4.0];
/// Largest number of stretch states on a longer grid. The time goes with its third power, and
/// more would not leave room for the coupling of the projections.
const LONGER_BASIS: usize = 1500;
/// Share of the momenta behind the last one below which a partition function has enough of them.
const LAST_MOMENTUM: f64 = 1e-4;
/// Least share of a partition function that its levels have.
const LEAST_KNOWN: f64 = 0.5;

/// What one calculation resolves.
struct Resolution {
    /// Steps of the grid in units of half the shortest wave.
    steps: [f64; 2],
    /// Nodes of the angle for each unit of the largest angular momentum of the bend.
    nodes: f64,
    /// Energy above the lowest level at the crossing in `k_B T`.
    above: f64,
    /// Least value of `above` that the largest basis may leave.
    least: f64,
    /// Way in bohr beyond the last geometry where the molecule hops.
    margin: f64,
    /// Energy of the basis above the highest level, where the largest basis for coupled
    /// projections has room for it. The small matrix elements of a hop through a barrier need
    /// states of the stretches that the energies of the levels do not need.
    spare: f64,
    /// Energy above the highest state of the basis where the grid ends. The small matrix elements
    /// of a hop through a barrier need more of it than the energies do.
    wall: f64,
}

const FINE: Resolution = Resolution {
    steps: [0.85, 0.5],
    nodes: 1.5,
    above: 7.0,
    least: 3.0,
    margin: 3.2,
    spare: 0.3 * EV_TO_HARTREE,
    wall: 3.0 * EV_TO_HARTREE,
};
const COARSE: Resolution = Resolution {
    steps: [1.0, 0.62],
    nodes: 1.25,
    above: 5.5,
    least: 0.0,
    margin: 2.5,
    spare: 0.0,
    wall: 2.4 * EV_TO_HARTREE,
};

/// Both states and their coupling at each of the geometries, in Cartesian coordinates.
pub(super) type States<'a> = dyn Fn(&[[f64; 9]]) -> Result<Vec<[f64; 3]>, SiError> + 'a;

/// A molecule of three atoms, in atomic units.
pub(super) struct ThreeAtoms<'a> {
    pub elements: &'a [String],
    pub masses: [f64; 3],
    pub minimum: &'a [f64],
    pub crossing: &'a [f64],
    /// Of the reactant.
    pub frequencies: &'a [f64],
    /// Energy of the minimum on the scale of `states`.
    pub zero: f64,
    pub states: &'a States<'a>,
}

/// Parts of the error of `ln k`. Their sum is the error of the row. Without a sharp rate they are
/// those of the limit of narrow windows, and the row has no error.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct StateSumError {
    /// Change of the limit of narrow windows without the widest one, and with the next widths. For
    /// a bound product at least the distance from what has passed in the part of
    /// [`PassRecord::part_fs`].
    pub windows: f64,
    /// Change on a coarser grid that ends earlier, with fewer angles and a lower cutoff.
    pub grid: f64,
    /// Change with the last longer grid.
    pub length: f64,
    /// For a partition function of the reactant from its levels the change on the coarser grid
    /// and a part of what is above the levels, else the distance from that partition function.
    pub partition: f64,
    /// Part of the classical estimate for the states above the highest complete level.
    pub cutoff: f64,
    /// Interpolation between the angular momenta and between their projections.
    pub rotation: f64,
    /// The coupling of the projections: nothing where the states have it. Else the largest of the
    /// change by its classical average and of the difference between both in a small basis.
    pub projections: f64,
    /// The same for every rate.
    pub least: f64,
}

impl StateSumError {
    fn total(&self) -> f64 {
        let Self {
            windows,
            grid,
            length,
            partition,
            cutoff,
            rotation,
            projections,
            least,
        } = *self;
        exact_sum_f64(&[
            windows,
            grid,
            length,
            partition,
            cutoff,
            rotation,
            projections,
            least,
        ])
    }
}

/// The sum over the states of both surfaces at one temperature.
#[derive(Clone, Debug, Serialize)]
pub struct StateSum {
    pub ln_rate: f64,
    /// `None` where no sharp rate is defined. The rate is then the size of the first pass.
    pub ln_rate_error: Option<f64>,
    pub error: StateSumError,
    /// For a bound product.
    pub first_pass: Option<PassRecord>,
    /// Stretch states of the reactant and of the product in the basis.
    pub basis: [usize; 2],
    /// Highest state of the basis, from the minimum of the reactant.
    pub cutoff_ev: f64,
    /// Whether the states have the coupling of the projections of the angular momentum. A rate
    /// without it has its classical average.
    pub coupled_projections: bool,
    /// Largest projection of the angular momentum in the sum.
    pub largest_projection: usize,
    pub geometries: usize,
    /// Widths of the Gaussians behind the rate, in meV.
    pub widths_mev: [f64; 3],
    /// Length in bohr that the grid has got because the rate still moved.
    pub longer_bohr: f64,
    /// Whether the partition function of the reactant is that of its levels and not the harmonic
    /// one.
    pub reactant_levels: bool,
    /// What the rate has in place of the harmonic bend and the turn of a reactant that is almost
    /// straight. The levels of the reactant have both.
    pub reactant: Option<AlmostStraight>,
    /// Lowest energy of the reactant on the grid, and where it is.
    #[serde(skip)]
    pub(super) lowest: (f64, [f64; 9]),
}

/// What has passed into a bound product until the flux changes its sign for the first time.
#[derive(Clone, Debug, Serialize)]
pub struct PassRecord {
    pub time_fs: f64,
    /// `ln` of the size of the first pass, as a rate.
    pub ln_rate: f64,
    /// Start and end of the part after it in which what has passed changes least.
    pub part_fs: [f64; 2],
    /// The least and the most that has passed in this part, over the first pass.
    pub passed: [f64; 2],
    /// Whether a sharp rate is defined.
    pub settles: bool,
    /// In words, whether the rate of the row is the first pass or what stays after it.
    pub rate_is: String,
}

impl PassRecord {
    /// `limit` is `ln` of the rate from narrow windows.
    fn new(pass: &FirstPass, rate: impl Fn(f64) -> f64, limit: f64) -> Self {
        let ln_rate = rate(pass.log);
        let [from, to] = pass.part_fs;
        let rate_is = if pass.settles() {
            format!(
                "what has passed and stays about the same from {from:.0} to {to:.0} fs. The first \
                 pass of {:.0} fs is {:+.2} from it in ln k",
                pass.time_fs,
                ln_rate - limit
            )
        } else {
            format!(
                "the size of the first pass of {:.0} fs, because no sharp rate is defined",
                pass.time_fs
            )
        };
        Self {
            time_fs: pass.time_fs,
            ln_rate,
            part_fs: pass.part_fs,
            passed: pass.passed,
            settles: pass.settles(),
            rate_is,
        }
    }
}

impl StateSum {
    /// Whether the error is small enough for a rate that is not approximate.
    fn is_sure(&self) -> bool {
        self.ln_rate_error.is_some_and(|error| error <= SURE)
    }

    /// Why the rate is approximate.
    pub(super) fn warning(&self) -> Option<String> {
        if let Some(pass) = self.first_pass.as_ref().filter(|pass| !pass.settles) {
            return Some(format!(
                "no sharp rate is defined: the product is bound and its levels are far apart, so \
                 what has passed does not settle after the first pass of {:.0} fs. The rate is \
                 the size of this first pass",
                pass.time_fs
            ));
        }
        (!self.is_sure()).then(|| {
            let error = self.ln_rate_error.unwrap_or(f64::INFINITY);
            let other = (self.first_pass.as_ref())
                .filter(|pass| (pass.ln_rate - self.ln_rate).abs() > SETTLED)
                .map_or(String::new(), |pass| {
                    format!(". The rate is {}", pass.rate_is)
                });
            format!("the sum over quantum states has an error of {error:.2} in ln k{other}")
        })
    }
}

fn refuse(reason: String) -> SiError {
    SiError::value(format!("the sum over quantum states: {reason}"))
}

/// Jacobi coordinates with the atom `apart` and the pair of the other two.
#[derive(Clone, Copy)]
struct Jacobi {
    order: [usize; 3],
    /// Reduced masses of `R` and of `r`.
    reduced: [f64; 2],
    /// Shares of the pair on both sides of its centre of mass.
    shares: [f64; 2],
}

impl Jacobi {
    fn new(masses: [f64; 3], apart: usize) -> Self {
        let order = [apart, (apart + 1) % 3, (apart + 2) % 3];
        let [a, b, c] = order.map(|atom| masses[atom]);
        Self {
            order,
            reduced: [a * (b + c) / (a + b + c), b * c / (b + c)],
            shares: [c / (b + c), b / (b + c)],
        }
    }

    fn geometry(&self, [far, near]: [f64; 2], cosine: f64) -> [f64; 9] {
        let sine = (1.0 - cosine * cosine).max(0.0).sqrt();
        let mut x = [0.0; 9];
        let [_, b, c] = self.order;
        for (atom, way) in [(b, self.shares[0]), (c, -self.shares[1])] {
            x[3 * atom] = way * near * sine;
            x[3 * atom + 2] = far + way * near * cosine;
        }
        x
    }

    /// `R` and `r` of a geometry.
    fn lengths(&self, x: &[f64]) -> [f64; 2] {
        let [a, b, c] = self.order;
        let length = |of: &dyn Fn(usize) -> f64| (0..3).map(|k| of(k).powi(2)).sum::<f64>().sqrt();
        let centre = |k: usize| self.shares[1] * x[3 * b + k] + self.shares[0] * x[3 * c + k];
        [
            length(&|k| centre(k) - x[3 * a + k]),
            length(&|k| x[3 * b + k] - x[3 * c + k]),
        ]
    }

    /// Moments of inertia of `R` and of `r`.
    fn moments(&self, lengths: [f64; 2]) -> [f64; 2] {
        [0, 1].map(|k| self.reduced[k] * lengths[k].powi(2))
    }

    /// The arrangement whose pair turns with the smallest part of the inertia at `x`. The
    /// coupling of the projections is weakest there.
    fn best(masses: [f64; 3], x: &[f64]) -> Self {
        let part = |jacobi: &Self| {
            let [far, near] = jacobi.moments(jacobi.lengths(x));
            near / far
        };
        (0..3)
            .map(|apart| Self::new(masses, apart))
            .min_by(|a, b| part(a).total_cmp(&part(b)))
            .expect("three arrangements")
    }
}

/// Where the molecule hops, from a coarse look at the surfaces.
struct Region {
    jacobi: Jacobi,
    /// Lowest `R` and `r` below the wall of [`FINE`], and the largest ones of the hop.
    ranges: [[f64; 2]; 2],
    /// Lowest energy of either state in the ranges.
    bottom: f64,
    /// Length of the grid beyond [`Resolution::margin`].
    longer: [f64; 2],
}

/// Energies on the grid of one calculation, from the minimum of the reactant.
struct Grid {
    lengths: [Vec<f64>; 2],
    steps: [f64; 2],
    cosines: Vec<f64>,
    weights: Vec<f64>,
    /// Reactant, product and coupling at each angle, with `r` running fastest.
    values: Vec<[Vec<f64>; 3]>,
    wall: f64,
}

impl Grid {
    /// See [`StateSum::lowest`].
    fn lowest(&self, jacobi: &Jacobi) -> (f64, [f64; 9]) {
        let columns = self.lengths[1].len();
        let energies = (self.values.iter().zip(&self.cosines)).flat_map(|(values, cosine)| {
            let points = values[0].iter().enumerate();
            points.map(move |(point, energy)| (*energy, point, *cosine))
        });
        let lowest = energies.min_by(|a, b| a.0.total_cmp(&b.0));
        let (energy, point, cosine) = lowest.expect("a grid has points");
        let lengths = [
            self.lengths[0][point / columns],
            self.lengths[1][point % columns],
        ];
        (energy, jacobi.geometry(lengths, cosine))
    }

    /// Whether a surface of `list` is below `energy` where the grid ends in `R` and in `r`.
    fn open(&self, list: &[usize], energy: f64) -> [bool; 2] {
        let [rows, columns] = [0, 1].map(|k| self.lengths[k].len());
        let below = |at: &dyn Fn(usize) -> usize, count: usize| {
            self.values.iter().any(|values| {
                (0..count).any(|k| list.iter().any(|&state| values[state][at(k)] < energy))
            })
        };
        [
            below(&|k| (rows - 1) * columns + k, columns),
            below(&|k| k * columns + columns - 1, rows),
        ]
    }

    /// Minima of the reactant below `energy` among the points of the grid.
    fn minima(&self, energy: f64) -> usize {
        let [rows, columns] = [0, 1].map(|k| self.lengths[k].len());
        let around = |k: usize, count: usize| k.saturating_sub(1)..(k + 2).min(count);
        let is_minimum = |node: usize, row: usize, column: usize| {
            let own = self.values[node][0][row * columns + column];
            own < energy
                && around(node, self.values.len()).all(|n| {
                    around(row, rows).all(|i| {
                        around(column, columns).all(|j| {
                            (n, i, j) == (node, row, column)
                                || self.values[n][0][i * columns + j] > own
                        })
                    })
                })
        };
        (0..self.values.len())
            .flat_map(|node| (0..rows).map(move |row| (node, row)))
            .map(|(node, row)| (0..columns).filter(|&k| is_minimum(node, row, k)).count())
            .sum()
    }

    /// Classical number of the stretch states of both surfaces below `energy`, at every angle.
    fn count(&self, jacobi: &Jacobi, energy: f64) -> f64 {
        let cell = self.steps[0] * self.steps[1];
        let mass = (jacobi.reduced[0] * jacobi.reduced[1]).sqrt();
        let depths: Vec<f64> = (self.values.iter())
            .flat_map(|values| values[..2].iter().flatten())
            .map(|own| (energy - own).max(0.0))
            .collect();
        exact_sum_f64(&depths) * cell * mass / (2.0 * std::f64::consts::PI)
    }
}

/// `n x n` kinetic energy on equidistant points.
fn kinetic(n: usize, step: f64, mass: f64) -> Array2<f64> {
    let scale = 1.0 / (2.0 * mass * step * step);
    Array2::from_shape_fn((n, n), |(i, j)| match i.abs_diff(j) {
        0 => scale * std::f64::consts::PI.powi(2) / 3.0,
        d => scale * if d % 2 == 0 { 2.0 } else { -2.0 } / (d * d) as f64,
    })
}

/// Associated Legendre functions of the order `k` on the nodes, one function in a row, with the
/// root of the weight. They are orthonormal on the nodes.
fn legendre(k: usize, cosines: &[f64], weights: &[f64]) -> Array2<f64> {
    let count = cosines.len() - k;
    let mut table = Array2::zeros((count, cosines.len()));
    let first: f64 = (1..=k)
        .map(|m| (2 * m + 1) as f64 / (2 * m) as f64)
        .product::<f64>()
        / 2.0;
    for (node, (z, w)) in cosines.iter().zip(weights).enumerate() {
        let mut last = 0.0;
        let mut own = (first * w).sqrt() * (1.0 - z * z).powf(0.5 * k as f64);
        for row in 0..count {
            table[[row, node]] = own;
            let (j, k) = ((row + k + 1) as f64, k as f64);
            let ratio = |j: f64| ((4.0 * j * j - 1.0) / (j * j - k * k)).sqrt();
            let back = if row == 0 { 0.0 } else { 1.0 / ratio(j - 1.0) };
            let next = ratio(j) * (z * own - back * last);
            last = own;
            own = next;
        }
    }
    table
}

/// The stretch states of one surface at every angle, and the matrices of the rotation in them.
#[derive(Clone)]
struct Surface {
    energies: Vec<f64>,
    /// Node of each state, and the first state of each node.
    node: Vec<usize>,
    first: Vec<usize>,
    /// Grid by states.
    states: Array2<f64>,
    /// `1 / 2 mu_R R^2`, and with that of `r` added.
    far: Array2<f64>,
    both: Array2<f64>,
    overlap: Array2<f64>,
}

/// A thread for each block of columns of the product `left^T right`.
fn product(left: &Array2<f64>, right: &Array2<f64>) -> Array2<f64> {
    let mut out = Array2::zeros((left.ncols(), right.ncols()));
    let width = right.ncols().div_ceil(rayon::current_num_threads()).max(1);
    let blocks: Vec<_> = out
        .axis_chunks_iter_mut(Axis(1), width)
        .zip(right.axis_chunks_iter(Axis(1), width))
        .collect();
    blocks
        .into_par_iter()
        .for_each(|(mut out, right)| out.assign(&left.t().dot(&right)));
    out
}

impl Surface {
    /// States below `cutoff` at every angle.
    fn new(grid: &Grid, state: usize, jacobi: &Jacobi, cutoff: f64) -> Result<Self, SiError> {
        let [rows, columns] = [0, 1].map(|k| grid.lengths[k].len());
        let [far, near] =
            [(0, rows), (1, columns)].map(|(k, n)| kinetic(n, grid.steps[k], jacobi.reduced[k]));
        let at_angle = |values: &[Vec<f64>; 3]| -> Result<(Vec<f64>, Array2<f64>), SiError> {
            let energy = &values[state];
            // The states of `r` at every `R`, and then those of both.
            let mut levels = Vec::new();
            let mut lines: Vec<(usize, Array2<f64>)> = Vec::with_capacity(rows);
            for row in 0..rows {
                let line = &energy[row * columns..][..columns];
                let inside: Vec<usize> = (0..columns).filter(|&k| line[k] < grid.wall).collect();
                let mut h = Array2::from_shape_fn((inside.len(), inside.len()), |(i, j)| {
                    near[[inside[i], inside[j]]]
                });
                for (i, &k) in inside.iter().enumerate() {
                    h[[i, i]] += line[k];
                }
                let n = inside.len();
                let (values, vectors) = linalg::eigh_of(h)?;
                let top = cutoff + CONTRACTION * (grid.wall - cutoff);
                let kept = values.iter().take_while(|e| **e < top).count();
                let mut line = Array2::zeros((columns, kept));
                for (i, &k) in inside.iter().enumerate() {
                    for state in 0..kept {
                        line[[k, state]] = vectors[i * n + state];
                    }
                }
                lines.push((levels.len(), line));
                levels.extend_from_slice(&values[..kept]);
            }
            let n = levels.len();
            let mut h = Array2::zeros((n, n));
            for (i, (from, left)) in lines.iter().enumerate() {
                for (j, (other, right)) in lines.iter().enumerate().take(i + 1) {
                    let block = left.t().dot(right) * far[[i, j]];
                    let (a, b) = (*from..from + left.ncols(), *other..other + right.ncols());
                    h.slice_mut(s![b.clone(), a.clone()]).assign(&block.t());
                    h.slice_mut(s![a, b]).assign(&block);
                }
            }
            for (k, level) in levels.iter().enumerate() {
                h[[k, k]] += level;
            }
            let (values, vectors) = linalg::eigh_of(h)?;
            let kept = values.iter().take_while(|e| **e < cutoff).count();
            let vectors = Array2::from_shape_vec((n, n), vectors)
                .map_err(|_| SiError::value("stretch states"))?;
            let mut states = Array2::zeros((rows * columns, kept));
            for (row, (from, line)) in lines.iter().enumerate() {
                let part = vectors.slice(s![*from..from + line.ncols(), ..kept]);
                states
                    .slice_mut(s![row * columns..(row + 1) * columns, ..])
                    .assign(&line.dot(&part));
            }
            Ok((values[..kept].to_vec(), states))
        };
        let angles: Vec<_> = grid
            .values
            .par_iter()
            .map(at_angle)
            .collect::<Result<_, _>>()?;
        let mut first = vec![0];
        let (mut energies, mut node) = (Vec::new(), Vec::new());
        for (k, (values, _)) in angles.iter().enumerate() {
            energies.extend_from_slice(values);
            node.extend(std::iter::repeat_n(k, values.len()));
            first.push(energies.len());
        }
        let mut states = Array2::zeros((rows * columns, energies.len()));
        for (k, (_, own)) in angles.iter().enumerate() {
            states.slice_mut(s![.., first[k]..first[k + 1]]).assign(own);
        }
        Ok(Self {
            energies,
            node,
            first,
            states,
            far: Array2::zeros((0, 0)),
            both: Array2::zeros((0, 0)),
            overlap: Array2::zeros((0, 0)),
        })
    }

    /// Leaves out the states above `cutoff`, and gives the places of the others.
    fn truncate(&mut self, cutoff: f64) -> Vec<usize> {
        let kept: Vec<usize> = (0..self.energies.len())
            .filter(|&state| self.energies[state] < cutoff)
            .collect();
        self.states = self.states.select(Axis(1), &kept);
        for matrix in [&mut self.far, &mut self.both, &mut self.overlap] {
            if !matrix.is_empty() {
                *matrix = matrix.select(Axis(0), &kept).select(Axis(1), &kept);
            }
        }
        self.first = (self.first.iter())
            .map(|first| kept.partition_point(|state| state < first))
            .collect();
        self.node = kept.iter().map(|&state| self.node[state]).collect();
        self.energies = kept.iter().map(|&state| self.energies[state]).collect();
        kept
    }

    /// Adds the matrices of the rotation, which need the most memory.
    fn turning(&mut self, grid: &Grid, jacobi: &Jacobi) {
        let inverse = |point: usize| {
            let columns = grid.lengths[1].len();
            let lengths = [
                grid.lengths[0][point / columns],
                grid.lengths[1][point % columns],
            ];
            jacobi.moments(lengths).map(|moment| 0.5 / moment)
        };
        let weighted = |of: &dyn Fn(usize) -> f64| {
            let mut scaled = self.states.clone();
            for (point, mut row) in scaled.rows_mut().into_iter().enumerate() {
                row *= of(point);
            }
            product(&self.states, &scaled)
        };
        self.far = weighted(&|point| inverse(point)[0]);
        self.both = weighted(&|point| inverse(point).iter().sum());
        self.overlap = weighted(&|_| 1.0);
    }

    /// Levels below `cutoff` and their states for one angular momentum and its projection.
    fn levels(
        &self,
        [j, k]: [usize; 2],
        functions: &Array2<f64>,
        cutoff: f64,
    ) -> Result<(Vec<f64>, Array2<f64>), SiError> {
        let mut raised = functions.clone();
        for (row, mut function) in raised.rows_mut().into_iter().enumerate() {
            let l = (row + k) as f64;
            function *= l * (l + 1.0);
        }
        let square = functions.t().dot(&raised);
        // A bend function that this projection does not have is far above all others.
        let kept = functions.t().dot(functions);
        let missing = if k == 0 { 0.0 } else { 100.0 * cutoff };
        let (j, k) = (j as f64, k as f64);
        let turn = j * (j + 1.0) - 2.0 * k * k;
        let n = self.energies.len();
        let mut h = Array2::from_shape_fn((n, n), |(a, b)| {
            let (p, q) = (self.node[a], self.node[b]);
            let same = f64::from(u8::from(p == q));
            square[[p, q]] * self.both[[a, b]]
                + same * turn * self.far[[a, b]]
                + missing * (same - kept[[p, q]]) * self.overlap[[a, b]]
        });
        for (a, energy) in self.energies.iter().enumerate() {
            h[[a, a]] += energy;
        }
        let (values, vectors) = linalg::eigh_of(h)?;
        let count = values.iter().take_while(|e| **e < cutoff).count();
        let vectors = Array2::from_shape_vec((n, n), vectors)
            .map_err(|_| SiError::value("levels of a surface"))?;
        Ok((
            values[..count].to_vec(),
            vectors.slice(s![.., ..count]).to_owned(),
        ))
    }

    /// What couples the states `left` of the projection `k` to those of the next one, but for the
    /// part with `J`.
    fn to_next(
        &self,
        k: usize,
        functions: [&Array2<f64>; 2],
        [left, right]: [&Array2<f64>; 2],
    ) -> Array2<f64> {
        let mut lower = functions[0].slice(s![1.., ..]).to_owned();
        for (row, mut function) in lower.rows_mut().into_iter().enumerate() {
            let l = (row + k + 1) as f64;
            function *= -(l * (l + 1.0) - (k * (k + 1)) as f64).sqrt();
        }
        let raised = lower.t().dot(functions[1]);
        let n = self.energies.len();
        let matrix = Array2::from_shape_fn((n, n), |(a, b)| {
            raised[[self.node[a], self.node[b]]] * self.far[[a, b]]
        });
        left.t().dot(&matrix.dot(right))
    }
}

/// `ln` of the flux times the partition function for one angular momentum and projection.
#[derive(Clone)]
struct Flux {
    /// For each of [`WINDOWS`].
    windows: [f64; WINDOWS.len()],
    /// The same without the factor for the coupling of the projections, for the middle window.
    apart: f64,
    /// `ln` of the part below the two energies of [`Top::marks`], for the middle window.
    below: [f64; 2],
    strengths: Strengths,
}

/// Step of the gap in [`Strengths`].
const GAP_STEP: f64 = 1e-3 * EV_TO_HARTREE;
/// Step of the time in [`FirstPass`], and the longest first pass. In fs.
const TIME_STEP: f64 = 0.25;
const LONGEST_PASS: f64 = 200.0;
/// Largest change in `ln` of what has passed in the part of [`FirstPass::part_fs`] for a sharp rate.
const SETTLED: f64 = 0.3;

/// Strength of the pairs of levels over the gap between them, from which the flux over the time
/// comes. A strength between two gaps of the list is shared by both.
#[derive(Clone)]
struct Strengths {
    /// `ln` of the factor that all have.
    log: f64,
    gaps: Vec<f64>,
}

impl Strengths {
    fn reach() -> f64 {
        WINDOW_REACH * WINDOWS[WINDOWS.len() - 1]
    }

    fn new(log: f64) -> Self {
        let steps = (2.0 * Self::reach() / GAP_STEP).ceil() as usize;
        Self {
            log,
            gaps: vec![0.0; steps + 2],
        }
    }

    fn add(&mut self, gap: f64, strength: f64) {
        let place = (gap + Self::reach()) / GAP_STEP;
        let (low, share) = (place.floor() as usize, place.fract());
        self.gaps[low] += (1.0 - share) * strength;
        self.gaps[low + 1] += share * strength;
    }

    fn added<'a>(known: impl Iterator<Item = (f64, &'a Self)> + Clone) -> Self {
        let largest = known.clone().map(|(_, own)| own.log);
        let mut whole = Self::new(largest.fold(f64::NEG_INFINITY, f64::max));
        for (factor, own) in known {
            let factor = factor * exp_certified(own.log - whole.log);
            for (sum, strength) in whole.gaps.iter_mut().zip(&own.gaps) {
                *sum += factor * strength;
            }
        }
        whole
    }

    /// The flux at a time, and what has passed until then, in units of the common factor.
    fn at(&self, time: f64) -> [f64; 2] {
        let mut whole = [0.0; 2];
        for (step, strength) in self.gaps.iter().enumerate().filter(|(_, own)| **own != 0.0) {
            let gap = step as f64 * GAP_STEP - Self::reach();
            let (sin, cos) = (gap * time).sin_cos();
            let passed = if (gap * time).abs() < 1e-6 {
                time
            } else {
                sin / gap
            };
            whole[0] += strength * cos;
            whole[1] += 2.0 * strength * passed;
        }
        whole
    }

    /// The first pass, which ends where the flux changes its sign, and the part after it in which
    /// what has passed changes least. This part starts before the thermal time, and lasts until
    /// twice its start and at least until the thermal time. A coupling with a zero near the
    /// crossing changes the sign of the flux before the molecule has passed.
    fn first_pass(&self, beta: f64) -> FirstPass {
        let step = TIME_STEP / (AU_TIME_S * 1e15);
        let last = (LONGEST_PASS / TIME_STEP) as usize;
        let end = (1..last)
            .find(|k| self.at(*k as f64 * step)[0] <= 0.0)
            .unwrap_or(last);
        let thermal = (beta / step).ceil() as usize;
        let passed: Vec<f64> = (0..=2 * end.max(thermal))
            .map(|k| self.at(k as f64 * step)[1])
            .collect();
        let size = passed[end];
        let part = |start: usize| {
            let stop = (2 * start).max(thermal);
            let [lowest, highest] = (passed[start..=stop].iter())
                .fold([f64::INFINITY, f64::NEG_INFINITY], |[low, high], own| {
                    [low.min(own / size), high.max(own / size)]
                });
            FirstPass {
                time_fs: end as f64 * TIME_STEP,
                log: self.log + ln_certified(size),
                part_fs: [start, stop].map(|k| k as f64 * TIME_STEP),
                passed: [lowest, highest],
            }
        };
        (end + 1..=thermal).map(part).fold(part(end), |best, own| {
            if own.change() < best.change() {
                own
            } else {
                best
            }
        })
    }
}

/// The flux into a bound product until it changes its sign for the first time. Levels that lie far
/// apart bring the molecule back, and what has passed does not settle at a number.
#[derive(Clone, Copy, Debug)]
struct FirstPass {
    time_fs: f64,
    /// `ln` of what has passed.
    log: f64,
    /// Start and end of the part after it in which what has passed changes least.
    part_fs: [f64; 2],
    /// The least and the most that has passed in this part, over the first pass.
    passed: [f64; 2],
}

impl FirstPass {
    /// Largest distance of `log` from `ln` of what has passed in the part that changes least.
    fn distance(&self, log: f64) -> f64 {
        if self.passed[0] <= 0.0 {
            return f64::INFINITY;
        }
        let distance = |passed: &f64| (self.log + ln_certified(*passed) - log).abs();
        self.passed.iter().map(distance).fold(0.0, f64::max)
    }

    /// Change in `ln` of what has passed in this part.
    fn change(&self) -> f64 {
        if self.passed[0] <= 0.0 {
            return f64::INFINITY;
        }
        ln_certified(self.passed[1] / self.passed[0])
    }

    fn settles(&self) -> bool {
        self.change() <= SETTLED
    }
}

/// Place in [`WINDOWS`] of the window that [`Flux::apart`] and [`Flux::below`] have.
const MIDDLE: usize = 1;

impl Flux {
    /// Each part of `known` added by `sum`.
    fn added(known: &[(usize, Self)], sum: &Sum) -> Self {
        let factors = (sum.factors)(&known.iter().map(|(k, _)| *k).collect::<Vec<_>>());
        let of = |value: &dyn Fn(&Self) -> f64| {
            (sum.log)(
                &(known.iter())
                    .map(|(k, flux)| (*k, value(flux)))
                    .collect::<Vec<_>>(),
            )
        };
        let windows: [f64; WINDOWS.len()] = std::array::from_fn(|k| of(&|flux| flux.windows[k]));
        let mut strengths = Strengths::added(
            (factors.iter().copied()).zip(known.iter().map(|(_, flux)| &flux.strengths)),
        );
        // A straight line between the terms is higher than one between their logarithms.
        let widest = WINDOWS.len() - 1;
        let line = (factors.iter().zip(known))
            .map(|(factor, (_, flux))| ln_certified(*factor) + flux.windows[widest])
            .collect::<Vec<_>>();
        strengths.log += windows[widest] - log_sum_exp_certified(&line);
        Self {
            windows,
            apart: of(&|flux| flux.apart),
            below: [0, 1].map(|k| of(&|flux| flux.below[k])),
            strengths,
        }
    }

    /// `ln` of the flux for windows of the width zero, from the narrowest ones.
    fn log(&self) -> f64 {
        narrow(&self.windows, 0, 3)
    }
}

/// A sum over all momenta or projections from some of them.
struct Sum {
    /// `ln` of the sum from the numbers of the known ones and `ln` of their terms.
    log: fn(&[(usize, f64)]) -> f64,
    /// Factor of each known one in the same sum with terms on a straight line between them. The
    /// flux at a time can be negative and has no logarithm.
    factors: fn(&[usize]) -> Vec<f64>,
}

const ALONE: Sum = Sum {
    log: |known| log_sum_exp_certified(&known.iter().map(|(_, log)| *log).collect::<Vec<_>>()),
    factors: |known| vec![1.0; known.len()],
};
const OVER_MOMENTA: Sum = Sum {
    log: over_momenta,
    factors: |known| {
        let turns = |j: usize| (2 * j + 1) as f64;
        factors(
            known,
            |j| (j * (j + 1)) as f64,
            |from, j| turns(j).powi(2) / turns(from),
        )
    },
};
const OVER_PROJECTIONS: Sum = Sum {
    log: over_projections,
    factors: |known| {
        factors(
            known,
            |k| (k * k) as f64,
            |_, k| if k == 0 { 1.0 } else { 2.0 },
        )
    },
};

/// Factors of `known` in a sum over all numbers up to the last one, where `term(from, k)` is the
/// factor of `k` for the value at `from`, and the values are on a straight line along `way`.
fn factors(
    known: &[usize],
    way: impl Fn(usize) -> f64,
    term: impl Fn(usize, usize) -> f64,
) -> Vec<f64> {
    let mut found = vec![0.0; known.len()];
    for (place, pair) in known.windows(2).enumerate() {
        let [from, to] = [pair[0], pair[1]];
        for k in from..to {
            let share = (way(k) - way(from)) / (way(to) - way(from));
            found[place] += (1.0 - share) * term(from, k);
            found[place + 1] += share * term(to, k);
        }
    }
    if let (Some(factor), Some(last)) = (found.last_mut(), known.last()) {
        *factor += term(*last, *last);
    }
    found
}

/// The highest energy of a basis.
#[derive(Clone, Copy)]
struct Top {
    cutoff: f64,
    /// The same as [`Resolution::above`], after the largest basis has lowered it.
    above: f64,
}

impl Top {
    /// Two energies below which the basis has every level.
    fn marks(&self, beta: f64) -> [f64; 2] {
        let below = DEPLETED.min(self.above / (3.0 * beta));
        [self.cutoff - below, self.cutoff - below - 1.0 / beta]
    }

    fn lowered(&self, cutoff: f64, beta: f64) -> Self {
        let cutoff = cutoff.min(self.cutoff);
        Self {
            cutoff,
            above: self.above - beta * (self.cutoff - cutoff),
        }
    }
}

/// Both surfaces on one grid.
struct Pair {
    surfaces: [Surface; 2],
    /// The coupling with the factor for the projections and without it.
    couplings: [Array2<f64>; 2],
    cosines: Vec<f64>,
    weights: Vec<f64>,
    top: Top,
    /// Classical weight of the hop by the potential energy.
    hops: Vec<(f64, f64)>,
    /// The same for the reactant.
    rests: Vec<(f64, f64)>,
    geometries: usize,
    /// See [`StateSum::lowest`].
    lowest: (f64, [f64; 9]),
    /// Whether a surface is below the cutoff at the end of `R` and of `r`.
    open: [bool; 2],
    /// Whether the product is above the cutoff at both ends.
    bound: bool,
    /// Minima of the reactant below the cutoff. `None` where it does not end above it on every
    /// side.
    minima: Option<usize>,
}

/// The levels of both surfaces for one projection `K` at `J = K`, as the basis of all `J`.
struct Block {
    projection: usize,
    levels: [Vec<f64>; 2],
    far: [Array2<f64>; 2],
    couplings: [Array2<f64>; 2],
    /// What couples them to those of the next projection, but for the part with `J`.
    next: Option<[Array2<f64>; 2]>,
}

impl Block {
    fn truncate(&mut self, cutoff: f64) {
        let counts = self
            .levels
            .each_ref()
            .map(|levels| levels.partition_point(|e| *e < cutoff));
        for (side, count) in counts.into_iter().enumerate() {
            self.levels[side].truncate(count);
            self.far[side] = self.far[side].slice(s![..count, ..count]).to_owned();
        }
        for coupling in &mut self.couplings {
            *coupling = coupling.slice(s![..counts[0], ..counts[1]]).to_owned();
        }
    }
}

/// Classical share of the `places`, which have a weight at each potential energy, below the first
/// of `marks`. The zero-point energy raises the levels by the amount that gives the ratio of the
/// two shares `below`.
fn share_below(places: &[(f64, f64)], marks: [f64; 2], below: [f64; 2], beta: f64) -> f64 {
    let lowest = (places.iter()).fold(f64::INFINITY, |low, (energy, _)| low.min(*energy));
    let share = |mark: f64, raised: f64| {
        let terms = places.iter().map(|(energy, weight)| {
            let own = weight * exp_certified(-beta * (energy - lowest));
            [own * kinetic_share(beta * (mark - raised - energy)), own]
        });
        let (parts, all): (Vec<f64>, Vec<f64>) = terms.map(|[part, own]| (part, own)).unzip();
        exact_sum_f64(&parts) / exact_sum_f64(&all)
    };
    let ratio = below[1] / below[0];
    let [mut low, mut high] = [0.0, marks[1] - lowest];
    for _ in 0..40 {
        let raised = 0.5 * (low + high);
        if share(marks[1], raised) > ratio * share(marks[0], raised) {
            low = raised;
        } else {
            high = raised;
        }
    }
    share(marks[0], 0.5 * (low + high))
}

/// Share of the classical flux below the kinetic energy `x k_B T`, for the six momenta of three
/// atoms without the motion of the centre of mass.
fn kinetic_share(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    1.0 - exp_certified(-x) * (1.0 + x + 0.5 * x * x)
}

/// `left^T matrix right` with the part of `matrix` that keeps the node of the angle. The states
/// of a node start at `first`.
fn same_node(matrix: &Array2<f64>, first: [&[usize]; 2], sides: [&Array2<f64>; 2]) -> Array2<f64> {
    let mut right = Array2::zeros((sides[0].nrows(), sides[1].ncols()));
    for (a, b) in first[0].windows(2).zip(first[1].windows(2)) {
        let own = matrix.slice(s![a[0]..a[1], b[0]..b[1]]);
        let ends = sides[1].slice(s![b[0]..b[1], ..]);
        right.slice_mut(s![a[0]..a[1], ..]).assign(&own.dot(&ends));
    }
    sides[0].t().dot(&right)
}

impl Pair {
    /// Classical share of the flux below the first mark.
    fn classical_share(&self, top: Top, below: [f64; 2], beta: f64) -> f64 {
        share_below(&self.hops, top.marks(beta), below, beta)
    }

    /// The blocks of `list` up to the first one that has no levels on a surface, and with what
    /// couples them for `coupled`.
    fn blocks(&self, list: &[usize], coupled: bool) -> Result<Vec<Block>, SiError> {
        type Side = (Vec<f64>, Array2<f64>);
        let functions: Vec<_> = (list.iter())
            .take_while(|k| **k + 4 < self.cosines.len())
            .map(|k| legendre(*k, &self.cosines, &self.weights))
            .collect();
        let mut sides: Vec<[Side; 2]> = Vec::new();
        let step = rayon::current_num_threads().max(4);
        while sides.len() < functions.len() {
            let from = sides.len();
            let found: Vec<[Side; 2]> = (from..functions.len().min(from + step))
                .into_par_iter()
                .map(|place| {
                    let k = list[place];
                    let level = |surface: &Surface| {
                        surface.levels([k, k], &functions[place], self.top.cutoff)
                    };
                    let [reactant, product] = &self.surfaces;
                    let (reactant, product) = rayon::join(|| level(reactant), || level(product));
                    Ok([reactant?, product?])
                })
                .collect::<Result<_, SiError>>()?;
            let count = found.len();
            let open = |side: &[Side; 2]| side.iter().all(|(levels, _)| !levels.is_empty());
            let kept = found.iter().take_while(|side| open(side)).count();
            sides.extend(found.into_iter().take(kept));
            if kept < count {
                break;
            }
        }
        let block = |place: usize| {
            let (k, own) = (list[place], &sides[place]);
            let states = [&own[0].1, &own[1].1];
            let next = (sides.get(place + 1)).filter(|_| coupled && list[place + 1] == k + 1);
            let next = next.map(|next| {
                let functions = [&functions[place], &functions[place + 1]];
                [0, 1].map(|side| {
                    let states = [states[side], &next[side].1];
                    self.surfaces[side].to_next(k, functions, states)
                })
            });
            let elements = |matrix: &Array2<f64>, [left, right]: [usize; 2]| {
                let first = [left, right].map(|side| &self.surfaces[side].first[..]);
                same_node(matrix, first, [states[left], states[right]])
            };
            Block {
                projection: k,
                levels: [own[0].0.clone(), own[1].0.clone()],
                far: [0, 1].map(|side| elements(&self.surfaces[side].far, [side, side])),
                couplings: (self.couplings.each_ref()).map(|coupling| elements(coupling, [0, 1])),
                next,
            }
        };
        Ok((0..sides.len()).into_par_iter().map(block).collect())
    }

    /// Leaves out the stretch states above `cutoff`.
    fn truncated(&self, cutoff: f64, beta: f64) -> Self {
        let mut surfaces = self.surfaces.clone();
        let [rows, columns] = surfaces.each_mut().map(|surface| surface.truncate(cutoff));
        Self {
            surfaces,
            couplings: self
                .couplings
                .each_ref()
                .map(|coupling| coupling.select(Axis(0), &rows).select(Axis(1), &columns)),
            cosines: self.cosines.clone(),
            weights: self.weights.clone(),
            top: self.top.lowered(cutoff, beta),
            hops: self.hops.clone(),
            rests: self.rests.clone(),
            geometries: self.geometries,
            lowest: self.lowest,
            open: self.open,
            bound: self.bound,
            minima: self.minima,
        }
    }
}

/// The flux between the levels of both surfaces, with the matrix elements of the coupling with
/// and without the factor for the projections.
fn added(
    [levels, others]: [&[f64]; 2],
    elements: [&Array2<f64>; 2],
    top: Top,
    beta: f64,
) -> Option<Flux> {
    let low = levels.first()?.max(*others.first()?);
    let widest = Strengths::reach();
    let mut strengths = Strengths::new(-beta * low);
    let mut terms: [Vec<f64>; WINDOWS.len()] = Default::default();
    let mut apart = Vec::new();
    let mut below: [Vec<f64>; 2] = Default::default();
    let marks = top.marks(beta);
    for (a, energy) in levels.iter().enumerate() {
        let from = others.partition_point(|e| *e < energy - widest);
        for (b, end) in others.iter().enumerate().skip(from) {
            let gap = end - energy;
            if gap > widest {
                break;
            }
            let mean = 0.5 * (energy + end);
            let weight = exp_certified(-beta * (mean - low));
            let window = |width: f64| exp_certified(-0.5 * (gap / width).powi(2)) / width;
            let strength = elements[0][[a, b]].powi(2) * weight;
            strengths.add(gap, strength);
            for (terms, width) in terms.iter_mut().zip(WINDOWS) {
                terms.push(strength * window(width));
            }
            let middle = window(WINDOWS[MIDDLE]);
            apart.push(elements[1][[a, b]].powi(2) * weight * middle);
            for (below, mark) in below.iter_mut().zip(marks) {
                if mean < mark {
                    below.push(strength * middle);
                }
            }
        }
    }
    let sums = terms.map(|terms| exact_sum_f64(&terms));
    let apart = exact_sum_f64(&apart);
    if !(apart > 0.0 && sums.iter().all(|sum| *sum > 0.0)) {
        return None;
    }
    let log =
        |sum: f64| ln_certified(sum) + 0.5 * ln_certified(2.0 * std::f64::consts::PI) - beta * low;
    Some(Flux {
        windows: sums.map(log),
        apart: log(apart),
        below: below.map(|terms| log(exact_sum_f64(&terms).max(f64::MIN_POSITIVE))),
        strengths,
    })
}

/// The levels of one surface for one projection, and what couples them.
struct Rung<'a> {
    projection: usize,
    levels: &'a [f64],
    far: &'a Array2<f64>,
    next: Option<&'a Array2<f64>>,
}

/// Energy matrix of one surface for the angular momentum `j`, and where each projection starts.
fn turning(ladder: &[Rung], j: usize) -> (Array2<f64>, Vec<usize>) {
    let square = (j * (j + 1)) as f64;
    let mut starts = vec![0];
    for rung in ladder {
        starts.push(starts[starts.len() - 1] + rung.levels.len());
    }
    let n = starts[ladder.len()];
    let mut h = Array2::zeros((n, n));
    for (place, rung) in ladder.iter().enumerate() {
        let k = rung.projection;
        let own = starts[place]..starts[place + 1];
        let raised = square - (k * (k + 1)) as f64;
        h.slice_mut(s![own.clone(), own.clone()])
            .assign(&(rung.far * raised));
        for (a, level) in own.clone().zip(rung.levels) {
            h[[a, a]] += level;
        }
        if let (true, Some(next)) = (place + 1 < ladder.len(), rung.next) {
            let other = starts[place + 1]..starts[place + 2];
            let twice = if k == 0 { 2.0 } else { 1.0 };
            let part = next.slice(s![..own.len(), ..other.len()]).to_owned()
                * (raised * twice).max(0.0).sqrt();
            h.slice_mut(s![other.clone(), own.clone()])
                .assign(&part.t());
            h.slice_mut(s![own, other]).assign(&part);
        }
    }
    (h, starts)
}

/// The levels of the reactant for one projection `K` at `J = K`, and what couples them.
struct Projection {
    levels: Vec<f64>,
    far: Array2<f64>,
    /// See [`Block::next`].
    next: Option<Array2<f64>>,
}

/// The levels of the reactant with the coupling of all projections, from the minimum. They need no
/// energies of the surface beyond those of the sum.
struct ReactantLevels {
    /// For `K = 0, 1, 2, ...`.
    projections: Vec<Projection>,
    /// Highest level. It is that of the sum, or lower where there are more than
    /// [`COUPLED_LEVELS`].
    cutoff: f64,
    /// The one of the sum.
    top: Top,
    /// See [`Pair::rests`].
    rests: Vec<(f64, f64)>,
}

impl Pair {
    fn reactant_levels(&self) -> Result<ReactantLevels, SiError> {
        let surface = &self.surfaces[0];
        let functions: Vec<_> = (0..self.cosines.len())
            .take_while(|k| *k + 4 < self.cosines.len())
            .map(|k| legendre(k, &self.cosines, &self.weights))
            .collect();
        let mut found: Vec<(Vec<f64>, Array2<f64>)> = Vec::new();
        let step = rayon::current_num_threads().max(4);
        while found.len() < functions.len() {
            let from = found.len();
            let own: Vec<_> = (from..functions.len().min(from + step))
                .into_par_iter()
                .map(|k| surface.levels([k, k], &functions[k], self.top.cutoff))
                .collect::<Result<_, SiError>>()?;
            let count = own.len();
            let open = own.iter().take_while(|(levels, _)| !levels.is_empty());
            let kept = open.count();
            found.extend(own.into_iter().take(kept));
            if kept < count {
                break;
            }
        }
        let mut all: Vec<f64> = (found.iter())
            .flat_map(|(levels, _)| levels.iter().copied())
            .collect();
        all.sort_by(f64::total_cmp);
        let cutoff = (all.get(COUPLED_LEVELS)).map_or(self.top.cutoff, |level| *level);
        let sides: Vec<(Vec<f64>, Array2<f64>)> = (found.into_iter())
            .map(|(levels, states)| {
                let count = levels.partition_point(|level| *level < cutoff);
                (
                    levels[..count].to_vec(),
                    states.slice(s![.., ..count]).to_owned(),
                )
            })
            .take_while(|(levels, _)| !levels.is_empty())
            .collect();
        let first = [&surface.first[..], &surface.first[..]];
        let projections = (0..sides.len())
            .into_par_iter()
            .map(|k| {
                let (levels, states) = &sides[k];
                Projection {
                    levels: levels.clone(),
                    far: same_node(&surface.far, first, [states, states]),
                    next: sides.get(k + 1).map(|(_, next)| {
                        surface.to_next(k, [&functions[k], &functions[k + 1]], [states, next])
                    }),
                }
            })
            .collect();
        Ok(ReactantLevels {
            projections,
            cutoff,
            top: self.top,
            rests: self.rests.clone(),
        })
    }
}

impl ReactantLevels {
    /// The levels below the cutoff at the angular momentum `j`, each one once.
    fn at(&self, j: usize) -> Result<Vec<f64>, SiError> {
        let ladder: Vec<Rung> = (self.projections.iter().enumerate())
            .take(j + 1)
            .map(|(projection, own)| Rung {
                projection,
                levels: &own.levels,
                far: &own.far,
                next: own.next.as_ref(),
            })
            .collect();
        let mut levels = Vec::new();
        // Even and odd under a reflection, as for the flux.
        for ladder in [&ladder[..], ladder.get(1..).unwrap_or_default()] {
            if !ladder.is_empty() {
                let (h, _) = turning(ladder, j);
                let n = h.nrows();
                levels.extend(linalg::eigvalsh_values(&linalg::into_row_major(h), n)?);
            }
        }
        levels.retain(|level| *level < self.cutoff);
        levels.sort_by(f64::total_cmp);
        Ok(levels)
    }

    /// `ln` of the partition function of the vibrations and the rotation, from the minimum, and
    /// the part of it that is the classical estimate for the levels above the cutoff. `None` when
    /// most of it is above.
    fn log_partition(&self, beta: f64) -> Result<Option<(f64, f64)>, SiError> {
        let lowered = self.top.lowered(self.cutoff, beta);
        let marks = Top {
            above: lowered.above.max(0.0),
            ..lowered
        }
        .marks(beta);
        // Below each of the marks.
        let mut known: [Vec<(usize, f64)>; 2] = Default::default();
        for group in MOMENTA.chunks(4) {
            let found: Vec<(usize, Vec<f64>)> = (group.par_iter())
                .map(|j| Ok((*j, self.at(*j)?)))
                .collect::<Result<_, SiError>>()?;
            let mut open = true;
            for (j, levels) in found {
                for (known, mark) in known.iter_mut().zip(marks) {
                    let below = levels.iter().take_while(|level| **level < mark);
                    let terms: Vec<f64> = below.map(|level| -beta * level).collect();
                    if terms.is_empty() {
                        open = false;
                    } else {
                        known.push((j, log_sum_exp_certified(&terms)));
                    }
                }
            }
            let known = &known[0];
            if !open || known.len() < 3 {
                break;
            }
            let last = over_momenta(&known[known.len() - 2..]);
            if exp_certified(last - over_momenta(known)) < LAST_MOMENTUM {
                break;
            }
        }
        if known.iter().any(Vec::is_empty) {
            return Ok(None);
        }
        let [log, lower] = known.map(|known| over_momenta(&known));
        let below = [1.0, exp_certified(lower - log)];
        let share = share_below(&self.rests, marks, below, beta);
        let above = -ln_certified(share);
        Ok((share > LEAST_KNOWN).then_some((log + above, above)))
    }
}

/// The flux of the angular momentum `j` between the levels of `blocks`, whose projections follow
/// each other. They are coupled, or a single one has the factor for that coupling.
fn turned(
    blocks: &[Block],
    j: usize,
    coupled: bool,
    top: Top,
    beta: f64,
) -> Result<Option<Flux>, SiError> {
    let solve = |side: usize| {
        let ladder: Vec<Rung> = (blocks.iter())
            .map(|block| Rung {
                projection: block.projection,
                levels: &block.levels[side],
                far: &block.far[side],
                next: block.next.as_ref().map(|next| &next[side]),
            })
            .collect();
        let (h, starts) = turning(&ladder, j);
        let n = h.nrows();
        let (values, vectors) = linalg::eigh_of(h)?;
        let vectors = Array2::from_shape_vec((n, n), vectors)
            .map_err(|_| SiError::value("levels of the coupled projections"))?;
        Ok::<_, SiError>((values, vectors, starts))
    };
    let (reactant, product) = rayon::join(|| solve(0), || solve(1));
    let ((levels, states, rows), (others, ends, columns)) = (reactant?, product?);
    let element = |which: usize| {
        let mut whole = Array2::zeros((levels.len(), others.len()));
        for (place, block) in blocks.iter().enumerate() {
            let left = states.slice(s![rows[place]..rows[place + 1], ..]);
            let right = ends.slice(s![columns[place]..columns[place + 1], ..]);
            whole += &left.t().dot(&block.couplings[which].dot(&right));
        }
        whole
    };
    let plain = element(1);
    let own = (!coupled).then(|| element(0));
    let elements = [own.as_ref().unwrap_or(&plain), &plain];
    Ok(added([&levels, &others], elements, top, beta))
}

/// The flux of the angular momentum `j`, added over its coupled projections.
fn turned_together(
    blocks: &[Block],
    j: usize,
    top: Top,
    beta: f64,
) -> Result<Option<Flux>, SiError> {
    let blocks = &blocks[..blocks.len().min(j + 1)];
    // Even and odd under a reflection. The projection zero is even.
    let found: Vec<Option<Flux>> = [blocks, &blocks[1..]]
        .into_par_iter()
        .filter(|blocks| !blocks.is_empty())
        .map(|blocks| turned(blocks, j, true, top, beta))
        .collect::<Result<_, SiError>>()?;
    let known: Vec<(usize, Flux)> = found.into_iter().flatten().enumerate().collect();
    Ok((!known.is_empty()).then(|| Flux::added(&known, &ALONE)))
}

/// `ln` of the sum over all angular momenta. The flux over `2 J + 1` between two of `known` is
/// on the straight line along `J (J + 1)`.
fn over_momenta(known: &[(usize, f64)]) -> f64 {
    let value = |(j, log): (usize, f64)| log - ln_certified((2 * j + 1) as f64);
    let mut terms = Vec::new();
    let mut add = |j: usize, log: f64| terms.push(log + 2.0 * ln_certified((2 * j + 1) as f64));
    for pair in known.windows(2) {
        let [(from, _), (to, _)] = [pair[0], pair[1]];
        let [low, high] = [pair[0], pair[1]].map(value);
        for j in from..to {
            let way = |j: usize| (j * (j + 1)) as f64;
            let share = (way(j) - way(from)) / (way(to) - way(from));
            add(j, low + share * (high - low));
        }
    }
    if let Some(last) = known.last() {
        add(last.0, value(*last));
    }
    log_sum_exp_certified(&terms)
}

/// Fluxes of some angular momenta or projections up to the first one without a flux, and `ln` of
/// the sum over those behind it.
struct Known {
    fluxes: Vec<(usize, Flux)>,
    lost: Option<f64>,
}

impl Known {
    fn new(found: &[(usize, Option<Flux>)], sum: &Sum) -> Self {
        let own = |found: &[(usize, Option<Flux>)]| -> Vec<(usize, Flux)> {
            (found.iter())
                .filter_map(|(k, flux)| Some((*k, flux.clone()?)))
                .collect()
        };
        let end = found.iter().take_while(|(_, flux)| flux.is_some()).count();
        let lost = own(&found[end..]);
        Self {
            fluxes: own(&found[..end]),
            lost: (!lost.is_empty()).then(|| Flux::added(&lost, sum).log()),
        }
    }
}

/// Refuses a sum with the logarithm `log` that `lost` would change.
fn without_gap(log: f64, lost: f64) -> Result<(), SiError> {
    if exp_certified(lost - log) < LAST_SHARE {
        return Ok(());
    }
    Err(refuse(
        "at some angular momenta the surfaces have no two states of the same energy, and at higher \
         ones they do"
            .to_string(),
    ))
}

/// The fluxes of the angular momenta `list`, until the last ones add nothing.
fn momenta(
    list: &[usize],
    flux: &(dyn Fn(usize) -> Result<Option<Flux>, SiError> + Sync),
) -> Result<Known, SiError> {
    let mut found: Vec<(usize, Option<Flux>)> = Vec::new();
    let (first, others) = list.split_at(list.len().min(8));
    for group in std::iter::once(first).chain(others.chunks(2)) {
        let own: Vec<(usize, Option<Flux>)> = (group.par_iter())
            .map(|j| Ok((*j, flux(*j)?)))
            .collect::<Result<_, SiError>>()?;
        found.extend(own);
        let known: Vec<(usize, Flux)> = (found.iter())
            .filter_map(|(j, flux)| Some((*j, flux.clone()?)))
            .collect();
        if known.is_empty() {
            break;
        }
        // A whole group without a flux can be a gap too, so only a small share ends the list.
        if known.len() < 2 {
            continue;
        }
        let last = Flux::added(&known[known.len() - 2..], &OVER_MOMENTA).log();
        if exp_certified(last - Flux::added(&known, &OVER_MOMENTA).log()) < LAST_SHARE {
            break;
        }
    }
    Ok(Known::new(&found, &OVER_MOMENTA))
}

/// The sum over `known`, and the change of its limits without every second one from the place
/// `from` on.
fn with_rotation(known: &[(usize, Flux)], from: usize, sum: &Sum) -> (Flux, [f64; LIMITS]) {
    let whole = Flux::added(known, sum);
    let last = known.len() - 1;
    let fewer: Vec<_> = (known.iter().enumerate())
        .filter(|(place, _)| *place < from || (place - from) % 2 == 0 || *place == last)
        .map(|(_, value)| value.clone())
        .collect();
    let fewer = Flux::added(&fewer, sum);
    let change = std::array::from_fn(|first| {
        (narrow(&fewer.windows, first, 3) - narrow(&whole.windows, first, 3)).abs()
    });
    (whole, change)
}

/// The error of a rate that is a number and has one.
fn finite(ln_rate: f64, error: f64) -> Result<f64, SiError> {
    if exp_certified(ln_rate).is_finite() && ln_rate.is_finite() && error.is_finite() {
        Ok(error)
    } else {
        Err(refuse("the sum has no finite rate or error".to_string()))
    }
}

fn nothing_meets() -> SiError {
    refuse("the surfaces have no two states of the same energy".to_string())
}

/// The sum with the coupling of all projections, whose blocks are `blocks`.
fn together(pair: &Pair, blocks: &[Block], top: Top, beta: f64) -> Result<Summed, SiError> {
    if blocks.is_empty() {
        return Err(nothing_meets());
    }
    let known = momenta(&MOMENTA, &|j| turned_together(blocks, j, top, beta))?;
    if known.fluxes.is_empty() {
        return Err(nothing_meets());
    }
    let (flux, rotation) = with_rotation(&known.fluxes, 4, &OVER_MOMENTA);
    if let Some(lost) = known.lost {
        without_gap(flux.log(), lost)?;
    }
    Summed::new(pair, flux, rotation, true, blocks.len() - 1, top, beta)
}

/// The sum over the projections of `blocks` and those between them, with the factor for their
/// coupling.
fn apart(pair: &Pair, blocks: &[Block], top: Top, beta: f64) -> Result<Summed, SiError> {
    let found: Vec<(usize, Option<(Flux, [f64; LIMITS])>, Option<f64>)> = (blocks.par_iter())
        .map(|block| {
            let k = block.projection;
            let list: Vec<usize> = std::iter::once(k)
                .chain(MOMENTA.into_iter().filter(|j| *j > k))
                .collect();
            let own = std::slice::from_ref(block);
            let known = momenta(&list, &|j| turned(own, j, false, top, beta))?;
            let whole =
                (!known.fluxes.is_empty()).then(|| with_rotation(&known.fluxes, 2, &OVER_MOMENTA));
            Ok((k, whole, known.lost))
        })
        .collect::<Result<_, SiError>>()?;
    let fluxes: Vec<(usize, Option<Flux>)> = (found.iter())
        .map(|(k, whole, _)| (*k, whole.as_ref().map(|(flux, _)| flux.clone())))
        .collect();
    let Known {
        fluxes: known,
        lost,
    } = Known::new(&fluxes, &OVER_PROJECTIONS);
    if known.is_empty() {
        return Err(nothing_meets());
    }
    let turning = (found.iter().take(known.len()))
        .filter_map(|(_, whole, _)| Some(whole.as_ref()?.1))
        .fold([0.0; LIMITS], |largest, own| {
            std::array::from_fn(|first| f64::max(largest[first], own[first]))
        });
    let (flux, mut rotation) = with_rotation(&known, 2, &OVER_PROJECTIONS);
    for (own, turning) in rotation.iter_mut().zip(turning) {
        *own += turning;
    }
    let gaps: Vec<(usize, f64)> = (found.iter())
        .filter_map(|(k, _, lost)| Some((*k, (*lost)?)))
        .collect();
    let gaps = (!gaps.is_empty()).then(|| over_projections(&gaps));
    for lost in lost.into_iter().chain(gaps) {
        without_gap(flux.log(), lost)?;
    }
    let largest = known[known.len() - 1].0;
    Summed::new(pair, flux, rotation, false, largest, top, beta)
}

/// The blocks of [`PROJECTIONS`], until the last ones add nothing. Those of one list here are
/// calculated together, because three are too few for the threads.
fn listed_blocks(pair: &Pair, beta: f64) -> Result<Vec<Block>, SiError> {
    let mut blocks: Vec<Block> = Vec::new();
    for groups in [&[0..6][..], &[6..9, 9..12], &[12..PROJECTIONS.len()]] {
        let whole = groups[0].start..groups[groups.len() - 1].end;
        let mut found = pair.blocks(&PROJECTIONS[whole], false)?.into_iter();
        for group in groups {
            blocks.extend(found.by_ref().take(group.len()));
            let ends: Vec<Option<Flux>> = [0, blocks.len().saturating_sub(1)]
                .into_iter()
                .filter_map(|place| blocks.get(place))
                .map(|block| {
                    turned(
                        std::slice::from_ref(block),
                        block.projection,
                        false,
                        pair.top,
                        beta,
                    )
                })
                .collect::<Result<_, _>>()?;
            let open = blocks.len() == group.end;
            let [Some(first), last] = &ends[..] else {
                return Ok(blocks);
            };
            // A last one without a flux can be a gap with others behind it.
            let small = |last: &Flux| exp_certified(last.log() - first.log()) < LAST_SHARE;
            if !open || last.as_ref().is_some_and(small) {
                return Ok(blocks);
            }
        }
    }
    Ok(blocks)
}

/// The blocks with at most [`COUPLED_LEVELS`] levels of a surface, and their highest energy.
fn coupled_blocks(pair: &Pair, beta: f64) -> Result<(Vec<Block>, Top), SiError> {
    let all: Vec<usize> = (0..pair.cosines.len()).collect();
    let mut blocks = pair.blocks(&all, true)?;
    let mut cutoff = pair.top.cutoff;
    for side in 0..2 {
        let mut levels: Vec<f64> = (blocks.iter())
            .flat_map(|block| block.levels[side].iter().copied())
            .collect();
        levels.sort_by(f64::total_cmp);
        cutoff = levels
            .get(COUPLED_LEVELS)
            .map_or(cutoff, |level| level.min(cutoff));
    }
    if cutoff < pair.top.cutoff {
        for block in &mut blocks {
            block.truncate(cutoff);
        }
        let open = |block: &Block| block.levels.iter().all(|levels| !levels.is_empty());
        let count = blocks.iter().take_while(|block| open(block)).count();
        blocks.truncate(count);
    }
    Ok((blocks, pair.top.lowered(cutoff, beta)))
}

/// Highest energy of the small basis of [`compared`], where both surfaces have states below it.
fn compared_cutoff(pair: &Pair) -> Result<f64, SiError> {
    let mut levels: Vec<f64> = (pair.surfaces.iter())
        .flat_map(|surface| surface.energies.iter().copied())
        .collect();
    levels.sort_by(f64::total_cmp);
    let cutoff = levels
        .get(COMPARED_BASIS)
        .copied()
        .unwrap_or(pair.top.cutoff);
    let open = |surface: &Surface| surface.energies.iter().any(|energy| *energy < cutoff);
    if pair.surfaces.iter().all(open) {
        Ok(cutoff)
    } else {
        Err(one_sided())
    }
}

fn one_sided() -> SiError {
    refuse(format!(
        "the lowest {COMPARED_BASIS} stretch states are of one surface, so the coupling of the \
         projections has no estimate"
    ))
}

/// Distance in `ln` of the flux with the factor from that with the coupling of the projections, in
/// a small basis: the larger one of the whole flux and of its part below an energy where that basis
/// has all levels.
fn compared(pair: &Pair, beta: f64) -> Result<f64, SiError> {
    let cutoff = compared_cutoff(pair)?;
    let small = pair.truncated(cutoff, beta);
    let (blocks, top) = coupled_blocks(&small, beta)?;
    if blocks.is_empty() {
        return Err(one_sided());
    }
    let coupled = together(&small, &blocks, top, beta)?;
    let apart = apart(&small, &blocks, top, beta)?;
    let below = (coupled.below - apart.below).abs();
    Ok(below.max((coupled.log - apart.log).abs()))
}

/// Classical weight of the hop in steps of a tenth of `thermal` in the mean energy of both
/// surfaces. The gap changes by much from one point of the grid to the next, so the window for
/// it is wide. Only the shape is used.
fn hops(grid: &Grid, thermal: f64) -> Vec<(f64, f64)> {
    const GAP: f64 = 0.2 * EV_TO_HARTREE;
    let step = 0.1 * thermal;
    let columns = grid.lengths[1].len();
    let mut found = std::collections::BTreeMap::<i64, f64>::new();
    for (values, weight) in grid.values.iter().zip(&grid.weights) {
        for (point, coupling) in values[2].iter().enumerate() {
            let [reactant, product] = [values[0][point], values[1][point]];
            let gap = (product - reactant).abs() / GAP;
            let mean = 0.5 * (reactant + product);
            if mean < grid.wall && gap < 6.0 {
                let area = grid.lengths[0][point / columns] * grid.lengths[1][point % columns];
                *found.entry((mean / step).floor() as i64).or_default() +=
                    weight * (area * coupling).powi(2) * exp_certified(-0.5 * gap * gap);
            }
        }
    }
    (found.into_iter())
        .map(|(place, weight)| ((place as f64 + 0.5) * step, weight))
        .collect()
}

/// Classical weight of the reactant in steps of a tenth of `thermal` in its energy.
fn rests(grid: &Grid, thermal: f64) -> Vec<(f64, f64)> {
    let step = 0.1 * thermal;
    let columns = grid.lengths[1].len();
    let mut found = std::collections::BTreeMap::<i64, f64>::new();
    for (values, weight) in grid.values.iter().zip(&grid.weights) {
        for (point, energy) in values[0].iter().enumerate() {
            if *energy < grid.wall {
                let area = grid.lengths[0][point / columns] * grid.lengths[1][point % columns];
                *found.entry((energy / step).floor() as i64).or_default() += weight * area * area;
            }
        }
    }
    (found.into_iter())
        .map(|(place, weight)| ((place as f64 + 0.5) * step, weight))
        .collect()
}

/// `ln` of a flux for windows of the width zero, from the straight line through `count` widths
/// from the place `from` on.
fn narrow(windows: &[f64; WINDOWS.len()], from: usize, count: usize) -> f64 {
    let squares: Vec<f64> = WINDOWS[from..from + count].iter().map(|w| w * w).collect();
    let windows = &windows[from..from + count];
    let mean = |values: &[f64]| exact_sum_f64(values) / count as f64;
    let (x, y) = (mean(&squares), mean(windows));
    let slope = exact_sum_f64(
        &squares
            .iter()
            .zip(windows)
            .map(|(square, value)| (square - x) * (value - y))
            .collect::<Vec<_>>(),
    ) / exact_sum_f64(
        &squares
            .iter()
            .map(|square| (square - x).powi(2))
            .collect::<Vec<_>>(),
    );
    y - slope * x
}

/// The limit of narrow windows from the three widths that agree best with what is around them.
struct Limit {
    /// Place of the first width in [`WINDOWS`].
    first: usize,
    log: f64,
    /// See [`StateSumError`].
    windows: f64,
    grid: f64,
}

impl Limit {
    fn new(fine: &Summed, coarse: &Summed) -> Self {
        let pass = fine.first_pass.filter(FirstPass::settles);
        let of = |first: usize| {
            let log = fine.limits[first];
            let beside = [first.checked_sub(1), Some(first + 1)]
                .into_iter()
                .flatten();
            let beside = beside
                .filter_map(|other| fine.limits.get(other))
                .map(|other| (other - log).abs())
                .fold(pass.map_or(0.0, |pass| pass.distance(log)), f64::max);
            Self {
                first,
                log,
                windows: (log - fine.fewer[first]).abs() + beside,
                grid: (log - coarse.limits[first]).abs(),
            }
        };
        (0..LIMITS)
            .map(of)
            .min_by(|a, b| a.spread().total_cmp(&b.spread()))
            .expect("there are widths")
    }

    fn spread(&self) -> f64 {
        self.windows + self.grid
    }
}

/// One calculation, added over the angular momenta and their projections.
struct Summed {
    /// With the narrowest windows.
    log: f64,
    /// `ln` of the flux from each three of [`WINDOWS`] that follow each other, and from the first
    /// two of them.
    limits: [f64; LIMITS],
    fewer: [f64; LIMITS],
    cutoff: f64,
    /// For each of `limits`.
    rotation: [f64; LIMITS],
    projections: f64,
    /// Whether the levels have the coupling of the projections.
    coupled: bool,
    largest: usize,
    /// `ln` of the flux below the first energy of [`Top::marks`].
    below: f64,
    /// For a bound product.
    first_pass: Option<FirstPass>,
}

impl Summed {
    fn new(
        pair: &Pair,
        flux: Flux,
        rotation: [f64; LIMITS],
        coupled: bool,
        largest: usize,
        top: Top,
        beta: f64,
    ) -> Result<Self, SiError> {
        let log = flux.log();
        let below = flux
            .below
            .map(|below| exp_certified(below - flux.windows[MIDDLE]));
        if below[0] < LAST_SHARE {
            return Err(refuse(
                "almost no states that meet are below the highest complete level".to_string(),
            ));
        }
        // The levels between the mark and the cutoff can add by chance what is missing above, so
        // the error is that of the whole part above the mark.
        let above = -ln_certified(pair.classical_share(top, below, beta));
        let tail = ln_certified(below[0]) + above;
        let factor = flux.windows[MIDDLE] - flux.apart;
        let limits =
            |count: usize| std::array::from_fn(|first| narrow(&flux.windows, first, count) + tail);
        Ok(Self {
            log: log + tail,
            limits: limits(3),
            fewer: limits(2),
            cutoff: TAIL_ERROR * tail.abs().max(above),
            rotation,
            projections: if coupled { 0.0 } else { factor.abs() },
            coupled,
            largest,
            below: flux.below[0],
            first_pass: pair.bound.then(|| {
                let pass = flux.strengths.first_pass(beta);
                FirstPass {
                    log: pass.log + tail,
                    ..pass
                }
            }),
        })
    }
}

/// `ln` of the sum over the projections. A value between two of `known` is on the straight line
/// along the square of the projection.
fn over_projections(known: &[(usize, f64)]) -> f64 {
    let mut terms = Vec::new();
    let mut add = |k: usize, log: f64| {
        terms.push(log + if k == 0 { 0.0 } else { std::f64::consts::LN_2 });
    };
    for pair in known.windows(2) {
        let [(from, low), (to, high)] = [pair[0], pair[1]];
        for k in from..to {
            let share = (k * k - from * from) as f64 / (to * to - from * from) as f64;
            add(k, low + share * (high - low));
        }
    }
    if let Some((k, log)) = known.last() {
        add(*k, *log);
    }
    log_sum_exp_certified(&terms)
}

/// The sum with the coupling of the projections where it fits, or as `coupled` says.
fn whole_sum(pair: &Pair, beta: f64, coupled: Option<bool>) -> Result<Summed, SiError> {
    let basis: usize = pair
        .surfaces
        .iter()
        .map(|surface| surface.energies.len())
        .sum();
    if coupled.unwrap_or(basis <= COUPLED_BASIS) {
        let (blocks, top) = coupled_blocks(pair, beta)?;
        if top.above >= LEAST_COUPLED || coupled == Some(true) {
            return together(pair, &blocks, top, beta);
        }
    }
    if coupled.is_none() {
        compared_cutoff(pair)?;
    }
    apart(pair, &listed_blocks(pair, beta)?, pair.top, beta)
}

impl ThreeAtoms<'_> {
    /// Both states from the minimum of the reactant, and the coupling. Atoms on top of each
    /// other and energies that are no number are above every wall.
    fn at(&self, geometries: &[[f64; 9]]) -> Result<Vec<[f64; 3]>, SiError> {
        let open = |x: &[f64; 9]| {
            [[0, 1], [1, 2], [2, 0]].iter().all(|[a, b]| {
                let square: f64 = (0..3).map(|k| (x[3 * a + k] - x[3 * b + k]).powi(2)).sum();
                square >= CLOSEST * CLOSEST
            })
        };
        let asked: Vec<[f64; 9]> = geometries.iter().filter(|x| open(x)).copied().collect();
        let mut answers = (self.states)(&asked)?.into_iter();
        let own = |x| {
            let found = if open(x) { answers.next() } else { None };
            let found = found.filter(|values| values.iter().all(|value| value.is_finite()));
            found.map_or(
                [f64::INFINITY, f64::INFINITY, 0.0],
                |[reactant, product, coupling]| {
                    [reactant - self.zero, product - self.zero, coupling]
                },
            )
        };
        Ok(geometries.iter().map(own).collect())
    }

    /// Minima of the reactant that differ by the numbers of equal atoms only.
    fn wells(&self) -> Result<usize, SiError> {
        let distance = |a: usize, b: usize| {
            let x = self.minimum;
            (0..3)
                .map(|k| (x[3 * a + k] - x[3 * b + k]).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        let shape =
            |order: [usize; 3]| [[0, 1], [1, 2], [2, 0]].map(|[a, b]| distance(order[a], order[b]));
        let mut shapes = vec![shape([0, 1, 2])];
        for order in [[1, 0, 2], [0, 2, 1], [2, 1, 0], [1, 2, 0], [2, 0, 1]] {
            if !(0..3).all(|k| self.elements[k] == self.elements[order[k]]) {
                continue;
            }
            let own = shape(order);
            let known = shapes
                .iter()
                .any(|known| known.iter().zip(&own).all(|(a, b)| (a - b).abs() < 1e-3));
            if known {
                continue;
            }
            let same = (0..3).all(|k| (self.masses[k] / self.masses[order[k]] - 1.0).abs() < 1e-6);
            if !same {
                return Err(refuse(
                    "isotopes on other places are a second reactant, which the partition \
                     function does not have"
                        .to_string(),
                ));
            }
            shapes.push(own);
        }
        Ok(shapes.len())
    }

    /// `ln` of the partition function of the reactant from its minimum, without the motion of
    /// the centre of mass: harmonic vibrations and a rigid classical rotor.
    fn log_partition(&self, beta: f64) -> Result<f64, SiError> {
        let total: f64 = self.masses.iter().sum();
        let centre = [0, 1, 2].map(|k| {
            (0..3)
                .map(|atom| self.masses[atom] * self.minimum[3 * atom + k])
                .sum::<f64>()
                / total
        });
        let mut tensor = [0.0; 9];
        for (atom, mass) in self.masses.iter().enumerate() {
            let at = [0, 1, 2].map(|k| self.minimum[3 * atom + k] - centre[k]);
            let square: f64 = at.iter().map(|x| x * x).sum();
            for k in 0..3 {
                for l in 0..3 {
                    let own = if k == l { square } else { 0.0 };
                    tensor[3 * k + l] += mass * (own - at[k] * at[l]);
                }
            }
        }
        let moments = linalg::eigvalsh_values(&tensor, 3)?;
        let turn = |moment: f64| ln_certified(2.0 * moment / beta);
        // Four vibrations are those of a linear molecule.
        let rotation = if self.frequencies.len() == 4 {
            turn(moments[2])
        } else {
            0.5 * (ln_certified(std::f64::consts::PI)
                + moments.iter().map(|moment| turn(*moment)).sum::<f64>())
        };
        let vibrations = self.frequencies.iter().map(|frequency| {
            let half = 0.5 * beta * frequency;
            -half - ln_certified(-(-2.0 * half).exp_m1())
        });
        Ok(rotation + exact_sum_f64(&vibrations.collect::<Vec<_>>()))
    }

    /// Highest state of a calculation: above the crossing by the zero-point energy of the
    /// reactant, of which the crossing has less, and by the thermal energy.
    fn cutoff(&self, beta: f64, above: f64) -> Result<f64, SiError> {
        let x: [f64; 9] = self
            .crossing
            .try_into()
            .map_err(|_| refuse("a molecule that has not three atoms".to_string()))?;
        let [reactant, product, _] = self.at(&[x])?[0];
        let zero_point = 0.5 * exact_sum_f64(self.frequencies);
        Ok(reactant.max(product).max(0.0) + zero_point + above / beta)
    }

    /// The grid ends `longer` bohr later in `R` and in `r`.
    fn region(&self, beta: f64, longer: [f64; 2]) -> Result<Region, SiError> {
        const STEP: f64 = 0.2;
        const FARTHEST: f64 = 14.0;
        let jacobi = Jacobi::best(self.masses, self.crossing);
        let wall = self.cutoff(beta, FINE.above)? + FINE.wall;
        let angles = gauss_legendre_rule(12)?;
        let lengths: Vec<f64> = (2..)
            .map(|k| k as f64 * STEP)
            .take_while(|x| *x < FARTHEST)
            .collect();
        let n = lengths.len();
        let mut lowest = [vec![f64::INFINITY; n], vec![f64::INFINITY; n]];
        let mut hops = [vec![0.0; n], vec![0.0; n]];
        let mut energies = Vec::with_capacity(n * n);
        let mut geometries = Vec::with_capacity(n * n * angles.nodes.len());
        for far in &lengths {
            for near in &lengths {
                let turned = angles.nodes.iter();
                geometries.extend(turned.map(|cosine| jacobi.geometry([*far, *near], *cosine)));
            }
        }
        let mut values = self.at(&geometries)?.into_iter();
        for (i, far) in lengths.iter().enumerate() {
            for (j, near) in lengths.iter().enumerate() {
                let mut low = f64::INFINITY;
                for (weight, own) in angles.weights.iter().zip(&mut values) {
                    let [reactant, product, coupling] = own;
                    low = low.min(reactant).min(product);
                    let above = beta * reactant.max(product);
                    if above < 600.0 {
                        let hop = (coupling * far * near).powi(2) * weight * exp_certified(-above);
                        hops[0][i] += hop;
                        hops[1][j] += hop;
                    }
                }
                lowest[0][i] = lowest[0][i].min(low);
                lowest[1][j] = lowest[1][j].min(low);
                energies.push(low);
            }
        }
        let start = jacobi.lengths(self.minimum);
        let mut ranges = [[0.0; 2]; 2];
        for k in 0..2 {
            let total: f64 = hops[k].iter().sum();
            if total.is_nan() || total <= 0.0 {
                return Err(refuse("the surfaces do not meet".to_string()));
            }
            let mut beyond = 0.0;
            let last = (0..n)
                .rev()
                .find(|&i| {
                    beyond += hops[k][i];
                    beyond > 1e-3 * total
                })
                .unwrap_or(n - 1);
            let first = (0..n).find(|&i| lowest[k][i] < wall).unwrap_or(0);
            ranges[k] = [
                (lengths[first] - STEP).max(0.5 * STEP),
                lengths[last].max(start[k] - 1.0),
            ];
        }
        let inside = |k: usize, i: usize| lengths[i] <= ranges[k][1] + FINE.margin + longer[k];
        let bottom = (0..n * n)
            .filter(|p| inside(0, p / n) && inside(1, p % n))
            .map(|p| energies[p])
            .fold(f64::INFINITY, f64::min);
        Ok(Region {
            jacobi,
            ranges,
            bottom,
            longer,
        })
    }

    fn grid(&self, region: &Region, cutoff: f64, own: &Resolution) -> Result<Grid, SiError> {
        let jacobi = &region.jacobi;
        let wall = cutoff + own.wall;
        let steps = [0, 1].map(|k| {
            let momentum = (2.0 * jacobi.reduced[k] * (wall - region.bottom)).sqrt();
            own.steps[k] * std::f64::consts::PI / momentum
        });
        let lengths = [0, 1].map(|k| {
            let [first, last] = region.ranges[k];
            let count =
                ((last + own.margin + region.longer[k] - first) / steps[k]).ceil() as usize + 1;
            (0..count)
                .map(|i| first + i as f64 * steps[k])
                .collect::<Vec<f64>>()
        });
        let [far, near] = jacobi.moments([region.ranges[0][1], region.ranges[1][1]]);
        let inertia = far * near / (far + near);
        let largest = (2.0 * inertia * (cutoff - region.bottom)).sqrt();
        let nodes = (own.nodes * largest).ceil() as usize + 3;
        let points = lengths[0].len() * lengths[1].len();
        if points * nodes > LARGEST_GRID {
            return Err(refuse(format!(
                "a grid of {} geometries is too large, and at most {LARGEST_GRID} are taken",
                points * nodes
            )));
        }
        let rule = gauss_legendre_rule(nodes)?;
        let mut values = Vec::with_capacity(nodes);
        for cosine in &rule.nodes {
            let mut at: [Vec<f64>; 3] = Default::default();
            let line = |far: &f64| {
                let far = *far;
                (lengths[1].iter()).map(move |near| jacobi.geometry([far, *near], *cosine))
            };
            let geometries: Vec<[f64; 9]> = lengths[0].iter().flat_map(line).collect();
            for point in self.at(&geometries)? {
                for (values, value) in at.iter_mut().zip(point) {
                    values.push(value);
                }
            }
            values.push(at);
        }
        Ok(Grid {
            lengths,
            steps,
            cosines: rule.nodes,
            weights: rule.weights,
            values,
            wall,
        })
    }

    fn pair(&self, region: &Region, beta: f64, own: &Resolution) -> Result<Pair, SiError> {
        let cutoff = self.cutoff(beta, own.above)?;
        let jacobi = &region.jacobi;
        let grid = self.grid(region, cutoff, own)?;
        let needed = grid.count(jacobi, cutoff - (own.above - own.least).max(0.0) / beta);
        if needed > HOPELESS * LARGEST_BASIS as f64 {
            return Err(refuse(format!(
                "about {needed:.0} stretch states are needed, and at most {LARGEST_BASIS} are taken"
            )));
        }
        let mut surfaces = [
            Surface::new(&grid, 0, jacobi, cutoff + own.spare)?,
            Surface::new(&grid, 1, jacobi, cutoff + own.spare)?,
        ];
        let mut levels: Vec<f64> = (surfaces.iter())
            .flat_map(|surface| surface.energies.iter().copied())
            .collect();
        levels.sort_by(f64::total_cmp);
        let cutoff = (levels.get(LARGEST_BASIS)).map_or(cutoff, |level| level.min(cutoff));
        let above = own.above - beta * (self.cutoff(beta, own.above)? - cutoff);
        if above < own.least {
            return Err(refuse(format!(
                "{} stretch states are needed, and at most {LARGEST_BASIS} are taken",
                levels.len()
            )));
        }
        let least = levels.partition_point(|level| *level < cutoff);
        let basis = (levels.get(least.max(COUPLED_BASIS)))
            .map_or(cutoff + own.spare, |level| level.min(cutoff + own.spare));
        for surface in &mut surfaces {
            surface.truncate(basis);
            surface.turning(&grid, jacobi);
        }
        let counts = surfaces.each_ref().map(|surface| surface.energies.len());
        let columns = grid.lengths[1].len();
        let coupling = |coupled: bool| {
            let mut whole = Array2::zeros((counts[0], counts[1]));
            for (node, values) in grid.values.iter().enumerate() {
                let [from, to] = surfaces
                    .each_ref()
                    .map(|surface| surface.first[node]..surface.first[node + 1]);
                let mut right = surfaces[1].states.slice(s![.., to.clone()]).to_owned();
                for (point, mut row) in right.rows_mut().into_iter().enumerate() {
                    let lengths = [
                        grid.lengths[0][point / columns],
                        grid.lengths[1][point % columns],
                    ];
                    let [far, near] = jacobi.moments(lengths);
                    let ratio = near / far;
                    // The classical flux with the coupling of the projections over that without it is
                    // the square root of this, and the flux has the square of the matrix element.
                    let factor = (1.0 + ratio) * (1.0 + ratio * grid.cosines[node].powi(2));
                    let power = if coupled { factor.powf(0.25) } else { 1.0 };
                    row *= power * values[2][point];
                }
                let left = surfaces[0].states.slice(s![.., from.clone()]);
                whole.slice_mut(s![from, to]).assign(&left.t().dot(&right));
            }
            whole
        };
        let couplings = [coupling(true), coupling(false)];
        let hops = hops(&grid, 1.0 / beta);
        let rests = rests(&grid, 1.0 / beta);
        let ends = grid.open(&[0], cutoff) == [false; 2];
        let minima = ends.then(|| grid.minima(cutoff));
        Ok(Pair {
            surfaces,
            couplings,
            hops,
            rests,
            top: Top { cutoff, above },
            geometries: grid.values.len() * grid.values[0][0].len(),
            lowest: grid.lowest(jacobi),
            open: grid.open(&[0, 1], cutoff),
            bound: grid.open(&[1], cutoff) == [false; 2],
            minima,
            cosines: grid.cosines,
            weights: grid.weights,
        })
    }

    /// The flux on a grid that is `longer`. A sum before it had the projections coupled or not,
    /// and this one has to be the same.
    fn sum_on(&self, beta: f64, longer: [f64; 2], before: Option<bool>) -> Result<Found, SiError> {
        let region = self.region(beta, longer)?;
        let fine = self.pair(&region, beta, &FINE)?;
        let counts = fine
            .surfaces
            .each_ref()
            .map(|surface| surface.energies.len());
        if before.is_some() && counts[0] + counts[1] > LONGER_BASIS {
            return Err(refuse(format!(
                "a longer grid has more than {LONGER_BASIS} stretch states"
            )));
        }
        let sum = whole_sum(&fine, beta, before)?;
        let coarse = Resolution {
            above: COARSE.above.min(fine.top.above - 1.0),
            least: 0.0,
            ..COARSE
        };
        let coarse = self.pair(&region, beta, &coarse)?;
        let (other, compared) = rayon::join(
            || whole_sum(&coarse, beta, Some(sum.coupled)),
            || (!sum.coupled).then(|| compared(&fine, beta)).transpose(),
        );
        Ok(Found {
            limit: Limit::new(&sum, &other?),
            // The difference in a small basis can be near zero by chance, so the size of the factor
            // counts too.
            projections: sum.projections.max(compared?.unwrap_or(0.0)),
            sum,
            counts,
            pairs: [fine, coarse],
        })
    }

    /// `ln` of the partition function of the reactant. It is from the levels where the reactant has
    /// no more minima than the images of the given one. Images that are close together are fewer
    /// minima, and the harmonic one would count each. With another isomer it is the harmonic one
    /// with the factor of a reactant that is almost `straight`.
    fn partition(
        &self,
        [fine, coarse]: &[Pair; 2],
        beta: f64,
        straight: Option<AlmostStraight>,
    ) -> Result<Partition, SiError> {
        let wells = self.wells()?;
        let own = straight.unwrap_or_default();
        let harmonic = self.log_partition(beta)? + ln_certified(wells as f64) + own.ln_factor;
        let [levels, other] =
            [fine, coarse].map(|pair| pair.reactant_levels()?.log_partition(beta));
        // The grid does not see a low barrier between two minima, so the lowest energy counts too.
        let is_lowest = -beta * fine.lowest.0 <= ln_certified(DOUBTFUL_FACTOR);
        let has_no_isomer =
            is_lowest && (fine.minima).is_some_and(|count| (1..=wells).contains(&count));
        let from_levels = levels?.zip(other?).map(|((log, above), (other, _))| {
            let error = (log - other).abs() + TAIL_ERROR * above;
            (log, error)
        });
        Ok(match from_levels {
            Some((log, error)) if has_no_isomer => Partition {
                log,
                error,
                of_levels: true,
                straight: None,
            },
            other => Partition {
                log: harmonic,
                error: own.ln_error
                    + other.map_or(0.0, |(log, error)| (log - harmonic).abs() + error),
                of_levels: false,
                straight,
            },
        })
    }

    /// The rate at the inverse temperature `beta`. A reactant that is almost `straight` has a
    /// factor for its harmonic partition function.
    pub(super) fn rate(
        &self,
        beta: f64,
        straight: Option<AlmostStraight>,
    ) -> Result<StateSum, SiError> {
        self.wells()?;
        let mut found = self.sum_on(beta, [0.0; 2], None)?;
        let partition = self.partition(&found.pairs, beta, straight)?;
        let (mut length, mut longer_bohr) = (0.0, 0.0);
        for longer in LONGER {
            let open = found.pairs[0].open;
            if found.limit.spread() <= STEADY || open == [false; 2] {
                break;
            }
            let ways = open.map(|open| if open { longer } else { 0.0 });
            // A longer grid that is too large leaves the rate of the shorter one.
            let Ok(next) = self.sum_on(beta, ways, Some(found.sum.coupled)) else {
                break;
            };
            length = (next.limit.log - found.limit.log).abs();
            longer_bohr = longer;
            found = next;
        }
        let Found {
            limit,
            sum,
            projections,
            counts,
            pairs: [fine, _],
        } = found;
        let error = StateSumError {
            windows: limit.windows,
            grid: limit.grid,
            length,
            partition: partition.error,
            cutoff: sum.cutoff,
            rotation: sum.rotation[limit.first],
            projections,
            least: LEAST_ERROR,
        };
        let rate = |log: f64| log - partition.log - ln_certified(AU_TIME_S);
        let first_pass =
            (sum.first_pass.as_ref()).map(|pass| PassRecord::new(pass, rate, rate(limit.log)));
        let unsettled = first_pass.as_ref().filter(|pass| !pass.settles);
        let ln_rate = unsettled.map_or(rate(limit.log), |pass| pass.ln_rate);
        let ln_rate_error = Some(finite(ln_rate, error.total())?).filter(|_| unsettled.is_none());
        Ok(StateSum {
            ln_rate,
            ln_rate_error,
            error,
            first_pass,
            basis: counts,
            cutoff_ev: fine.top.cutoff / EV_TO_HARTREE,
            coupled_projections: sum.coupled,
            largest_projection: sum.largest,
            geometries: fine.geometries,
            widths_mev: std::array::from_fn(|k| 1e3 * WINDOWS[limit.first + k] / EV_TO_HARTREE),
            longer_bohr,
            reactant_levels: partition.of_levels,
            reactant: partition.straight,
            lowest: fine.lowest,
        })
    }
}

/// The flux on one grid, fine and coarse.
struct Found {
    limit: Limit,
    sum: Summed,
    projections: f64,
    /// Stretch states of the reactant and of the product.
    counts: [usize; 2],
    pairs: [Pair; 2],
}

/// The partition function of the reactant in a rate.
struct Partition {
    log: f64,
    error: f64,
    of_levels: bool,
    straight: Option<AlmostStraight>,
}

#[cfg(test)]
mod tests {
    use super::*;

    const AMU: f64 = 1822.8885;
    const KELVIN: f64 = 3.166_811_563_455_6e-6;

    /// Bond lengths and the cosine of the angle at the second atom.
    fn internal(x: &[f64; 9]) -> [f64; 3] {
        let bond = |atom: usize| [0, 1, 2].map(|k| x[3 * atom + k] - x[3 + k]);
        let dot = |a: [f64; 3], b: [f64; 3]| (0..3).map(|k| a[k] * b[k]).sum::<f64>();
        let (u, w) = (bond(0), bond(2));
        let (a, b) = (dot(u, u).sqrt(), dot(w, w).sqrt());
        [a, b, dot(u, w) / (a * b)]
    }

    /// Two bent molecules whose coupling is zero next to the crossing.
    fn bent(x: &[[f64; 9]]) -> Result<Vec<[f64; 3]>, SiError> {
        let at = |x: &[f64; 9]| {
            let [a, b, z] = internal(x);
            let bend = 0.03 * (z + 0.3).powi(2);
            [
                0.1 * (a - 1.9).powi(2) + 0.15 * (b - 2.2).powi(2) + bend,
                -0.005 + 0.1 * (a - 2.3).powi(2) + 0.15 * (b - 2.3).powi(2) + bend,
                1e-3 * (a - 2.1),
            ]
        };
        Ok(x.iter().map(at).collect())
    }

    fn place(a: f64, b: f64) -> [f64; 9] {
        let z: f64 = -0.3;
        let sine = (1.0 - z * z).sqrt();
        [a * sine, 0.0, a * z, 0.0, 0.0, 0.0, 0.0, 0.0, b]
    }

    fn with_the_bent_molecule<T>(run: impl FnOnce(&ThreeAtoms) -> T) -> T {
        let elements = ["C", "O", "S"].map(String::from);
        let frequencies = [630.243_540_93, 1_521.338_211_81, 2_111.656_071]
            .map(|wavenumber| wavenumber * 4.556_335_252_912e-6);
        run(&ThreeAtoms {
            elements: &elements,
            masses: [1.5, 6.0, 8.0].map(|mass| mass * AMU),
            minimum: &place(1.9, 2.2),
            crossing: &place(1.9 + 1.0 / 7.0, 2.2 + 1.0 / 28.0),
            frequencies: &frequencies,
            zero: 0.0,
            states: &bent,
        })
    }

    /// The zero of the coupling ends the first pass early, and what has passed then does not stay,
    /// although it changes little up to twice this time. The size of the first pass is from the
    /// levels of a separate program. The limit of the narrow windows is that of another one with a
    /// finer grid, a higher cutoff and more states of the stretches: 21.57884 over the harmonic
    /// partition function, and that of the levels is higher by 0.03157.
    #[test]
    fn a_coupling_with_a_zero_has_the_first_pass_and_the_limit_of_other_programs() {
        let beta = 1.0 / (KELVIN * 600.0);
        let (found, limit) = with_the_bent_molecule(|molecule| {
            let region = molecule.region(beta, [0.0; 2]).unwrap();
            let pairs = [FINE, COARSE].map(|own| molecule.pair(&region, beta, &own).unwrap());
            let partition = molecule.partition(&pairs, beta, None).unwrap();
            let sum = whole_sum(&pairs[0], beta, None).unwrap();
            let limit = sum.limits[0] - partition.log - ln_certified(AU_TIME_S);
            (molecule.rate(beta, None).unwrap(), limit)
        });
        assert!((limit - 21.547_27).abs() < 0.2, "{limit}");
        let pass = found.first_pass.as_ref().unwrap();
        println!("{limit} {pass:?}");
        assert!((pass.ln_rate - 23.870).abs() < 0.1, "{pass:?}");
        assert!(
            (pass.time_fs - 3.5).abs() < 1.0 && !pass.settles,
            "{pass:?}"
        );
        assert!(found.coupled_projections && found.error.projections == 0.0);
        assert!(found.reactant_levels && found.reactant.is_none());
    }

    /// Two bent molecules of which none comes apart.
    fn bound(x: &[[f64; 9]]) -> Result<Vec<[f64; 3]>, SiError> {
        let at = |x: &[f64; 9]| {
            let [a, b, z] = internal(x);
            let (mean, difference) = (0.5 * (a + b), (a - b).powi(2));
            let bend = 0.03 * (z + 0.2).powi(2);
            [
                0.15 * (mean - 2.3).powi(2) + 0.06 * difference + bend,
                0.003 + 0.15 * (mean - 2.75).powi(2) + 0.075 * difference + bend,
                2e-4,
            ]
        };
        Ok(x.iter().map(at).collect())
    }

    /// The levels of light atoms in a bound product lie far apart, and what has passed goes back.
    /// The other values are from the levels of a separate program with a classical rotation: the
    /// size of the first pass, its time, and what is left of it at the least up to twice the time.
    #[test]
    fn a_light_bound_product_has_no_sharp_rate() {
        let elements = ["O", "S", "O"].map(String::from);
        let frequencies = [592.300_872, 1_532.254_49, 2_004.130_941]
            .map(|wavenumber| wavenumber * 4.556_335_252_912e-6);
        let place = |bond: f64| {
            let (sine, cosine) = (0.96_f64.sqrt() * bond, -0.2 * bond);
            [sine, 0.0, cosine, 0.0, 0.0, 0.0, 0.0, 0.0, bond]
        };
        let molecule = ThreeAtoms {
            elements: &elements,
            masses: [2.0, 9.0, 2.0].map(|mass| mass * AMU),
            minimum: &place(2.3),
            crossing: &place(2.547_222),
            frequencies: &frequencies,
            zero: 0.0,
            states: &bound,
        };
        let found = molecule.rate(1.0 / (KELVIN * 400.0), None).unwrap();
        let pass = found.first_pass.as_ref().unwrap();
        assert!((pass.ln_rate - 22.581).abs() < 0.1, "{found:?}");
        assert!((pass.time_fs - 14.75).abs() < 1.0, "{found:?}");
        assert!((pass.passed[0] - 0.051).abs() < 0.05, "{found:?}");
        assert!(!pass.settles && !found.is_sure());
        assert_eq!((found.ln_rate, found.ln_rate_error), (pass.ln_rate, None));
        let warning = found.warning().unwrap();
        assert!(
            warning.contains("no sharp rate is defined") && warning.contains("first pass of 1"),
            "{warning}"
        );
    }

    /// Terms on a straight line between the known ones have the sum over all of them.
    #[test]
    fn the_factors_of_a_sum_hold_for_terms_on_a_line() {
        let known = [0, 1, 2, 4, 7, 11];
        let sum = |factors: Vec<f64>, term: &dyn Fn(usize) -> f64| {
            let terms = factors.iter().zip(known).map(|(own, k)| own * term(k));
            terms.sum::<f64>()
        };
        let turns = |j: usize| (2 * j + 1) as f64;
        let line = |square: usize| 300.0 - 2.0 * square as f64;
        let momenta = sum((OVER_MOMENTA.factors)(&known), &|j| {
            turns(j) * line(j * (j + 1))
        });
        let expected: f64 = (0..=11).map(|j| turns(j).powi(2) * line(j * (j + 1))).sum();
        assert!((momenta / expected - 1.0).abs() < 1e-12);
        let projections = sum((OVER_PROJECTIONS.factors)(&known), &|k| line(k * k));
        let both: f64 = (1..=11).map(|k| 2.0 * line(k * k)).sum();
        assert!((projections / (line(0) + both) - 1.0).abs() < 1e-12);
    }

    /// The levels of the other program have the coupling of all projections too.
    #[test]
    fn the_partition_function_of_the_levels_is_that_of_another_program() {
        for (temperature, expected) in [(300.0, -3.904_83), (600.0, 2.449_33)] {
            let beta = 1.0 / (KELVIN * temperature);
            let found = with_the_bent_molecule(|molecule| {
                let region = molecule.region(beta, [0.0; 2]).unwrap();
                let pairs = [FINE, COARSE].map(|own| molecule.pair(&region, beta, &own).unwrap());
                molecule.partition(&pairs, beta, None).unwrap()
            });
            let difference = (found.log - expected).abs();
            println!("{temperature}: {difference} {}", found.error);
            assert!(found.of_levels && found.error < 0.1);
            assert!(difference < found.error, "{difference} {}", found.error);
        }
    }

    /// The reactant has a second minimum below the energy of the levels.
    fn two_minima(x: &[[f64; 9]]) -> Result<Vec<[f64; 3]>, SiError> {
        let mut found = bent(x)?;
        for (x, energies) in x.iter().zip(&mut found) {
            let [a, b, z] = internal(x);
            let other = 0.004 + 0.1 * (a - 2.7).powi(2) + 0.15 * (b - 2.2).powi(2);
            energies[0] = energies[0].min(other + 0.03 * (z + 0.3).powi(2));
        }
        Ok(found)
    }

    #[test]
    fn a_reactant_with_a_second_minimum_keeps_its_harmonic_partition_function() {
        let beta = 1.0 / (KELVIN * 300.0);
        with_the_bent_molecule(|molecule| {
            let molecule = ThreeAtoms {
                states: &two_minima,
                ..*molecule
            };
            let region = molecule.region(beta, [0.0; 2]).unwrap();
            let pairs = [(); 2].map(|()| molecule.pair(&region, beta, &COARSE).unwrap());
            assert_eq!(pairs[0].minima, Some(2));
            let found = molecule.partition(&pairs, beta, None).unwrap();
            assert!(!found.of_levels);
            assert_eq!(found.log, molecule.log_partition(beta).unwrap());
            let levels = pairs[0].reactant_levels().unwrap();
            let (levels, _) = levels.log_partition(beta).unwrap().unwrap();
            let distance = (levels - found.log).abs();
            assert!(distance > 0.01 && found.error >= distance, "{distance}");
        });
    }

    /// The bonds are equal but for two shallow wells in their difference, which are images.
    fn meeting_wells(x: &[[f64; 9]]) -> Result<Vec<[f64; 3]>, SiError> {
        let at = |x: &[f64; 9]| {
            let [a, b, z] = internal(x);
            let (mean, apart) = (0.5 * (a + b), a - b);
            let bend = 0.04 * (z + 0.3).powi(2);
            let rest = 1.49_f64.sqrt() * 0.05;
            let well = (apart * apart + 0.035_f64.powi(2)).sqrt() - rest;
            [
                0.15 * (mean - 2.4).powi(2) + 0.0745 * well * well + bend,
                0.003 + 0.15 * (mean - 2.8).powi(2) + 0.075 * apart * apart + bend,
                2e-4,
            ]
        };
        Ok(x.iter().map(at).collect())
    }

    /// The barrier between the two wells is 0.05 k_BT, and two harmonic wells have 1.6 times the
    /// partition function of the levels. The other value is from the levels at `J = 0` of a separate
    /// program in other coordinates, times the classical rotation.
    #[test]
    fn wells_that_have_met_are_not_counted_twice() {
        let elements = ["O", "S", "O"].map(String::from);
        let beta = 1.0 / (KELVIN * 300.0);
        let molecule = ThreeAtoms {
            elements: &elements,
            masses: [2.0, 7.0, 2.0].map(|mass| mass * AMU),
            minimum: &place(2.425, 2.375),
            crossing: &place(2.65, 2.6),
            frequencies: &[657.940, 1_550.321, 1_903.355].map(|own| own * 4.556_335_252_912e-6),
            zero: 0.0,
            states: &meeting_wells,
        };
        assert_eq!(molecule.wells().unwrap(), 2);
        let region = molecule.region(beta, [0.0; 2]).unwrap();
        let pairs = [FINE, COARSE].map(|own| molecule.pair(&region, beta, &own).unwrap());
        let found = molecule.partition(&pairs, beta, None).unwrap();
        assert!(found.of_levels, "{:?}", pairs[0].minima);
        let harmonic = molecule.log_partition(beta).unwrap() + std::f64::consts::LN_2;
        assert!((found.log + 3.503).abs() < 0.02, "{}", found.log);
        assert!(harmonic - found.log > 0.45, "{harmonic}");
    }

    /// Two straight molecules of which the second one comes apart.
    fn straight(x: &[[f64; 9]]) -> Result<Vec<[f64; 3]>, SiError> {
        let at = |x: &[f64; 9]| {
            let [a, b, z] = internal(x);
            let bond = 0.5 * 0.866_357 * (b - 2.119_786).powi(2);
            let other = 0.5 * 0.834_929 * (b - 2.149_888).powi(2);
            let (stretched, bend) = (a - 2.406_333, 1.0 + z);
            let near = stretched * (-stretched * stretched).exp();
            [
                0.136_981 * (1.0 - (-1.024_069 * (a - 1.985_925)).exp()).powi(2)
                    + bond
                    + (0.050_023 + 0.002_591 * bend + 0.005_861 * near) * bend,
                0.022_547 * ((-1.244_156 * stretched).exp() - 1.0)
                    + 0.006_368
                    + other
                    + (0.084_688 + 0.056_917 * bend + 0.030_579 * near) * bend,
                4.556_335e-6
                    * (-1.036_245 * (a - 2.289_717)).exp()
                    * (1.0 - 0.250_561 * (b - 2.138_455))
                    * (1.0 + 0.945_338 * bend),
            ]
        };
        Ok(x.iter().map(at).collect())
    }

    /// The light atom that leaves has levels further apart than the narrow windows, and at 200 K
    /// the grid that ends 3.2 bohr behind the hop is too short. The other values are from the
    /// levels of the bonds and of the bend in a separate program. The rate from the narrow windows
    /// over the harmonic partition function was 0.99 too high at 300 K, with an error of 0.22.
    #[test]
    fn a_light_atom_that_leaves_has_the_rate_of_another_program() {
        let elements = ["H", "C", "O"].map(String::from);
        let frequencies = [820.951_608, 820.951_608, 2_822.171_918, 4_917.796_49]
            .map(|wavenumber| wavenumber * 4.556_335_252_912e-6);
        let line = |a: f64, b: f64| [0.0, 0.0, -a, 0.0, 0.0, 0.0, 0.0, 0.0, b];
        let molecule = ThreeAtoms {
            elements: &elements,
            masses: [1.008, 15.995, 1.008].map(|mass| mass * AMU),
            minimum: &line(1.985_925, 2.119_786),
            crossing: &line(2.289_717, 2.138_455),
            frequencies: &frequencies,
            zero: 0.0,
            states: &straight,
        };
        for (temperature, expected, longer) in [(200.0, 16.883, true), (300.0, 16.893, false)] {
            let found = molecule.rate(1.0 / (KELVIN * temperature), None).unwrap();
            let difference = (found.ln_rate - expected).abs();
            assert!(difference < 0.1 && found.is_sure(), "{expected} {found:?}");
            assert_eq!(found.longer_bohr > 0.0, longer, "{found:?}");
            assert!(found.widths_mev[0] > 20.0, "{found:?}");
            assert!(found.first_pass.is_none());
        }
    }

    /// The factor for the coupling of the projections is no more than an average, and its size
    /// does not show how far off it is. The comparison in a small basis does.
    #[test]
    fn the_comparison_finds_how_far_the_factor_is_from_coupled_projections() {
        let beta = 1.0 / (KELVIN * 600.0);
        let [coupled, factor, compared] = with_the_bent_molecule(|molecule| {
            let region = molecule.region(beta, [0.0; 2]).unwrap();
            let pair = molecule.pair(&region, beta, &COARSE).unwrap();
            let [coupled, factor] =
                [true, false].map(|coupled| whole_sum(&pair, beta, Some(coupled)).unwrap());
            assert!(coupled.coupled && !factor.coupled);
            [coupled.log, factor.log, compared(&pair, beta).unwrap()]
        });
        let difference = (coupled - factor).abs();
        assert!(difference > 0.1, "{difference}");
        assert!(compared > 0.9 * difference, "{compared} {difference}");
    }

    /// Without states of the product in the small basis nothing can be compared there.
    #[test]
    fn a_small_basis_of_one_surface_is_refused() {
        let beta = 1.0 / (KELVIN * 600.0);
        with_the_bent_molecule(|molecule| {
            let region = molecule.region(beta, [0.0; 2]).unwrap();
            let mut pair = molecule.pair(&region, beta, &COARSE).unwrap();
            compared_cutoff(&pair).unwrap();
            for energy in &mut pair.surfaces[1].energies {
                *energy += 1.0;
            }
            let error = compared(&pair, beta).unwrap_err().to_string();
            assert!(error.contains("of one surface"), "{error}");
        });
    }

    #[test]
    fn the_classical_number_of_stretch_states_is_close_to_the_true_one() {
        let beta = 1.0 / (KELVIN * 600.0);
        with_the_bent_molecule(|molecule| {
            let region = molecule.region(beta, [0.0; 2]).unwrap();
            let cutoff = molecule.cutoff(beta, COARSE.above).unwrap();
            let grid = molecule.grid(&region, cutoff, &COARSE).unwrap();
            let found = [0, 1].map(|state| {
                let surface = Surface::new(&grid, state, &region.jacobi, cutoff).unwrap();
                surface.energies.len()
            });
            let ratio = grid.count(&region.jacobi, cutoff) / (found[0] + found[1]) as f64;
            assert!((ratio - 1.0).abs() < 0.2, "{ratio}");
        });
    }

    #[test]
    fn isotopes_on_other_places_are_refused() {
        let elements = ["H", "O", "H"].map(String::from);
        let bent_wells = |masses: [f64; 3], b: f64| {
            ThreeAtoms {
                elements: &elements,
                masses: masses.map(|mass| mass * AMU),
                minimum: &place(1.9, b),
                crossing: &place(2.0, b),
                frequencies: &[0.01; 3],
                zero: 0.0,
                states: &bent,
            }
            .wells()
        };
        assert_eq!(bent_wells([1.0, 16.0, 1.0], 1.9).unwrap(), 1);
        assert_eq!(bent_wells([1.0, 16.0, 1.0], 2.2).unwrap(), 2);
        let refusal = bent_wells([1.0, 16.0, 2.0], 2.2).unwrap_err().to_string();
        assert!(refusal.contains("isotopes on other places"), "{refusal}");
    }

    #[test]
    fn legendre_functions_have_their_angular_momentum() {
        let rule = gauss_legendre_rule(12).unwrap();
        for k in [0, 1, 4] {
            let table = legendre(k, &rule.nodes, &rule.weights);
            let overlap = table.dot(&table.t());
            for ((a, b), value) in overlap.indexed_iter() {
                let expected = f64::from(u8::from(a == b));
                assert!((value - expected).abs() < 1e-12, "{k} {a} {b}: {value}");
            }
        }
    }

    /// `ln` of the flux falls along `J (J + 1)`, so the sum over a few momenta is that over all.
    fn flat(log: f64) -> Flux {
        Flux {
            windows: [log; WINDOWS.len()],
            apart: log,
            below: [log; 2],
            strengths: Strengths::new(log),
        }
    }

    /// The flux of an angular momentum behind a gap is lost, also in a later group. One that adds
    /// nothing does not matter.
    #[test]
    fn a_gap_in_the_angular_momenta_is_found() {
        let of = |gap: &'static [usize], fall: f64| {
            momenta(&MOMENTA, &move |j| {
                let log = -fall * (j * (j + 1)) as f64;
                Ok((!gap.contains(&j)).then(|| flat(log)))
            })
            .unwrap()
        };
        for (gap, fall) in [
            (&[3][..], 0.01),
            (&[8, 11], 0.01),
            (&[0], 0.01),
            (&[15, 20], 1e-3),
        ] {
            let whole = of(&[], fall);
            assert!(whole.lost.is_none() && whole.fluxes.len() > 8);
            let known = of(gap, fall);
            let next = MOMENTA.iter().position(|j| *j == gap[0]).unwrap();
            assert_eq!(known.fluxes.len(), next);
            let log = Flux::added(&whole.fluxes, &OVER_MOMENTA).log();
            assert!(without_gap(log, known.lost.unwrap()).is_err(), "{gap:?}");
        }
        let cold = of(&[4], 1.0);
        let log = Flux::added(&cold.fluxes, &OVER_MOMENTA).log();
        without_gap(log, cold.lost.unwrap()).unwrap();
        let ended = of(&MOMENTA[5..], 0.01);
        assert!(ended.lost.is_none() && ended.fluxes.len() == 5);
    }

    #[test]
    fn a_sum_without_a_number_is_refused() {
        assert_eq!(finite(-3.0, 0.1).unwrap(), 0.1);
        for (log, error) in [
            (f64::NAN, 0.1),
            (f64::NEG_INFINITY, 0.1),
            (800.0, 0.1),
            (1.0, f64::NAN),
            (1.0, f64::INFINITY),
        ] {
            assert!(finite(log, error).is_err(), "{log} {error}");
        }
        let beta = 1.0 / (KELVIN * 600.0);
        with_the_bent_molecule(|molecule| {
            let region = molecule.region(beta, [0.0; 2]).unwrap();
            let mut pair = molecule.pair(&region, beta, &COARSE).unwrap();
            // Nothing below the mark has the smallest number for its flux, at any size of the whole.
            for log in [0.0, -300.0] {
                let mut flux = flat(log);
                flux.below = [ln_certified(f64::MIN_POSITIVE); 2];
                let sum = Summed::new(&pair, flux, [0.0; LIMITS], true, 0, pair.top, beta);
                assert!(sum.is_err_and(|error| error.to_string().contains("complete level")));
            }
            let summed = |pair: &Pair| {
                Summed::new(pair, flat(0.0), [0.0; LIMITS], true, 0, pair.top, beta).unwrap()
            };
            finite(summed(&pair).log, summed(&pair).cutoff).unwrap();
            pair.hops.clear();
            assert!(finite(summed(&pair).log, summed(&pair).cutoff).is_err());
        });
    }

    #[test]
    fn momenta_between_the_calculated_ones_are_in_the_sum() {
        let log = |j: usize| ((2 * j + 1) as f64).ln() - 0.01 * (j * (j + 1)) as f64;
        let known = MOMENTA[..15].iter().map(|j| (*j, log(*j)));
        let found = over_momenta(&known.collect::<Vec<_>>());
        let all = (0..100).map(|j| ((2 * j + 1) as f64 * log(j).exp()));
        assert!((found - all.sum::<f64>().ln()).abs() < 1e-10);
    }

    #[test]
    fn the_limit_of_narrow_windows_is_along_the_square_of_the_width() {
        let windows = WINDOWS.map(|width| 1.5 - 3e4 * width * width);
        for (first, count) in [(0, 2), (0, 3), (LIMITS - 1, 2), (LIMITS - 1, 3)] {
            assert!((narrow(&windows, first, count) - 1.5).abs() < 1e-12);
        }
    }

    /// Three squares of two momenta each.
    #[test]
    fn the_share_below_an_energy_is_that_of_six_momenta() {
        assert_eq!(kinetic_share(-1.0), 0.0);
        let step = 1e-4;
        let terms = (0..20_000).map(|k| (f64::from(k) + 0.5) * step);
        let expected: f64 = terms.map(|x| step * 0.5 * x * x * (-x).exp()).sum();
        assert!((kinetic_share(2.0) - expected).abs() < 1e-8);
    }
}
