//! States of the two-channel model, and what their rounding errors do to the flux-side
//! rate.
//!
//! # Parity
//!
//! The model is symmetric. The reflection `x -> -x` that also exchanges the two diabatic states commutes with the
//! Hamiltonian `H`. With the Hamiltonian `h` of state 0 and the reflection `J` of its nodes
//! the two parities have the matrices `h + Delta J` and `h - Delta J`. The projection on
//! the products is `1/2 + P`, where `P` changes the parity and has a norm of at most `1/2`.
//!
//! The open product of the projected rate has no such symmetry. Its states are in one
//! group, and `P` connects all of them. The bound is the same.
//!
//! # The bound
//!
//! With `a = beta / 4`, `Phi = i [H, exp(-a H) P exp(-a H)]` and the average over the
//! times `t` of the rate, the flux-side rate is
//! ```text
//! C = <Phi, W>,   W = mean of the integral over s from -t to t of exp(i H s) Phi exp(-i H s) / 2.
//! ```
//! The integral can start at `-t` because `<Phi, exp(i H s) Phi exp(-i H s)>` is even in
//! `s`. Then `|W_mn| = |P_mn| exp(-a (E_m + E_n)) |mean of sin((E_m - E_n) t)|`.
//!
//! The computed states `X` with the energies `L` are, once they are made orthogonal, exact
//! states of a matrix `H + E`. With `|.|` for the Frobenius norm and the residual
//! `R = H X - X L`, `|E| <= sqrt(2) |R|` apart from the error of the orthogonality. When
//! all energies are at least 0, every factor `x (exp(-a y) - exp(-a x)) / (x - y)` of a
//! first-order change of `H exp(-a H)` is at most 1, and `x exp(-a x) <= 1 / (e a)`. So
//! ```text
//! |change of Phi| <= D = (2 + 1 / e) |E| + a |E|^2 / 2,
//! |change of C|   <= 2 D |W| + T D^2 + T^2 |E| |Phi|^2,     T^2 = mean of t^2.
//! ```
//! `C` is quadratic in the small flux, and `D` is absolute. A rate below about `T D^2` is
//! therefore only noise, however flat its plateau is.

use std::f64::consts::E;

use rgsafemath_core::{
    blue_norm2, exact_dot_f64, exp_certified, gamma, proves_positive_definite, sinpi_certified,
    unit_roundoff, StorageOrder,
};

use super::PI;
use crate::error::SiError;
use crate::linalg;

/// Covers the rounding of the bound itself, whose operations have relative errors of
/// at most `1e-10`.
const MARGIN: f64 = 1.01;

/// Largest coefficient of another state in the correction of a state. A larger one
/// belongs to two states whose energies are too close for the correction.
const LARGEST_MIXING: f64 = 1e-3;

/// A matrix with a band and, for one parity of the symmetric model, the coupling on its
/// other diagonal.
struct Banded<'a> {
    /// Row-major Hamiltonian of diabatic state 0, or of both states without a symmetry.
    diabatic: &'a [f64],
    size: usize,
    /// Entries of `diabatic` further from the diagonal are zero.
    band: usize,
    /// Coupling with the sign of the parity, zero without a symmetry.
    coupling: f64,
}

impl Banded<'_> {
    fn matrix(&self) -> Vec<f64> {
        let mut out = self.diabatic.to_vec();
        for (i, row) in out.chunks_mut(self.size).enumerate() {
            row[self.size - 1 - i] += self.coupling;
        }
        out
    }

    /// `H x - energy x`, each component rounded once.
    fn residual(&self, x: &[f64], energy: f64) -> Vec<f64> {
        let (mut left, mut right) = (Vec::new(), Vec::new());
        (0..self.size)
            .map(|i| {
                let near = i.saturating_sub(self.band)..(i + self.band + 1).min(self.size);
                left.clear();
                right.clear();
                left.extend_from_slice(&self.diabatic[i * self.size..][near.clone()]);
                right.extend_from_slice(&x[near]);
                left.extend([self.coupling, -energy]);
                right.extend([x[self.size - 1 - i], x[i]]);
                exact_dot_f64(&left, &right)
            })
            .collect()
    }

    /// The states with energies below `e_max`, after one step of first-order perturbation
    /// theory with exact residuals. The eigenvalue solver leaves residuals of some
    /// rounding errors of the largest energy, which the walls set.
    fn states(&self, e_max: f64) -> Result<States, SiError> {
        let n = self.size;
        let matrix = self.matrix();
        let (energies, columns) = linalg::eigh(&matrix, n)?;
        let kept = energies.partition_point(|&energy| energy < e_max);
        if kept == 0 {
            return Err(SiError::value(format!(
                "no state has an energy below e_max = {e_max}"
            )));
        }
        let column = |k: usize| -> Vec<f64> { (0..n).map(|i| columns[i * n + k]).collect() };
        let all: Vec<Vec<f64>> = (0..n).map(column).collect();
        let mut out = States {
            energies: Vec::with_capacity(kept),
            vectors: Vec::with_capacity(kept),
            residual: 0.0,
            overlap: 0.0,
            above: f64::INFINITY,
        };
        let mut residuals = Vec::with_capacity(kept * n);
        for k in 0..kept {
            let rayleigh = |x: &[f64], energy: f64| {
                energy + exact_dot_f64(x, &self.residual(x, energy)) / exact_dot_f64(x, x)
            };
            let energy = rayleigh(&all[k], energies[k]);
            let residual = self.residual(&all[k], energy);
            let mut change = vec![0.0; n];
            for (j, other) in all.iter().enumerate() {
                let share = if j == k {
                    0.5 * (1.0 - exact_dot_f64(other, other))
                } else {
                    dot(other, &residual) / (energy - energies[j])
                };
                if share.abs() < LARGEST_MIXING {
                    for (total, value) in change.iter_mut().zip(other) {
                        *total += share * value;
                    }
                }
            }
            let x: Vec<f64> = all[k].iter().zip(&change).map(|(v, d)| v + d).collect();
            let energy = rayleigh(&x, energy);
            residuals.extend(self.residual(&x, energy));
            out.energies.push(energy);
            out.vectors.push(x);
        }
        out.set_errors(&residuals)?;
        if kept < n {
            out.above = self.gap_above(matrix, &out, energies[kept])?;
        }
        Ok(out)
    }

    /// An energy between the states and `next` with a proof that no other state is below
    /// it: `H + s X X^T` is larger, and `X X^T` can raise no more than its rank of
    /// eigenvalues.
    fn gap_above(&self, mut matrix: Vec<f64>, states: &States, next: f64) -> Result<f64, SiError> {
        let n = self.size;
        let (lowest, highest) = states.range();
        let cut = 0.5 * (highest + next);
        let raise = 2.0 * (cut - lowest);
        for x in &states.vectors {
            for (value, row) in x.iter().zip(matrix.chunks_mut(n)) {
                let factor = raise * value;
                row.iter_mut()
                    .zip(x)
                    .for_each(|(entry, v)| *entry += factor * v);
            }
        }
        // Each entry has at most `kept + 2` rounded sums of the products and of `H`.
        let count = states.vectors.len();
        let widest = self
            .diabatic
            .chunks(n)
            .map(|row| row.iter().map(|v| v.abs()).sum::<f64>())
            .fold(0.0, f64::max);
        let size = widest + self.coupling.abs() + raise * count as f64 * (1.0 + states.overlap);
        let slack = MARGIN * gamma(count + 3) * size;
        let proved = proves_positive_definite(matrix, n, StorageOrder::RowMajor, -(cut + slack))
            .map_err(|error| SiError::runtime(format!("states above e_max: {error:?}")))?;
        if proved && cut > highest {
            Ok(cut)
        } else {
            Err(SiError::runtime(format!(
                "there is no proof that all states below the energy {cut} were found"
            )))
        }
    }
}

/// States of one matrix below a cutoff.
struct States {
    energies: Vec<f64>,
    vectors: Vec<Vec<f64>>,
    /// Bound of the Frobenius norm of `H Q - Q L`, where the columns of `Q` are the states
    /// after they are made orthogonal with `(X^T X)^(-1/2)`.
    residual: f64,
    /// Frobenius norm of `X^T X - 1`.
    overlap: f64,
    /// All other states have a larger energy.
    above: f64,
}

impl States {
    fn range(&self) -> (f64, f64) {
        self.energies.iter().fold(
            (f64::INFINITY, f64::NEG_INFINITY),
            |(low, high), &energy| (low.min(energy), high.max(energy)),
        )
    }

    fn set_errors(&mut self, residuals: &[f64]) -> Result<(), SiError> {
        // `(X^T X)^(-1/2)` is `1 - G / 2` up to `|G|^2`, and commutes with `L` only without `G`.
        let (mut overlaps, mut commutator) = (Vec::new(), Vec::new());
        for (j, x) in self.vectors.iter().enumerate() {
            for (k, y) in self.vectors[..=j].iter().enumerate() {
                let overlap = if j == k {
                    let (mut left, mut right) = (x.clone(), x.clone());
                    left.push(-1.0);
                    right.push(1.0);
                    exact_dot_f64(&left, &right)
                } else {
                    std::f64::consts::SQRT_2 * exact_dot_f64(x, y)
                };
                overlaps.push(overlap);
                commutator.push(overlap * (self.energies[j] - self.energies[k]));
            }
        }
        let (low, high) = self.range();
        let overlap = blue_norm2(&overlaps);
        if !(overlap < 0.1) {
            return Err(SiError::runtime(
                "the states of the flux-side rate are not orthogonal",
            ));
        }
        self.overlap = overlap;
        self.residual = blue_norm2(residuals) / (1.0 - overlap)
            + (1.0 + overlap) * (0.5 * blue_norm2(&commutator) + (high - low) * overlap * overlap);
        Ok(())
    }
}

/// Rounded product for a correction, which needs only its first digits.
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

/// Bound of the norm of the difference between the matrix and one with exactly these states.
fn distance(groups: &[States]) -> f64 {
    let residuals: Vec<f64> = groups.iter().map(|group| group.residual).collect();
    std::f64::consts::SQRT_2 * blue_norm2(&residuals)
}

/// States below a cutoff and the projection on the products.
pub(super) struct FluxStates {
    /// The even and the odd states, or one group without a symmetry.
    groups: Vec<States>,
    /// `P` between the states of the first group, in rows, and those of the last one.
    change: Vec<f64>,
    /// Number of all states of the matrix.
    all: usize,
}

/// A flux-side rate with a bound of what rounding did to it.
#[derive(Debug, Clone, Copy)]
pub(super) struct Rounded {
    pub(super) rate: f64,
    pub(super) error: f64,
}

/// Mean and standard deviation of the times over which the correlation function is averaged.
#[derive(Clone, Copy)]
pub(super) struct Times {
    pub(super) mean: f64,
    pub(super) width: f64,
}

impl FluxStates {
    /// `diabatic` is the Hamiltonian of state 0 with `band` diagonals on each side, and
    /// `product` the projection of this state on the products. State 1 is its mirror image.
    pub(super) fn new(
        diabatic: &[f64],
        band: usize,
        coupling: f64,
        product: &[f64],
        e_max: f64,
    ) -> Result<Self, SiError> {
        let of = |coupling| {
            Banded {
                diabatic,
                size: product.len(),
                band,
                coupling,
            }
            .states(e_max)
        };
        Self::from_groups(vec![of(coupling)?, of(-coupling)?], product)
    }

    /// `hamiltonian` is the matrix of both diabatic states with `band` diagonals on each
    /// side, and `product` their projection on the products.
    pub(super) fn without_symmetry(
        hamiltonian: &[f64],
        band: usize,
        product: &[f64],
        e_max: f64,
    ) -> Result<Self, SiError> {
        let states = Banded {
            diabatic: hamiltonian,
            size: product.len(),
            band,
            coupling: 0.0,
        }
        .states(e_max)?;
        Self::from_groups(vec![states], product)
    }

    fn from_groups(groups: Vec<States>, product: &[f64]) -> Result<Self, SiError> {
        let shift = distance(&groups);
        if groups.iter().any(|s| !(s.range().1 < s.above - shift)) {
            return Err(SiError::runtime(
                "the states below and above e_max are not separate",
            ));
        }
        let (rows, columns) = (&groups[0].vectors, &groups[groups.len() - 1].vectors);
        let mut change = Vec::with_capacity(rows.len() * columns.len());
        for x in rows {
            let flux: Vec<f64> = x.iter().zip(product).map(|(v, p)| v * (p - 0.5)).collect();
            change.extend(columns.iter().map(|y| exact_dot_f64(&flux, y)));
        }
        Ok(Self {
            all: groups.len() * product.len(),
            groups,
            change,
        })
    }

    /// The flux-side correlation function of all states of the matrix, averaged over `times`.
    pub(super) fn correlation(&self, beta: f64, times: Times) -> Rounded {
        let Times { mean, width } = times;
        let quarter = 0.25 * beta;
        let (first, last) = (&self.groups[0], &self.groups[self.groups.len() - 1]);
        let shift = distance(&self.groups);
        let lowest = first.range().0.min(last.range().0) - shift;
        let boltzmann = |energy: f64| exp_certified(-0.5 * beta * (energy - lowest));
        let damping = |gap: f64| exp_certified(-0.5 * (gap * width).powi(2));

        let (mut rate, mut flux2, mut integral2) = (0.0, 0.0, 0.0);
        // Each pair of parities stands for two pairs of states.
        let pairs = self.groups.len() as f64;
        let rows = self.change.chunks(last.energies.len());
        for (left, row) in first.energies.iter().zip(rows) {
            for (right, element) in last.energies.iter().zip(row) {
                let gap = left - right;
                let weight = pairs * boltzmann(*left) * boltzmann(*right) * element * element;
                let wave = sinpi_certified(gap * mean / PI) * damping(gap);
                rate += weight * gap * wave;
                flux2 += weight * gap * gap;
                integral2 += weight * wave * wave;
            }
        }

        let time = rgsafemath_core::hypot_certified(mean, width);
        let (flux, integral) = (flux2.sqrt(), integral2.sqrt());
        // Errors of the projection from the overlaps of the states and from its own sums.
        let (left, right) = (first.overlap, last.overlap);
        let states: usize = self.groups.iter().map(|group| group.energies.len()).sum();
        let projection = std::f64::consts::FRAC_1_SQRT_2 * (left + right + left * right)
            + 2.0 * unit_roundoff() * (1.0 + (states as f64).sqrt());
        let of_projection = projection / (E * quarter);
        let of_matrix = (2.0 + 1.0 / E) * shift + 0.5 * quarter * shift * shift;
        let rest = self.rest(beta, lowest, shift, boltzmann, damping);
        let whole_flux = flux + of_projection + rest.flux + of_matrix;
        let largest = self
            .groups
            .iter()
            .map(|states| states.range())
            .fold(0.0_f64, |m, (low, high)| m.max(low.abs()).max(high.abs()));
        // Rounding of the arguments and of the sum. The exponents magnify it.
        let exponent = 2.0 * beta * largest + (2.0 * largest * width).powi(2);
        let steps = 64.0 + 4.0 * exponent + (states * states) as f64;
        let sum = gamma(steps.min(1e15) as usize) * time * flux2;
        let error =
            2.0 * (of_projection + of_matrix) * (integral + time * of_projection + rest.integral)
                + time * (of_projection.powi(2) + of_matrix.powi(2))
                + time * time * shift * whole_flux * whole_flux
                + rest.rate
                + sum;
        let scale = exp_certified(-beta * lowest);
        Rounded {
            rate: scale * rate,
            error: MARGIN * scale * error,
        }
    }

    /// Largest contributions of the states above the cutoff. A row of `P` has a norm of at
    /// most `1/2`.
    fn rest(
        &self,
        beta: f64,
        lowest: f64,
        shift: f64,
        boltzmann: impl Fn(f64) -> f64,
        damping: impl Fn(f64) -> f64,
    ) -> Rest {
        let above = self
            .groups
            .iter()
            .fold(f64::INFINITY, |m, s| m.min(s.above))
            - shift;
        if above == f64::INFINITY {
            return Rest::default();
        }
        let high = boltzmann(above);
        let all = 0.25 * self.all as f64;
        let energy = (above - lowest).max(4.0 / beta);
        let (mut rate, mut flux2, mut integral2) =
            (all * high * high, all * high * high, all * high * high);
        for state in self.groups.iter().flat_map(|group| &group.energies) {
            let weight = 0.5 * boltzmann(*state) * high;
            let wave = damping((above - state).max(0.0));
            rate += weight * wave;
            flux2 += weight;
            integral2 += weight * wave * wave;
        }
        Rest {
            rate: rate * energy,
            flux: flux2.sqrt() * energy,
            integral: integral2.sqrt(),
        }
    }
}

/// Bounds for the states above the cutoff.
#[derive(Default)]
struct Rest {
    rate: f64,
    flux: f64,
    integral: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: usize = 24;
    const TIMES: Times = Times {
        mean: 7.0,
        width: 1.0,
    };

    /// Numbers between -1 and 1 from a linear congruence.
    fn numbers(seed: u64) -> impl Iterator<Item = f64> {
        let step = |state: &u64| Some(state.wrapping_mul(6_364_136_223_846_793_005) ^ 0x5bd1_e995);
        std::iter::successors(Some(2 * seed + 1), step)
            .map(|n| (n >> 11) as f64 / 2f64.powi(52) - 1.0)
    }

    /// A symmetric matrix with entries of the size `scale`, and its Frobenius norm.
    fn symmetric(seed: u64, scale: f64) -> (Vec<f64>, f64) {
        let mut out = vec![0.0; SIZE * SIZE];
        let mut entries = numbers(seed);
        for i in 0..SIZE {
            for j in 0..=i {
                let entry = scale * entries.next().unwrap();
                out[i * SIZE + j] = entry;
                out[j * SIZE + i] = entry;
            }
        }
        let norm = blue_norm2(&out);
        (out, norm)
    }

    /// Kinetic energy and a slope that keeps state 0 on the left.
    fn chain() -> Vec<f64> {
        let mut out = vec![0.0; SIZE * SIZE];
        for i in 0..SIZE {
            out[i * (SIZE + 1)] = 2.0 + 0.3 * i as f64;
            if i > 0 {
                out[i * SIZE + i - 1] = -1.0;
                out[(i - 1) * SIZE + i] = -1.0;
            }
        }
        out
    }

    fn states(diabatic: &[f64], coupling: f64, e_max: f64) -> FluxStates {
        let product: Vec<f64> = (0..SIZE).map(|i| f64::from(i > SIZE / 3)).collect();
        FluxStates::new(diabatic, SIZE, coupling, &product, e_max).unwrap()
    }

    /// The bound for the distance between two matrices covers the difference of their rates.
    #[test]
    fn the_bound_covers_a_change_of_the_matrix() {
        let mut largest = 0.0_f64;
        for coupling in [1e-3, 0.1, 1.0] {
            let mut exact = states(&chain(), coupling, f64::INFINITY);
            for (seed, scale) in (0..60).zip([1e-9, 1e-7, 1e-5, 1e-3].into_iter().cycle()) {
                let (change, norm) = symmetric(seed, scale);
                let moved: Vec<f64> = chain().iter().zip(&change).map(|(h, e)| h + e).collect();
                let moved = states(&moved, coupling, f64::INFINITY);
                // Both parities change, each by `norm`.
                for group in &mut exact.groups {
                    group.residual = norm * std::f64::consts::FRAC_1_SQRT_2;
                }
                for beta in [0.5, 3.0] {
                    let Rounded { rate, error } = exact.correlation(beta, TIMES);
                    let found = (moved.correlation(beta, TIMES).rate - rate).abs();
                    assert!(
                        found <= error,
                        "{coupling} {seed} {beta}: {found:e}, {error:e}"
                    );
                    largest = largest.max(found / error);
                }
            }
        }
        assert!(
            largest > 1e-4,
            "the bound is {:.0} times too large",
            1.0 / largest
        );
    }

    /// The bound covers the states above the cutoff.
    #[test]
    fn the_bound_covers_the_states_that_are_left_out() {
        for coupling in [1e-3, 0.1, 1.0] {
            let all = states(&chain(), coupling, f64::INFINITY);
            for e_max in [3.0, 5.0, 7.0] {
                let low = states(&chain(), coupling, e_max);
                assert!(low.groups[0].energies.len() < SIZE);
                for beta in [0.5, 3.0, 12.0] {
                    let Rounded { rate, error } = low.correlation(beta, TIMES);
                    let found = (all.correlation(beta, TIMES).rate - rate).abs();
                    assert!(
                        found <= error,
                        "{coupling} {e_max} {beta}: {found:e}, {error:e}"
                    );
                }
            }
        }
    }

    /// The symmetric model without its symmetry has the same rate, and a bound that covers
    /// what the cutoff and a change of the matrix do.
    #[test]
    fn one_group_of_states_gives_the_rate_of_the_two_parities() {
        let double = 2 * SIZE;
        let both = |coupling: f64, change: &[f64]| {
            let mut out = change.to_vec();
            for i in 0..SIZE {
                for j in 0..SIZE {
                    out[i * double + j] += chain()[i * SIZE + j];
                    out[(double - 1 - i) * double + double - 1 - j] += chain()[i * SIZE + j];
                }
                out[i * double + SIZE + i] += coupling;
                out[(SIZE + i) * double + i] += coupling;
            }
            out
        };
        let right = |i: usize| f64::from(i > SIZE / 3);
        let product: Vec<f64> = (0..SIZE)
            .map(right)
            .chain((0..SIZE).map(|i| 1.0 - right(SIZE - 1 - i)))
            .collect();
        let of = |matrix: &[f64], e_max| {
            FluxStates::without_symmetry(matrix, double, &product, e_max).unwrap()
        };
        let still = vec![0.0; double * double];
        for coupling in [0.1, 1.0] {
            let parities = states(&chain(), coupling, f64::INFINITY);
            let mut whole = of(&both(coupling, &still), f64::INFINITY);
            let low = of(&both(coupling, &still), 5.0);
            assert!(low.groups[0].energies.len() < double);
            let mut entries = numbers(3);
            let mut change = still.clone();
            for i in 0..double {
                for j in 0..=i {
                    let entry = 1e-6 * entries.next().unwrap();
                    change[i * double + j] = entry;
                    change[j * double + i] = entry;
                }
            }
            let moved = of(&both(coupling, &change), f64::INFINITY);
            for beta in [0.5, 3.0] {
                let expected = parities.correlation(beta, TIMES);
                let found = whole.correlation(beta, TIMES);
                assert!(
                    (found.rate - expected.rate).abs() <= found.error + expected.error,
                    "{coupling} {beta}: {found:?} {expected:?}"
                );
                let cut = low.correlation(beta, TIMES);
                assert!(
                    (cut.rate - found.rate).abs() <= cut.error,
                    "{cut:?} {found:?}"
                );
            }
            whole.groups[0].residual = blue_norm2(&change) * std::f64::consts::FRAC_1_SQRT_2;
            for beta in [0.5, 3.0] {
                let Rounded { rate, error } = whole.correlation(beta, TIMES);
                let found = (moved.correlation(beta, TIMES).rate - rate).abs();
                assert!(
                    found <= error && error < 1e5 * found,
                    "{found:e}, {error:e}"
                );
            }
        }
    }

    #[test]
    fn a_missing_state_is_found() {
        let diabatic = chain();
        let parity = Banded {
            diabatic: &diabatic,
            size: SIZE,
            band: 1,
            coupling: 0.1,
        };
        let mut found = parity.states(5.0).unwrap();
        let next = 2.0 * found.above - found.range().1;
        assert!(parity.gap_above(parity.matrix(), &found, next).is_ok());
        found.energies.remove(1);
        found.vectors.remove(1);
        assert!(parity.gap_above(parity.matrix(), &found, next).is_err());
    }
}
