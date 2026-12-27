//! The second variation of the action in the cosine basis, and the part of its
//! spectrum that the Morse index needs.
//!
//! Between the functions `k` and `l` it has the block
//!
//! ```text
//! 2 Σ_t w_t [ φ̇_t kl sin kφ_t sin lφ_t M + cos kφ_t cos lφ_t H_t/φ̇_t ]
//! ```
//!
//! over the nodes `t`, with the masses `M` and the Hessian `H_t`. A product of
//! two cosines is half the sum of the cosines at `|k − l|` and at `k + l`. So a
//! block is half the sum of two cosine transforms, and the `K²` blocks take
//! `2K − 1` transforms in place of a sum over the nodes each.
//!
//! The orbit of a rate has one negative direction, close to its velocity `v`.
//! With `A` the matrix on the complement of the rigid motions, the second
//! eigenvalue of `A` is at least the lowest of `A + τ v vᵀ` (Cauchy
//! interlacing). One Cholesky factorization of `A + τ v vᵀ − s` then shows that
//! every eigenvalue but one lies above `s`, and its solves give the lowest. The
//! residual of its vector for `A` itself bounds what those solves lose. A matrix
//! where one of the two fails, as every one of another index, gets its whole
//! spectrum.

use ndarray::{Array1, ArrayView1, ArrayView2};
use rgmin::vecops;

use super::{AmplitudeMode, PI};
use crate::cbe::rounding_gamma;
use crate::chirp::{self, ChirpGrid};
use crate::dct;
use crate::error::{SiError, SpdRefusal};
use crate::linalg;

/// Order up to which the whole spectrum costs no more than its ends.
const WHOLE_SPECTRUM: usize = 128;

/// Largest number of products of one Lanczos run.
const LANCZOS_STEPS: usize = 80;

/// Largest residual of the Ritz pair of the lowest eigenvalue, relative to its
/// value for the inverse. The Rayleigh quotient of its vector errs by the square.
const LOWEST_RESIDUAL: f64 = 1e-8;

/// The same for the second and the highest eigenvalue, which only enter the
/// condition number. A residual shows that an eigenvalue is near, and not that it
/// is the outermost one. The steps to this residual give that one time to appear.
const END_RESIDUAL: f64 = 1e-4;

/// The second variation, `n × n` with `n = k_count · d`, for the Cartesian
/// Hessians `hessians[t]` at the nodes.
pub(super) fn jacobian(
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
    hessians: &[Vec<f64>],
) -> Result<Vec<f64>, SiError> {
    if grid.map.amplitude_mode() == AmplitudeMode::Envelope {
        return Ok(summed_jacobian(k_count, masses, grid, hessians));
    }
    let d = masses.len();
    let n = k_count * d;
    let orders = (2 * k_count).saturating_sub(1);
    let potential = chirp::potential_projection(&hessians.concat(), orders, d * d, grid)?;
    let kinetic = dct::cc_project(&grid.rate, grid.m, orders, 1, 2.0 * PI)?;
    let mut jac = vec![0.0; n * n];
    for k in 0..k_count {
        for l in 0..k_count {
            let (below, above) = (k.abs_diff(l), k + l);
            let motion = 0.5 * (k * l) as f64 * (kinetic[below] - kinetic[above]);
            for a in 0..d {
                let left = &potential[(below * d + a) * d..][..d];
                let right = &potential[(above * d + a) * d..][..d];
                let row = &mut jac[(k * d + a) * n + l * d..][..d];
                for ((slot, left), right) in row.iter_mut().zip(left).zip(right) {
                    *slot = 0.5 * (left + right);
                }
                row[a] += masses[a] * motion;
            }
        }
    }
    Ok(jac)
}

/// [`jacobian`] in any basis, by its sum over the nodes.
fn summed_jacobian(
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
    hessians: &[Vec<f64>],
) -> Vec<f64> {
    let d = masses.len();
    let n = k_count * d;
    let mut jac = vec![0.0; n * n];
    for (t, hessian) in hessians.iter().enumerate() {
        let basis = |order: u32| -> Vec<f64> {
            (0..k_count)
                .map(|k| grid.map.basis(k, grid.phi[t], order))
                .collect()
        };
        let (values, slopes) = (basis(0), basis(1));
        let weight = 2.0 * grid.weights[t] / grid.rate[t];
        let stiffness = 2.0 * grid.weights[t] * grid.rate[t];
        for k in 0..k_count {
            for l in 0..k_count {
                let factor = weight * values[k] * values[l];
                let motion = stiffness * slopes[k] * slopes[l];
                for a in 0..d {
                    let row = &mut jac[(k * d + a) * n + l * d..][..d];
                    for (slot, value) in row.iter_mut().zip(&hessian[a * d..][..d]) {
                        *slot += factor * value;
                    }
                    row[a] += masses[a] * motion;
                }
            }
        }
    }
    jac
}

/// The eigenvalues of the symmetric `matrix` in ascending order, or three of
/// them that stand for all: the lowest, the second and the highest.
///
/// Three are returned where every eigenvalue but the lowest is shown to be above
/// `tolerance`. `soft` is a unit vector near the lowest eigenvector and `lift` a
/// value of the order of the largest diagonal entry. The lowest then errs by at
/// most `tolerance`. Without `soft` it has to be above `tolerance` as well, and it
/// stands with the highest alone. These two and the second are for a condition
/// number and hold to about three digits.
pub(super) fn ends(
    matrix: &[f64],
    n: usize,
    soft: Option<&[f64]>,
    lift: f64,
    tolerance: f64,
) -> Result<Vec<f64>, SiError> {
    if n > WHOLE_SPECTRUM {
        if let Some(ends) = factored_ends(matrix, n, soft, lift, tolerance)? {
            return Ok(ends);
        }
    }
    linalg::eigvalsh_values(matrix, n)
}

/// The ends of the spectrum by one factorization, or `None` where it does not
/// show the place of the others.
fn factored_ends(
    matrix: &[f64],
    n: usize,
    soft: Option<&[f64]>,
    lift: f64,
    tolerance: f64,
) -> Result<Option<Vec<f64>>, SiError> {
    let floor = 2.0 * tolerance;
    let mut raised = matrix.to_vec();
    for (i, row) in raised.chunks_exact_mut(n).enumerate() {
        if let Some(soft) = soft {
            let left = lift * soft[i];
            for (slot, value) in row.iter_mut().zip(soft) {
                *slot += left * value;
            }
        }
        row[i] -= floor;
    }
    let factor = match linalg::factor_spd(&raised, n) {
        Ok(factor) => factor,
        Err(SpdRefusal::NotPositiveDefinite { .. }) => return Ok(None),
        Err(error) => return Err(SiError::Spd(error)),
    };
    // The factor is that of a matrix within this distance, so the lowest
    // eigenvalue of `raised` is above minus the distance, and that of `matrix`
    // above `floor` less the distance.
    let distance = rounding_gamma(n + 1)? * factor.growth();
    if distance.is_nan() || distance > tolerance {
        return Ok(None);
    }
    let solve = |rhs: ArrayView1<'_, f64>| -> Result<Array1<f64>, SiError> {
        let mut solution = vec![0.0; n];
        linalg::solve_spd_into(&factor, &rhs.to_vec(), &mut solution).map_err(SiError::Spd)?;
        Ok(Array1::from(solution))
    };
    let dense = ArrayView2::from_shape((n, n), matrix)
        .map_err(|_| SiError::value("the second variation is not a square matrix"))?;
    let start = scattered(n);
    let Some(top) = outer_pairs(start.clone(), [f64::INFINITY, END_RESIDUAL], |x| {
        Ok(vecops::gemv(dense, x))
    })?
    else {
        return Ok(None);
    };
    let Some(soft) = soft else {
        let inverse = outer_pairs(start, [f64::INFINITY, END_RESIDUAL], solve)?;
        return Ok(inverse.map(|inverse| vec![floor + 1.0 / inverse.highest, top.highest]));
    };
    // The inverse of `matrix − floor` is that of `raised` with the lift taken
    // out again (Sherman and Morrison). The sign of the pivot is that of the
    // lowest eigenvalue of `matrix − floor`.
    let image = solve(ArrayView1::from(soft))?;
    let pivot = 1.0 - lift * vecops::dot(ArrayView1::from(soft), image.view());
    if pivot.is_nan() || pivot >= 0.0 {
        return Ok(None);
    }
    let mut near = image.clone();
    vecops::scale(1.0 / vecops::nrm2(image.view()), &mut near);
    vecops::axpy(1.0, start.view(), &mut near);
    let Some(inverse) = outer_pairs(near, [LOWEST_RESIDUAL, END_RESIDUAL], |x| {
        let mut solution = solve(x)?;
        let share = lift * vecops::dot(image.view(), x) / pivot;
        vecops::axpy(share, image.view(), &mut solution);
        Ok(solution)
    })?
    else {
        return Ok(None);
    };
    let mut vector = inverse.vector;
    vecops::scale(1.0 / vecops::nrm2(vector.view()), &mut vector);
    let mut rest = vecops::gemv(dense, vector.view());
    let lowest = vecops::dot(vector.view(), rest.view());
    vecops::axpy(-lowest, vector.view(), &mut rest);
    let residual = vecops::nrm2(rest.view());
    // The solves lose their digits where `raised` is close to singular. This
    // residual is that of `matrix`, so an eigenvalue lies within it of `lowest`.
    // One eigenvalue lies below `floor`, and this has to be it. The others are
    // above `tolerance`, so the quotient errs by at most the square of the
    // residual over the distance to `tolerance`.
    let lowest_found =
        lowest + residual < floor && residual * residual <= tolerance * (tolerance - lowest);
    Ok(lowest_found.then(|| vec![lowest, floor + 1.0 / inverse.highest, top.highest]))
}

/// A unit vector with entries of one size and signs without a pattern, the same
/// for every call. An eigenvector at an end of the spectrum has few large
/// entries, and this vector has a share of it wherever they are.
fn scattered(n: usize) -> Array1<f64> {
    let size = 1.0 / (n as f64).sqrt();
    (1..=n)
        .map(|i| {
            if (i as f64 * 0.618_033_988_749_895).fract() < 0.5 {
                -size
            } else {
                size
            }
        })
        .collect()
}

/// The two ends of the spectrum of a symmetric operator.
struct OuterPairs {
    /// The Ritz vector of the lowest eigenvalue.
    vector: Array1<f64>,
    highest: f64,
}

/// Lanczos with full reorthogonalization from `start`, until the residuals of
/// the lowest and of the highest Ritz pair are at most `allowed` times their
/// values. `None` where [`LANCZOS_STEPS`] products do not reach that.
fn outer_pairs(
    start: Array1<f64>,
    allowed: [f64; 2],
    mut apply: impl FnMut(ArrayView1<'_, f64>) -> Result<Array1<f64>, SiError>,
) -> Result<Option<OuterPairs>, SiError> {
    let n = start.len();
    let mut basis: Vec<Array1<f64>> = Vec::new();
    let mut diagonal = Vec::new();
    let mut border = Vec::new();
    let mut size = vecops::nrm2(start.view());
    let mut next = start;
    for step in 1..=LANCZOS_STEPS.min(n) {
        vecops::scale(1.0 / size, &mut next);
        let image = apply(next.view())?;
        diagonal.push(vecops::dot(next.view(), image.view()));
        basis.push(next);
        next = image;
        for _ in 0..2 {
            for direction in &basis {
                let share = vecops::dot(direction.view(), next.view());
                vecops::axpy(-share, direction.view(), &mut next);
            }
        }
        size = vecops::nrm2(next.view());
        let mut small = vec![0.0; step * step];
        for (j, value) in diagonal.iter().enumerate() {
            small[j * (step + 1)] = *value;
        }
        for (j, value) in border.iter().enumerate() {
            small[j * (step + 1) + 1] = *value;
            small[j * (step + 1) + step] = *value;
        }
        if !size.is_finite() || small.iter().any(|value| !value.is_finite()) {
            return Err(SiError::runtime(
                "a product with the second variation was not finite",
            ));
        }
        let (values, vectors) = linalg::eigh(&small, step)?;
        let settled = |column: usize, allowed: f64| {
            size * vectors[(step - 1) * step + column].abs() / values[column].abs() <= allowed
        };
        if settled(0, allowed[0]) && settled(step - 1, allowed[1]) {
            let mut vector = Array1::zeros(n);
            for (j, direction) in basis.iter().enumerate() {
                vecops::axpy(vectors[j * step], direction.view(), &mut vector);
            }
            return Ok(Some(OuterPairs {
                vector,
                highest: values[step - 1],
            }));
        }
        border.push(size);
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chirp::ChirpMap;
    use crate::cold::morse_tolerance;
    use crate::galerkin::dealias_m;

    /// Numbers in `(-0.5, 0.5)` without a pattern, from a seed.
    fn numbers(seed: usize, count: usize) -> Vec<f64> {
        (1..=count)
            .map(|i| ((i * i + 7 * seed + 3) as f64 * 0.754_877_666_246_693).fract() - 0.5)
            .collect()
    }

    #[test]
    fn the_assembled_columns_are_directional_products() {
        let masses = [1.0, 3.0, 7.0];
        let d = masses.len();
        let map = ChirpMap::new(1.1, 0.3).unwrap();
        for map in [
            ChirpMap::plain(1.1).unwrap(),
            map,
            map.with_amplitude(AmplitudeMode::WeightedGram, 0.2)
                .unwrap(),
            map.with_amplitude(AmplitudeMode::Envelope, 0.2).unwrap(),
        ] {
            for k_count in [1usize, 2, 7] {
                let grid = ChirpGrid::new(map, 5.0, dealias_m(k_count)).unwrap();
                let hessians: Vec<Vec<f64>> =
                    (0..grid.nodes()).map(|t| numbers(t, d * d)).collect();
                let jac = jacobian(k_count, &masses, &grid, &hessians).unwrap();
                let n = k_count * d;
                assert_eq!(jac.len(), n * n);
                // The size of the terms that an entry sums. A Hessian here has
                // entries up to a half.
                let scale: f64 = (0..grid.nodes())
                    .map(|t| {
                        let motion = (k_count * k_count) as f64 * masses[2] * grid.rate[t];
                        2.0 * grid.weights[t] * (0.5 / grid.rate[t] + motion)
                    })
                    .sum();
                let bar = (grid.nodes() + n) as f64 * f64::EPSILON * scale;
                for column in 0..n {
                    let mut probe = vec![0.0; n];
                    probe[column] = 1.0;
                    let product = |t: usize, v: &[f64]| -> Result<Vec<f64>, SiError> {
                        Ok(hessians[t]
                            .chunks_exact(d)
                            .map(|row| row.iter().zip(v).map(|(h, v)| h * v).sum())
                            .collect())
                    };
                    let image =
                        chirp::jacobian_matvec_nodal(k_count, &masses, &grid, &probe, product)
                            .unwrap();
                    for (row, value) in image.iter().enumerate() {
                        let gap = (jac[row * n + column] - value).abs();
                        assert!(gap <= bar, "{k_count} functions, {row}, {column}: {gap:e}");
                    }
                }
            }
        }
    }

    /// A symmetric matrix with the given eigenvalues, and its eigenvectors in rows.
    fn with_eigenvalues(values: &[f64], seed: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
        let n = values.len();
        let mut mixing = numbers(seed, n * n);
        for row in 0..n {
            for column in 0..row {
                mixing[row * n + column] = mixing[column * n + row];
            }
        }
        let (_, columns) = linalg::eigh(&mixing, n).unwrap();
        let vectors: Vec<Vec<f64>> = (0..n)
            .map(|j| (0..n).map(|i| columns[i * n + j]).collect())
            .collect();
        let mut matrix = vec![0.0; n * n];
        for (value, vector) in values.iter().zip(&vectors) {
            for (row, left) in matrix.chunks_exact_mut(n).zip(vector) {
                for (slot, right) in row.iter_mut().zip(vector) {
                    *slot += value * left * right;
                }
            }
        }
        (matrix, vectors)
    }

    /// Eigenvalues of an orbit in the shape of a second variation: `lowest`,
    /// `second`, and others up to 3.
    fn eigenvalues(lowest: f64, second: f64) -> Vec<f64> {
        let mut values = vec![lowest, second];
        values.extend((1..=148).map(|j| 2e-3 + 3.0 * (j as f64 / 148.0).powi(2)));
        values
    }

    fn unit(vector: Vec<f64>) -> Vec<f64> {
        let size = vector.iter().map(|value| value * value).sum::<f64>().sqrt();
        vector.into_iter().map(|value| value / size).collect()
    }

    const TOLERANCE: f64 = 1e-11;

    #[test]
    fn three_eigenvalues_stand_for_an_index_of_one() {
        let values = eigenvalues(-2e-3, 1.5e-3);
        let n = values.len();
        let (matrix, vectors) = with_eigenvalues(&values, 1);
        // The velocity of a path is not the eigenvector itself.
        let soft = unit(
            (0..n)
                .map(|i| vectors[0][i] + 0.3 * vectors[2][i] - 0.1 * vectors[90][i])
                .collect(),
        );
        let ends = ends(&matrix, n, Some(&soft), 1.0, TOLERANCE).unwrap();
        assert_eq!(ends.len(), 3);
        let rounding = n as f64 * f64::EPSILON * values[n - 1];
        assert!(
            (ends[0] - values[0]).abs() <= rounding,
            "{:e}",
            ends[0] - values[0]
        );
        assert!((ends[1] / values[1] - 1.0).abs() <= 1e-3, "{}", ends[1]);
        assert!((ends[2] / values[n - 1] - 1.0).abs() <= 1e-3, "{}", ends[2]);
    }

    #[test]
    fn a_positive_matrix_has_two_ends() {
        let values = eigenvalues(1e-3, 1.5e-3);
        let n = values.len();
        let (matrix, _) = with_eigenvalues(&values, 1);
        let ends = ends(&matrix, n, None, 1.0, TOLERANCE).unwrap();
        assert_eq!(ends.len(), 2);
        assert!((ends[0] / values[0] - 1.0).abs() <= 1e-3, "{}", ends[0]);
        assert!((ends[1] / values[n - 1] - 1.0).abs() <= 1e-3, "{}", ends[1]);
    }

    #[test]
    fn what_a_factorization_does_not_show_takes_the_whole_spectrum() {
        // The lowest, the second, and the eigenvector next to the soft direction.
        for (lowest, second, near, what) in [
            (-2e-3, -1e-3, 0, "index two"),
            (-2e-3, 0.5 * TOLERANCE, 0, "a second one in the rounding"),
            (-2e-3, 1.5e-3, 1, "a soft direction beside the lowest"),
            (1e-3, 1.5e-3, 0, "index zero"),
        ] {
            let values = eigenvalues(lowest, second);
            let n = values.len();
            let (matrix, vectors) = with_eigenvalues(&values, 1);
            let found = ends(&matrix, n, Some(&vectors[near]), 1.0, TOLERANCE).unwrap();
            assert_eq!(found.len(), n, "{what}");
            let rounding = n as f64 * f64::EPSILON * values[n - 1];
            assert!((found[0] - values[0]).abs() <= rounding, "{what}");
            let negative = values.iter().filter(|value| **value < 0.0).count();
            assert_eq!(
                found.iter().filter(|value| **value < -TOLERANCE).count(),
                negative
            );
        }
        // Without a soft direction the lowest has to be positive.
        let (matrix, _) = with_eigenvalues(&eigenvalues(-2e-3, 1.5e-3), 1);
        assert_eq!(ends(&matrix, 150, None, 1.0, TOLERANCE).unwrap().len(), 150);
    }

    #[test]
    fn a_factor_close_to_singular_does_not_hide_the_lowest() {
        // The second eigenvalue stands where the factorization is shifted to.
        for lowest in [-0.5, -0.1] {
            for seed in 1..=12 {
                for second in [2.0 * TOLERANCE, 2.0001 * TOLERANCE, 2.1 * TOLERANCE] {
                    let values = eigenvalues(lowest, second);
                    let n = values.len();
                    let (matrix, vectors) = with_eigenvalues(&values, seed);
                    let found = ends(&matrix, n, Some(&vectors[0]), 1.0, TOLERANCE).unwrap();
                    let gap = (found[0] - lowest).abs();
                    assert!(
                        gap <= TOLERANCE,
                        "{lowest}, {second:e}, seed {seed}: {gap:e}"
                    );
                    let negative = found.iter().filter(|value| **value < -TOLERANCE).count();
                    assert_eq!(negative, 1, "{lowest}, {second:e}, seed {seed}");
                }
            }
        }
        // A direction beside the lowest eigenvector lifts the lowest to that place.
        let n = 150;
        let mut matrix = vec![0.0; n * n];
        for i in 0..n {
            matrix[i * (n + 1)] = match i {
                0 => -0.5,
                1 => 0.05,
                _ => 0.1 + 2.9 * (i - 2) as f64 / (n - 3) as f64,
            };
        }
        let mut soft = vec![0.0; n];
        soft[..2].copy_from_slice(&[0.961_375_277_529_485_4, 0.275_240_941_277_101_64]);
        let tolerance = 7.99e-13;
        let found = ends(&matrix, n, Some(&soft), 3.0, tolerance).unwrap();
        assert!((found[0] + 0.5).abs() <= tolerance, "{}", found[0]);
    }

    #[test]
    fn the_ends_are_the_outermost_eigenvalues_wherever_they_sit() {
        let n = 150;
        for place in 0..n {
            // Two eigenvalues stand out at each end, close to each other.
            let mut values: Vec<f64> = (0..n)
                .map(|i| 1e-2 * 30.0_f64.powf(i as f64 / (n - 1) as f64))
                .collect();
            for (away, value) in [(0, 3.15), (4, 3.0), (75, 1e-3), (79, 1.05e-3)] {
                values[(place + away) % n] = value;
            }
            let diagonal = |values: &[f64]| -> Vec<f64> {
                let mut matrix = vec![0.0; n * n];
                for (i, value) in values.iter().enumerate() {
                    matrix[i * (n + 1)] = *value;
                }
                matrix
            };
            let found = ends(&diagonal(&values), n, None, 1.0, 1e-12).unwrap();
            assert_eq!(found.len(), 2);
            let direction = (place + 30) % n;
            values[direction] = -2e-3;
            let mut soft = vec![0.0; n];
            soft[direction] = 1.0;
            let beside = ends(&diagonal(&values), n, Some(&soft), 3.0, 1e-12).unwrap();
            assert_eq!(beside.len(), 3);
            for (value, exact) in [
                (found[0], 1e-3),
                (found[1], 3.15),
                (beside[0], -2e-3),
                (beside[1], 1e-3),
                (beside[2], 3.15),
            ] {
                assert!(
                    (value / exact - 1.0).abs() <= 1e-3,
                    "{place}: {value} for {exact}"
                );
            }
        }
    }

    #[test]
    fn the_ends_of_an_orbit_are_those_of_its_spectrum() {
        // The instanton of `V₀ sech²(q/a)` with unit mass is
        // `q = a asinh(A cos ωτ)`, `A² = V₀/E − 1`, `E = V₀ (ω/ω_b)²`, beside a
        // vibration that hardens at the top of the barrier.
        let (top, width, period) = (0.02_f64, 30.0_f64, 2.0 * PI);
        let k_count = 80;
        let map = ChirpMap::new(0.5 * PI, 0.35).unwrap();
        for ratio in [0.7_f64, 0.3] {
            let omega = ratio * (2.0 * top).sqrt() / width;
            let grid = ChirpGrid::new(map, period / omega, dealias_m(k_count)).unwrap();
            let amplitude = (1.0 / (ratio * ratio) - 1.0).sqrt();
            let mut hessians = Vec::new();
            let mut velocity = Vec::new();
            for tau in &grid.tau {
                let (sine, cosine) = (omega * tau).sin_cos();
                let square = 1.0 + (amplitude * cosine).powi(2);
                let along = top / (width * width) * (4.0 * square - 6.0) / (square * square);
                hessians.push(vec![along, 0.0, 0.0, 4e-5 * (1.0 + 0.5 / square)]);
                velocity.extend([-width * amplitude * omega * sine / square.sqrt(), 0.0]);
            }
            let matrix = jacobian(k_count, &[1.0, 1.0], &grid, &hessians).unwrap();
            let n = 2 * k_count;
            let soft = unit(dct::cc_project(&velocity, grid.m, k_count, 2, PI).unwrap());
            let lift = (0..n).fold(0.0_f64, |most, i| most.max(matrix[i * n + i]));
            let tolerance = morse_tolerance(&matrix, n).unwrap();
            let found = ends(&matrix, n, Some(&soft), lift, tolerance).unwrap();
            assert_eq!(found.len(), 3, "at {ratio} of the crossover");
            let spectrum = linalg::eigvalsh_values(&matrix, n).unwrap();
            assert!(spectrum[0] < -tolerance && spectrum[1] > tolerance);
            assert!(
                (found[0] - spectrum[0]).abs() <= tolerance,
                "{:e}",
                found[0] - spectrum[0]
            );
            assert!((found[1] / spectrum[1] - 1.0).abs() <= 1e-3, "{}", found[1]);
            assert!(
                (found[2] / spectrum[n - 1] - 1.0).abs() <= 1e-3,
                "{}",
                found[2]
            );
        }
    }
}
