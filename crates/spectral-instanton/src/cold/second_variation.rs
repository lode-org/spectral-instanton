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
//! spectrum, or with many cosines the eigenvalues that decide its index.

use faer::linalg::triangular_solve::{solve_lower_triangular_in_place, solve_upper_triangular_in_place};
use faer::linalg::solvers::Llt;
use faer::{Mat, MatRef, Par, Side};
use rgsafemath_core::gemv_dot2;

use super::{AmplitudeMode, PI};
use crate::cbe::rounding_gamma;
use crate::chirp::{self, ChirpGrid};
use crate::dct;
use crate::error::{SiError, SpdRefusal};
use crate::galerkin::pair_block;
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

/// Most cosines for which all eigenvalues are computed.
const ALL: usize = 192;

/// Fewest cosines that are kept where the others are eliminated.
const KEPT: usize = 96;

/// Most shifts in the search for the lowest eigenvalue.
const SHIFTS: usize = 12;

/// [`jacobian`] for the Hessians at the nodes in one array.
pub(super) fn assembled(
    hessians: &[f64],
    masses: &[f64],
    k_count: usize,
    grid: &ChirpGrid,
) -> Result<Vec<f64>, SiError> {
    let cells = masses.len() * masses.len();
    if cells == 0 || k_count == 0 || hessians.len() != grid.nodes() * cells {
        return Err(SiError::value(
            "the Hessians of the path do not match the chirp grid",
        ));
    }
    let hessians: Vec<Vec<f64>> = hessians.chunks_exact(cells).map(<[f64]>::to_vec).collect();
    jacobian(k_count, masses, grid, &hessians)
}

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
    let mut jac = pair_block(&potential, d, k_count);
    for k in 0..k_count {
        for l in 0..k_count {
            let motion = 0.5 * (k * l) as f64 * (kinetic[k.abs_diff(l)] - kinetic[k + l]);
            for (a, mass) in masses.iter().enumerate() {
                jac[(k * d + a) * n + l * d + a] += mass * motion;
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

/// The [`ends`], or for many cosines the [`deciding_eigenvalues`] where one
/// factorization does not show the place of the others.
pub(super) fn deciding(
    matrix: &[f64],
    k_count: usize,
    d: usize,
    soft: Option<&[f64]>,
    lift: f64,
    tolerance: f64,
) -> Result<Vec<f64>, SiError> {
    let n = k_count * d;
    if k_count <= ALL {
        return ends(matrix, n, soft, lift, tolerance);
    }
    match factored_ends(matrix, n, soft, lift, tolerance)? {
        Some(ends) => Ok(ends),
        None => deciding_eigenvalues(matrix, k_count, d),
    }
}

/// Eigenvalues with which the sign of every eigenvalue of the symmetric `matrix`
/// is counted: `d` coordinates in `k_count` cosines, the cosines in order.
///
/// Up to [`ALL`] cosines these are the eigenvalues. In more, the high cosines are
/// stiff through their kinetic energy, and their block `H` is positive definite.
/// With `B` its coupling to the block `A` of the low ones, the matrix has as many
/// negative eigenvalues as `S = A − Bᵀ H⁻¹ B` (E. V. Haynsworth, Linear Algebra
/// Appl. 1, 73 (1968), doi:10.1016/0024-3795(68)90050-5).
///
/// The values returned then are those of `S x = μ (1 + ZᵀZ) x` with
/// `Z = H⁻¹ B`. They have the signs of `S`. An eigenvalue `λ` of the matrix close
/// to zero is one of them up to `λ²` over the lowest eigenvalue of `H`, because
/// `1 + ZᵀZ` is the slope of `S` when the matrix is shifted. The last value stands
/// for the eliminated ones. It is the largest sum over a row, a bound of the
/// largest eigenvalue.
pub(super) fn deciding_eigenvalues(
    matrix: &[f64],
    k_count: usize,
    d: usize,
) -> Result<Vec<f64>, SiError> {
    let n = k_count * d;
    let Some(Eliminated {
        high, half, kept, ..
    }) = eliminated(matrix, k_count, d)?
    else {
        return linalg::eigvalsh_values(matrix, n);
    };
    let low = kept.nrows();
    let mut half = half;
    solve_upper_triangular_in_place(high.L().transpose(), half.as_mut(), Par::Seq);
    let slope = Mat::<f64>::identity(low, low) + half.transpose() * &half;
    let slope = slope
        .llt(Side::Lower)
        .map_err(|_| SiError::runtime("the slope of the reduced second variation is singular"))?;
    let mut scaled = kept;
    solve_lower_triangular_in_place(slope.L(), scaled.as_mut(), Par::Seq);
    let mut scaled = scaled.transpose().to_owned();
    solve_lower_triangular_in_place(slope.L(), scaled.as_mut(), Par::Seq);
    let mut values = symmetric_values(&scaled)?;
    let rows = matrix.chunks_exact(n);
    let largest = rows.map(|row| row.iter().map(|value| value.abs()).sum::<f64>());
    values.push(largest.fold(0.0, f64::max));
    Ok(values)
}

/// The lowest eigenvalue of the symmetric `matrix`, within `bar`.
///
/// The lowest value of [`deciding_eigenvalues`] is a Rayleigh quotient, and so
/// lies above the eigenvalue by the square of the error of its vector. With the
/// matrix shifted by it the next one is a correction, and these converge
/// quadratically.
pub(super) fn lowest_eigenvalue(
    matrix: &[f64],
    k_count: usize,
    d: usize,
    bar: f64,
) -> Result<f64, SiError> {
    let n = k_count * d;
    let mut shifted = matrix.to_vec();
    let mut lowest = 0.0;
    for _ in 0..SHIFTS {
        let change = deciding_eigenvalues(&shifted, k_count, d)?[0];
        lowest += change;
        if k_count <= ALL || change.abs() <= bar {
            return Ok(lowest);
        }
        for row in 0..n {
            shifted[row * n + row] = matrix[row * n + row] - lowest;
        }
    }
    Err(SiError::runtime(
        "the lowest eigenvalue of the second variation did not settle",
    ))
}

/// The number of negative eigenvalues of the symmetric `matrix`, and a distance
/// from zero inside which it has none.
///
/// Up to [`ALL`] cosines the distance is that of the nearest computed
/// eigenvalue, whose rounding the caller adds. In more, the matrix is shifted by
/// `±σ`. Both eliminations are exact for a matrix within `ε` of the shifted one
/// (N. J. Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed.,
/// theorems 8.5 and 10.3). When both count the same, no eigenvalue lies closer to
/// zero than `σ − ε`. The distance is zero where the counts differ or a sign is
/// open.
pub(super) fn enclosed_count(
    matrix: &[f64],
    k_count: usize,
    d: usize,
) -> Result<(usize, f64), SiError> {
    let n = k_count * d;
    let values = deciding_eigenvalues(matrix, k_count, d)?;
    if values.iter().any(|value| !value.is_finite()) {
        return Err(SiError::runtime(
            "a second-variation eigenvalue was not finite",
        ));
    }
    let negative = values.iter().filter(|value| **value < 0.0).count();
    let nearest = values.iter().fold(f64::INFINITY, |a, v| a.min(v.abs()));
    if values.len() == n {
        return Ok((negative, nearest));
    }
    for part in [0.99, 0.9, 0.5] {
        let shift = part * nearest;
        let mut allowance = 0.0_f64;
        let mut same = true;
        for signed in [shift, -shift] {
            let mut shifted = matrix.to_vec();
            for row in 0..n {
                shifted[row * n + row] -= signed;
            }
            let counted = match eliminated(&shifted, k_count, d)? {
                Some(eliminated) => eliminated.inertia()?,
                None => None,
            };
            match counted {
                Some((count, rounding)) if count == negative => {
                    allowance = allowance.max(rounding);
                }
                _ => {
                    same = false;
                    break;
                }
            }
        }
        if same {
            return Ok((negative, (shift - allowance).max(0.0)));
        }
    }
    Ok((negative, 0.0))
}

/// A symmetric matrix with its high cosines eliminated.
struct Eliminated {
    /// `H = L Lᵀ`.
    high: Llt<f64>,
    /// `L⁻¹ B`.
    half: Mat<f64>,
    /// `S = A − Bᵀ H⁻¹ B`.
    kept: Mat<f64>,
    /// Largest entry on the diagonal of the matrix.
    largest: f64,
}

/// Nothing up to [`ALL`] cosines, and where the block of the upper half of the
/// cosines is not positive definite.
fn eliminated(matrix: &[f64], k_count: usize, d: usize) -> Result<Option<Eliminated>, SiError> {
    let n = k_count * d;
    if matrix.len() != n * n || matrix.iter().any(|value| !value.is_finite()) {
        return Err(SiError::runtime("the second variation is not finite"));
    }
    if k_count <= ALL {
        return Ok(None);
    }
    let whole = MatRef::from_row_major_slice(matrix, n, n);
    let mut cosines = KEPT;
    while 2 * cosines <= k_count {
        let low = cosines * d;
        if let Ok(high) = whole.submatrix(low, low, n - low, n - low).llt(Side::Lower) {
            let mut half = whole.submatrix(low, 0, n - low, low).to_owned();
            solve_lower_triangular_in_place(high.L(), half.as_mut(), Par::Seq);
            let kept = whole.submatrix(0, 0, low, low) - half.transpose() * &half;
            let largest = (0..n).fold(0.0, |most: f64, row| most.max(whole[(row, row)].abs()));
            return Ok(Some(Eliminated {
                high,
                half,
                kept,
                largest,
            }));
        }
        cosines *= 2;
    }
    Ok(None)
}

impl Eliminated {
    /// The negative eigenvalues of the matrix, and a bound of the change of the
    /// matrix that makes this count exact. Nothing where rounding leaves the
    /// sign of an eigenvalue of `S` open.
    fn inertia(&self) -> Result<Option<(usize, f64)>, SiError> {
        let low = self.kept.nrows();
        let rows = low + self.half.nrows();
        let values = symmetric_values(&self.kept)?;
        let own = rounding_gamma(low * low)? * self.kept.norm_l2();
        if values.iter().any(|value| value.abs() <= own) {
            return Ok(None);
        }
        // An entry of `L Lᵀ`, `L (L⁻¹B)` or `BᵀH⁻¹B` is a sum of at most `rows`
        // products, in any order.
        let factors = self.high.L().norm_l2() + self.half.norm_l2();
        let rounding = rounding_gamma(rows + 2)? * factors * factors
            + rounding_gamma(2)? * (self.kept.norm_l2() + self.largest)
            + own;
        let negative = values.iter().filter(|value| **value < 0.0).count();
        Ok(Some((negative, rounding)))
    }
}

/// Eigenvalues of the symmetric part of `matrix`.
fn symmetric_values(matrix: &Mat<f64>) -> Result<Vec<f64>, SiError> {
    let n = matrix.nrows();
    let mut rows = Vec::with_capacity(n * n);
    for row in 0..n {
        rows.extend((0..n).map(|column| matrix[(row, column)].midpoint(matrix[(column, row)])));
    }
    linalg::eigvalsh_values(&rows, n)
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
    let solve = |rhs: &[f64]| -> Result<Vec<f64>, SiError> {
        let mut solution = vec![0.0; n];
        linalg::solve_spd_into(&factor, rhs, &mut solution).map_err(SiError::Spd)?;
        Ok(solution)
    };
    let product = |x: &[f64]| -> Vec<f64> {
        let mut image = vec![0.0; n];
        gemv_dot2(matrix, n, n, x, &mut image);
        image
    };
    let start = scattered(n);
    let Some(top) = outer_pairs(start.clone(), [f64::INFINITY, END_RESIDUAL], |x| {
        Ok(product(x))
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
    let image = solve(soft)?;
    let pivot = 1.0 - lift * linalg::dot(soft, &image);
    if pivot.is_nan() || pivot >= 0.0 {
        return Ok(None);
    }
    let mut near = unit(image.clone());
    linalg::add_scaled(&mut near, 1.0, &start);
    let Some(inverse) = outer_pairs(near, [LOWEST_RESIDUAL, END_RESIDUAL], |x| {
        let mut solution = solve(x)?;
        linalg::add_scaled(&mut solution, lift * linalg::dot(&image, x) / pivot, &image);
        Ok(solution)
    })?
    else {
        return Ok(None);
    };
    let vector = unit(inverse.vector);
    let mut rest = product(&vector);
    let lowest = linalg::dot(&vector, &rest);
    linalg::add_scaled(&mut rest, -lowest, &vector);
    let residual = linalg::norm2(&rest);
    // The solves lose their digits where `raised` is close to singular. This
    // residual is that of `matrix`, so an eigenvalue lies within it of `lowest`.
    // One eigenvalue lies below `floor`, and this has to be it. The others are
    // above `tolerance`, so the quotient errs by at most the square of the
    // residual over the distance to `tolerance`.
    let lowest_found =
        lowest + residual < floor && residual * residual <= tolerance * (tolerance - lowest);
    Ok(lowest_found.then(|| vec![lowest, floor + 1.0 / inverse.highest, top.highest]))
}

/// `vector` over its length.
fn unit(vector: Vec<f64>) -> Vec<f64> {
    let size = linalg::norm2(&vector);
    vector.into_iter().map(|value| value / size).collect()
}

/// A unit vector with entries of one size and signs without a pattern, the same
/// for every call. An eigenvector at an end of the spectrum has few large
/// entries, and this vector has a share of it wherever they are.
fn scattered(n: usize) -> Vec<f64> {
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
    vector: Vec<f64>,
    highest: f64,
}

/// Lanczos with full reorthogonalization from `start`, until the residuals of
/// the lowest and of the highest Ritz pair are at most `allowed` times their
/// values. `None` where [`LANCZOS_STEPS`] products do not reach that.
fn outer_pairs(
    start: Vec<f64>,
    allowed: [f64; 2],
    mut apply: impl FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
) -> Result<Option<OuterPairs>, SiError> {
    let n = start.len();
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut diagonal = Vec::new();
    let mut border = Vec::new();
    let mut next = start;
    for step in 1..=LANCZOS_STEPS.min(n) {
        next = unit(next);
        let image = apply(&next)?;
        diagonal.push(linalg::dot(&next, &image));
        basis.push(next);
        next = image;
        linalg::project(&mut next, &basis);
        linalg::project(&mut next, &basis);
        let size = linalg::norm2(&next);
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
            let mut vector = vec![0.0; n];
            for (j, direction) in basis.iter().enumerate() {
                linalg::add_scaled(&mut vector, vectors[j * step], direction);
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

    const MASSES: [f64; 2] = [1.0, 2.5];

    fn grid(k_count: usize) -> ChirpGrid {
        let map = ChirpMap::new(1.4, 0.3).expect("a chirped map");
        ChirpGrid::new(map, 40.0, dealias_m(k_count)).expect("grid")
    }

    /// Hessians along a path that crosses a barrier of curvature `−depth`, with a
    /// jump beside it as a surface made of pieces has one.
    fn hessians(grid: &ChirpGrid, depth: f64) -> Vec<Vec<f64>> {
        let middle = grid.tau[grid.nodes() / 2];
        let at = |tau: &f64| {
            let near = 1.0 / (tau - middle).cosh().powi(2);
            let jump = if *tau > middle + 2.0 { 0.01 } else { 0.0 };
            let across = 0.3 * near + jump;
            vec![1.0 - (1.0 + depth) * near, across, across, 2.0 + near]
        };
        grid.tau.iter().map(at).collect()
    }

    /// One, two and more negative directions, and a direction so soft that only
    /// its sign decides, on either side of zero.
    #[test]
    fn the_kept_cosines_count_the_negative_directions_of_all() {
        let (k_count, d) = (ALL + 8, MASSES.len());
        let grid = grid(k_count);
        let n = k_count * d;
        let negative = |values: &[f64]| values.iter().filter(|value| **value < 0.0).count();
        let mut seen = Vec::new();
        for depth in [1.0, 5.0, 30.0] {
            let mut matrix = jacobian(k_count, &MASSES, &grid, &hessians(&grid, depth))
                .expect("second variation");
            let all = linalg::eigvalsh_values(&matrix, n).expect("all eigenvalues");
            let kept = deciding_eigenvalues(&matrix, k_count, d).expect("deciding eigenvalues");
            assert!(kept.len() < n);
            assert_eq!(negative(&kept), negative(&all), "{depth}");
            assert!(kept.last() >= all.last(), "{depth}");
            let nearest = all
                .iter()
                .fold(f64::INFINITY, |a, value| a.min(value.abs()));
            let (count, margin) = enclosed_count(&matrix, k_count, d).expect("a count");
            assert_eq!(count, negative(&all), "{depth}");
            let part = margin / nearest;
            assert!(part > 0.9 && part <= 1.0, "{depth}: {part}");
            seen.push(negative(&all));

            let mut moved = 0.0;
            for soft in [1e-7, -1e-7] {
                let shift = all[1] - soft - moved;
                moved += shift;
                for row in 0..n {
                    matrix[row * n + row] -= shift;
                }
                let kept = deciding_eigenvalues(&matrix, k_count, d).expect("deciding eigenvalues");
                assert_eq!(negative(&kept), if soft < 0.0 { 2 } else { 1 }, "{depth}");
                assert!((kept[1] / soft - 1.0).abs() < 1e-3, "{depth}: {}", kept[1]);
                let (count, margin) = enclosed_count(&matrix, k_count, d).expect("a count");
                assert_eq!(count, if soft < 0.0 { 2 } else { 1 }, "{depth}");
                assert!(margin < 1e-7, "{depth}: {margin:e}");
                let lowest = lowest_eigenvalue(&matrix, k_count, d, 1e-11).expect("the lowest");
                assert!(
                    (lowest - (all[0] - moved)).abs() < 1e-10,
                    "{depth}: {lowest}"
                );
            }
        }
        assert_eq!(seen[0], 1);
        assert!(seen[1] > 1 && seen[2] > seen[1], "{seen:?}");
    }
}
