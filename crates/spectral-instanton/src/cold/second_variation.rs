//! The matrix of the second variation of the action in the cosines of an orbit,
//! and the eigenvalues that its Morse index needs.
//!
//! An orbit on a surface whose curvature has a kink can take a thousand and more
//! cosines. The matrix then has more than ten thousand rows. A sum over the
//! nodes for each entry, and all eigenvalues, would take much longer than the
//! orbit and its rate.

use std::f64::consts::PI;

use faer::linalg::triangular_solve::{solve_lower_triangular_in_place, solve_upper_triangular_in_place};
use faer::linalg::solvers::Llt;
use faer::{Mat, MatRef, Par, Side};

use crate::cbe::rounding_gamma;
use crate::chirp::{self, AmplitudeMode, ChirpGrid};
use crate::error::SiError;
use crate::{dct, linalg};

/// Most cosines for which all eigenvalues are computed.
const ALL: usize = 192;

/// Fewest cosines that are kept where the others are eliminated.
const KEPT: usize = 96;

/// Most shifts in the search for the lowest eigenvalue.
const SHIFTS: usize = 12;

/// `∂²S/∂c∂c` in `k_count` cosines, row by row. `hessians` has the Hessian of the
/// surface at each node of `grid`, without masses.
///
/// `2 cos kφ cos lφ = cos (k − l)φ + cos (k + l)φ`, so an entry of the potential
/// part is half the sum of two cosine moments of the Hessian, and one of the
/// kinetic part half the difference of two moments of `φ̇`. An envelope of the
/// cosines breaks that, and there each entry is a sum over the nodes.
pub(super) fn assembled(
    hessians: &[f64],
    masses: &[f64],
    k_count: usize,
    grid: &ChirpGrid,
) -> Result<Vec<f64>, SiError> {
    let d = masses.len();
    let cells = d * d;
    if d == 0 || k_count == 0 || hessians.len() != grid.nodes() * cells {
        return Err(SiError::value(
            "the Hessians of the path do not match the chirp grid",
        ));
    }
    if grid.map.amplitude_mode() == AmplitudeMode::Envelope {
        return summed(hessians, masses, k_count, grid);
    }
    let n = k_count * d;
    let mut samples = hessians.to_vec();
    for (hessian, rate) in samples.chunks_exact_mut(cells).zip(&grid.rate) {
        for value in hessian {
            *value /= rate;
        }
    }
    let count = 2 * k_count - 1;
    let potential = dct::cc_project(&samples, grid.m, count, cells, 2.0 * PI)?;
    let kinetic = dct::cc_project(&grid.rate, grid.m, count, 1, 2.0 * PI)?;
    let mut matrix = vec![0.0; n * n];
    for k in 0..k_count {
        for l in 0..k_count {
            let (near, far) = (k.abs_diff(l), k + l);
            for a in 0..d {
                let row = &mut matrix[(k * d + a) * n + l * d..][..d];
                for (b, entry) in row.iter_mut().enumerate() {
                    let cell = a * d + b;
                    *entry = 0.5 * (potential[near * cells + cell] + potential[far * cells + cell]);
                }
                let waves = 0.5 * k as f64 * l as f64;
                row[a] += masses[a] * waves * (kinetic[near] - kinetic[far]);
            }
        }
    }
    Ok(matrix)
}

/// [`assembled`] by a sum over the nodes for each entry.
fn summed(
    hessians: &[f64],
    masses: &[f64],
    k_count: usize,
    grid: &ChirpGrid,
) -> Result<Vec<f64>, SiError> {
    let d = masses.len();
    let n = k_count * d;
    let mut matrix = vec![0.0; n * n];
    for (t, hessian) in hessians.chunks_exact(d * d).enumerate() {
        let weight = 2.0 * grid.weights[t] / grid.rate[t];
        let waves: Vec<f64> = (0..k_count)
            .map(|k| grid.map.basis(k, grid.phi[t], 0))
            .collect();
        for k in 0..k_count {
            for l in 0..k_count {
                let factor = weight * waves[k] * waves[l];
                for a in 0..d {
                    for b in 0..d {
                        matrix[(k * d + a) * n + l * d + b] += factor * hessian[a * d + b];
                    }
                }
            }
        }
    }
    for column in 0..n {
        let mut probe = vec![0.0; n];
        probe[column] = 1.0;
        let kinetic = chirp::kinetic_gradient(&probe, k_count, masses, grid)?;
        for (row, value) in kinetic.iter().enumerate() {
            matrix[row * n + column] += *value;
        }
    }
    Ok(matrix)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chirp::ChirpMap;
    use crate::galerkin::dealias_m;

    const MASSES: [f64; 2] = [1.0, 2.5];

    fn grid(k_count: usize) -> ChirpGrid {
        let map = ChirpMap::new(1.4, 0.3).expect("a chirped map");
        ChirpGrid::new(map, 40.0, dealias_m(k_count)).expect("grid")
    }

    /// Hessians along a path that crosses a barrier of curvature `−depth`, with a
    /// jump beside it as a surface made of pieces has one.
    fn hessians(grid: &ChirpGrid, depth: f64) -> Vec<f64> {
        let middle = grid.tau[grid.nodes() / 2];
        let at = |tau: &f64| {
            let near = 1.0 / (tau - middle).cosh().powi(2);
            let jump = if *tau > middle + 2.0 { 0.01 } else { 0.0 };
            let across = 0.3 * near + jump;
            [1.0 - (1.0 + depth) * near, across, across, 2.0 + near]
        };
        grid.tau.iter().flat_map(at).collect()
    }

    #[test]
    fn the_moments_give_the_sum_over_the_nodes() {
        for (k_count, map) in [
            (3, ChirpMap::plain(1.2).expect("a plain map")),
            (40, ChirpMap::new(1.4, 0.3).expect("a chirped map")),
        ] {
            let grid = ChirpGrid::new(map, 40.0, dealias_m(k_count)).expect("grid");
            let hessians = hessians(&grid, 4.0);
            let moments = assembled(&hessians, &MASSES, k_count, &grid).expect("moments");
            let sums = summed(&hessians, &MASSES, k_count, &grid).expect("sums");
            let largest = sums
                .iter()
                .fold(0.0_f64, |most, value| most.max(value.abs()));
            for (moment, sum) in moments.iter().zip(&sums) {
                assert!((moment - sum).abs() < 1e-13 * largest, "{moment} {sum}");
            }
        }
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
            let mut matrix = assembled(&hessians(&grid, depth), &MASSES, k_count, &grid)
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
