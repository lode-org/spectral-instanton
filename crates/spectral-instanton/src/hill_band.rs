//! Log-determinant and inertia of the bordered Hill core by elimination in a
//! band.
//!
//! In the basis `1, sqrt(2) cos(nu_j tau), sqrt(2) sin(nu_j tau)` with
//! `nu_j = 2 pi j / beta` the operator `-d^2/dtau^2 + W(tau)` has the blocks
//!
//! ```text
//! A_jl = nu_j^2 delta_jl + W_|j-l| + W_(j+l)     cosines
//! A_jl = nu_j^2 delta_jl + W_|j-l| - W_(j+l)     sines
//! ```
//!
//! with the Fourier coefficients `W_n` of the Hessian along the orbit. An
//! orbit released from rest is even in time, so `W_n` is real and the cosines
//! do not couple to the sines. The Hessian is a smooth function of `tau`, so
//! `W_n` falls off exponentially and a mode feels its near neighbours only.
//! The high modes are positive definite, the one negative direction and the
//! soft ones live in the lowest few. That is the shape
//! [`rgmin::banded`] eliminates: high modes first, the lowest modes and the
//! kernel vectors of the border in the dense remainder.
//!
//! # What a dropped coupling costs
//!
//! Let `A` be the matrix of a sector with its border, `B` the one without the
//! dropped couplings and `E = A - B`. The change of `log|det|` is
//! `log|det(I + B^-1 E)|`, and [`rgmin::log_det_change`] bounds it from norms
//! of the blocks of `B^-1` and `E`:
//!
//! ```text
//! |change| <= sum_jl g_jl |E_lj|_* + y^2 / (2 (1 - y)),   y = |T^-1 g f T|_F,
//! ```
//!
//! where `|E|_*` is the nuclear norm, `f` holds the Frobenius norms of `E` and
//! `T` the square roots of the diagonal of `g`. The norms of `E` follow from
//! those of `W_n`. The norms `g` of the inverse come from two sources. The
//! high modes obey `|A_jj^-1| <= 1 / (nu_j^2 + min eig W_0 - |W_2j|)`, and
//! [`rgmin::block_inverse_bounds`] turns that and the norms of their couplings
//! into bounds for the inverse of the whole block. The remainder is small and
//! dense, and its inverse is computed. Below `y = 1` no eigenvalue crosses
//! zero, so the count of negative directions is that of the full matrix.
//!
//! The bound is part of the result and the widths are chosen so that it stays
//! within the tolerance of the caller. When no choice saves work, or none
//! meets the tolerance, every coupling is kept and nothing is dropped.
//!
//! # What rounding costs
//!
//! The factor of the high modes `H` and the Schur complement `S` of the rest
//! come out as those of a matrix `A + E`. With `u` the unit roundoff, `s_a`
//! the norm of row `a` of the factor, `p` panels of `w` columns and
//! `m = p + w + 4`,
//!
//! ```text
//! |E_ab| <= m u s_a s_b + p u |S_ab|
//! ```
//!
//! (Higham, Theorem 10.3, for the products and subtractions of each entry).
//! The frequencies add a relative error of the diagonal, and the transform
//! that gave the `W_n` adds the matrix of a function of `tau` that is small in
//! every point. The remainder is brought to entries of order one by a diagonal
//! `D` and diagonalized, `D S D = Q Theta Q^T`. Then
//!
//! ```text
//! (A + E)^-1 = [H^-1, 0; 0, 0] + sum_i y_i y_i^T / theta_i,
//! y_i = [-H^-1 C; I] D q_i,
//! ```
//!
//! with the couplings `C` between `H` and the rest. Each part of `E` obeys
//! `|y_i^T E y_j| <= e_i e_j` with a number `e_i` that follows from `s`, the
//! frequencies and the norms of the blocks of `y_i`. With `h` the same for the
//! first term,
//!
//! ```text
//! y = h + sum_i e_i^2 / |theta_i|
//! ```
//!
//! bounds the trace and the Frobenius norm in the series above, so the change
//! of `log|det|` is at most `y + y^2 / (2 (1 - y))` and no eigenvalue crosses
//! zero while `y < 1`. That is part of the result too. At `y >= 1` rounding
//! decides the sign of an eigenvalue, the count of negative directions is
//! unknown, and the section is refused as [`SiError::UnresolvedMorse`].
//!
//! The largest term belongs to the softest eigenvalue, the separation of kink
//! and antikink, which falls as `exp(-omega beta / 2)`. An error relative to
//! the norm of the whole matrix would leave its sign open long before rounding
//! does. The numbers `e_i` see the few low modes that its eigenvector holds.
//!
//! # Choice of method
//!
//! An initial-value problem in time gives the determinant of the whole
//! operator at a cost that does not depend on the number of modes (Dunne). The
//! tail behind the mode cutoff completes the determinant of exactly this
//! section, so the section itself is factored here. A low-rank update of the
//! free operator has the rank of the coupling, which for a Hessian that varies
//! in every coordinate is all of it. Stochastic estimates of a log-determinant
//! carry a statistical error far above the tolerances asked for.
//!
//! # References
//!
//! - E. V. Haynsworth, Linear Algebra Appl. 1, 73 (1968),
//!   doi:10.1016/0024-3795(68)90050-5: the inertia of a partitioned matrix is
//!   that of its leading block plus that of the Schur complement.
//! - B. Simon, Adv. Math. 24, 244 (1977), doi:10.1016/0001-8708(77)90057-3:
//!   determinants of trace-class perturbations of the identity.
//! - R. A. Horn and C. R. Johnson, Matrix Analysis, 2nd ed., Cambridge
//!   University Press (2012), doi:10.1017/CBO9781139020411: the bounds of
//!   Collatz and Wielandt on the largest eigenvalue of a nonnegative matrix.
//! - N. J. Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed.,
//!   SIAM (2002), doi:10.1137/1.9780898718027: the backward error of the
//!   Cholesky factorization and of the fast Fourier transform.
//! - G. V. Dunne, J. Phys. A 41, 304006 (2008),
//!   doi:10.1088/1751-8113/41/30/304006: functional determinants from
//!   initial-value problems.

use std::f64::consts::{LN_2, PI, SQRT_2};

use ndarray::{Array1, ArrayView1};
use rgmin::banded::{elimination_flops, BandedOptions, BandedSymmetric};
use rgmin::vecops::{axpy, Acc};
use rgmin::{block_inverse_bounds, log_det_change, partitioned_inverse_bounds, CertificateError};
use rustfft::num_complex::Complex;

use crate::error::SiError;
use crate::linalg;
use crate::log_domain::log2;
use crate::outward::{add_up, mul_up, sqrt_up};
use rgsafemath_core::{ln_certified, sincospi_certified};

/// Largest imaginary part, relative to the largest real one, of an even
/// Hessian. The imaginary parts are its odd part in time. What is dropped of
/// them is charged like rounding.
const EVEN: f64 = 1e-12;

/// Share of the log-determinant tolerance that dropped couplings may take.
const SHARE: f64 = 0.1;

/// Share of that limit the first choice of the widths aims at. The widths come
/// from an estimate of the change at leading order, the acceptance from its
/// bound, which on the matrices of the H + CH4 orbits is 0.8 to 1.7 times the
/// estimate. The rest is room for orbits where the two are further apart.
const AIM: f64 = 0.2;

/// Choices of the widths before every coupling is kept.
const PASSES: usize = 3;

/// Unit roundoff.
pub(crate) const UNIT: f64 = 0.5 * f64::EPSILON;

/// Relative rounding of the `nu_j^2` on the diagonal: `pi`, a product and a
/// quotient for `nu_j`, all doubled by the square, the square itself and the
/// sum with the mean Hessian.
pub(crate) const FREQUENCY: f64 = 7.0 * UNIT;

/// Smallest share of its diagonal that the lower bound on the eigenvalues of
/// an eliminated mode keeps. A mode below it can hold an eigenvalue near zero,
/// and those are resolved one by one in the remainder.
const CLEAR: f64 = 1e-3;

/// Log-determinant of the core with its kernel removed.
#[derive(Debug, Clone)]
pub(crate) struct HillCoreDeterminant {
    /// `log|det A|` on the complement of the kernel vectors.
    pub log_abs_det: f64,
    /// Negative directions on that complement.
    pub negative: usize,
    /// Bound on the change of `log_abs_det` from the dropped couplings.
    pub dropped: f64,
    /// Bound on the rounding error of `log_abs_det`.
    pub rounding: f64,
    /// One entry per parity sector, cosines first, or a single one when the
    /// Hessian is not even in time.
    pub sectors: Vec<HillSectorWork>,
}

impl HillCoreDeterminant {
    /// Bound on the error of `log_abs_det`.
    ///
    /// `rounding` bounds the factorization. `dropped` bounds the couplings the
    /// band leaves out and is computed from the inverse of the factored
    /// matrix. A relative error `r` of that inverse multiplies the dropped
    /// part by `1 / (1 - r)` when `r < 1`. When `dropped` is zero the bound is
    /// exactly `rounding`. When `r >= 1` the inverse is not known and the
    /// bound is infinite.
    pub(crate) fn error(&self) -> f64 {
        if self.dropped == 0.0 {
            self.rounding
        } else if self.rounding < 1.0 {
            self.dropped / (1.0 - self.rounding) + self.rounding
        } else {
            f64::INFINITY
        }
    }
}

/// How one parity sector of the bordered Hill core was factored.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct HillSectorWork {
    /// Rows without the border.
    pub rows: usize,
    /// Rows eliminated in the band. Zero when every coupling was kept.
    pub eliminated: usize,
    /// Largest distance between two coupled modes that was kept.
    pub widest: usize,
    /// Floating-point operations of the factorization.
    pub flops: f64,
    /// Bound on the change of the log-determinant from the couplings that were
    /// dropped in this sector.
    pub dropped: f64,
    /// Bound on the rounding error of the log-determinant of this sector.
    pub rounding: f64,
}

/// Fourier coefficients of the Hessian and the vectors of the border.
pub(crate) struct HillCore<'a> {
    /// `nq` blocks of `d x d` coefficients, periodic order.
    pub hat: &'a [Complex<f64>],
    pub d: usize,
    pub beta: f64,
    /// Highest mode kept.
    pub modes: usize,
    /// Orthonormal kernel vectors, one column each, in the row order
    /// `1, cos 1, sin 1, cos 2, ...` of the dense matrix.
    pub kernel: &'a [f64],
    pub rank: usize,
}

impl HillCore<'_> {
    fn check(&self) -> Result<(), SiError> {
        let rows = self.d * (2 * self.modes + 1);
        if self.d == 0
            || self.modes == 0
            || self.hat.len() < (2 * self.modes + 1) * self.d * self.d
            || self.kernel.len() != rows * self.rank
        {
            return Err(SiError::value("Hill core dimensions"));
        }
        if !(self.beta > 0.0 && self.beta.is_finite()) {
            return Err(SiError::value("Hill core inverse temperature"));
        }
        Ok(())
    }
}

/// Factor the core with an error of at most a tenth of `tolerance` from
/// dropped couplings. The rounding error is bounded, and a core with an
/// eigenvalue whose sign it decides is refused.
pub(crate) fn hill_core_determinant(
    core: &HillCore<'_>,
    tolerance: f64,
) -> Result<HillCoreDeterminant, SiError> {
    core.check()?;
    if !(tolerance > 0.0) {
        return Err(SiError::value("Hill core tolerance"));
    }
    let parity = border_parity(core);
    let harmonics = Harmonics::new(core, parity.is_some())?;
    let sectors = split(core, &harmonics, parity);
    let limit = SHARE * tolerance / sectors.len() as f64;
    let mut total = HillCoreDeterminant {
        log_abs_det: 0.0,
        negative: 0,
        dropped: 0.0,
        rounding: 0.0,
        sectors: Vec::with_capacity(sectors.len()),
    };
    for sector in &sectors {
        let gram = sector.gram_log_det()?;
        let factored = sector.factor(limit)?;
        if let Some(open) = factored.open {
            return Err(SiError::unresolved_morse(
                total.negative + factored.negative.saturating_sub(sector.rank),
                open.count,
                open.rounding,
                open.size,
            ));
        }
        let negative = factored
            .negative
            .checked_sub(sector.rank)
            .ok_or_else(|| SiError::runtime("an analytic kernel border has no negative partner"))?;
        let before = total.log_abs_det;
        total.log_abs_det += factored.log_abs_det - gram;
        total.negative += negative;
        total.dropped = add_up(total.dropped, factored.work.dropped);
        // Two sums, and a Gram matrix that is the identity up to rounding.
        let pairs = (sector.rank * (sector.rank + 1)) as f64;
        total.rounding += factored.work.rounding
            + UNIT * (2.0 * pairs + factored.log_abs_det.abs() + before.abs());
        total.sectors.push(factored.work);
    }
    total.rounding += UNIT * total.log_abs_det.abs();
    Ok(total)
}

/// The inverse of the core with its kernel removed.
#[cfg_attr(test, derive(Clone))]
pub(crate) struct HillCoreInverse {
    d: usize,
    beta: f64,
    sectors: Vec<InverseSector>,
}

#[cfg_attr(test, derive(Clone))]
struct InverseSector {
    factor: linalg::SymFactor,
    /// Rows with the border.
    order: usize,
    /// Mode and parity of each `d` rows in front of the border.
    functions: Vec<(usize, Part)>,
}

impl HillCoreInverse {
    /// Factor the sectors as dense matrices.
    pub(crate) fn new(core: &HillCore<'_>) -> Result<Self, SiError> {
        core.check()?;
        let parity = border_parity(core);
        let harmonics = Harmonics::new(core, parity.is_some())?;
        let sectors = split(core, &harmonics, parity)
            .iter()
            .map(|sector| {
                let order = sector.rows() + sector.rank;
                Ok(InverseSector {
                    factor: linalg::factor_symmetric(&sector.bordered(), order)?,
                    order,
                    functions: sector.functions().collect(),
                })
            })
            .collect::<Result<_, SiError>>()?;
        Ok(Self {
            d: core.d,
            beta: core.beta,
            sectors,
        })
    }

    /// The Green's function at equal times, for each `tau` of `times`: the
    /// row-major `d x d` matrix `sum_jl phi_j(tau) (A^-1)_jl phi_l(tau)` over
    /// the basis functions `phi` of the core. One solve serves all times.
    pub(crate) fn greens(&mut self, times: &[f64]) -> Result<Vec<Vec<f64>>, SiError> {
        let d = self.d;
        let mut greens = vec![vec![0.0; d * d]; times.len()];
        for sector in self.sectors.iter_mut().filter(|sector| sector.order > 0) {
            let values: Vec<Vec<f64>> = times
                .iter()
                .map(|tau| {
                    let value = |&(mode, part): &(usize, Part)| {
                        let (sine, cosine) =
                            sincospi_certified(2.0 * mode as f64 * tau / self.beta);
                        match part {
                            _ if mode == 0 => 1.0,
                            Part::Cosine => SQRT_2 * cosine,
                            Part::Sine => SQRT_2 * sine,
                        }
                    };
                    sector.functions.iter().map(value).collect()
                })
                .collect();
            // A column for each coordinate at each time.
            let block = sector.order * d;
            let mut columns = vec![0.0; block * times.len()];
            for (sources, values) in columns.chunks_exact_mut(block).zip(&values) {
                for (column, source) in sources.chunks_exact_mut(sector.order).enumerate() {
                    for (rows, value) in source.chunks_exact_mut(d).zip(values) {
                        rows[column] = *value;
                    }
                }
            }
            linalg::solve_symmetric_columns(&mut sector.factor, &mut columns)?;
            for ((green, solved), values) in greens
                .iter_mut()
                .zip(columns.chunks_exact(block))
                .zip(&values)
            {
                for (column, solution) in solved.chunks_exact(sector.order).enumerate() {
                    for (rows, value) in solution.chunks_exact(d).zip(values) {
                        for (row, entry) in rows.iter().enumerate() {
                            green[row * d + column] += value * entry;
                        }
                    }
                }
            }
        }
        Ok(greens)
    }
}

/// The two parity sectors, or the whole core in one when its border or its
/// Hessian mixes them.
fn split<'a>(
    core: &HillCore<'_>,
    harmonics: &'a Harmonics,
    parity: Option<(Vec<usize>, Vec<usize>)>,
) -> Vec<Sector<'a>> {
    match parity {
        Some((cosines, sines)) if harmonics.even() => vec![
            Sector::new(core, harmonics, &[Part::Cosine], &cosines),
            Sector::new(core, harmonics, &[Part::Sine], &sines),
        ],
        _ => {
            let all: Vec<usize> = (0..core.rank).collect();
            vec![Sector::new(
                core,
                harmonics,
                &[Part::Cosine, Part::Sine],
                &all,
            )]
        }
    }
}

/// Columns of the border that lie in the cosines and those that lie in the
/// sines. `None` when a column mixes the two.
fn border_parity(core: &HillCore<'_>) -> Option<(Vec<usize>, Vec<usize>)> {
    let d = core.d;
    let sine = |row: usize| row >= d && ((row - d) / d) % 2 == 1;
    let lies_in = |column: usize, parity: bool| {
        core.kernel
            .chunks_exact(core.rank)
            .enumerate()
            .all(|(row, line)| line[column] == 0.0 || sine(row) == parity)
    };
    let (sines, cosines): (Vec<usize>, Vec<usize>) =
        (0..core.rank).partition(|&column| lies_in(column, true));
    cosines
        .iter()
        .all(|&column| lies_in(column, false))
        .then_some((cosines, sines))
}

/// Coefficients `W_0` to `W_{2 modes}` and their norms.
struct Harmonics {
    d: usize,
    /// Real parts, symmetrized.
    re: Vec<f64>,
    /// Imaginary parts, symmetrized. Empty when the sines are factored on
    /// their own.
    im: Vec<f64>,
    /// Bound on the spectral norm of what rounding added to the Hessian, as a
    /// function of `tau`, on its way to the coefficients and to the blocks.
    rounding: f64,
    /// Smallest eigenvalue of `W_0`.
    floor: f64,
    /// Norms of the coupling a coefficient makes between two modes.
    spectral: Vec<f64>,
    nuclear: Vec<f64>,
    frobenius: Vec<f64>,
}

impl Harmonics {
    /// `separable` says that the border does not couple cosines to sines.
    fn new(core: &HillCore<'_>, separable: bool) -> Result<Self, SiError> {
        let (d, count) = (core.d, 2 * core.modes + 1);
        let cells = d * d;
        let part = |pick: fn(&Complex<f64>) -> f64| -> Vec<f64> {
            let mut out = vec![0.0; count * cells];
            for (block, from) in out
                .chunks_exact_mut(cells)
                .zip(core.hat.chunks_exact(cells))
            {
                for i in 0..d {
                    for j in 0..d {
                        block[i * d + j] = 0.5 * (pick(&from[i * d + j]) + pick(&from[j * d + i]));
                    }
                }
            }
            out
        };
        let largest = |values: &[f64]| values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let re = part(|z| z.re);
        let mut im = part(|z| z.im);
        if re.iter().chain(&im).any(|v| !v.is_finite()) {
            return Err(SiError::value("Hill Fourier coefficients must be finite"));
        }
        let mut rounding = harmonic_error(core.hat, cells);
        if separable && largest(&im) <= EVEN * largest(&re) {
            rounding += total_norm(core.hat, cells, |z| z.im * z.im);
            im.clear();
        }
        let mut out = Self {
            d,
            rounding,
            floor: 0.0,
            spectral: vec![0.0; count],
            nuclear: vec![0.0; count],
            frobenius: vec![0.0; count],
            re,
            im,
        };
        for n in 0..count {
            let eigen = linalg::eigvalsh(&out.re[n * cells..][..cells], d)?;
            if n == 0 {
                out.floor = eigen.iter().copied().fold(f64::INFINITY, f64::min);
            }
            let mut norms = symmetric_norms(&eigen);
            if !out.im.is_empty() {
                // A coupling holds [re, -im; im, re], and the triangle
                // inequality splits a complex coefficient into its parts.
                let other = symmetric_norms(&linalg::eigvalsh(&out.im[n * cells..][..cells], d)?);
                // The triangle inequality is an upper bound only when each
                // sum and product rounds upward.
                // `SQRT_2` lies above the root of two.
                let squares = add_up(mul_up(norms.2, norms.2), mul_up(other.2, other.2));
                norms = (
                    add_up(norms.0, other.0),
                    mul_up(2.0, add_up(norms.1, other.1)),
                    mul_up(SQRT_2, sqrt_up(squares)),
                );
            }
            (out.spectral[n], out.nuclear[n], out.frobenius[n]) = norms;
        }
        Ok(out)
    }

    fn even(&self) -> bool {
        self.im.is_empty()
    }
}

/// Bound on the rounding error of the harmonics of a function on `nodes`
/// points, as the largest value of the function of `tau` they add, relative to
/// the largest value of the function itself.
///
/// Three roundings weigh a Hessian with the masses, three more make a block of
/// the matrix from two coefficients. The transform adds a relative error that
/// grows with the logarithm of the grid (Higham, Theorem 24.2, for the root
/// mean square). `the_transform_stays_within_its_rounding` measures it for the
/// grids of the tests, with prime factors up to 1009.
pub(crate) fn harmonic_rounding(nodes: usize) -> f64 {
    UNIT * (6.0 + 2.0 * log2(nodes.max(2) as f64))
}

/// Bound on the spectral norm of what rounding has added to a Hessian by the
/// time its coefficients `hat`, blocks of `cells` numbers, make the matrix.
pub(crate) fn harmonic_error(hat: &[Complex<f64>], cells: usize) -> f64 {
    harmonic_rounding(hat.len() / cells) * total_norm(hat, cells, Complex::norm_sqr)
}

/// Sum of the Frobenius norms of all harmonics, which is not below the largest
/// norm that the function has along the orbit.
fn total_norm(hat: &[Complex<f64>], cells: usize, square: fn(&Complex<f64>) -> f64) -> f64 {
    hat.chunks_exact(cells)
        .map(|block| block.iter().map(square).sum::<f64>().sqrt())
        .sum()
}

/// Bounds on the spectral, nuclear and Frobenius norm of a symmetric matrix
/// from its computed eigenvalues.
///
/// Each eigenvalue counts with the backward error of the eigensolver, and
/// every sum, product and root rounds upward.
fn symmetric_norms(eigenvalues: &[f64]) -> (f64, f64, f64) {
    let largest = eigenvalues.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let error = rgsaddle::eigensolve::relative_zero_tolerance(largest, eigenvalues.len());
    let (mut nuclear, mut squares) = (0.0_f64, 0.0_f64);
    for value in eigenvalues {
        let bound = add_up(value.abs(), error);
        nuclear = add_up(nuclear, bound);
        squares = add_up(squares, mul_up(bound, bound));
    }
    (add_up(largest, error), nuclear, sqrt_up(squares))
}

/// Bound on a norm of the coupling between the modes `j` and `l` from that
/// norm of the coefficients. The sum and the constant factor round upward.
fn coupling(norms: &[f64], j: usize, l: usize) -> f64 {
    if j == 0 || l == 0 {
        mul_up(SQRT_2, norms[j + l])
    } else {
        add_up(norms[j.abs_diff(l)], norms[j + l])
    }
}

/// Largest singular value of a row-major matrix with `columns` columns.
fn spectral_norm(a: &[f64], columns: usize) -> Result<f64, SiError> {
    let mut gram = vec![0.0; columns * columns];
    for row in a.chunks_exact(columns) {
        for (line, &x) in gram.chunks_exact_mut(columns).zip(row) {
            for (g, &y) in line.iter_mut().zip(row) {
                *g += x * y;
            }
        }
    }
    let eigen = linalg::eigvalsh(&gram, columns)?;
    Ok(eigen.into_iter().fold(0.0, f64::max).sqrt())
}

#[derive(Clone, Copy, PartialEq)]
enum Part {
    Cosine,
    Sine,
}

struct Factored {
    log_abs_det: f64,
    /// Negative directions of the bordered matrix. With `open` set, only those
    /// that rounding cannot turn.
    negative: usize,
    open: Option<Open>,
    work: HillSectorWork,
}

/// Eigenvalues whose sign rounding decides.
#[derive(Clone, Copy)]
struct Open {
    count: usize,
    /// Rounding error and size of the least certain one, as curvatures along
    /// its vector.
    rounding: f64,
    size: f64,
}

/// A sector with its high modes eliminated.
struct Reduced {
    remainder: Remainder,
    log_abs_det: f64,
    negative: usize,
    open: Option<Open>,
    /// Bound on the rounding error of `log_abs_det`.
    rounding: f64,
    flops: f64,
}

/// An eigenvalue `theta` of the remainder and what rounding can add to it.
struct Share {
    theta: f64,
    error: f64,
    /// Squared norm of its vector over all modes.
    whole: f64,
}

impl Share {
    fn relative(&self) -> f64 {
        self.error / self.theta.abs()
    }
}

/// What rounding does to the log-determinant and to the count of negative
/// directions.
struct Rounding {
    bound: f64,
    negative: usize,
    open: Option<Open>,
}

impl Rounding {
    /// `block` is the part of the eliminated modes in the sum `y` of the
    /// module documentation, `logarithms` the sum of the sizes of all
    /// logarithms. Each of those and its sum are off by at most three units.
    fn new(block: f64, shares: &[Share], logarithms: f64) -> Self {
        let y = block + shares.iter().map(Share::relative).sum::<f64>();
        let negative = shares.iter().filter(|share| share.theta < 0.0);
        if y < 1.0 {
            return Self {
                bound: y + 0.5 * y * y / (1.0 - y) + 3.0 * UNIT * logarithms,
                negative: negative.count(),
                open: None,
            };
        }
        // Vectors whose shares add up to less than one span a space on which
        // the exact matrix is negative too.
        let mut sure: Vec<f64> = negative.map(Share::relative).collect();
        sure.sort_by(f64::total_cmp);
        let mut sum = 0.0;
        let negative = sure
            .iter()
            .take_while(|&&share| {
                sum += share;
                sum < 1.0
            })
            .count();
        let undecided = |relative: f64| usize::from(!(relative < 1.0));
        let mut open = Open {
            count: undecided(block),
            rounding: block,
            size: 1.0,
        };
        let mut largest = block;
        for share in shares {
            let relative = share.relative();
            open.count += undecided(relative);
            // In this order NaN is the largest value.
            if relative.total_cmp(&largest).is_gt() {
                largest = relative;
                open.rounding = share.error / share.whole;
                open.size = share.theta.abs() / share.whole;
            }
        }
        open.count = open.count.max(1);
        Self {
            bound: f64::INFINITY,
            negative,
            open: Some(open),
        }
    }
}

/// Spectrum of the Schur complement `S`, scaled to entries of order one by
/// powers of two on the diagonal of `D`.
struct Remainder {
    order: usize,
    /// Eigenvalues `theta` of `D S D`, ascending.
    values: Vec<f64>,
    /// `D q` for each unit eigenvector `q`, one row each.
    vectors: Vec<f64>,
    log_abs_det: f64,
    /// Sum of the sizes of the logarithms in `log_abs_det`.
    logarithms: f64,
    /// Bound on `|q_i^T F q_j|` for the error `F` of the scaled matrix.
    rounding: f64,
}

impl Remainder {
    /// `powers` holds the exponents of `D`. The entries of `schur` are the
    /// results of `panels` subtractions.
    fn new(mut schur: Vec<f64>, powers: &[i32], panels: usize) -> Result<Self, SiError> {
        let order = powers.len();
        let scale: Vec<f64> = powers.iter().map(|&k| 2.0_f64.powi(k)).collect();
        let (mut largest, mut widest) = (0.0_f64, 0.0_f64);
        for (line, &row) in schur.chunks_exact_mut(order.max(1)).zip(&scale) {
            let mut sum = 0.0;
            for (entry, &column) in line.iter_mut().zip(&scale) {
                *entry *= row * column;
                largest = largest.max(entry.abs());
                sum += entry.abs();
            }
            widest = widest.max(sum);
        }
        let (values, columns) = linalg::eigh(&schur, order)?;
        let mut vectors = vec![0.0; order * order];
        for (row, line) in columns.chunks_exact(order.max(1)).enumerate() {
            for (k, &entry) in line.iter().enumerate() {
                vectors[k * order + row] = scale[row] * entry;
            }
        }
        let scaled = -2.0 * powers.iter().map(|&k| f64::from(k)).sum::<f64>() * LN_2;
        let (mut sum, mut logarithms) = (Acc::from_value(scaled), scaled.abs());
        for value in &values {
            let term = ln_certified(value.abs());
            sum.add(term);
            logarithms += term.abs();
        }
        Ok(Self {
            order,
            values,
            vectors,
            log_abs_det: sum.value(),
            logarithms,
            rounding: rgsaddle::eigensolve::relative_zero_tolerance(largest, order)
                + panels as f64 * UNIT * widest,
        })
    }

    /// The inverse of `S`, row-major.
    fn inverse(&self) -> Vec<f64> {
        (0..self.order)
            .flat_map(|row| {
                let mut line = Array1::zeros(self.order);
                for (vector, value) in self.vectors.chunks_exact(self.order).zip(&self.values) {
                    axpy(vector[row] / value, ArrayView1::from(vector), &mut line);
                }
                line
            })
            .collect()
    }
}

/// The rows of one parity, or of both, highest mode first.
struct Sector<'a> {
    harmonics: &'a Harmonics,
    beta: f64,
    parts: &'static [Part],
    /// Lowest and highest mode.
    first: usize,
    top: usize,
    /// One row per kernel vector.
    border: Vec<f64>,
    rank: usize,
}

impl<'a> Sector<'a> {
    fn new(
        core: &HillCore<'_>,
        harmonics: &'a Harmonics,
        parts: &'static [Part],
        columns: &[usize],
    ) -> Self {
        let d = core.d;
        // Rows of a mode in the dense matrix.
        let source = |mode: usize, part: Part| match (mode, part) {
            (0, _) => 0,
            (_, Part::Cosine) => d + (mode - 1) * 2 * d,
            (_, Part::Sine) => (mode * 2) * d,
        };
        let mut sector = Self {
            harmonics,
            beta: core.beta,
            parts,
            first: usize::from(!parts.contains(&Part::Cosine)),
            top: core.modes,
            border: Vec::new(),
            rank: columns.len(),
        };
        let rows: Vec<usize> = sector
            .functions()
            .flat_map(|(mode, part)| (0..d).map(move |r| source(mode, part) + r))
            .collect();
        sector.border = columns
            .iter()
            .flat_map(|&c| rows.iter().map(move |&r| core.kernel[r * core.rank + c]))
            .collect();
        sector
    }

    /// Mode and parity of each `d` rows, in the order of the rows.
    fn functions(&self) -> impl Iterator<Item = (usize, Part)> + '_ {
        (self.first..=self.top).rev().flat_map(move |mode| {
            self.parts
                .iter()
                .filter(move |&&part| mode > 0 || part == Part::Cosine)
                .map(move |&part| (mode, part))
        })
    }

    fn frequency(&self, mode: usize) -> f64 {
        2.0 * PI * mode as f64 / self.beta
    }

    /// Rows of a mode above the lowest one.
    fn width(&self) -> usize {
        self.parts.len() * self.harmonics.d
    }

    fn rows_of(&self, mode: usize) -> usize {
        if mode == 0 {
            self.harmonics.d
        } else {
            self.width()
        }
    }

    fn start(&self, mode: usize) -> usize {
        (self.top - mode) * self.width()
    }

    fn end(&self, mode: usize) -> usize {
        self.start(mode) + self.rows_of(mode)
    }

    fn rows(&self) -> usize {
        self.end(self.first)
    }

    /// Write the coupling between the modes `j >= l` to `out`, row-major with
    /// `rows_of(l)` columns.
    fn block(&self, j: usize, l: usize, out: &mut [f64]) {
        let d = self.harmonics.d;
        let columns = self.rows_of(l);
        out.fill(0.0);
        let mut add = |a: usize, b: usize, from: &[f64], n: usize, scale: f64| {
            let source = &from[n * d * d..][..d * d];
            for (r, line) in source.chunks_exact(d).enumerate() {
                let target = &mut out[(a * d + r) * columns + b * d..][..d];
                for (t, &s) in target.iter_mut().zip(line) {
                    *t += scale * s;
                }
            }
        };
        let (re, im) = (&self.harmonics.re, &self.harmonics.im);
        for (a, &row) in self.parts.iter().enumerate() {
            if j == 0 && row == Part::Sine {
                continue;
            }
            for (b, &column) in self.parts.iter().enumerate() {
                if l == 0 && column == Part::Sine {
                    continue;
                }
                let sum = j + l;
                match (row, column) {
                    (Part::Cosine, Part::Cosine) if sum == 0 => add(a, b, re, 0, 1.0),
                    (Part::Cosine, Part::Cosine) if l == 0 => add(a, b, re, sum, SQRT_2),
                    (Part::Sine, Part::Cosine) if l == 0 => add(a, b, im, sum, -SQRT_2),
                    (Part::Cosine, Part::Cosine) => {
                        add(a, b, re, j - l, 1.0);
                        add(a, b, re, sum, 1.0);
                    }
                    (Part::Sine, Part::Sine) => {
                        add(a, b, re, j - l, 1.0);
                        add(a, b, re, sum, -1.0);
                    }
                    // <sqrt(2) cos p, W sqrt(2) sin q> holds
                    // -im W_(q-p) - im W_(q+p), and im W_(-n) = -im W_n.
                    (Part::Cosine, Part::Sine) => {
                        if j > l {
                            add(a, b, im, j - l, 1.0);
                        }
                        add(a, b, im, sum, -1.0);
                    }
                    (Part::Sine, Part::Cosine) => {
                        if j > l {
                            add(a, b, im, j - l, -1.0);
                        }
                        add(a, b, im, sum, -1.0);
                    }
                }
            }
        }
        if j == l {
            let square = self.frequency(j).powi(2);
            for r in 0..columns {
                out[r * columns + r] += square;
            }
        }
    }

    /// `log det` of the Gram matrix of the kernel vectors.
    fn gram_log_det(&self) -> Result<f64, SiError> {
        let rows = self.rows();
        let mut gram = vec![0.0; self.rank * self.rank];
        for (a, left) in self.border.chunks_exact(rows).enumerate() {
            for (b, right) in self.border.chunks_exact(rows).enumerate() {
                gram[a * self.rank + b] = linalg::dot(left, right);
            }
        }
        linalg::lu_logabs(&gram, self.rank)
            .map_err(|e| SiError::value(format!("Gram matrix of the analytic kernel: {e}")))
    }

    /// The bordered sector as a dense matrix.
    fn bordered(&self) -> Vec<f64> {
        let rows = self.rows();
        let order = rows + self.rank;
        let mut a = vec![0.0; order * order];
        let mut scratch = vec![0.0; self.width() * self.width()];
        for j in self.first..=self.top {
            for l in self.first..=j {
                let (height, columns) = (self.rows_of(j), self.rows_of(l));
                let block = &mut scratch[..height * columns];
                self.block(j, l, block);
                for (r, line) in block.chunks_exact(columns).enumerate() {
                    for (c, &value) in line.iter().enumerate() {
                        let (p, q) = (self.start(j) + r, self.start(l) + c);
                        a[p * order + q] = value;
                        a[q * order + p] = value;
                    }
                }
            }
        }
        for (b, line) in self.border.chunks_exact(rows).enumerate() {
            for (row, &value) in line.iter().enumerate() {
                a[(rows + b) * order + row] = value;
                a[row * order + rows + b] = value;
            }
        }
        a
    }

    /// Diagonal entries of the rows of a mode.
    fn diagonal(&self, mode: usize) -> Vec<f64> {
        let size = self.rows_of(mode);
        let mut block = vec![0.0; size * size];
        self.block(mode, mode, &mut block);
        block.into_iter().step_by(size + 1).collect()
    }

    /// `log|det|` and the negative directions of the bordered sector. Dropped
    /// couplings change the logarithm by at most `limit`.
    fn factor(&self, limit: f64) -> Result<Factored, SiError> {
        let core = self.lowest_dominated();
        if let Some(core) = core {
            if let Some(factored) = self.banded(core, limit)? {
                return Ok(factored);
            }
        }
        // Without a mode whose diagonal outweighs its couplings nothing is
        // eliminated, and every eigenvalue is resolved.
        let kept = vec![self.first; self.top + 1];
        let reduced = self.reduce(core.unwrap_or(self.top + 1), &kept)?;
        Ok(Factored {
            log_abs_det: reduced.log_abs_det,
            negative: reduced.negative,
            open: reduced.open,
            work: HillSectorWork {
                rows: self.rows(),
                eliminated: 0,
                widest: self.top - self.first,
                flops: reduced.flops,
                dropped: 0.0,
                rounding: reduced.rounding,
            },
        })
    }

    /// Lower bound on the smallest eigenvalue of the diagonal block of a mode.
    fn floor(&self, mode: usize) -> f64 {
        let own = if mode == 0 {
            0.0
        } else {
            self.harmonics.spectral[2 * mode]
        };
        self.frequency(mode).powi(2) + self.harmonics.floor - own
    }

    /// Lowest mode from which on the diagonal outweighs the couplings: with
    /// both scaled to a unit diagonal, the largest eigenvalue of the norms of
    /// the couplings is at most one half. Fewer modes have fewer couplings, so
    /// every higher mode has the property too.
    fn lowest_dominated(&self) -> Option<usize> {
        let (mut low, mut high) = (self.first, self.top + 1);
        while low < high {
            let middle = low + (high - low) / 2;
            if self.dominated(middle) {
                high = middle;
            } else {
                low = middle + 1;
            }
        }
        (high <= self.top).then_some(high)
    }

    fn dominated(&self, core: usize) -> bool {
        let clear = |mode: usize| {
            let size = self.frequency(mode).powi(2) + self.harmonics.spectral[0];
            let floor = self.floor(mode);
            floor > 0.0 && floor >= CLEAR * size
        };
        if !(core..=self.top).all(clear) {
            return false;
        }
        let scale: Vec<f64> = (core..=self.top)
            .map(|mode| self.floor(mode).sqrt().recip())
            .collect();
        // For a nonnegative matrix Y and a positive vector x the largest
        // eigenvalue lies between the extremes of (Y x)_i / x_i (Collatz and
        // Wielandt). A few steps of the power method close that interval.
        let mut x = vec![1.0_f64; scale.len()];
        for _ in 0..32 {
            let (mut low, mut high) = (f64::INFINITY, 0.0_f64);
            let next: Vec<f64> = (0..x.len())
                .map(|i| {
                    let mut sum = 0.0;
                    for k in 0..x.len() {
                        if k != i {
                            let norm = coupling(&self.harmonics.spectral, core + i, core + k);
                            sum += norm * scale[k] * x[k];
                        }
                    }
                    let value = scale[i] * sum;
                    low = low.min(value / x[i]);
                    high = high.max(value / x[i]);
                    // The shift keeps the iterate positive.
                    value + 1e-3 * x[i]
                })
                .collect();
            if high <= 0.5 {
                return true;
            }
            if low > 0.5 {
                return false;
            }
            let largest = next.iter().copied().fold(0.0, f64::max);
            x = next.into_iter().map(|v| v / largest).collect();
        }
        false
    }

    /// Lowest mode each mode stays coupled to, by mode.
    ///
    /// Without the coupling `A_jl` the log-determinant changes by about
    /// `|G_jj| |G_ll| |A_jl|_F^2` with the inverse `G`, estimated by `scale`.
    /// Every mode above the core gets the same share of `aim`. A lower mode
    /// keeps every coupling a higher one keeps, which makes the rows an
    /// envelope.
    fn kept(&self, scale: &[f64], core: usize, aim: f64) -> Vec<usize> {
        let share = aim / (self.top + 1 - core) as f64;
        let mut lowest = vec![self.first; self.top + 1];
        let mut bound = self.top;
        for j in (core..=self.top).rev() {
            let mut sum = 0.0;
            let mut l = self.first;
            while l < j {
                let norm = coupling(&self.harmonics.frobenius, j, l);
                // An underestimated sum would drop a coupling the share still holds.
                sum = add_up(sum, mul_up(mul_up(norm, norm), mul_up(scale[j], scale[l])));
                if sum > share {
                    break;
                }
                l += 1;
            }
            bound = bound.min(l);
            lowest[j] = bound.min(j);
        }
        lowest
    }

    /// Eliminate the high modes in a band. `None` when it is cheaper to keep
    /// every coupling, when no choice of the widths meets `limit`, and when
    /// rounding leaves a sign open, which only the full matrix can report.
    fn banded(&self, core: usize, limit: f64) -> Result<Option<Factored>, SiError> {
        let modes = (self.top + 1 - self.first) as f64;
        let certificate = 4.0 * modes.powi(3);
        let whole = dense_flops(self.rows() + self.rank);
        if certificate >= whole {
            return Ok(None);
        }
        // A mode below the core has about the inverse of the free operator.
        // The constant mode has none and counts as half a step.
        let half = 0.5 * self.frequency(1);
        let mut scale: Vec<f64> = (0..=self.top)
            .map(|mode| {
                if mode >= core {
                    self.floor(mode).recip()
                } else {
                    self.frequency(mode).max(half).powi(-2)
                }
            })
            .collect();
        let mut aim = AIM * limit;
        for _ in 0..PASSES {
            let kept = self.kept(&scale, core, aim);
            let leading = self.leading(core);
            // Both routes resolve the same remainder.
            let remainder = dense_flops(self.rows() - leading + self.rank);
            let band = elimination_flops(&self.reach(&kept, core), self.rank, leading);
            if band + remainder + certificate >= whole {
                return Ok(None);
            }
            let reduced = self.reduce(core, &kept)?;
            if reduced.open.is_some() {
                return Ok(None);
            }
            let inverse = self.inverse_norms(core, &kept, &reduced.remainder.inverse())?;
            match self.change(&kept, &inverse) {
                Ok(change) if change <= limit => {
                    let widest = (self.first..=self.top).map(|j| j - kept[j].max(self.first));
                    return Ok(Some(Factored {
                        log_abs_det: reduced.log_abs_det,
                        negative: reduced.negative,
                        open: None,
                        work: HillSectorWork {
                            rows: self.rows(),
                            eliminated: leading,
                            widest: widest.max().unwrap_or(0),
                            flops: reduced.flops + certificate,
                            dropped: change,
                            rounding: reduced.rounding,
                        },
                    }));
                }
                Ok(_) | Err(CertificateError::LargePerturbation { .. }) => {}
                Err(error) => return Err(SiError::runtime(format!("banded Hill bound: {error}"))),
            }
            // The bounds on the inverse replace the estimate.
            let count = self.top + 1 - self.first;
            for (block, mode) in (self.first..=self.top).rev().enumerate() {
                scale[mode] = inverse[block * count + block];
            }
            aim *= 0.1;
        }
        Ok(None)
    }

    /// Rows of the modes from `core` on.
    fn leading(&self, core: usize) -> usize {
        if core > self.top {
            0
        } else {
            self.end(core)
        }
    }

    /// Eliminate the modes from `core` on, with the couplings in `kept`, and
    /// resolve the eigenvalues of what is left.
    fn reduce(&self, core: usize, kept: &[usize]) -> Result<Reduced, SiError> {
        let leading = self.leading(core);
        let reach = self.reach(kept, core);
        let eliminated = self
            .assemble(kept, &reach)?
            .eliminate(leading)
            .map_err(|e| SiError::runtime(format!("Hill elimination: {e}")))?;
        let order = eliminated.order;
        let below = || (self.first..core).rev();

        // An entry is the result of at most `panels` products, each of `panel`
        // terms. Inside a panel the products have one term. The block of the
        // border is one product over all eliminated rows.
        let panel = BandedOptions::default().panel;
        let panels = leading.div_ceil(panel);
        let depth = (panel + panels + 4) as f64;
        let corner = (leading as f64 / depth).max(1.0);

        // Norms of the rows of the factor, from what they took off the
        // diagonal.
        let mut factor: Vec<f64> = below().flat_map(|mode| self.diagonal(mode)).collect();
        let modes = factor.len();
        factor.resize(order, 0.0);
        for (row, entry) in factor.iter_mut().enumerate() {
            let weight = if row < modes { 1.0 } else { corner };
            let taken = *entry - eliminated.schur[row * (order + 1)];
            *entry = (weight * taken.max(0.0)).sqrt();
        }

        // The rows of a mode get entries of order one. A kernel vector is
        // scaled against the lowest mode.
        let power = |mode: usize| {
            let size = self.frequency(mode.max(1)).powi(2) + self.harmonics.spectral[0];
            -(0.5 * log2(size)).round() as i32
        };
        let mut powers: Vec<i32> = below()
            .flat_map(|mode| std::iter::repeat_n(power(mode), self.rows_of(mode)))
            .collect();
        powers.resize(order, -power(self.first));
        let remainder = Remainder::new(eliminated.schur, &powers, panels)?;

        let mut log_abs_det = Acc::from_value(eliminated.log_det);
        log_abs_det.add(remainder.log_abs_det);
        let rounding = self.rounding(core, &factor, depth * UNIT, &remainder)?;
        let high = (self.top + 1 - core) as f64;
        let rest = (core - self.first + self.rank) as f64;
        Ok(Reduced {
            log_abs_det: log_abs_det.value(),
            negative: rounding.negative,
            open: rounding.open,
            rounding: rounding.bound,
            flops: elimination_flops(&reach, self.rank, leading)
                + 9.0 * (order as f64).powi(3)
                + high.powi(3) / 3.0
                + 2.0 * high.powi(2) * rest,
            remainder,
        })
    }

    /// Bound on the rounding error of the log-determinant, as derived in the
    /// module documentation. `factor` holds the norms of the rows of the
    /// factor below the eliminated block, `steps` the relative error of its
    /// products.
    fn rounding(
        &self,
        core: usize,
        factor: &[f64],
        steps: f64,
        remainder: &Remainder,
    ) -> Result<Rounding, SiError> {
        let harmonics = self.harmonics;
        let above = || (core..=self.top).rev();
        let below = || (self.first..core).rev();
        let high = self.top + 1 - core;
        let square = |mode: usize| self.frequency(mode).powi(2);
        let floors: Vec<f64> = above().map(|mode| self.floor(mode)).collect();
        let traces: Vec<f64> = above()
            .map(|mode| self.diagonal(mode).iter().sum())
            .collect();

        // The eliminated block. Its diagonal outweighs its couplings, so the
        // inverse of a mode is at most twice that of its own block.
        let (mut block, mut reach) = (0.0, 0.0);
        let mut logarithms = remainder.logarithms;
        for ((mode, floor), trace) in above().zip(&floors).zip(&traces) {
            let rows = self.rows_of(mode) as f64;
            block += 2.0 * rows / floor * (harmonics.rounding + FREQUENCY * square(mode));
            reach += (2.0 * trace / floor).sqrt();
            logarithms += rows
                * ln_certified(0.5 * floor)
                    .abs()
                    .max(ln_certified(*trace).abs());
        }
        block += steps * (self.width() as f64).sqrt() * reach * reach;

        // Norms of `H^-1 C`, one row for each mode and each kernel vector of
        // the remainder. The inverse of the matrix of the norms bounds the
        // norms of the inverse.
        let mut norms = vec![0.0; high * high];
        for ((line, row), floor) in norms
            .chunks_exact_mut(high.max(1))
            .zip(above())
            .zip(&floors)
        {
            for (entry, column) in line.iter_mut().zip(above()) {
                *entry = if row == column {
                    *floor
                } else {
                    -coupling(&harmonics.spectral, row, column)
                };
            }
        }
        let norms = linalg::factor_positive_definite(&norms, high)?;
        let mut solved = Vec::with_capacity(high * (core - self.first + self.rank));
        for column in below() {
            let source: Vec<f64> = above()
                .map(|mode| coupling(&harmonics.spectral, mode, column))
                .collect();
            solved.extend(linalg::solve_positive_definite(&norms, &source)?);
        }
        for vector in self.border.chunks_exact(self.rows()) {
            let source: Vec<f64> = above()
                .map(|mode| linalg::norm2(&vector[self.start(mode)..self.end(mode)]))
                .collect();
            solved.extend(linalg::solve_positive_definite(&norms, &source)?);
        }

        let offset = self.leading(core);
        let mut shares = Vec::with_capacity(remainder.order);
        for (vector, theta) in remainder
            .vectors
            .chunks_exact(remainder.order.max(1))
            .zip(&remainder.values)
        {
            let (modes, border) = vector.split_at(self.rows() - offset);
            let low: Vec<f64> = below()
                .map(|mode| {
                    linalg::norm2(&modes[self.start(mode) - offset..self.end(mode) - offset])
                })
                .collect();
            let mut top = Array1::zeros(high);
            let sizes = low.iter().copied().chain(border.iter().map(|v| v.abs()));
            for (line, size) in solved.chunks_exact(high.max(1)).zip(sizes) {
                axpy(size, ArrayView1::from(line), &mut top);
            }
            let (mut whole, mut kinetic) = (0.0, 0.0);
            for (mode, size) in above().zip(&top).chain(below().zip(&low)) {
                whole += size * size;
                kinetic += square(mode) * size * size;
            }
            let mut products = 0.0;
            for (size, trace) in top.iter().zip(&traces) {
                products += size * trace.sqrt();
            }
            for (entry, row) in vector.iter().zip(factor) {
                products += entry.abs() * row;
            }
            let error = harmonics.rounding * whole
                + FREQUENCY * kinetic
                + steps * products * products
                + remainder.rounding;
            shares.push(Share {
                theta: *theta,
                error,
                whole,
            });
        }
        Ok(Rounding::new(block, &shares, logarithms))
    }

    /// End of each row of the envelope.
    fn reach(&self, kept: &[usize], core: usize) -> Vec<usize> {
        let mut reach = Vec::with_capacity(self.rows());
        for mode in (self.first..=self.top).rev() {
            let end = if mode < core {
                self.rows()
            } else {
                self.end(kept[mode])
            };
            reach.resize(reach.len() + self.rows_of(mode), end);
        }
        reach
    }

    fn assemble(&self, kept: &[usize], reach: &[usize]) -> Result<BandedSymmetric, SiError> {
        let mut a = BandedSymmetric::zeros(reach, self.rank, &BandedOptions::default())
            .map_err(|e| SiError::runtime(format!("banded Hill envelope: {e}")))?;
        let mut scratch = vec![0.0; self.width() * self.width()];
        for j in self.first..=self.top {
            for l in kept[j]..=j {
                let (height, columns) = (self.rows_of(j), self.rows_of(l));
                let block = &mut scratch[..height * columns];
                self.block(j, l, block);
                for (r, line) in block.chunks_exact(columns).enumerate() {
                    let row = self.start(j) + r;
                    // The diagonal block is stored from its diagonal on.
                    let skip = if l == j { r } else { 0 };
                    let offset = self.start(l) + skip - row;
                    a.row_mut(row)[offset..][..columns - skip].copy_from_slice(&line[skip..]);
                }
            }
        }
        for (b, line) in self.border.chunks_exact(self.rows()).enumerate() {
            a.border_mut(b).copy_from_slice(line);
        }
        Ok(a)
    }

    /// Bounds on the norms of the blocks of the inverse of the kept matrix,
    /// modes only, highest mode first.
    ///
    /// `remainder` is the inverse of the Schur complement, which is the block
    /// of the inverse on the core modes and the border.
    fn inverse_norms(
        &self,
        core: usize,
        kept: &[usize],
        remainder: &[f64],
    ) -> Result<Vec<f64>, SiError> {
        let refuse = |e: CertificateError| SiError::runtime(format!("banded Hill inverse: {e}"));
        let high = self.top + 1 - core;
        let mode = |block: usize| self.top - block;
        let norm = |j: usize, l: usize| {
            let (upper, lower) = (j.max(l), j.min(l));
            if upper == lower || lower < kept[upper] {
                0.0
            } else {
                coupling(&self.harmonics.spectral, j, l)
            }
        };
        let smallest: Vec<f64> = (0..high).map(|block| self.floor(mode(block))).collect();
        let couplings: Vec<f64> = (0..high * high)
            .map(|k| norm(mode(k / high), mode(k % high)))
            .collect();
        let leading = block_inverse_bounds(&smallest, &couplings).map_err(refuse)?;

        // Row ranges of the remainder: the core modes, then the border.
        let offset = self.end(core);
        let mut ranges: Vec<std::ops::Range<usize>> = (self.first..core)
            .rev()
            .map(|mode| self.start(mode) - offset..self.end(mode) - offset)
            .collect();
        let rows = self.rows();
        if self.rank > 0 {
            ranges.push(rows - offset..rows - offset + self.rank);
        }
        let order = rows - offset + self.rank;
        let rest = ranges.len();
        let mut mixed = vec![0.0; high * rest];
        for (block, line) in mixed.chunks_exact_mut(rest.max(1)).enumerate() {
            let j = mode(block);
            for (slot, l) in line.iter_mut().zip((self.first..core).rev()) {
                *slot = norm(j, l);
            }
            if self.rank > 0 {
                let vectors: Vec<f64> = self
                    .border
                    .chunks_exact(rows)
                    .flat_map(|vector| &vector[self.start(j)..self.end(j)])
                    .copied()
                    .collect();
                line[rest - 1] = spectral_norm(&vectors, self.rows_of(j))?;
            }
        }
        let mut schur = vec![0.0; rest * rest];
        for (a, left) in ranges.iter().enumerate() {
            for (b, right) in ranges.iter().enumerate().skip(a) {
                let block: Vec<f64> = left
                    .clone()
                    .flat_map(|r| &remainder[r * order + right.start..r * order + right.end])
                    .copied()
                    .collect();
                let value = spectral_norm(&block, right.len())?;
                schur[a * rest + b] = value;
                schur[b * rest + a] = value;
            }
        }
        let all =
            partitioned_inverse_bounds(&leading, &mixed, &schur, high, rest).map_err(refuse)?;
        // The border takes no part in the perturbation.
        let (count, stride) = (self.top + 1 - self.first, high + rest);
        Ok((0..count)
            .flat_map(|row| &all[row * stride..row * stride + count])
            .copied()
            .collect())
    }

    /// Bound on the change of the log-determinant from the dropped couplings.
    fn change(&self, kept: &[usize], inverse: &[f64]) -> Result<f64, CertificateError> {
        let count = self.top + 1 - self.first;
        let mut nuclear = vec![0.0; count * count];
        let mut frobenius = vec![0.0; count * count];
        for j in self.first..=self.top {
            for l in self.first..kept[j] {
                let (a, b) = (self.top - j, self.top - l);
                for (table, norms) in [
                    (&mut nuclear, &self.harmonics.nuclear),
                    (&mut frobenius, &self.harmonics.frobenius),
                ] {
                    let value = coupling(norms, j, l);
                    table[a * count + b] = value;
                    table[b * count + a] = value;
                }
            }
        }
        let change = log_det_change(inverse, &nuclear, &frobenius, count)?;
        Ok(add_up(change.first_order, change.remainder))
    }
}

/// Operations of a dense symmetric factorization.
fn dense_flops(order: usize) -> f64 {
    (order as f64).powi(3) / 3.0
}

#[cfg(test)]
mod tests {
    use ndarray::{Array2, ArrayView2};
    use twofloat::TwoFloat;

    use super::*;
    use crate::hill::{fft_axis0, orthonormalize_kernel, exterior_green_sum, real_hill_matrix};
    use crate::sector_det::log_abs_det_precise;

    /// Frequencies are the integers.
    const BETA: f64 = 2.0 * PI;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        }
    }

    /// Where the kernel vectors of a case have their entries.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Kernel {
        None,
        /// One vector in the sines, as for the phase of an orbit.
        Phase,
        /// The phase and three vectors in the cosines, as for rigid motions.
        PhaseAndRigid,
        /// Two vectors with entries in both.
        Mixed,
    }

    impl Kernel {
        /// Whether a vector has entries in the sines and in the cosines.
        fn columns(self) -> &'static [(bool, bool)] {
            const SINE: (bool, bool) = (true, false);
            const COSINE: (bool, bool) = (false, true);
            match self {
                Self::None => &[],
                Self::Phase => &[SINE],
                Self::PhaseAndRigid => &[SINE, COSINE, COSINE, COSINE],
                Self::Mixed => &[(true, true), (true, true)],
            }
        }
    }

    /// Mode and parity of a block of the dense matrix, which runs
    /// `1, cos 1, sin 1, cos 2, ...`.
    fn mode_of(block: usize) -> (usize, bool) {
        (block.div_ceil(2), block > 0 && block.is_multiple_of(2))
    }

    struct Case {
        hat: Vec<Complex<f64>>,
        nq: usize,
        d: usize,
        modes: usize,
        kernel: Vec<f64>,
        rank: usize,
    }

    /// The axes `I - 2 u u^T` of a random reflection, one per column, and the
    /// matrix with the curvatures `mean` along them.
    fn turned(rng: &mut Lcg, mean: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let d = mean.len();
        let mut u: Vec<f64> = (0..d).map(|_| rng.next()).collect();
        let norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
        u.iter_mut().for_each(|x| *x /= norm);
        let axis = |i: usize, k: usize| f64::from(u8::from(i == k)) - 2.0 * u[i] * u[k];
        let cells = |entry: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
            (0..d * d).map(|cell| entry(cell / d, cell % d)).collect()
        };
        (
            cells(&axis),
            cells(&|i, j| (0..d).map(|k| axis(i, k) * mean[k] * axis(j, k)).sum()),
        )
    }

    impl Case {
        /// A Hessian without time dependence, with the curvatures `mean` along
        /// random axes. The kernel vector is `sin tau` along the first axis.
        fn constant(rng: &mut Lcg, mean: &[f64], modes: usize) -> Self {
            let (d, nq) = (mean.len(), 4 * modes + 4);
            let (axes, matrix) = turned(rng, mean);
            let mut hat = vec![Complex::new(0.0, 0.0); nq * d * d];
            for (entry, value) in hat.iter_mut().zip(&matrix) {
                entry.re = *value;
            }
            let mut kernel = vec![0.0; d * (2 * modes + 1)];
            for (entry, line) in kernel[2 * d..3 * d].iter_mut().zip(axes.chunks_exact(d)) {
                *entry = line[0];
            }
            Self {
                hat,
                nq,
                d,
                modes,
                kernel,
                rank: 1,
            }
        }

        /// Mean curvatures `mean` along random axes, harmonics that fall off
        /// as `decay^n` and random orthonormal kernel vectors.
        fn random(
            rng: &mut Lcg,
            mean: &[f64],
            modes: usize,
            decay: f64,
            even: bool,
            kernel: Kernel,
        ) -> Self {
            let d = mean.len();
            let (nq, cells) = (4 * modes + 4, d * d);
            let mut hat = vec![Complex::new(0.0, 0.0); nq * cells];
            for (entry, value) in hat.iter_mut().zip(&turned(rng, mean).1) {
                entry.re = *value;
            }
            for n in 1..nq / 2 {
                let size = decay.powi(n as i32);
                for i in 0..d {
                    for j in 0..=i {
                        let phase = if even { 0.0 } else { rng.next() };
                        let value = Complex::new(rng.next(), phase) * size;
                        for (row, column) in [(i, j), (j, i)] {
                            hat[n * cells + row * d + column] = value;
                            hat[(nq - n) * cells + row * d + column] = value.conj();
                        }
                    }
                }
            }
            let columns = kernel.columns();
            let rank = columns.len();
            let mut vectors = vec![0.0; d * (2 * modes + 1) * rank];
            for (row, line) in vectors.chunks_exact_mut(rank.max(1)).enumerate() {
                let (mode, sine) = mode_of(row / d);
                for (entry, &(sines, cosines)) in line.iter_mut().zip(columns) {
                    if (sine && sines) || (!sine && cosines) {
                        *entry = rng.next() * 0.5_f64.powi(mode as i32);
                    }
                }
            }
            orthonormalize_kernel(&mut vectors, d * (2 * modes + 1), rank).expect("kernel");
            Self {
                hat,
                nq,
                d,
                modes,
                kernel: vectors,
                rank,
            }
        }

        fn core(&self) -> HillCore<'_> {
            HillCore {
                hat: &self.hat,
                d: self.d,
                beta: BETA,
                modes: self.modes,
                kernel: &self.kernel,
                rank: self.rank,
            }
        }

        fn rows(&self) -> usize {
            self.d * (2 * self.modes + 1)
        }

        /// The Hessian at the time `tau`.
        fn hessian(&self, tau: f64) -> Vec<f64> {
            let cells = self.d * self.d;
            let mut w = vec![0.0; cells];
            for (n, block) in self.hat.chunks_exact(cells).enumerate() {
                // The upper half of the periodic order holds the negative
                // harmonics.
                let period = if n > self.nq / 2 { self.nq } else { 0 };
                let turn = Complex::from_polar(1.0, (n as f64 - period as f64) * tau);
                for (sum, value) in w.iter_mut().zip(block) {
                    *sum += (value * turn).re;
                }
            }
            w
        }

        fn matrix(&self) -> Vec<f64> {
            let re: Vec<f64> = self.hat.iter().map(|z| z.re).collect();
            let im: Vec<f64> = self.hat.iter().map(|z| z.im).collect();
            real_hill_matrix(&re, &im, self.nq, self.d, BETA, self.modes, 2 * self.modes)
        }

        /// The matrix with its border in doubled precision, from
        /// `<W cos n tau> = re W_n` and `<W sin n tau> = -im W_n`.
        fn bordered(&self) -> Vec<TwoFloat> {
            // SQRT_2 and what it leaves out.
            let root = TwoFloat::new_add(SQRT_2, -9.667293313452913e-17);
            let (n, d) = (self.rows(), self.d);
            let order = n + self.rank;
            let harmonic = |mode: isize, row: usize, column: usize| {
                let block = mode.rem_euclid(self.nq as isize) as usize * d * d;
                let (a, b) = (
                    self.hat[block + row * d + column],
                    self.hat[block + column * d + row],
                );
                (
                    TwoFloat::new_add(a.re, b.re) * 0.5,
                    TwoFloat::new_add(a.im, b.im) * 0.5,
                )
            };
            let mut a = vec![TwoFloat::from(0.0); order * order];
            for row in 0..n {
                let (j, row_sine) = mode_of(row / d);
                for column in 0..n {
                    let (l, column_sine) = mode_of(column / d);
                    let (near, far) = (j as isize - l as isize, (j + l) as isize);
                    let (near, far) = (
                        harmonic(near, row % d, column % d),
                        harmonic(far, row % d, column % d),
                    );
                    let value = match (row_sine, column_sine) {
                        (false, false) => near.0 + far.0,
                        (true, true) => near.0 - far.0,
                        (false, true) => near.1 - far.1,
                        (true, false) => -near.1 - far.1,
                    };
                    // The constant function is a cosine over sqrt(2).
                    a[row * order + column] = match (j, l) {
                        (0, 0) => value * 0.5,
                        (0, _) | (_, 0) => value * 0.5 * root,
                        _ => value,
                    };
                }
                a[row * order + row] += (j * j) as f64;
                for b in 0..self.rank {
                    let value = TwoFloat::from(self.kernel[row * self.rank + b]);
                    a[row * order + n + b] = value;
                    a[(n + b) * order + row] = value;
                }
            }
            a
        }
    }

    /// The same determinant from elimination in doubled precision.
    struct Reference {
        log_abs_det: TwoFloat,
        negative: usize,
    }

    fn reference(case: &Case) -> Reference {
        let (n, rank) = (case.rows(), case.rank);
        let matrix = case.matrix();
        let bordered = case.bordered();
        for (row, line) in bordered.chunks_exact(n + rank).take(n).enumerate() {
            for (got, want) in line.iter().zip(&matrix[row * n..][..n]) {
                let size = want.abs() + 1.0;
                assert!((got.hi() - want).abs() <= 8.0 * UNIT * size, "{got} {want}");
            }
        }
        let mut gram = vec![TwoFloat::from(0.0); rank * rank];
        for vector in case.kernel.chunks_exact(rank.max(1)) {
            for (line, &x) in gram.chunks_exact_mut(rank).zip(vector) {
                for (entry, &y) in line.iter_mut().zip(vector) {
                    *entry += TwoFloat::new_mul(x, y);
                }
            }
        }
        let log_abs_det = log_abs_det_precise(bordered, n + rank).expect("bordered matrix")
            - log_abs_det_precise(gram, rank).expect("Gram matrix");

        let m = n - rank;
        let q = linalg::orthonormal_complement(&case.kernel, n, rank).expect("complement");
        let q = Array2::from_shape_vec((n, m), q).expect("complement shape");
        let h = ArrayView2::from_shape((n, n), &matrix).expect("matrix shape");
        let projected: Vec<f64> = q.t().dot(&h.dot(&q)).iter().copied().collect();
        let eigen = linalg::eigvalsh_values(&projected, m).expect("spectrum");
        Reference {
            log_abs_det,
            negative: eigen.iter().filter(|v| **v < 0.0).count(),
        }
    }

    /// Factor the core and return it with its distance from `want`.
    fn covered(case: &Case, want: &Reference, tolerance: f64) -> (HillCoreDeterminant, f64) {
        let got = hill_core_determinant(&case.core(), tolerance).expect("core determinant");
        let error = (want.log_abs_det - got.log_abs_det).abs().hi();
        assert!(
            error <= got.error(),
            "error {error:.3e} exceeds the bounds {:.3e} for the dropped couplings and {:.3e} \
             for the rounding",
            got.dropped,
            got.rounding
        );
        assert_eq!(got.negative, want.negative, "negative directions");
        assert!(
            got.dropped <= SHARE * tolerance,
            "bound {:.3e} at tolerance {tolerance:.0e}",
            got.dropped
        );
        (got, error)
    }

    #[test]
    fn the_dense_matrix_holds_the_galerkin_integrals() {
        let mut rng = Lcg(3);
        for even in [true, false] {
            let case = Case::random(&mut rng, &[-1.7, 0.8], 5, 0.7, even, Kernel::None);
            let (d, n) = (case.d, case.rows());
            // The trapezoidal rule is exact once it has more nodes than the
            // degree of the integrand, here 2 modes + nq / 2.
            let nodes = 2 * case.nq;
            let blocks = 2 * case.modes + 1;
            let mut want = vec![0.0; n * n];
            for node in 0..nodes {
                let tau = BETA * node as f64 / nodes as f64;
                let basis: Vec<f64> = (0..blocks)
                    .map(|block| match mode_of(block) {
                        (0, _) => 1.0,
                        (mode, true) => SQRT_2 * (mode as f64 * tau).sin(),
                        (mode, false) => SQRT_2 * (mode as f64 * tau).cos(),
                    })
                    .collect();
                let w = case.hessian(tau);
                for row in 0..n {
                    for column in 0..n {
                        want[row * n + column] +=
                            basis[row / d] * w[(row % d) * d + column % d] * basis[column / d]
                                / nodes as f64;
                    }
                }
            }
            for row in 0..n {
                want[row * n + row] += (mode_of(row / d).0 as f64).powi(2);
            }
            for (got, want) in case.matrix().iter().zip(&want) {
                assert!((got - want).abs() < 1e-13, "{got} against {want}");
            }
        }
    }

    #[test]
    fn small_sections_are_factored_whole() {
        let mut rng = Lcg(5);
        for mean in [&[-0.4][..], &[-1.7, 0.8], &[-0.4, 0.8, 5.0]] {
            for even in [true, false] {
                for kernel in [
                    Kernel::None,
                    Kernel::Phase,
                    Kernel::PhaseAndRigid,
                    Kernel::Mixed,
                ] {
                    let case = Case::random(&mut rng, mean, 4, 0.6, even, kernel);
                    let (got, _) = covered(&case, &reference(&case), 1e-9);
                    let split = even && kernel != Kernel::Mixed;
                    assert_eq!(got.sectors.len(), 1 + usize::from(split));
                    assert_eq!(
                        got.sectors.iter().map(|s| s.rows).sum::<usize>(),
                        case.rows()
                    );
                    assert!(got.sectors.iter().all(|s| s.eliminated == 0));
                    assert_eq!(got.dropped, 0.0);
                }
            }
        }
    }

    #[test]
    fn the_bound_covers_the_dropped_couplings() {
        let mut rng = Lcg(7);
        let mut measured = 0;
        // Curvatures below -1 make the lowest cosine and sine negative too.
        for (mean, modes) in [
            (&[-0.4, 0.8, 5.0][..], 60),
            (&[-1.7, 0.3, 0.8, 2.0, 5.0, 20.0], 36),
        ] {
            for even in [true, false] {
                for kernel in [
                    Kernel::None,
                    Kernel::Phase,
                    Kernel::PhaseAndRigid,
                    Kernel::Mixed,
                ] {
                    let case = Case::random(&mut rng, mean, modes, 0.6, even, kernel);
                    let want = reference(&case);
                    let mut widest = 0;
                    for tolerance in [1e-1, 1e-3, 1e-5] {
                        let (got, error) = covered(&case, &want, tolerance);
                        assert!(
                            got.sectors.iter().all(|s| s.eliminated > 0),
                            "{:?}",
                            got.sectors
                        );
                        let reach = got.sectors.iter().map(|s| s.widest).max();
                        assert!(reach >= Some(widest), "a tighter tolerance kept less");
                        widest = reach.unwrap_or(0);
                        measured += usize::from(error > got.rounding);
                    }
                }
            }
        }
        // Rounding hides the dropped couplings at the tightest tolerance only.
        assert!(
            measured >= 32,
            "{measured} of 48 errors exceed the rounding"
        );
    }

    #[test]
    fn a_constant_hessian_has_the_determinant_of_its_modes() {
        // Curvature -1 on a circle of length 2 pi has the zero modes cos and
        // sin, which the border removes.
        let mean = [-1.0, 2.0, 5.0];
        let (d, modes) = (mean.len(), 60);
        let nq = 4 * modes + 4;
        let mut hat = vec![Complex::new(0.0, 0.0); nq * d * d];
        for (axis, curvature) in mean.iter().enumerate() {
            hat[axis * d + axis].re = *curvature;
        }
        let rank = 2;
        let mut kernel = vec![0.0; d * (2 * modes + 1) * rank];
        kernel[d * rank] = 1.0;
        kernel[2 * d * rank + 1] = 1.0;
        let core = HillCore {
            hat: &hat,
            d,
            beta: BETA,
            modes,
            kernel: &kernel,
            rank,
        };
        let got = hill_core_determinant(&core, 1e-7).expect("core determinant");
        let (mut want, mut size) = (0.0, 0.0);
        for curvature in mean {
            for mode in 0..=modes {
                let value = (mode * mode) as f64 + curvature;
                if value != 0.0 {
                    let term = f64::from(1 + u8::from(mode > 0)) * value.abs().ln();
                    want += term;
                    size += term.abs();
                }
            }
        }
        // Every factor is a product or a quotient or two away from its value.
        let error = (got.log_abs_det - want).abs();
        assert!(
            error <= (4.0 * linalg::EPS * size).min(got.rounding),
            "{} against {want}, bound {:.3e}",
            got.log_abs_det,
            got.rounding
        );
        assert_eq!(got.negative, 1);
        assert_eq!(got.dropped, 0.0);
        assert!(got.sectors.iter().all(|s| s.eliminated > 0));
    }

    #[test]
    fn the_rounding_covers_a_soft_eigenvalue() {
        // On a circle of length 2 pi the first curvature leaves `soft` for the
        // cosine and the sine of the lowest mode. The border removes the sine.
        let mut rng = Lcg(31);
        for modes in [12, 36] {
            for soft in [1e-8, -1e-8, 1e-10, -1e-10, 1e-12, -1e-12] {
                let mean = [-1.0 + soft, 0.3, 0.8, 2.0, 5.0, 20.0];
                let case = Case::constant(&mut rng, &mean, modes);
                let got = hill_core_determinant(&case.core(), 1e-7).expect("core determinant");
                let mut want = Acc::from_value(f64::ln(soft.abs()));
                for (axis, curvature) in mean.iter().enumerate() {
                    want.add(curvature.abs().ln());
                    for mode in 1..=modes {
                        if (axis, mode) != (0, 1) {
                            want.add(2.0 * ((mode * mode) as f64 + curvature).ln());
                        }
                    }
                }
                let error = (got.log_abs_det - want.value()).abs();
                assert!(
                    error <= got.rounding,
                    "{modes} modes, {soft:e}: error {error:.3e}, bound {:.3e}",
                    got.rounding
                );
                assert_eq!(got.negative, 1 + usize::from(soft < 0.0));
                assert_eq!(got.dropped, 0.0);
                println!(
                    "modes {modes} soft {soft:e} error {error:.3e} bound {:.3e} in units {:.1}",
                    got.rounding,
                    got.rounding * soft.abs() / UNIT
                );
            }
        }
    }

    #[test]
    fn a_sign_that_rounding_decides_is_refused() {
        // The mode `cos tau` has no curvature here, and the constant one along
        // the same axis is negative.
        let mut rng = Lcg(29);
        for modes in [12, 36] {
            for _ in 0..12 {
                let mean = [-1.0, 0.3, 0.8, 2.0, 5.0, 20.0];
                let case = Case::constant(&mut rng, &mean, modes);
                match hill_core_determinant(&case.core(), 1e-7) {
                    Err(SiError::UnresolvedMorse {
                        certified_negative: 1,
                        unresolved: 1,
                        tolerance,
                        smallest_abs,
                    }) => assert!(smallest_abs <= tolerance, "{smallest_abs:e} {tolerance:e}"),
                    other => panic!("{modes} modes: {other:?}"),
                }
            }
        }
    }

    #[test]
    fn only_signs_that_rounding_cannot_turn_are_counted() {
        let share = |theta: f64, error: f64| Share {
            theta,
            error,
            whole: 4.0,
        };
        let closed = Rounding::new(0.125, &[share(-2.0, 0.25), share(1.0, 0.25)], 0.0);
        assert!(closed.open.is_none());
        assert_eq!(closed.negative, 1);
        assert_eq!(closed.bound, 0.5 + 0.5 * 0.25 / 0.5);
        // Two of the three negative ones keep their sign together. The third
        // could lose it, and none does so on its own.
        let shares = [
            share(-2.0, 0.25),
            share(-1.0, 0.75),
            share(-1.0, 0.5),
            share(4.0, 0.5),
        ];
        let open = Rounding::new(0.0, &shares, 0.0);
        assert_eq!(open.negative, 2);
        assert!(open.bound.is_infinite());
        let least = open.open.expect("an undecided sign");
        assert_eq!((least.count, least.rounding, least.size), (1, 0.1875, 0.25));
        // An eigenvalue of zero and one that is not a number have no sign.
        let shares = [share(0.0, 0.25), share(-1.0, 0.25), share(f64::NAN, 0.25)];
        let open = Rounding::new(0.0, &shares, 0.0);
        assert_eq!(open.negative, 1);
        assert_eq!(open.open.map(|open| open.count), Some(2));
    }

    /// `(a, b)` for the complex number `a + i b` in doubled precision.
    type Pair = (TwoFloat, TwoFloat);

    fn product(x: Pair, y: Pair) -> Pair {
        (x.0 * y.0 - x.1 * y.1, x.0 * y.1 + x.1 * y.0)
    }

    /// `exp(-2 pi i / n)`.
    fn root_of_unity(n: usize) -> Pair {
        let start = Complex::from_polar(1.0, -2.0 * PI / n as f64);
        let start = (TwoFloat::from(start.re), TwoFloat::from(start.im));
        let mut power = (TwoFloat::from(1.0), TwoFloat::from(0.0));
        for bit in (0..usize::BITS - n.leading_zeros()).rev() {
            power = product(power, power);
            if (n >> bit) & 1 == 1 {
                power = product(power, start);
            }
        }
        // One step of Newton's method for `z^n = 1` squares the error.
        let defect = ((power.0 - 1.0) / n as f64, power.1 / n as f64);
        let step = product(start, defect);
        (start.0 - step.0, start.1 - step.1)
    }

    #[test]
    fn the_transform_stays_within_its_rounding() {
        let mut rng = Lcg(37);
        for nodes in [52, 64, 97, 105, 243, 256, 509, 1000, 1009, 1024] {
            // A smooth function, sampled and rounded.
            let shape: Vec<(f64, f64)> = (0..12)
                .map(|n| (rng.next() * 0.6_f64.powi(n), PI * rng.next()))
                .collect();
            let samples: Vec<f64> = (0..nodes)
                .map(|node| {
                    let tau = 2.0 * PI * node as f64 / nodes as f64;
                    let term = |(n, (size, phase)): (usize, &(f64, f64))| {
                        size * (n as f64 * tau + phase).cos()
                    };
                    shape.iter().enumerate().map(term).sum()
                })
                .collect();
            let got = fft_axis0(&samples, nodes, 1).expect("transform");

            // What the transform adds to each coefficient.
            let root = root_of_unity(nodes);
            let mut turn = (TwoFloat::from(1.0), TwoFloat::from(0.0));
            let mut added = Vec::with_capacity(nodes);
            for value in &got {
                let mut sum = (TwoFloat::from(0.0), TwoFloat::from(0.0));
                // Horner's scheme from the last sample on.
                for &sample in samples.iter().rev() {
                    sum = product(sum, turn);
                    sum.0 += sample;
                }
                added.push(Complex::new(
                    (TwoFloat::from(value.re) - sum.0 / nodes as f64).hi(),
                    (TwoFloat::from(value.im) - sum.1 / nodes as f64).hi(),
                ));
                turn = product(turn, root);
            }

            // The largest value of the function of `tau` with these
            // coefficients, from four points per node: between points a
            // polynomial of degree `nodes / 2` is larger by at most
            // `1 / cos(pi / 8)`.
            let points = 4 * nodes;
            let mut largest = 0.0_f64;
            for point in 0..points {
                let mut sum = 0.0;
                for (n, value) in added.iter().enumerate() {
                    let mode = if 2 * n > nodes { points + n - nodes } else { n };
                    let angle = 2.0 * PI * ((mode * point) % points) as f64 / points as f64;
                    sum += value.re * angle.cos() - value.im * angle.sin();
                }
                largest = largest.max(sum.abs());
            }
            largest /= (PI / 8.0).cos();
            let size: f64 = got.iter().map(|value| value.norm()).sum();
            // Six of the units belong to the masses and to the blocks.
            let bound = (harmonic_rounding(nodes) - 6.0 * UNIT) * size;
            println!(
                "{nodes} nodes: {:.2} units of {:.2}",
                largest / size / UNIT,
                bound / size / UNIT
            );
            assert!(
                largest > 0.0 && largest <= bound,
                "{nodes} nodes: {largest:e}, {bound:e}"
            );
        }
    }

    impl HillCoreInverse {
        /// [`HillCoreInverse::greens`] at one time.
        fn at(&self, tau: f64) -> Result<Vec<f64>, SiError> {
            Ok(self.clone().greens(&[tau])?.remove(0))
        }
    }

    #[test]
    fn one_solve_gives_the_inverse_at_every_time() {
        // The whole matrix in one sector with a border, and two sectors. LAPACK
        // factors the matrices of 48 modes in blocks of columns.
        for (modes, limit, even, kernel) in [
            (6, 1e-12, false, Kernel::Mixed),
            (6, 1e-12, true, Kernel::PhaseAndRigid),
            (48, 1e-10, false, Kernel::Mixed),
            (48, 1e-10, true, Kernel::PhaseAndRigid),
        ] {
            let case = Case::random(&mut Lcg(5), &[-1.7, 0.8, 5.0], modes, 0.6, even, kernel);
            let mut inverse = HillCoreInverse::new(&case.core()).expect("inverse");
            let times: Vec<f64> = (0..7).map(|node| BETA * f64::from(node) / 9.0).collect();
            let greens = inverse.greens(&times).expect("Green's functions");
            assert_eq!(greens.len(), times.len());
            for (tau, green) in times.iter().zip(&greens) {
                let mut want = vec![0.0; green.len()];
                for sector in &inverse.sectors {
                    for column in 0..inverse.d {
                        let values: Vec<f64> = sector
                            .functions
                            .iter()
                            .map(|&(mode, part)| match part {
                                _ if mode == 0 => 1.0,
                                Part::Cosine => SQRT_2 * (mode as f64 * tau).cos(),
                                Part::Sine => SQRT_2 * (mode as f64 * tau).sin(),
                            })
                            .collect();
                        let mut source = vec![0.0; sector.order];
                        for (mode, value) in values.iter().enumerate() {
                            source[mode * inverse.d + column] = *value;
                        }
                        // The blocked solve has put the factor back.
                        let solved =
                            linalg::solve_symmetric(&sector.factor, &source).expect("one column");
                        for (mode, value) in values.iter().enumerate() {
                            for row in 0..inverse.d {
                                want[row * inverse.d + column] +=
                                    value * solved[mode * inverse.d + row];
                            }
                        }
                    }
                }
                for (got, want) in green.iter().zip(&want) {
                    assert!(
                        (got - want).abs() <= limit * (1.0 + want.abs()),
                        "{modes} modes, {kernel:?} at {tau}: {got} against {want}"
                    );
                }
            }
            assert!(inverse.greens(&[]).expect("no times").is_empty());
        }
    }

    #[test]
    fn the_inverse_sums_the_modes_of_a_constant_hessian() {
        let mean = [-0.4, 0.3, 5.0];
        let (d, modes) = (mean.len(), 12);
        let mut hat = vec![Complex::new(0.0, 0.0); (4 * modes + 4) * d * d];
        for (axis, curvature) in mean.iter().enumerate() {
            hat[axis * d + axis].re = *curvature;
        }
        let inverse = HillCoreInverse::new(&HillCore {
            hat: &hat,
            d,
            beta: BETA,
            modes,
            kernel: &[],
            rank: 0,
        })
        .expect("inverse");
        for tau in [0.0, 0.3, 0.5 * BETA] {
            let green = inverse.at(tau).expect("Green's function");
            for (cell, got) in green.iter().enumerate() {
                let (row, column) = (cell / d, cell % d);
                let curvature = mean[row];
                let want = if row != column {
                    0.0
                } else if curvature > 0.0 {
                    // The sum over all integers is pi coth(pi w) / w.
                    let root = curvature.sqrt();
                    let above = exterior_green_sum(curvature, BETA, modes).expect("tail");
                    PI / (root * (PI * root).tanh()) - above
                } else {
                    let modes = (1..=modes).map(|k| 2.0 / ((k * k) as f64 + curvature));
                    modes.sum::<f64>() + 1.0 / curvature
                };
                assert!(
                    (got - want).abs() <= 1e-13 * (1.0 + want.abs()),
                    "({row}, {column}) at {tau}: {got} against {want}"
                );
            }
        }
    }

    #[test]
    fn the_inverse_gives_the_slope_of_the_determinant() {
        // With any border, not only with the kernel of the core.
        let mut rng = Lcg(23);
        for even in [true, false] {
            for kernel in [
                Kernel::None,
                Kernel::Phase,
                Kernel::PhaseAndRigid,
                Kernel::Mixed,
            ] {
                let case = Case::random(&mut rng, &[-1.7, 0.8, 5.0], 4, 0.6, even, kernel);
                let change = Case::random(&mut rng, &[0.3, -0.2, 0.1], 4, 0.5, even, Kernel::None);
                let step = 1e-5;
                let shifted = |sign: f64| {
                    let hat: Vec<Complex<f64>> = case
                        .hat
                        .iter()
                        .zip(&change.hat)
                        .map(|(w, dw)| w + dw * (sign * step))
                        .collect();
                    let core = HillCore {
                        hat: &hat,
                        ..case.core()
                    };
                    hill_core_determinant(&core, 1e-9)
                        .expect("core determinant")
                        .log_abs_det
                };
                let want = (shifted(1.0) - shifted(-1.0)) / (2.0 * step);
                let inverse = HillCoreInverse::new(&case.core()).expect("inverse");
                // Exact past the degree of the integrand, as above.
                let nodes = 2 * case.nq;
                let sum: f64 = (0..nodes)
                    .map(|node| {
                        let tau = BETA * node as f64 / nodes as f64;
                        let green = inverse.at(tau).expect("Green's function");
                        let dw = change.hessian(tau);
                        green.iter().zip(&dw).map(|(g, w)| g * w).sum::<f64>()
                    })
                    .sum();
                let got = sum / nodes as f64;
                assert!(
                    (got - want).abs() <= 1e-6 * (1.0 + want.abs()),
                    "even {even}, {kernel:?}: {got} against {want}"
                );
            }
        }
    }

    #[test]
    fn couplings_as_large_as_the_diagonal_keep_the_dense_matrix() {
        // Slowly falling harmonics reach the square of the highest frequency.
        let mean = [-0.4, 0.3, 0.8, 2.0, 5.0, 20.0];
        let case = Case::random(&mut Lcg(11), &mean, 12, 0.98, true, Kernel::PhaseAndRigid);
        let (got, _) = covered(&case, &reference(&case), 1e-3);
        assert!(got.sectors.iter().all(|s| s.eliminated == 0));
        assert_eq!(got.dropped, 0.0);
    }

    #[test]
    fn a_tolerance_below_every_coupling_drops_nothing() {
        let mean = [-0.4, 0.3, 0.8, 2.0, 5.0, 20.0];
        let case = Case::random(&mut Lcg(13), &mean, 36, 0.6, true, Kernel::Phase);
        let (got, _) = covered(&case, &reference(&case), 1e-300);
        assert_eq!(got.dropped, 0.0);
    }

    #[test]
    fn rounding_in_the_odd_part_does_not_join_the_parities() {
        let mean = [-0.4, 0.8, 5.0];
        for (size, sectors) in [(1e-14, 2), (1e-6, 1)] {
            let mut case = Case::random(&mut Lcg(17), &mean, 60, 0.6, true, Kernel::Phase);
            let cells = case.d * case.d;
            for n in 1..case.nq / 2 {
                for cell in 0..cells {
                    let part = size * case.hat[n * cells + cell].re;
                    case.hat[n * cells + cell].im = part;
                    case.hat[(case.nq - n) * cells + cell].im = -part;
                }
            }
            let (got, _) = covered(&case, &reference(&case), 1e-5);
            assert_eq!(got.sectors.len(), sectors);
        }
    }

    #[test]
    fn invalid_cores_are_refused() {
        let case = Case::random(
            &mut Lcg(19),
            &[-0.4, 0.8, 5.0],
            8,
            0.6,
            true,
            Kernel::PhaseAndRigid,
        );
        let refused = |core: HillCore<'_>, tolerance: f64| {
            hill_core_determinant(&core, tolerance)
                .expect_err("an invalid core")
                .to_string()
        };
        let short = HillCore {
            kernel: &case.kernel[1..],
            ..case.core()
        };
        assert!(refused(short, 1e-7).contains("Hill core dimensions"));
        for tolerance in [0.0, f64::NAN] {
            assert!(refused(case.core(), tolerance).contains("tolerance"));
        }
        let mut hat = case.hat.clone();
        hat[case.d * case.d].re = f64::NAN;
        let broken = HillCore {
            hat: &hat,
            ..case.core()
        };
        assert!(refused(broken, 1e-7).contains("must be finite"));
        let zero = vec![0.0; case.kernel.len()];
        let vanished = HillCore {
            kernel: &zero,
            ..case.core()
        };
        assert!(refused(vanished, 1e-7).contains("Gram matrix of the analytic kernel"));
    }

    /// The square of `1 + eps` is `1 + 2 eps + eps²`. The plain product drops
    /// the last term, and dividing by one factor still returns the other.
    #[test]
    fn a_product_and_a_root_round_outward() {
        let value = 1.0 + f64::EPSILON;
        let exact = TwoFloat::new_mul(value, value);
        assert_eq!((value * value / value).to_bits(), value.to_bits());
        assert!(TwoFloat::from(value * value) < exact);
        assert!(TwoFloat::from(mul_up(value, value)) >= exact);
        assert_eq!(mul_up(1.5, 2.0).to_bits(), 3.0_f64.to_bits());
        assert_eq!(mul_up(0.0, 3.0).to_bits(), 0.0_f64.to_bits());
        assert!(mul_up(1.0e-200, 1.0e-200) > 0.0);

        let mut rounded_square_misses = 0;
        for square in (2..100).map(f64::from) {
            let root = square.sqrt();
            let below = TwoFloat::new_mul(root, root) < TwoFloat::from(square);
            rounded_square_misses += usize::from(below && root * root >= square);
            let up = sqrt_up(square);
            assert!(
                TwoFloat::new_mul(up, up) >= TwoFloat::from(square),
                "{square}"
            );
            assert!(up == root || below, "{square}");
        }
        assert!(rounded_square_misses > 0);
        assert_eq!(sqrt_up(0.0).to_bits(), 0.0_f64.to_bits());
    }

    /// `1 + eps/2` is the sum whose nearest `f64` is `1`, below the exact sum.
    #[test]
    fn the_nuclear_norm_rounds_outward_when_the_plain_sum_does_not() {
        let terms = [1.0, f64::EPSILON / 2.0];
        let plain: f64 = terms.iter().map(|value| value.abs()).sum();
        let exact = TwoFloat::from(1.0) + TwoFloat::from(f64::EPSILON / 2.0);
        assert!(
            TwoFloat::from(plain) < exact,
            "plain {plain:.17e} is not below the exact sum"
        );
        let up = add_up(terms[0], terms[1]);
        let (_, nuclear, _) = symmetric_norms(&terms);
        for bound in [up, nuclear] {
            assert!(
                TwoFloat::from(bound) >= exact,
                "{bound:.17e} lies below the exact sum"
            );
        }
    }
}
