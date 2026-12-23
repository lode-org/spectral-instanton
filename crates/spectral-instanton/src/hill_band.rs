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
//! meets the tolerance, the sector is factored as a dense matrix and nothing
//! is dropped.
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
//! - J. R. Bunch and L. Kaufman, Math. Comp. 31, 163 (1977),
//!   doi:10.1090/S0025-5718-1977-0428694-0: the factorization of the dense
//!   remainder.
//! - B. Simon, Adv. Math. 24, 244 (1977), doi:10.1016/0001-8708(77)90057-3:
//!   determinants of trace-class perturbations of the identity.
//! - R. A. Horn and C. R. Johnson, Matrix Analysis, 2nd ed., Cambridge
//!   University Press (2012), doi:10.1017/CBO9781139020411: the bounds of
//!   Collatz and Wielandt on the largest eigenvalue of a nonnegative matrix.
//! - G. V. Dunne, J. Phys. A 41, 304006 (2008),
//!   doi:10.1088/1751-8113/41/30/304006: functional determinants from
//!   initial-value problems.

use std::f64::consts::{PI, SQRT_2};

use rgmin::banded::{elimination_flops, BandedOptions, BandedSymmetric};
use rgmin::{block_inverse_bounds, log_det_change, partitioned_inverse_bounds, CertificateError};
use rustfft::num_complex::Complex;

use crate::error::SiError;
use crate::linalg;

/// Largest imaginary part, relative to the largest real one, of an even
/// Hessian. Imaginary parts couple cosines to sines only, so they enter the
/// determinant at second order: `1e-12` times the condition of a sector,
/// squared.
const EVEN: f64 = 1e-12;

/// Share of the log-determinant tolerance that dropped couplings may take.
const SHARE: f64 = 0.1;

/// Share of that limit the first choice of the widths aims at. The widths come
/// from an estimate of the change at leading order, the acceptance from its
/// bound, which on the matrices of the H + CH4 orbits is 0.8 to 1.7 times the
/// estimate. The rest is room for orbits where the two are further apart.
const AIM: f64 = 0.2;

/// Choices of the widths before the dense factorization takes over.
const PASSES: usize = 3;

/// Log-determinant of the core with its kernel removed.
#[derive(Debug, Clone)]
pub(crate) struct HillCoreDeterminant {
    /// `log|det A|` on the complement of the kernel vectors.
    pub log_abs_det: f64,
    /// Negative directions on that complement.
    pub negative: usize,
    /// Bound on the change of `log_abs_det` from the dropped couplings.
    pub dropped: f64,
    /// One entry per parity sector, cosines first, or a single one when the
    /// Hessian is not even in time.
    pub sectors: Vec<HillSectorWork>,
}

/// How one parity sector of the bordered Hill core was factored.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HillSectorWork {
    /// Rows without the border.
    pub rows: usize,
    /// Rows eliminated in the band. Zero for a dense factorization.
    pub eliminated: usize,
    /// Largest distance between two coupled modes that was kept.
    pub widest: usize,
    /// Floating-point operations of the factorization.
    pub flops: f64,
    /// Bound on the change of the log-determinant from this sector.
    pub dropped: f64,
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
/// dropped couplings.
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
        sectors: Vec::with_capacity(sectors.len()),
    };
    for sector in &sectors {
        let gram = sector.gram_log_det()?;
        let factored = match sector.banded(limit)? {
            Some(factored) => factored,
            None => sector.dense()?,
        };
        let negative = factored
            .negative
            .checked_sub(sector.rank)
            .ok_or_else(|| SiError::runtime("an analytic kernel border has no negative partner"))?;
        total.log_abs_det += factored.log_abs_det - gram;
        total.negative += negative;
        total.dropped += factored.work.dropped;
        total.sectors.push(factored.work);
    }
    Ok(total)
}

/// The inverse of the core with its kernel removed.
pub(crate) struct HillCoreInverse {
    d: usize,
    beta: f64,
    sectors: Vec<InverseSector>,
}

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

    /// The Green's function at the equal times `tau`: the row-major `d x d`
    /// matrix `sum_jl phi_j(tau) (A^-1)_jl phi_l(tau)` over the basis
    /// functions `phi` of the core.
    pub(crate) fn at(&self, tau: f64) -> Result<Vec<f64>, SiError> {
        let d = self.d;
        let mut green = vec![0.0; d * d];
        for sector in &self.sectors {
            let values: Vec<f64> = sector
                .functions
                .iter()
                .map(|&(mode, part)| {
                    let phase = 2.0 * PI * mode as f64 * tau / self.beta;
                    match part {
                        _ if mode == 0 => 1.0,
                        Part::Cosine => SQRT_2 * phase.cos(),
                        Part::Sine => SQRT_2 * phase.sin(),
                    }
                })
                .collect();
            for column in 0..d {
                let mut source = vec![0.0; sector.order];
                for (rows, value) in source.chunks_exact_mut(d).zip(&values) {
                    rows[column] = *value;
                }
                let solved = linalg::solve_symmetric(&sector.factor, &source)?;
                for (rows, value) in solved.chunks_exact(d).zip(&values) {
                    for (row, entry) in rows.iter().enumerate() {
                        green[row * d + column] += value * entry;
                    }
                }
            }
        }
        Ok(green)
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
        if separable && largest(&im) <= EVEN * largest(&re) {
            im.clear();
        }
        let mut out = Self {
            d,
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
                norms = (
                    norms.0 + other.0,
                    2.0 * (norms.1 + other.1),
                    SQRT_2 * norms.2.hypot(other.2),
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

/// Spectral, nuclear and Frobenius norm of a symmetric matrix.
fn symmetric_norms(eigenvalues: &[f64]) -> (f64, f64, f64) {
    let mut norms = (0.0_f64, 0.0, 0.0);
    for value in eigenvalues {
        norms.0 = norms.0.max(value.abs());
        norms.1 += value.abs();
        norms.2 += value * value;
    }
    (norms.0, norms.1, norms.2.sqrt())
}

/// Bound on a norm of the coupling between the modes `j` and `l` from that
/// norm of the coefficients.
fn coupling(norms: &[f64], j: usize, l: usize) -> f64 {
    if j == 0 || l == 0 {
        SQRT_2 * norms[j + l]
    } else {
        norms[j.abs_diff(l)] + norms[j + l]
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
    /// Negative directions of the bordered matrix.
    negative: usize,
    work: HillSectorWork,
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
                gram[a * self.rank + b] = left.iter().zip(right).map(|(x, y)| x * y).sum();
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

    /// Factor the bordered sector as a dense matrix.
    fn dense(&self) -> Result<Factored, SiError> {
        let rows = self.rows();
        let order = rows + self.rank;
        let (log_abs_det, negative) =
            linalg::ldl_logabs_inertia_in_place(&mut self.bordered(), order, 0.0)?;
        Ok(Factored {
            log_abs_det,
            negative,
            work: HillSectorWork {
                rows,
                eliminated: 0,
                widest: self.top - self.first,
                flops: dense_flops(order),
                dropped: 0.0,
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
    /// the couplings is at most one half.
    fn lowest_dominated(&self) -> Option<usize> {
        (self.first..=self.top).find(|&core| self.dominated(core))
    }

    fn dominated(&self, core: usize) -> bool {
        let scale: Vec<f64> = (core..=self.top)
            .map(|mode| self.floor(mode))
            .map(|floor| {
                if floor > 0.0 {
                    floor.sqrt().recip()
                } else {
                    0.0
                }
            })
            .collect();
        if scale.contains(&0.0) {
            return false;
        }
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
                sum += norm * norm * scale[j] * scale[l];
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

    /// Eliminate the high modes in a band. `None` when the dense
    /// factorization is cheaper or the bound cannot be met.
    fn banded(&self, limit: f64) -> Result<Option<Factored>, SiError> {
        let modes = (self.top + 1 - self.first) as f64;
        let certificate = 4.0 * modes.powi(3);
        let dense = dense_flops(self.rows() + self.rank);
        if certificate >= dense {
            return Ok(None);
        }
        let Some(core) = self.lowest_dominated() else {
            return Ok(None);
        };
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
            let reach = self.reach(&kept, core);
            let leading = self.end(core);
            let remainder = self.rows() - leading + self.rank;
            let flops = elimination_flops(&reach, self.rank, leading) + dense_flops(remainder);
            if flops + certificate >= dense {
                return Ok(None);
            }
            let factored = self
                .assemble(&kept, &reach)?
                .log_det(leading)
                .map_err(|e| SiError::runtime(format!("banded Hill elimination: {e}")))?;
            if factored.ambiguous > 0 {
                return Ok(None);
            }
            let remainder = match &factored.remaining {
                Some(remaining) => remaining
                    .inverse()
                    .map_err(|e| SiError::runtime(format!("banded Hill remainder: {e}")))?,
                None => Vec::new(),
            };
            let inverse = self.inverse_norms(core, &kept, &remainder)?;
            match self.change(&kept, &inverse) {
                Ok(change) if change <= limit => {
                    let widest = (self.first..=self.top).map(|j| j - kept[j].max(self.first));
                    return Ok(Some(Factored {
                        log_abs_det: factored.log_abs_det,
                        negative: factored.negative,
                        work: HillSectorWork {
                            rows: self.rows(),
                            eliminated: leading,
                            widest: widest.max().unwrap_or(0),
                            flops: flops + certificate,
                            dropped: change,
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
        Ok(log_det_change(inverse, &nuclear, &frobenius, count)?.total)
    }
}

/// Operations of a dense symmetric factorization.
fn dense_flops(order: usize) -> f64 {
    (order as f64).powi(3) / 3.0
}

#[cfg(test)]
mod tests {
    use ndarray::{Array2, ArrayView2};

    use super::*;
    use crate::hill::{orthonormalize_kernel, positive_exterior_green_sum, real_hill_matrix};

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

    impl Case {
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
            // The reflection I - 2 u u^T turns the axes.
            let mut u: Vec<f64> = (0..d).map(|_| rng.next()).collect();
            let norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
            u.iter_mut().for_each(|x| *x /= norm);
            let axis = |i: usize, k: usize| f64::from(u8::from(i == k)) - 2.0 * u[i] * u[k];
            for i in 0..d {
                for j in 0..d {
                    hat[i * d + j].re = (0..d).map(|k| axis(i, k) * mean[k] * axis(j, k)).sum();
                }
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
    }

    /// The same determinant from the spectrum of the projected matrix.
    struct Reference {
        log_abs_det: f64,
        negative: usize,
        /// Bound on the rounding error of either route: a relative error of
        /// `n eps` in the entries of the matrix scaled to a unit diagonal, over
        /// the `n` rows, times the condition number of that matrix.
        rounding: f64,
    }

    fn reference(case: &Case) -> Reference {
        let n = case.rows();
        let m = n - case.rank;
        let q = linalg::orthonormal_complement(&case.kernel, n, case.rank).expect("complement");
        let q = Array2::from_shape_vec((n, m), q).expect("complement shape");
        let matrix = case.matrix();
        let h = ArrayView2::from_shape((n, n), &matrix).expect("matrix shape");
        let projected = q.t().dot(&h.dot(&q));
        // A congruence keeps the inertia and shifts log|det| by its own.
        let scale: Vec<f64> = projected.diag().iter().map(|v| v.abs().sqrt()).collect();
        let scaled: Vec<f64> = projected
            .indexed_iter()
            .map(|((i, j), v)| v / (scale[i] * scale[j]))
            .collect();
        let eigen = linalg::eigvalsh_values(&scaled, m).expect("spectrum");
        let sizes = || eigen.iter().map(|v| v.abs());
        let condition = sizes().fold(0.0, f64::max) / sizes().fold(f64::INFINITY, f64::min);
        Reference {
            log_abs_det: sizes().map(f64::ln).sum::<f64>()
                + 2.0 * scale.iter().map(|v| v.ln()).sum::<f64>(),
            negative: eigen.iter().filter(|v| **v < 0.0).count(),
            rounding: (m * m) as f64 * linalg::EPS * condition,
        }
    }

    /// Factor the core and return it with its distance from `want`.
    fn covered(case: &Case, want: &Reference, tolerance: f64) -> (HillCoreDeterminant, f64) {
        let got = hill_core_determinant(&case.core(), tolerance).expect("core determinant");
        let error = (got.log_abs_det - want.log_abs_det).abs();
        assert!(
            error <= got.dropped + want.rounding,
            "error {error:.3e} exceeds the bound {:.3e} and the rounding {:.3e}",
            got.dropped,
            want.rounding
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
                        measured += usize::from(error > 10.0 * want.rounding);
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
        assert!(
            (got.log_abs_det - want).abs() <= 4.0 * linalg::EPS * size,
            "{} against {want}",
            got.log_abs_det
        );
        assert_eq!(got.negative, 1);
        assert_eq!(got.dropped, 0.0);
        assert!(got.sectors.iter().all(|s| s.eliminated > 0));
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
                    let above = positive_exterior_green_sum(curvature, BETA, modes).expect("tail");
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
}
