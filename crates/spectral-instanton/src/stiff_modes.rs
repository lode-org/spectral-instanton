//! What the vibrations in which the path never moves do to a rate beyond first order.
//!
//! The path of a symmetric reaction stays in a few directions `P`. The other ones,
//! `X`, are at rest along the whole path and enter only through their determinant. Its
//! change along the path is a force, and the change of that force with the path one more
//! term in the action,
//!
//! ```text
//! f_X = ½ S‴ G_X,        D = ½ S⁗ G_X − ½ S‴ G_X G_X S‴.
//! ```
//!
//! The first order of [`crate::anharmonic`] takes each of them once and about the orbit
//! `q₀`. Stiff vibrations that change much along the path need more: they move the path
//! itself, and the first-order terms are then large and cancel. With `X` integrated
//! for every path the effective action is `S + ½ ln det S″_XX`. Its stationary path `q*`
//! has `∇S + f_X = 0` and the curvature `S″ + D`. With `W` the plain rate about a path,
//!
//! ```text
//! B = [W_D(q*) − W(q₀)] − [½ f_X G f_X + f_X G (f − f_X) − ½ Tr G D]
//! ```
//!
//! is what this adds to the full first order, whose own share of `X` is the second
//! bracket. `f` is the whole force of first order. `B` has no first order.
//!
//! `P` is the span of the path and of all that its Hessians couple to it, so no element
//! of a Hessian joins `P` and `X`.

use crate::anharmonic::{placed_beads, Generator, Path};
use crate::bend::{combine, dot, gram, Pair, Ring};
use crate::cbe_ring::{Factor, Sector};
use crate::error::SiError;
use crate::path_derivatives::{cosine_weights, PathDerivatives, STEP};
use crate::pes::Pes;
use crate::soft_mode::ln_erfcx;
use crate::step_error::Orbit;
use crate::{linalg, ColdSystem};

const SQRT_PI: f64 = 1.772_453_850_905_516;
/// Points of the orbit from which `P` is taken.
const POINTS: usize = 24;
/// Smallest part of a direction, over the largest one, that still counts for `P`.
const IN_SPAN: f64 = 1e-4;
/// Largest `β_N ω` of the stiffest vibration on the first ring, and its fewest beads.
const STIFFEST_STEP: f64 = 0.9;
const FEWEST: usize = 16;
/// Largest number of distinct beads, and of those times the directions of `P`.
const MOST_BEADS: usize = 256;
const MOST_COORDINATES: usize = 1600;
/// Accepted change of the extrapolated `B` at a doubling of the beads.
const SETTLED: f64 = 5e-3;
/// Largest term of the first-order share of `X` with which `B` is taken as zero.
const NEGLIGIBLE: f64 = 1e-2;
/// Largest Newton step in bohr, and the length of the one that ends the search.
const LARGEST_STEP: f64 = 0.27;
const STILL: f64 = 1e-7;
/// Largest predicted move in bohr for one increase of the force, and the smallest
/// increase that is tried.
const LARGEST_MOVE: f64 = 0.19;
const SMALLEST_INCREASE: f64 = 0.004;
/// Newton steps at one strength of the force, and evaluations of the whole search.
const NEWTON: usize = 25;
const MOST_EVALUATIONS: usize = 600;
/// Two rings on which the search stops this close to the same strength show that the
/// number of beads is not what stops it. A finer ring would then only cost more.
const SAME_STRENGTH: f64 = 0.01;

/// The directions of `P` and `X` in mass-weighted coordinates, `d × r` and `d × m`.
#[derive(Clone, Debug)]
pub(crate) struct Split {
    p: Vec<f64>,
    r: usize,
    x: Vec<f64>,
    m: usize,
}

impl Split {
    /// `None` where `X` has no vibration.
    pub(crate) fn of<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
        motions: &[Generator],
        orbit: &Orbit,
    ) -> Result<Option<Self>, SiError> {
        let d = system.masses.len();
        let mut ring = Ring::new(pes, system, beta, POINTS);
        let x: Vec<f64> = (0..POINTS)
            .flat_map(|i| orbit.at_mapped(std::f64::consts::PI * (i as f64 + 0.5) / POINTS as f64))
            .collect();
        let hessians = ring.hessians(&x, POINTS)?;
        let y: Vec<f64> = (x.chunks_exact(d))
            .flat_map(|x| x.iter().zip(&ring.root).map(|(x, r)| x * r))
            .collect();
        let mean: Vec<f64> = (0..d)
            .map(|a| y.iter().skip(a).step_by(d).sum::<f64>() / POINTS as f64)
            .collect();
        let shifts: Vec<Vec<f64>> = (motions.iter())
            .filter(|motion| motion.turn.is_none())
            .map(|motion| motion.shift.clone())
            .collect();
        let shifts = from_columns(&shifts, d);
        let (shifts, count) = linalg::orthonormal_span(&shifts, d, shifts.len() / d)?;
        let across_shifts = |v: Vec<f64>| -> Vec<f64> { without(v, &shifts, count) };
        let moves: Vec<Vec<f64>> = (y.chunks_exact(d))
            .map(|y| across_shifts(y.iter().zip(&mean).map(|(y, m)| y - m).collect()))
            .collect();
        let (mut p, mut r) = (Vec::new(), 0);
        let largest =
            |v: &[Vec<f64>]| (v.iter().map(|v| dot(v, v).sqrt())).fold(f64::MIN_POSITIVE, f64::max);
        extend(&mut p, &mut r, d, &moves, IN_SPAN * largest(&moves))?;
        let stiff =
            (hessians.iter().flatten()).fold(f64::MIN_POSITIVE, |most, v| most.max(v.abs()));
        loop {
            let before = r;
            // What the Hessians couple to `P`.
            let coupled: Vec<Vec<f64>> = (hessians.iter())
                .flat_map(|hessian| columns_of(&combine(hessian, d, &p, r), r))
                .map(across_shifts)
                .collect();
            extend(&mut p, &mut r, d, &coupled, IN_SPAN * stiff)?;
            if r == before && !motions.is_empty() {
                // A rigid motion belongs to one of the two as a whole.
                let rigid = whitened(motions, &y, d)?;
                let inside = columns_inside(&rigid, motions.len(), &p, r, d);
                let shared = linalg::eigh(
                    &gram(&inside, motions.len(), &inside, motions.len()),
                    motions.len(),
                );
                let mut turned = Vec::new();
                if let Ok((values, vectors)) = shared {
                    let k = motions.len();
                    for (c, value) in values.iter().enumerate() {
                        if value.max(0.0).sqrt() > IN_SPAN.sqrt() {
                            let mix: Vec<f64> = (0..k).map(|a| vectors[a * k + c]).collect();
                            let motion = combine(&rigid, k, &mix, 1);
                            turned.extend(
                                (motion.chunks_exact(d)).map(|v| across_shifts(v.to_vec())),
                            );
                        }
                    }
                }
                if !turned.is_empty() {
                    extend(&mut p, &mut r, d, &turned, IN_SPAN * largest(&turned))?;
                }
            }
            if r == before || r == d {
                break;
            }
        }
        if r == 0 || r >= d {
            return Ok(None);
        }
        let projector: Vec<f64> = (0..d * d)
            .map(|ab| dot(&p[ab / d * r..][..r], &p[ab % d * r..][..r]))
            .collect();
        let vectors = linalg::eigh(&projector, d)?.1;
        let m = d - r;
        let x: Vec<f64> = (vectors.chunks_exact(d))
            .flat_map(|row| row[..m].iter().copied())
            .collect();
        let split = Self { p, r, x, m };
        if motions.is_empty() {
            return Ok(Some(split));
        }
        let rigid = whitened(motions, &y, d)?;
        let (_, rigid) = span_of(
            &columns_inside(&rigid, motions.len(), &split.x, m, d),
            motions.len(),
        )?;
        Ok((rigid < m).then_some(split))
    }
}

/// The columns of `v` as a row-major matrix.
fn from_columns(v: &[Vec<f64>], rows: usize) -> Vec<f64> {
    (0..rows)
        .flat_map(|i| v.iter().map(move |v| v[i]))
        .collect()
}

fn columns_of(a: &[f64], count: usize) -> Vec<Vec<f64>> {
    (0..count)
        .map(|c| a.iter().skip(c).step_by(count).copied().collect())
        .collect()
}

/// `v` less its part in the orthonormal columns of `basis`.
fn without(mut v: Vec<f64>, basis: &[f64], count: usize) -> Vec<f64> {
    if count > 0 {
        // Twice, against rounding.
        for _ in 0..2 {
            let inside = gram(basis, count, &v, 1);
            for (v, row) in v.iter_mut().zip(basis.chunks_exact(count)) {
                *v -= dot(row, &inside);
            }
        }
    }
    v
}

/// Add to the orthonormal columns `p` what `vectors` have outside them above `least`.
fn extend(
    p: &mut Vec<f64>,
    r: &mut usize,
    d: usize,
    vectors: &[Vec<f64>],
    least: f64,
) -> Result<(), SiError> {
    let left: Vec<Vec<f64>> = (vectors.iter())
        .map(|v| without(v.clone(), p, *r))
        .filter(|v| dot(v, v).sqrt() > least)
        .collect();
    if left.is_empty() {
        return Ok(());
    }
    let (values, axes) = linalg::eigh(
        &{
            let columns = from_columns(&left, d);
            let count = left.len();
            (0..d * d)
                .map(|ab| {
                    dot(
                        &columns[ab / d * count..][..count],
                        &columns[ab % d * count..][..count],
                    )
                })
                .collect::<Vec<f64>>()
        },
        d,
    )?;
    let mut all = columns_of(p, (*r).max(1));
    if *r == 0 {
        all.clear();
    }
    for c in (0..d).rev().filter(|&c| values[c].max(0.0).sqrt() > least) {
        let mut v: Vec<f64> = axes.iter().skip(c).step_by(d).copied().collect();
        for own in &all {
            let inside = dot(own, &v);
            v.iter_mut()
                .zip(own)
                .for_each(|(v, own)| *v -= inside * own);
        }
        let size = dot(&v, &v).sqrt();
        if size > 0.5 {
            v.iter_mut().for_each(|v| *v /= size);
            all.push(v);
        }
    }
    *r = all.len();
    *p = from_columns(&all, d);
    Ok(())
}

/// The rigid motions at the beads `y` as orthonormal columns, `n d × k`.
fn whitened(motions: &[Generator], y: &[f64], d: usize) -> Result<Vec<f64>, SiError> {
    let k = motions.len();
    if k == 0 {
        return Ok(Vec::new());
    }
    let columns: Vec<Vec<f64>> = (motions.iter())
        .map(|motion| y.chunks_exact(d).flat_map(|y| motion.at(y)).collect())
        .collect();
    crate::bend::orthonormal(&from_columns(&columns, y.len()), k)
}

/// The columns of `a`, `n d × k`, in the basis `d × r` at every bead.
fn columns_inside(a: &[f64], k: usize, basis: &[f64], r: usize, d: usize) -> Vec<f64> {
    if k == 0 {
        return Vec::new();
    }
    (a.chunks_exact(d * k))
        .flat_map(|bead| gram(basis, r, bead, k))
        .collect()
}

/// Orthonormal columns of the span of `a`, whose own columns are at most one long.
fn span_of(a: &[f64], k: usize) -> Result<(Vec<f64>, usize), SiError> {
    if k == 0 || a.is_empty() {
        return Ok((Vec::new(), 0));
    }
    let rows = a.len() / k;
    let (u, sizes) = linalg::svd_thin(a, rows, k)?;
    let width = rows.min(k);
    let rank = sizes.iter().filter(|size| **size > IN_SPAN.sqrt()).count();
    let out = (u.chunks_exact(width))
        .flat_map(|row| row[..rank].iter().copied())
        .collect();
    Ok((out, rank))
}

/// What [`beyond_first_order`] found.
#[derive(Clone, Debug)]
pub(crate) enum Beyond {
    /// The vibrations of `X` do not change along the path.
    Nothing,
    Found(Found),
    /// There is no path `q*`, for this reason. The number is the first-order share of `X`.
    Lost(f64, String),
    /// The calculation could not start, for this reason, so nothing is known of `X`.
    Skipped(String),
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Found {
    /// `B`.
    pub(crate) value: f64,
    /// The first-order share of `X`.
    pub(crate) share: f64,
    /// Change of the extrapolated `B` at the last doubling of the beads.
    pub(crate) beads_bar: f64,
    /// Change of `B` when the shorter difference step is taken alone.
    pub(crate) step: f64,
    pub(crate) beads: usize,
}

/// `B` of one orbit, and the Hessian-vector products and forces that it took. `bend` is
/// the pair of modes that the rate integrates over, and what that adds to the harmonic
/// `ln κ`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn beyond_first_order<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    stiffest: f64,
    motions: &[Generator],
    split: &Split,
    orbit: &Orbit,
    bend: Option<(&Pair, f64)>,
) -> Result<(Beyond, [u64; 2]), SiError> {
    let mut n = FEWEST;
    while beta * stiffest / (2 * n) as f64 > STIFFEST_STEP {
        n *= 2;
    }
    let too_large = |n: usize| n > MOST_BEADS || n * split.r > MOST_COORDINATES;
    let mut calls = [0, 0];
    if too_large(2 * n) {
        let reason = "the path moves in too many directions";
        return Ok((Beyond::Skipped(reason.to_string()), calls));
    }
    let root: Vec<f64> = system.masses.iter().map(|m| m.sqrt()).collect();
    let mut along = PathDerivatives::along(orbit, root, motions);
    along.refine();
    along.refine();
    let path = Path::Orbit {
        orbit,
        held: crate::anharmonic::Held::Nothing,
    };
    let mut last: Option<(f64, f64)> = None;
    let mut previous: Option<f64> = None;
    let mut found = Found::default();
    let mut before: Option<Vec<f64>> = None;
    let mut moved: [Option<Vec<f64>>; 2] = [None, None];
    let mut stopped: Option<f64> = None;
    loop {
        // A ring of few beads can stand too far off to start a finer one, so each
        // starts from the orbit, and from the one before it where that fails.
        let (placed, hvps) = placed_beads(pes, system, beta, n, motions, &path, &mut along)?;
        calls[0] += hvps;
        let (at_rest, base) = inside(split, &placed);
        let mut problem = Problem {
            ring: Ring::new(&mut *pes, system, beta, n),
            motions,
            split,
            base: &base,
            bend: None,
            counted: Counted::Stiff,
            evaluations: 0,
        };
        let outcome = problem.beyond(
            [Some(&at_rest), before.as_ref()],
            &moved,
            bend,
            last.is_none(),
        );
        calls[0] += problem.ring.hvps;
        calls[1] += problem.ring.forces;
        let own = match outcome? {
            Outcome::Nothing if last.is_none() => return Ok((Beyond::Nothing, calls)),
            Outcome::Nothing => {
                return Err(SiError::runtime("the stiff vibrations lost their force"))
            }
            // Few beads hold a cold path where they stand, and the force then
            // moves it in jumps. A search that stops at the same strength on two
            // rings has another reason.
            Outcome::Lost(share, lost) => {
                let same = (stopped.zip(lost.strength))
                    .is_some_and(|(before, now)| (before - now).abs() <= SAME_STRENGTH);
                if last.is_some() || same || too_large(4 * n) {
                    return Ok((Beyond::Lost(share, lost.reason), calls));
                }
                stopped = lost.strength;
                n *= 2;
                continue;
            }
            Outcome::Skipped(_) if last.is_none() && !too_large(4 * n) => {
                n *= 2;
                continue;
            }
            Outcome::Skipped(reason) => return Ok((Beyond::Skipped(reason), calls)),
            Outcome::Found(own) => own,
        };
        if let Some(step) = own.step {
            found.step = step;
        }
        found.beads = 2 * n;
        let extrapolated = |a: f64, b: f64| b + (b - a) / 3.0;
        if let Some((value, share)) = last {
            found.value = extrapolated(value, own.value);
            found.share = extrapolated(share, own.share);
            if let Some(previous) = previous {
                found.beads_bar = (found.value - previous).abs();
                if found.beads_bar <= SETTLED || too_large(2 * n) {
                    return Ok((found.unless_negligible(), calls));
                }
            } else if too_large(2 * n) {
                found.beads_bar = (own.value - value).abs();
                return Ok((found.unless_negligible(), calls));
            }
            previous = Some(found.value);
        }
        last = Some((own.value, own.share));
        before = Some(finer(&own.at_rest, split.r));
        moved = own
            .moved
            .map(|moved| moved.map(|moved| finer(&moved, split.r)));
        n *= 2;
    }
}

/// The smooth ring through `c`, `n × r`, on twice as many beads.
fn finer(c: &[f64], r: usize) -> Vec<f64> {
    let n = c.len() / r;
    let mut out = Vec::with_capacity(2 * c.len());
    for k in 0..2 * n {
        let angle = std::f64::consts::PI * (k as f64 + 0.5) / (2 * n) as f64;
        let weights = cosine_weights(angle, n);
        for a in 0..r {
            out.push(
                (weights.iter().zip(c.iter().skip(a).step_by(r)))
                    .map(|(w, c)| w * c)
                    .sum(),
            );
        }
    }
    out
}

/// The coordinates of the beads `y` in `P`, and their mean outside it.
fn inside(split: &Split, y: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let d = split.p.len() / split.r;
    let count = (y.len() / d) as f64;
    let mean: Vec<f64> = (0..d)
        .map(|a| y.iter().skip(a).step_by(d).sum::<f64>() / count)
        .collect();
    let c = (y.chunks_exact(d))
        .flat_map(|y| gram(&split.p, split.r, y, 1))
        .collect();
    (c, without(mean, &split.p, split.r))
}

struct Problem<'m, 'p, P: Pes> {
    ring: Ring<'p, P>,
    motions: &'m [Generator],
    split: &'m Split,
    /// The part of the beads outside `P`, the same for all of them.
    base: &'m [f64],
    /// The bend that the rate is integrated over, and which part of `X` counts.
    bend: Option<Bend>,
    counted: Counted,
    evaluations: usize,
}

/// The vibrations whose energy moves the path.
#[derive(Clone, Copy, PartialEq)]
enum Counted {
    /// Those of `X` without the integrated bend.
    Stiff,
    Bend,
    Both,
}

/// The integrated bend in its plane `z` along any path, with the weight
/// `exp(−λ z²/2 − c z⁴)`. The determinants give `λ` and the integral about the orbit
/// gives `c`, which stays as it is there.
#[derive(Clone)]
struct Bend {
    /// In the coordinates of `X`, `n m × 2`.
    plane: Vec<f64>,
    /// `λ/(4 √c)` on the orbit. Infinite for a harmonic bend.
    softness: f64,
    /// `ln λ` on the orbit.
    at_rest: f64,
}

impl Bend {
    /// For a bend whose integral is `exp(gain)` of the harmonic one. A gain that is
    /// not negative leaves no room for `c`.
    fn new(plane: Vec<f64>, at_rest: f64, gain: f64) -> Result<Self, SiError> {
        let gain_at = |x: f64| -> Result<f64, SiError> {
            Ok(rgsafemath_core::ln_certified(SQRT_PI * x) + ln_erfcx(x)?)
        };
        let (mut low, mut high) = (1e-6_f64, 1e4_f64);
        let softness = if gain >= gain_at(high)? {
            f64::INFINITY
        } else {
            for _ in 0..200 {
                let middle = (low * high).sqrt();
                if gain_at(middle)? < gain {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            (low * high).sqrt()
        };
        Ok(Self {
            plane,
            softness,
            at_rest,
        })
    }

    /// `ln` of the integral over that of the orbit, less a constant, its negative
    /// derivative by `ln |λ|`, and the derivative of that.
    fn weight(&self, ln_size: f64, negative: bool) -> Result<[f64; 3], SiError> {
        let change = ln_size - self.at_rest;
        if self.softness.is_infinite() {
            return Ok([-change, 1.0, 0.0]);
        }
        let x = self.softness
            * rgsafemath_core::exp_certified(change)
            * if negative { -1.0 } else { 1.0 };
        let value = ln_erfcx(x)?;
        let pole = 2.0 / SQRT_PI * rgsafemath_core::exp_certified(-value);
        let first = 2.0 * x - pole;
        let second = 2.0 + pole * first;
        Ok([value, -x * first, -(x * first + x * x * second)])
    }
}

enum Outcome {
    Nothing,
    Found(OnRing),
    Lost(f64, NoPath),
    Skipped(String),
}

/// Why there is no path `q*` on a ring.
struct NoPath {
    reason: String,
    /// Strength of the force at which the search for it stopped.
    strength: Option<f64>,
}

impl NoPath {
    fn because(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
            strength: None,
        }
    }
}

struct OnRing {
    value: f64,
    share: f64,
    step: Option<f64>,
    at_rest: Vec<f64>,
    moved: [Option<Vec<f64>>; 2],
}

/// The path `q*` of some vibrations and what their energy does beyond first order.
struct Moved {
    value: f64,
    step: f64,
    c: Vec<f64>,
}

/// The ring at `c` with what `X` does to it. Matrices and forces are those of half the
/// action over `β_N`, for the distinct beads.
struct State {
    c: Vec<f64>,
    y: Vec<f64>,
    action: f64,
    gradient: Vec<f64>,
    /// `V″` in `P` at each bead.
    curvature: Vec<Vec<f64>>,
    /// `ln |det|` of `X`, even and odd, and its negative modes.
    log_det: f64,
    negative: usize,
    /// `f_X`, and `D` for even and odd displacements.
    push: Vec<f64>,
    even: Vec<f64>,
    odd: Vec<f64>,
    /// `ln |λ|` of the integrated bend and whether `λ < 0`.
    bend: Option<(f64, bool)>,
}

impl Found {
    /// Below [`NEGLIGIBLE`] the term is no larger than its own error, and the first
    /// order stays as it is.
    fn unless_negligible(self) -> Beyond {
        if self.value.abs() < NEGLIGIBLE {
            Beyond::Nothing
        } else {
            Beyond::Found(self)
        }
    }
}

/// Symmetric bordered matrix, dense and row-major.
struct Bordered {
    cells: Vec<f64>,
    inside: usize,
    size: usize,
    unit: f64,
}

impl Bordered {
    fn new(matrix: &[f64], inside: usize, border: &[f64], k: usize) -> Self {
        let size = inside + k;
        // A border as large as the matrix keeps the eigenvalues apart from rounding.
        let unit = (matrix.iter()).fold(f64::MIN_POSITIVE, |most, v| most.max(v.abs()));
        let mut cells = vec![0.0; size * size];
        for i in 0..inside {
            cells[i * size..i * size + inside]
                .copy_from_slice(&matrix[i * inside..(i + 1) * inside]);
            for c in 0..k {
                cells[i * size + inside + c] = unit * border[i * k + c];
                cells[(inside + c) * size + i] = unit * border[i * k + c];
            }
        }
        Self {
            cells,
            inside,
            size,
            unit,
        }
    }

    /// `ln |det|` and the number of negative eigenvalues less one for each border.
    fn log_det(&self) -> Result<(f64, i64), SiError> {
        let k = self.size - self.inside;
        let values = linalg::eigvalsh(&self.cells, self.size)?;
        let sum: f64 = values
            .iter()
            .map(|v| rgsafemath_core::ln_certified(v.abs()))
            .sum();
        let negative = values.iter().filter(|v| **v < 0.0).count() as i64 - k as i64;
        Ok((
            sum - 2.0 * k as f64 * rgsafemath_core::ln_certified(self.unit),
            negative,
        ))
    }

    /// The solutions outside the border for `count` right sides in columns.
    fn solve(&self, right: &[f64], count: usize) -> Result<Vec<f64>, SiError> {
        let mut all = right.to_vec();
        all.resize(self.size * count, 0.0);
        let mut out = linalg::solve_columns(&self.cells, self.size, &all, count)?;
        out.truncate(self.inside * count);
        Ok(out)
    }
}

impl<P: Pes> Problem<'_, '_, P> {
    fn beads(&self, c: &[f64]) -> Vec<f64> {
        let r = self.split.r;
        (c.chunks_exact(r))
            .flat_map(|c| {
                (self.split.p.chunks_exact(r).zip(self.base)).map(|(row, base)| base + dot(row, c))
            })
            .collect()
    }

    /// Largest Cartesian component of a displacement in `P`.
    fn length(&self, move_: &[f64]) -> f64 {
        let r = self.split.r;
        let whole: Vec<f64> = (move_.chunks_exact(r))
            .flat_map(|c| self.split.p.chunks_exact(r).map(|row| dot(row, c)))
            .collect();
        self.ring.largest(&whole)
    }

    /// The rigid motions at the beads in one part, as orthonormal columns.
    fn rigid(&self, y: &[f64], basis: &[f64], count: usize) -> Result<(Vec<f64>, usize), SiError> {
        let k = self.motions.len();
        let rigid = whitened(self.motions, y, self.ring.d)?;
        span_of(&columns_inside(&rigid, k, basis, count, self.ring.d), k)
    }

    /// The Hessian of the ring in a basis of `count` directions, with `V″` on `blocks`.
    fn sector(
        &self,
        blocks: &[Vec<f64>],
        count: usize,
        end: f64,
        border: Vec<f64>,
        k: usize,
    ) -> Sector {
        let (n, spring) = (self.ring.n, self.ring.spring);
        let mut diag = blocks.to_vec();
        for (j, block) in diag.iter_mut().enumerate() {
            let own = 2.0 + if j == 0 || j + 1 == n { end } else { 0.0 };
            for a in 0..count {
                block[a * count + a] += own * spring;
            }
        }
        Sector {
            m: n,
            d: count,
            diag,
            off: vec![-spring; n - 1],
            border,
            k,
        }
    }

    /// The same as a dense matrix.
    fn dense(&self, blocks: &[Vec<f64>], count: usize, end: f64) -> Vec<f64> {
        let sector = self.sector(blocks, count, end, Vec::new(), 0);
        let size = self.ring.n * count;
        let mut out = vec![0.0; size * size];
        for (j, block) in sector.diag.iter().enumerate() {
            for a in 0..count {
                let row = (j * count + a) * size;
                out[row + j * count..row + (j + 1) * count]
                    .copy_from_slice(&block[a * count..(a + 1) * count]);
                if j > 0 {
                    out[row + (j - 1) * count + a] = -self.ring.spring;
                }
                if j + 1 < self.ring.n {
                    out[row + (j + 1) * count + a] = -self.ring.spring;
                }
            }
        }
        out
    }

    /// The ring at `c`. Without `with_push` the force of `X` and its change are left out,
    /// and `short` takes them from the shorter difference step alone.
    fn state(&mut self, c: &[f64], with_push: bool, short: bool) -> Result<State, SiError> {
        self.evaluations += 1;
        let (n, d, step) = (self.ring.n, self.ring.d, self.ring.step);
        let (r, m) = (self.split.r, self.split.m);
        let y = self.beads(c);
        let (action, gradient) = self.ring.gradient(&y)?;
        let gradient: Vec<f64> = (gradient.chunks_exact(d))
            .flat_map(|g| gram(&self.split.p, r, g, 1))
            .collect();
        let hessians = self.ring.hessians(&self.ring.cartesian(&y), n)?;
        let within = |basis: &[f64], count: usize| -> Vec<Vec<f64>> {
            (hessians.iter())
                .map(|h| gram(basis, count, &combine(h, d, basis, count), count))
                .collect()
        };
        let curvature = within(&self.split.p, r);
        let across = within(&self.split.x, m);
        let (rigid, free) = self.rigid(&y, &self.split.x, m)?;
        let odd = self.sector(&across, m, 1.0, Vec::new(), 0);
        let at_odd = odd.factor()?;
        let (border, k) = match &self.bend {
            Some(bend) if free == 0 => (bend.plane.clone(), 2),
            Some(bend) => {
                let both = crate::bend::beside(&rigid, free, &bend.plane, 2);
                (crate::bend::orthonormal(&both, free + 2)?, free + 2)
            }
            None => (rigid.clone(), free),
        };
        let even = self.sector(&across, m, -1.0, border, k);
        let at_even = even.factor()?;
        let negative = (at_even.negative + at_odd.negative).saturating_sub(k);
        let mut state = State {
            c: c.to_vec(),
            action,
            gradient,
            curvature,
            log_det: at_even.logabs + at_odd.logabs,
            negative,
            push: vec![0.0; n * r],
            even: Vec::new(),
            odd: Vec::new(),
            bend: None,
            y,
        };
        // Without the plane held, the even modes contain the bend.
        let bend = match &self.bend {
            Some(bend) => {
                let even = self.sector(&across, m, -1.0, rigid, free);
                let at_even = even.factor()?;
                let ln_size = 0.5 * (at_even.logabs + at_odd.logabs - state.log_det);
                let unstable = (at_even.negative + at_odd.negative).saturating_sub(free) > negative;
                state.bend = Some((ln_size, unstable));
                Some((even, at_even, bend.weight(ln_size, unstable)?))
            }
            None => None,
        }
        .filter(|_| self.counted != Counted::Stiff);
        if self.counted == Counted::Bend {
            (state.log_det, state.negative) = (0.0, 0);
        }
        if let Some((_, _, [value, _, _])) = &bend {
            state.log_det -= 2.0 * value;
        }
        if !with_push {
            return Ok(state);
        }
        let held = propagators(&even, &at_even, &odd, &at_odd, step);
        let whole = (bend.as_ref())
            .map(|(even, at_even, _)| propagators(even, at_even, &odd, &at_odd, step));
        let slope = bend.as_ref().map_or(0.0, |(_, _, weight)| weight[1]);
        let stiff = if self.counted == Counted::Bend {
            0.0
        } else {
            1.0
        };
        let block = |green: &[Vec<f64>], i: usize| green[i][i * m * m..(i + 1) * m * m].to_vec();
        // The propagator of the bend alone at each bead.
        let of_bend: Vec<Vec<f64>> = (0..n)
            .map(|i| match &whole {
                Some(whole) => (block(&whole.0, i).iter().zip(block(&held.0, i)))
                    .map(|(w, h)| w - h)
                    .collect(),
                None => vec![0.0; m * m],
            })
            .collect();
        let own: Vec<Vec<f64>> = (of_bend.iter().enumerate())
            .map(|(i, bend)| {
                (block(&held.0, i).iter().zip(bend))
                    .map(|(h, b)| stiff * h + slope * b)
                    .collect()
            })
            .collect();
        let (third, fourth) =
            self.derivatives(&state.y, &hessians, &own, &self.split.x, m, short)?;
        let mut force_of_bend = vec![0.0; n * r];
        for (i, third) in third.iter().enumerate() {
            for (k, third) in third.iter().enumerate() {
                state.push[i * r + k] = 0.5 * dot(third, &own[i]);
                force_of_bend[i * r + k] = 0.5 * dot(third, &of_bend[i]);
            }
        }
        let size = n * r;
        (state.even, state.odd) = (vec![0.0; size * size], vec![0.0; size * size]);
        let mut greens = vec![(stiff - slope, &held)];
        greens.extend(whole.as_ref().map(|whole| (slope, whole)));
        let curve = bend
            .as_ref()
            .map_or(0.0, |(_, _, weight)| 2.0 * step * weight[2]);
        for i in 0..n {
            for j in 0..=i {
                let mut traces = [vec![0.0; r * r], vec![0.0; r * r]];
                for (share, (near, far)) in &greens {
                    if *share == 0.0 {
                        continue;
                    }
                    for (green, traces) in [near, far].into_iter().zip(&mut traces) {
                        // `G(i, j)` and `G(j, i)`.
                        let there = &green[j][i * m * m..(i + 1) * m * m];
                        let back = &green[i][j * m * m..(j + 1) * m * m];
                        let left: Vec<Vec<f64>> =
                            third[i].iter().map(|v| combine(v, m, there, m)).collect();
                        let right: Vec<Vec<f64>> =
                            third[j].iter().map(|v| combine(v, m, back, m)).collect();
                        for (k, left) in left.iter().enumerate() {
                            for (l, right) in right.iter().enumerate() {
                                let mut trace = 0.0;
                                for a in 0..m {
                                    for b in 0..m {
                                        trace += left[a * m + b] * right[b * m + a];
                                    }
                                }
                                traces[k * r + l] -= 0.5 * step * share * trace;
                            }
                        }
                    }
                }
                for k in 0..r {
                    for l in 0..r {
                        let (near, far) = (traces[0][k * r + l], traces[1][k * r + l]);
                        let own = if i == j {
                            0.5 * fourth[i][k * r + l]
                        } else {
                            0.0
                        };
                        let (a, b) = (i * r + k, j * r + l);
                        let bent = curve * force_of_bend[a] * force_of_bend[b];
                        for (cells, value) in [
                            (&mut state.even, own + near + far + bent),
                            (&mut state.odd, own + near - far),
                        ] {
                            cells[a * size + b] = value;
                            cells[b * size + a] = value;
                        }
                    }
                }
            }
        }
        Ok(state)
    }

    /// `V‴_k` within the directions of `basis` for every direction `k` of `P`, and
    /// `V⁗_kl : g` with `g` the propagator of the bead to itself in them.
    #[allow(clippy::type_complexity)]
    fn derivatives(
        &mut self,
        y: &[f64],
        hessians: &[Vec<f64>],
        own: &[Vec<f64>],
        basis: &[f64],
        m: usize,
        short: bool,
    ) -> Result<(Vec<Vec<Vec<f64>>>, Vec<Vec<f64>>), SiError> {
        const SHIFTS: [f64; 4] = [STEP, -STEP, 2.0 * STEP, -2.0 * STEP];
        let (n, d, r) = (self.ring.n, self.ring.d, self.split.r);
        let used = if short { 2 } else { 4 };
        let light = |v: &[f64]| -> Vec<f64> {
            v.iter()
                .zip(&self.ring.root)
                .map(|(v, root)| v / root)
                .collect()
        };
        let into: Vec<Vec<f64>> = columns_of(&self.split.p, r)
            .iter()
            .map(|v| light(v))
            .collect();
        let mut points = Vec::new();
        let mut frames = Vec::with_capacity(n);
        for (own, y) in own.iter().zip(y.chunks_exact(d)) {
            let (values, vectors) = linalg::eigh(own, m)?;
            let along = combine(basis, m, &vectors, m);
            let x = light(y);
            let sizes: Vec<f64> = (columns_of(&along, m).iter())
                .map(|v| {
                    let v = light(v);
                    let size = dot(&v, &v).sqrt().max(f64::MIN_POSITIVE);
                    for shift in &SHIFTS[..used] {
                        points.push(
                            x.iter()
                                .zip(&v)
                                .map(|(x, v)| x + shift * v / size)
                                .collect::<Vec<f64>>(),
                        );
                    }
                    size
                })
                .collect();
            frames.push((values, along, sizes));
        }
        let count = points.len();
        let points = points.concat();
        let directions: Vec<f64> = (into.iter()).flat_map(|v| v.repeat(count)).collect();
        let products = self
            .ring
            .surface()
            .products(&points, &directions, count, d, r)?;
        self.ring.hvps += (count * r) as u64;
        let at = |i: usize, s: usize, shift: usize, k: usize| -> Vec<f64> {
            let row = (k * count + (i * m + s) * used + shift) * d;
            products[row..row + d]
                .iter()
                .zip(&self.ring.root)
                .map(|(v, root)| v / root)
                .collect()
        };
        let mut third = Vec::with_capacity(n);
        let mut fourth = Vec::with_capacity(n);
        for (i, (values, along, sizes)) in frames.iter().enumerate() {
            let here = combine(&hessians[i], d, &self.split.p, r);
            let mut own_third = Vec::with_capacity(r);
            let mut own_fourth = vec![0.0; r * r];
            for k in 0..r {
                let here: Vec<f64> = here.iter().skip(k).step_by(r).copied().collect();
                let mut slab = vec![0.0; m * m];
                for (s, size) in sizes.iter().enumerate() {
                    let differences = |first: usize, step: f64| -> (Vec<f64>, Vec<f64>) {
                        let (plus, minus) = (at(i, s, first, k), at(i, s, first + 1, k));
                        let odd = plus
                            .iter()
                            .zip(&minus)
                            .map(|(p, m)| size * (p - m) / (2.0 * step));
                        let even = (plus.iter().zip(&minus).zip(&here))
                            .map(|((p, m), h)| size * size * (p + m - 2.0 * h) / (step * step));
                        (odd.collect(), even.collect())
                    };
                    let (mut odd, mut even) = differences(0, STEP);
                    if !short {
                        let long = differences(2, 2.0 * STEP);
                        for (best, long) in [(&mut odd, long.0), (&mut even, long.1)] {
                            best.iter_mut()
                                .zip(long)
                                .for_each(|(b, l)| *b += (*b - l) / 3.0);
                        }
                    }
                    for (t, v) in gram(along, m, &odd, 1).into_iter().enumerate() {
                        slab[s * m + t] += 0.5 * v;
                        slab[t * m + s] += 0.5 * v;
                    }
                    for (l, v) in gram(&self.split.p, r, &even, 1).into_iter().enumerate() {
                        own_fourth[k * r + l] += 0.5 * values[s] * v;
                        own_fourth[l * r + k] += 0.5 * values[s] * v;
                    }
                }
                // From the vectors of the bead back to the basis.
                let turn = gram(basis, m, along, m);
                let half = combine(&turn, m, &slab, m);
                let mut whole = vec![0.0; m * m];
                for a in 0..m {
                    for b in 0..m {
                        whole[a * m + b] = dot(&half[a * m..][..m], &turn[b * m..][..m]);
                    }
                }
                own_third.push(whole);
            }
            third.push(own_third);
            fourth.push(own_fourth);
        }
        Ok((third, fourth))
    }

    /// The Hessians in `P` of even and odd displacements with `strength · D`.
    fn matrices(&self, state: &State, strength: f64) -> Result<[Bordered; 2], SiError> {
        let r = self.split.r;
        let size = self.ring.n * r;
        let whole = |end: f64, change: &[f64]| -> Vec<f64> {
            let mut out = self.dense(&state.curvature, r, end);
            if strength != 0.0 {
                out.iter_mut()
                    .zip(change)
                    .for_each(|(o, v)| *o += strength * v);
            }
            out
        };
        let (rigid, k) = self.rigid(&state.y, &self.split.p, r)?;
        let velocity = self.velocity(&state.c);
        let length = dot(&velocity, &velocity).sqrt();
        let velocity: Vec<f64> = velocity.iter().map(|v| v / length).collect();
        Ok([
            Bordered::new(&whole(-1.0, &state.even), size, &rigid, k),
            Bordered::new(&whole(1.0, &state.odd), size, &velocity, 1),
        ])
    }

    /// `y_{j+1} − y_{j−1}` on the even ring.
    fn velocity(&self, c: &[f64]) -> Vec<f64> {
        let (n, r) = (self.ring.n, self.split.r);
        (0..n * r)
            .map(|i| {
                let (j, a) = (i / r, i % r);
                c[(j + 1).min(n - 1) * r + a] - c[j.saturating_sub(1) * r + a]
            })
            .collect()
    }

    /// `ln` of the plain rate about the ring up to a constant, and its negative modes.
    fn rate(&self, state: &State, strength: f64) -> Result<(f64, i64), SiError> {
        let [even, odd] = self.matrices(state, strength)?;
        let (even, odd) = (even.log_det()?, odd.log_det()?);
        let velocity = self.velocity(&state.c);
        let k = self.motions.len();
        let mut volume = 0.0;
        if k > 0 {
            let columns: Vec<Vec<f64>> = (self.motions.iter())
                .map(|motion| {
                    state
                        .y
                        .chunks_exact(self.ring.d)
                        .flat_map(|y| motion.at(y))
                        .collect()
                })
                .collect();
            let columns = from_columns(&columns, state.y.len());
            volume = (linalg::eigvalsh(&gram(&columns, k, &columns, k), k)?.iter())
                .map(|v| rgsafemath_core::ln_certified(*v))
                .sum();
        }
        let sum = -state.action - 0.5 * (state.log_det + even.0 + odd.0)
            + 0.5 * rgsafemath_core::ln_certified(dot(&velocity, &velocity))
            + 0.5 * volume;
        Ok((sum, even.1 + odd.1 + state.negative as i64))
    }

    /// The path on which the whole force with `strength · f_X` vanishes, near `c`.
    fn relax(&mut self, c: &[f64], strength: f64, short: bool) -> Result<Option<State>, SiError> {
        let mut state = self.state(c, strength != 0.0, short)?;
        let mut last: Option<f64> = None;
        for _ in 0..NEWTON {
            let [matrix, _] = self.matrices(&state, strength)?;
            let force: Vec<f64> = (state.gradient.iter().zip(&state.push))
                .map(|(g, f)| -(g + strength * f))
                .collect();
            let Ok(change) = matrix.solve(&force, 1) else {
                return Ok(None);
            };
            let size = self.length(&change);
            let shrinks = last.is_none_or(|last| size <= 0.7 * last);
            // Noise of the surface can end the search before the last digits.
            let small = size < 1e-4;
            if size.is_nan() || size > LARGEST_STEP || !(shrinks || small) {
                return Ok(None);
            }
            if size < STILL || (small && !shrinks) {
                return Ok(Some(state));
            }
            last = Some(size);
            let next: Vec<f64> = state.c.iter().zip(&change).map(|(c, v)| c + v).collect();
            state = self.state(&next, strength != 0.0, short)?;
        }
        Ok(None)
    }

    /// `q*` from the ring at rest, by a force of `X` that grows from zero.
    fn follow(&mut self, start: &State) -> Result<Result<State, f64>, SiError> {
        let mut state = None;
        let (mut strength, mut increase) = (0.0, 0.25_f64);
        while strength < 1.0 {
            let here = state.as_ref().unwrap_or(start);
            let [matrix, _] = self.matrices(here, strength)?;
            let force: Vec<f64> = here.push.iter().map(|f| -f).collect();
            let Ok(slope) = matrix.solve(&force, 1) else {
                return Ok(Err(strength));
            };
            let c = here.c.clone();
            let most = LARGEST_MOVE / self.length(&slope).max(f64::MIN_POSITIVE);
            increase = increase.min(1.0 - strength).min(most);
            loop {
                if increase < SMALLEST_INCREASE.min(1.0 - strength)
                    || self.evaluations > MOST_EVALUATIONS
                {
                    return Ok(Err(strength));
                }
                let predicted: Vec<f64> = c
                    .iter()
                    .zip(&slope)
                    .map(|(c, v)| c + increase * v)
                    .collect();
                let before = self.evaluations;
                if let Some(found) = self.relax(&predicted, strength + increase, false)? {
                    strength += increase;
                    state = Some(found);
                    if self.evaluations - before <= 5 {
                        increase = (2.0 * increase).min(0.5);
                    }
                    break;
                }
                increase *= 0.5;
            }
        }
        state
            .map(Ok)
            .ok_or_else(|| SiError::runtime("the force of the vibrations did not grow"))
    }

    /// The first-order share of `X` about the ring at rest, and its three terms.
    fn share(&mut self, rest: &State) -> Result<[f64; 3], SiError> {
        let (n, r, step) = (self.ring.n, self.split.r, self.ring.step);
        let size = n * r;
        let [even, odd] = self.matrices(rest, 0.0)?;
        let eye = linalg::eye(size);
        let (at_even, at_odd) = (even.solve(&eye, size)?, odd.solve(&eye, size)?);
        let own: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..r * r)
                    .map(|ab| {
                        let at = (i * r + ab / r) * size + i * r + ab % r;
                        let mirror = (i * r + ab % r) * size + i * r + ab / r;
                        (at_even[at] + at_odd[at] + at_even[mirror] + at_odd[mirror]) / (4.0 * step)
                    })
                    .collect()
            })
            .collect();
        let hessians = self.ring.hessians(&self.ring.cartesian(&rest.y), n)?;
        let split = self.split;
        let (third, _) = self.derivatives(&rest.y, &hessians, &own, &split.p, r, false)?;
        // The rest of the first-order force: the determinant in `P`, the velocity in the
        // phase and the volume of the rotations.
        let velocity = self.velocity(&rest.c);
        let square = dot(&velocity, &velocity);
        let mut force: Vec<f64> = (third.iter().zip(&own))
            .flat_map(|(third, own)| third.iter().map(move |third| 0.5 * dot(third, own)))
            .collect();
        for (i, v) in velocity.iter().enumerate() {
            let (j, k) = (i / r, i % r);
            let v = v / (2.0 * step * square);
            force[(j + 1).min(n - 1) * r + k] -= v;
            force[j.saturating_sub(1) * r + k] += v;
        }
        for (f, volume) in force.iter_mut().zip(self.volume_force(&rest.y)?) {
            *f -= volume / step;
        }
        let moved = even.solve(&rest.push, 1)?;
        let trace = |inverse: &[f64], change: &[f64]| -> f64 { dot(inverse, change) };
        Ok([
            step * dot(&rest.push, &moved),
            2.0 * step * dot(&force, &moved),
            -0.5 * (trace(&at_even, &rest.even) + trace(&at_odd, &rest.odd)),
        ])
    }

    /// `½ ∇ ln det ⟨L_a y, L_b y⟩` for each bead in `P`, with the rotations summed over
    /// the distinct beads.
    fn volume_force(&self, y: &[f64]) -> Result<Vec<f64>, SiError> {
        let (d, r, k) = (self.ring.d, self.split.r, self.motions.len());
        if k == 0 {
            return Ok(vec![0.0; y.len() / d * r]);
        }
        let columns: Vec<Vec<f64>> = (self.motions.iter())
            .map(|motion| y.chunks_exact(d).flat_map(|y| motion.at(y)).collect())
            .collect();
        let columns = from_columns(&columns, y.len());
        let metric = gram(&columns, k, &columns, k);
        let inverse = linalg::solve_columns(&metric, k, &linalg::eye(k), k)?;
        let mut out = Vec::with_capacity(y.len() / d * r);
        for bead in columns.chunks_exact(d * k) {
            let mut force = vec![0.0; d];
            for (a, motion) in self.motions.iter().enumerate() {
                let Some(turn) = &motion.turn else { continue };
                for b in 0..k {
                    let at: Vec<f64> = bead.iter().skip(b).step_by(k).copied().collect();
                    // The turn is antisymmetric.
                    for (f, row) in force.iter_mut().zip(turn.chunks_exact(d)) {
                        *f -= inverse[a * k + b] * dot(row, &at);
                    }
                }
            }
            // One bead of the whole ring has half of what the distinct one has.
            out.extend(gram(&self.split.p, r, &force, 1).iter().map(|f| 0.5 * f));
        }
        Ok(out)
    }

    /// `B` on this ring. `starts` are where the ring at rest is looked for and `moved`,
    /// where they are known, the paths `q*`. The integral over `bend` has what the bend alone
    /// does to the path. So only the rest counts.
    fn beyond(
        &mut self,
        starts: [Option<&Vec<f64>>; 2],
        moved: &[Option<Vec<f64>>; 2],
        bend: Option<(&Pair, f64)>,
        first: bool,
    ) -> Result<Outcome, SiError> {
        let mut rest = None;
        for start in starts.into_iter().flatten() {
            if rest.is_none() {
                rest = self.relax(start, 0.0, false)?;
            }
        }
        let Some(rest) = rest else {
            let reason = "the ring did not come to rest beside the orbit".to_string();
            return Ok(Outcome::Skipped(reason));
        };
        let rest = rest.c;
        if let Some((pair, gain)) = bend {
            let state = self.state(&rest, false, false)?;
            let plane = self.plane_of(pair, &state)?;
            self.bend = Some(Bend::new(plane, 0.0, gain)?);
        }
        let state = self.state(&rest, true, false)?;
        let terms = self.share(&state)?;
        let share: f64 = terms.iter().sum();
        if first && terms.iter().all(|term| term.abs() < NEGLIGIBLE) {
            return Ok(Outcome::Nothing);
        }
        let mut found = OnRing {
            value: 0.0,
            share,
            step: None,
            at_rest: rest,
            moved: [None, None],
        };
        let parts: &[(Counted, f64)] = match (&mut self.bend, state.bend) {
            (Some(_), Some((_, true))) => {
                let lost = NoPath::because("the bend is unstable on the orbit");
                return Ok(Outcome::Lost(share, lost));
            }
            (Some(bend), Some((ln_size, false))) => {
                bend.at_rest = ln_size;
                &[(Counted::Both, 1.0), (Counted::Bend, -1.0)]
            }
            _ => &[(Counted::Stiff, 1.0)],
        };
        for ((counted, sign), near) in parts.iter().zip(moved).map(|(part, near)| (*part, near)) {
            self.counted = counted;
            match self.moved(&found.at_rest, near.as_deref(), first)? {
                Ok(own) => {
                    found.value += sign * own.value;
                    if first {
                        *found.step.get_or_insert(0.0) += sign * own.step;
                    }
                    found.moved[usize::from(sign < 0.0)] = Some(own.c);
                }
                Err(lost) => return Ok(Outcome::Lost(share, lost)),
            }
        }
        Ok(Outcome::Found(found))
    }

    /// The path `q*` of the counted vibrations, or why there is none.
    fn moved(
        &mut self,
        at_rest: &[f64],
        near: Option<&[f64]>,
        first: bool,
    ) -> Result<Result<Moved, NoPath>, SiError> {
        let rest = self.state(at_rest, true, false)?;
        let share: f64 = self.share(&rest)?.iter().sum();
        let (before, negative) = self.rate(&rest, 0.0)?;
        if negative != 1 {
            return Err(SiError::index(1, negative.max(0) as usize));
        }
        let near = match near {
            Some(near) => self.relax(near, 1.0, false)?,
            None => None,
        };
        let there = match near {
            Some(state) => state,
            None => match self.follow(&rest)? {
                Ok(state) => state,
                Err(strength) => {
                    return Ok(Err(NoPath {
                        reason: format!("the search for it stops at {strength:.2} of their force"),
                        strength: Some(strength),
                    }));
                }
            },
        };
        let (after, negative) = self.rate(&there, 1.0)?;
        if negative != 1 {
            let reason = format!("it has {negative} unstable modes and not one");
            return Ok(Err(NoPath::because(reason)));
        }
        let value = after - before - share;
        let mut step = 0.0;
        if first {
            step = match self.relax(&there.c, 1.0, true)? {
                Some(short) => {
                    let coarse = self.state(at_rest, true, true)?;
                    let share_of_short: f64 = self.share(&coarse)?.iter().sum();
                    self.rate(&short, 1.0)?.0 - before - share_of_short - value
                }
                None => f64::INFINITY,
            };
        }
        Ok(Ok(Moved {
            value,
            step,
            c: there.c,
        }))
    }

    /// The integrated pair on the ring at rest, in the coordinates of `X`.
    fn plane_of(&mut self, pair: &Pair, rest: &State) -> Result<Vec<f64>, SiError> {
        let (d, m) = (self.ring.d, self.split.m);
        let blocks = self.ring.blocks(&rest.y)?;
        let k = self.motions.len();
        let rigid = whitened(self.motions, &rest.y, d)?;
        let (_, plane) = pair.on(&self.ring.sector(&blocks, -1.0, &rigid, k), &self.ring.root)?;
        crate::bend::orthonormal(&columns_inside(&plane, 2, &self.split.x, m, d), 2)
    }
}

/// `G(j, i)` from every distinct bead `i` to the bead `j` and to its mirror image, `n`
/// blocks of `m × m` for each `i`.
#[allow(clippy::type_complexity)]
fn propagators(
    even: &Sector,
    at_even: &Factor,
    odd: &Sector,
    at_odd: &Factor,
    step: f64,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let (n, m) = (even.m, even.d);
    let zeros = vec![0.0; even.k];
    let mut near = vec![vec![0.0; n * m * m]; n];
    let mut far = near.clone();
    for i in 0..n {
        for b in 0..m {
            let mut unit = vec![0.0; n * m];
            unit[i * m + b] = 1.0;
            let (e, _) = even.solve(at_even, &unit, &zeros);
            let (o, _) = odd.solve(at_odd, &unit, &[]);
            for (at, (e, o)) in e.iter().zip(&o).enumerate() {
                near[i][at * m + b] = (e + o) / (2.0 * step);
                far[i][at * m + b] = (e - o) / (2.0 * step);
            }
        }
    }
    (near, far)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pes::{DirectionalProduct, PesDeriv};
    use crate::KB_DEFAULT;

    const MASS: f64 = 1_837.0;

    /// `B sech²(x/w) + ½ K (1 + s sech²(x/w)) |y|²` with `across` coordinates `y`. In one
    /// coordinate it is the barrier with the zero-point energy of the `y` on it.
    struct Channel {
        barrier: f64,
        width: f64,
        spring: f64,
        swell: f64,
        across: usize,
    }

    impl Channel {
        /// `sech²(x/w)` and its first two derivatives.
        fn hump(&self, x: f64) -> [f64; 3] {
            let tanh = (x / self.width).tanh();
            let hump = 1.0 - tanh * tanh;
            [
                hump,
                -2.0 * hump * tanh / self.width,
                (4.0 * hump * tanh * tanh - 2.0 * hump * hump) / self.width.powi(2),
            ]
        }

        /// Energy, gradient and `H v`.
        fn at(&self, x: &[f64], v: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
            let [hump, slope, bend] = self.hump(x[0]);
            let y = &x[1..];
            let half = 0.5 * self.spring * self.swell * dot(y, y);
            let (mut energy, mut force) = (self.barrier * hump, self.barrier * slope);
            let mut curve = self.barrier * bend + half * bend;
            if y.is_empty() {
                let of_one = 0.5 * (self.spring / MASS).sqrt() * self.across as f64;
                let root = (1.0 + self.swell * hump).sqrt();
                let first = self.swell * slope / (2.0 * root);
                energy += of_one * root;
                force += of_one * first;
                curve += of_one * (self.swell * bend / (2.0 * root) - first * first / root);
            }
            let spring = self.spring * (1.0 + self.swell * hump);
            energy += 0.5 * spring * dot(y, y);
            let mixed = self.spring * self.swell * slope;
            let mut gradient = vec![force + half * slope];
            gradient.extend(y.iter().map(|y| spring * y));
            let mut product = vec![curve * v[0] + mixed * dot(y, &v[1..])];
            product.extend(
                (y.iter().zip(&v[1..])).map(|(y, along)| mixed * y * v[0] + spring * along),
            );
            (energy, gradient, product)
        }
    }

    impl Pes for Channel {
        fn evaluate(&mut self, xs: &[f64], _: usize, d: usize, _: u8) -> PesDeriv {
            let none = vec![0.0; d];
            let all: Vec<_> = xs.chunks_exact(d).map(|x| self.at(x, &none)).collect();
            PesDeriv {
                energy: all.iter().map(|(energy, ..)| *energy).collect(),
                gradient: Some(all.iter().flat_map(|(_, g, _)| g.clone()).collect()),
                hessian: None,
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            Ok(DirectionalProduct {
                value: self.at(x, v).2,
                cubic: Vec::new(),
                quartic: Vec::new(),
                ops: 32,
                scale: 1.0,
            })
        }
    }

    fn plain(channel: &mut Channel, d: usize, beta: f64) -> (f64, Orbit) {
        let (masses, x_ts) = (vec![MASS; d], vec![0.0; d]);
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: channel.at(&x_ts, &x_ts).0,
            molecule: false,
            periodic: false,
        };
        let mut orbit = None;
        let rate = crate::cold::cold_ln_kappa_with_orbit(
            channel,
            &system,
            beta,
            crate::ColdOptions::default(),
            |coeff, k_count, map| {
                orbit = Some(Orbit::new(coeff, k_count, map));
                Ok(())
            },
        )
        .expect("rate");
        (rate.log_kappa, orbit.expect("orbit"))
    }

    fn beyond(channel: &mut Channel, orbit: &Orbit, beta: f64) -> (Beyond, u64) {
        let d = 1 + channel.across;
        let (masses, x_ts) = (vec![MASS; d], vec![0.0; d]);
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: channel.barrier,
            molecule: false,
            periodic: false,
        };
        let split = Split::of(channel, &system, beta, &[], orbit)
            .expect("split")
            .expect("vibrations beside the path");
        let stiffest = (channel.spring * (1.0 + channel.swell.max(0.0)) / MASS).sqrt();
        let found = beyond_first_order(channel, &system, beta, stiffest, &[], &split, orbit, None);
        let (found, [hvps, _]) = found.expect("a result");
        (found, hvps)
    }

    /// Stiff vibrations follow the path, so all they do to it is what their zero-point
    /// energy does to the barrier.
    #[test]
    fn stiff_vibrations_act_as_their_zero_point_energy_on_the_barrier() {
        let mut channel = Channel {
            barrier: 0.02,
            width: 0.9,
            spring: 0.36,
            swell: 1.5,
            across: 3,
        };
        let beta = 1.0 / (KB_DEFAULT * 150.0);
        let (bare, orbit) = plain(&mut channel, 4, beta);
        let whole = plain(&mut channel, 1, beta).0 - bare;
        let (found, _) = beyond(&mut channel, &orbit, beta);
        let Beyond::Found(found) = found else {
            panic!("{found:?}")
        };
        assert!(found.value.abs() > 0.3, "{found:?}");
        let error = found.value + found.share - whole;
        assert!(error.abs() < 0.1 * found.value.abs(), "{found:?} {whole}");
    }

    /// The zero-point energy leaves nothing of this barrier, so no path with its force
    /// exists. The search stops at one strength on every ring, and two are enough.
    #[test]
    fn a_search_that_stops_at_one_strength_on_two_rings_ends_there() {
        let mut channel = Channel {
            barrier: 0.02,
            width: 0.9,
            spring: 0.36,
            swell: -0.9,
            across: 8,
        };
        let beta = 1.0 / (KB_DEFAULT * 150.0);
        let orbit = plain(&mut channel, 9, beta).1;
        let (found, hvps) = beyond(&mut channel, &orbit, beta);
        let Beyond::Lost(_, reason) = found else {
            panic!("{found:?}")
        };
        assert!(reason.contains("the search for it stops at"), "{reason}");
        // A third ring takes it above 200 000.
        assert!(hvps < 150_000, "{hvps}");
    }
}
