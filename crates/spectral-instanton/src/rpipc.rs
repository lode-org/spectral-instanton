//! First-order perturbatively corrected ring-polymer instanton rate (RPI+PC).
//!
//! Dušek, Lawrence and Richardson, J. Chem. Phys. (2026),
//! doi:10.1063/5.0300435. The flux-flux correlation function is expanded by
//! steepest descent on the discretized instanton whose two dividing-plane
//! beads are pinned, then integrated over time by Laplace's method. The
//! first-order coefficient is `Γ1 = Γx + Γt − Γr` [their Eqs. (11), (28),
//! (29) and (39)] and the corrected rate is `k0 (1 + ħ Γ1)`.
//!
//! Third and fourth derivatives enter only through `Pes::directional` jets
//! along each bead's fluctuation modes, along `dx̃/dτ` and along sums of
//! those directions. The beads are sampled from a supplied orbit, normally
//! the spectral cosine orbit, and are then made stationary for the bead
//! action at the stationary time `∂S/∂τ = 0`.
//!
//! Coordinates are mass weighted, so every degree of freedom has unit mass.

use crate::chirp::ChirpMap;
use crate::cold::ColdRate;
use crate::error::{RpiPcRefusal, SiError};
use crate::linalg;
use crate::pes::{Pes, Phase};
use rgsafemath_core::SpdFactorError;

const PI: f64 = std::f64::consts::PI;
const MAX_NEWTON: usize = 64;

fn refuse(refusal: RpiPcRefusal) -> SiError {
    SiError::RpiPc(refusal)
}

fn rounding_gamma(count: usize) -> f64 {
    let unit = count as f64 * f64::EPSILON;
    unit / (1.0 - unit)
}

fn finite(value: f64, stage: &'static str) -> Result<f64, SiError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(refuse(RpiPcRefusal::NonFinite {
            stage: stage.into(),
        }))
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// A dividing plane `n · (q − q‡) = 0` in mass-weighted coordinates.
#[derive(Clone, Copy, Debug)]
pub struct DividingSurface<'a> {
    /// A Cartesian point on the plane.
    pub point: &'a [f64],
    /// The plane normal in mass-weighted coordinates. Any positive length.
    pub normal: &'a [f64],
}

/// The reactant whose partition function divides the flux.
#[derive(Clone, Copy, Debug)]
pub enum Reactant<'a> {
    /// One-dimensional free translation, where `Zr,0` is exact and `Γr = 0`.
    Translational,
    /// A bound well. The reactant ring polymer collapses on this Cartesian
    /// minimum and every bead coordinate is integrated [Eq. (39)].
    Bound { minimum: &'a [f64] },
}

#[derive(Clone, Copy, Debug)]
pub struct RpiPcSystem<'a> {
    pub masses: &'a [f64],
    pub surface: DividingSurface<'a>,
    pub reactant: Reactant<'a>,
    pub beta: f64,
    pub hbar: f64,
}

/// Leading-order flux and first-order coefficients on one bead grid.
///
/// `spatial` is `[Γx_A, Γx_B, Γx_C]` of Eq. (28), `temporal` is
/// `[Γt_A, Γt_B, Γt_C]` of Eq. (29) and `reactant` is `[Γr_A, Γr_B]` of
/// Eq. (39). Each is per `ħ`.
#[derive(Clone, Debug)]
pub struct RpiPcTerms {
    pub beads: usize,
    pub beads_a: usize,
    /// Stationary imaginary time of the half-trajectory between the crossings.
    pub tau: f64,
    pub action: f64,
    /// `ln(k0 Zr,0)` of Eq. (10), both instantons included.
    pub ln_flux: f64,
    /// `ln Zr,0` of the collapsed reactant ring polymer, when it is bound.
    pub ln_reactant: Option<f64>,
    pub spatial: [f64; 3],
    pub temporal: [f64; 3],
    pub reactant: [f64; 2],
    pub gamma: f64,
    /// `[d²S/dτ², d³S/dτ³, d⁴S/dτ⁴]` along the stationary bead family.
    pub time_derivatives: [f64; 3],
    /// Rounding bound on `d²S/dτ²`.
    pub time_curvature_bound: f64,
    /// Negative eigenvalues of the pinned fixed-time bead Hessian.
    pub negative_modes: usize,
    pub jets: u64,
    pub residual: f64,
    pub allowance: f64,
}

impl RpiPcTerms {
    /// `ħ (Γx + Γt)`, the correction to `k Zr`.
    pub fn flux_correction(&self, hbar: f64) -> f64 {
        hbar * (self.spatial.iter().sum::<f64>() + self.temporal.iter().sum::<f64>())
    }
}

/// Imaginary-time sampler of a chirped cold-solver cosine orbit, Cartesian.
///
/// `period` is the imaginary-time length `βħ` of the RPI+PC system. The cold
/// solver works with `ħ = 1`, so `rate` must be the cold orbit solved at
/// `β_cold = βħ` for the same masses and surface.
pub fn spectral_orbit(
    rate: &ColdRate,
    period: f64,
    dimensions: usize,
) -> Result<impl FnMut(f64) -> Result<Vec<f64>, SiError> + '_, SiError> {
    if !(period.is_finite() && period > 0.0) {
        return Err(SiError::value("spectral orbit period must be positive"));
    }
    let map = ChirpMap::from_parts(
        rate.map == crate::cold::ColdMap::Plain,
        rate.theta_star,
        rate.sigma,
        rate.amplitude_mode,
        rate.amplitude,
    )?;
    let omega = 2.0 * PI / period;
    let k_count = rate.k_count;
    Ok(move |tau: f64| {
        let theta = (omega * tau).rem_euclid(2.0 * PI);
        let folded = if theta > PI { 2.0 * PI - theta } else { theta };
        let phi = map.forward(folded)?;
        let mut sample = vec![0.0; dimensions];
        for k in 0..k_count {
            let wave = map.basis(k, phi, 0);
            for (coordinate, slot) in sample.iter_mut().enumerate() {
                *slot += wave * rate.coeff[k * dimensions + coordinate];
            }
        }
        Ok(sample)
    })
}

/// Mass-weighted coordinates measured from a Cartesian `origin`, so every
/// rounding allowance built from them is unchanged by a rigid translation
/// of the surface, the plane and the orbit together.
struct Frame {
    f: usize,
    sqrt: Vec<f64>,
    inv_sqrt: Vec<f64>,
    origin: Vec<f64>,
}

impl Frame {
    fn new(masses: &[f64], origin: &[f64]) -> Result<Self, SiError> {
        if masses.is_empty() || masses.iter().any(|m| !(m.is_finite() && *m > 0.0)) {
            return Err(SiError::value("RPI+PC masses must be positive and finite"));
        }
        if origin.len() != masses.len() || origin.iter().any(|x| !x.is_finite()) {
            return Err(SiError::value("RPI+PC origin must be finite, one per mass"));
        }
        Ok(Self {
            f: masses.len(),
            sqrt: masses.iter().map(|m| m.sqrt()).collect(),
            inv_sqrt: masses.iter().map(|m| m.sqrt().recip()).collect(),
            origin: origin.to_vec(),
        })
    }

    /// Cartesian positions of a batch of mass-weighted points.
    fn cartesian(&self, q: &[f64]) -> Vec<f64> {
        q.iter()
            .enumerate()
            .map(|(k, v)| self.origin[k % self.f] + v * self.inv_sqrt[k % self.f])
            .collect()
    }

    /// Cartesian components of a mass-weighted direction.
    fn direction(&self, v: &[f64]) -> Vec<f64> {
        v.iter()
            .enumerate()
            .map(|(k, v)| v * self.inv_sqrt[k % self.f])
            .collect()
    }

    fn weighted(&self, x: &[f64]) -> Vec<f64> {
        x.iter()
            .enumerate()
            .map(|(k, v)| (v - self.origin[k % self.f]) * self.sqrt[k % self.f])
            .collect()
    }
}

/// `H v`, `D³V(v, v)` and `D⁴V(v, v, v)` in mass-weighted coordinates.
struct Jet {
    hv: Vec<f64>,
    cubic: Vec<f64>,
    quartic: Vec<f64>,
}

fn jet<P: Pes>(
    pes: &mut P,
    frame: &Frame,
    calls: &mut u64,
    q: &[f64],
    v: &[f64],
) -> Result<Jet, SiError> {
    let f = frame.f;
    let x = frame.cartesian(q);
    let vx = frame.direction(v);
    let product = pes.directional(&x, &vx)?;
    *calls = calls
        .checked_add(1)
        .ok_or_else(|| SiError::runtime("RPI+PC jet count overflowed"))?;
    if product.value.len() != f || product.cubic.len() != f || product.quartic.len() != f {
        return Err(refuse(RpiPcRefusal::MissingJet));
    }
    let scale = |values: &[f64]| -> Vec<f64> {
        values
            .iter()
            .zip(&frame.inv_sqrt)
            .map(|(a, s)| a * s)
            .collect()
    };
    let out = Jet {
        hv: scale(&product.value),
        cubic: scale(&product.cubic),
        quartic: scale(&product.quartic),
    };
    if out
        .hv
        .iter()
        .chain(&out.cubic)
        .chain(&out.quartic)
        .any(|v| !v.is_finite())
    {
        return Err(refuse(RpiPcRefusal::NonFinite {
            stage: std::borrow::Cow::Borrowed("jet"),
        }));
    }
    Ok(out)
}

fn axis(f: usize, a: usize) -> Vec<f64> {
    let mut e = vec![0.0; f];
    e[a] = 1.0;
    e
}

#[derive(Clone)]
struct Pin {
    normal: Vec<f64>,
    complement: Vec<f64>,
    level: f64,
}

impl Pin {
    fn new(frame: &Frame, surface: &DividingSurface<'_>) -> Result<Self, SiError> {
        let f = frame.f;
        if surface.point.len() != f || surface.normal.len() != f {
            return Err(SiError::value("dividing-surface length"));
        }
        let norm = dot(surface.normal, surface.normal).sqrt();
        if !(norm.is_finite() && norm > 0.0) {
            return Err(SiError::value("dividing-surface normal vanishes"));
        }
        let normal: Vec<f64> = surface.normal.iter().map(|v| v / norm).collect();
        let level = dot(&normal, &frame.weighted(surface.point));
        // Householder reflector mapping the normal to ±e_0; its other
        // columns span the plane.
        let sign = if normal[0] >= 0.0 { 1.0 } else { -1.0 };
        let mut u = normal.clone();
        u[0] += sign;
        let uu = dot(&u, &u);
        let mut complement = vec![0.0; f * (f - 1)];
        for col in 1..f {
            for row in 0..f {
                let identity = if row == col { 1.0 } else { 0.0 };
                complement[row * (f - 1) + col - 1] = identity - 2.0 * u[row] * u[col] / uu;
            }
        }
        Ok(Self {
            normal,
            complement,
            level,
        })
    }
}

#[derive(Clone)]
struct Ring {
    n: usize,
    na: usize,
    f: usize,
    tau: f64,
    total: f64,
    pin: Option<Pin>,
}

impl Ring {
    fn nb(&self) -> usize {
        self.n - self.na
    }
    fn da(&self) -> f64 {
        self.tau / self.na as f64
    }
    fn db(&self) -> f64 {
        if self.nb() == 0 {
            0.0
        } else {
            (self.total - self.tau) / self.nb() as f64
        }
    }
    fn link_a(&self, link: usize) -> bool {
        link < self.na
    }
    fn spring(&self, link: usize) -> f64 {
        if self.link_a(link) {
            self.da().recip()
        } else {
            self.db().recip()
        }
    }
    fn next(&self, i: usize) -> usize {
        (i + 1) % self.n
    }
    fn prev(&self, i: usize) -> usize {
        (i + self.n - 1) % self.n
    }
    fn ca(&self, i: usize) -> f64 {
        0.5 * (f64::from(u8::from(self.link_a(self.prev(i)))) + f64::from(u8::from(self.link_a(i))))
    }
    fn cb(&self, i: usize) -> f64 {
        1.0 - self.ca(i)
    }
    fn weight(&self, i: usize) -> f64 {
        self.da() * self.ca(i) + self.db() * self.cb(i)
    }
    fn pinned(&self, i: usize) -> bool {
        self.pin.is_some() && (i == 0 || i == self.na)
    }
    fn dims(&self, i: usize) -> usize {
        if self.pinned(i) {
            self.f - 1
        } else {
            self.f
        }
    }
    fn offsets(&self) -> (Vec<usize>, usize) {
        let mut offsets = Vec::with_capacity(self.n);
        let mut total = 0usize;
        for i in 0..self.n {
            offsets.push(total);
            total += self.dims(i);
        }
        (offsets, total)
    }
    fn full(&self) -> usize {
        self.n * self.f
    }
    /// `B_i[a, r]`, the bead basis of the reduced coordinates.
    fn basis(&self, i: usize, a: usize, r: usize) -> f64 {
        match (&self.pin, self.pinned(i)) {
            (Some(pin), true) => pin.complement[a * (self.f - 1) + r],
            _ => f64::from(u8::from(a == r)),
        }
    }
    fn to_reduced(&self, offsets: &[usize], m: usize, v: &[f64]) -> Vec<f64> {
        let f = self.f;
        let mut out = vec![0.0; m];
        for i in 0..self.n {
            for r in 0..self.dims(i) {
                out[offsets[i] + r] = (0..f).map(|a| self.basis(i, a, r) * v[i * f + a]).sum();
            }
        }
        out
    }
    fn to_full(&self, offsets: &[usize], red: &[f64]) -> Vec<f64> {
        let f = self.f;
        let mut out = vec![0.0; self.full()];
        for i in 0..self.n {
            for a in 0..f {
                out[i * f + a] = (0..self.dims(i))
                    .map(|r| self.basis(i, a, r) * red[offsets[i] + r])
                    .sum();
            }
        }
        out
    }
}

/// Link Laplacian of the a or b springs applied to a full bead vector.
fn laplacian(ring: &Ring, v: &[f64], a_links: bool) -> Vec<f64> {
    let f = ring.f;
    let mut out = vec![0.0; v.len()];
    for link in 0..ring.n {
        if ring.link_a(link) != a_links {
            continue;
        }
        let (i, j) = (link, ring.next(link));
        for c in 0..f {
            let d = v[i * f + c] - v[j * f + c];
            out[i * f + c] += d;
            out[j * f + c] -= d;
        }
    }
    out
}

fn laplacian_form(ring: &Ring, u: &[f64], v: &[f64], a_links: bool) -> f64 {
    let f = ring.f;
    let mut sum = 0.0;
    for link in 0..ring.n {
        if ring.link_a(link) != a_links {
            continue;
        }
        let (i, j) = (link, ring.next(link));
        for c in 0..f {
            sum += (u[i * f + c] - u[j * f + c]) * (v[i * f + c] - v[j * f + c]);
        }
    }
    sum
}

/// Energies, gradients and Hessians of the beads from axis jets.
struct Field {
    energy: Vec<f64>,
    grad: Vec<f64>,
    hess: Vec<f64>,
    cube_axes: Vec<f64>,
    quart_axes: Vec<f64>,
}

fn field<P: Pes>(
    pes: &mut P,
    frame: &Frame,
    calls: &mut u64,
    q: &[f64],
    n: usize,
) -> Result<Field, SiError> {
    let f = frame.f;
    let xs = frame.cartesian(q);
    let values = pes.evaluate(&xs, n, f, 1);
    let gradient = values
        .gradient
        .ok_or_else(|| SiError::runtime("RPI+PC needs surface gradients"))?;
    if values.energy.len() != n || gradient.len() != n * f {
        return Err(SiError::runtime("RPI+PC surface batch length"));
    }
    let grad: Vec<f64> = gradient
        .iter()
        .enumerate()
        .map(|(k, g)| g * frame.inv_sqrt[k % f])
        .collect();
    let mut hess = vec![0.0; n * f * f];
    let mut cube_axes = vec![0.0; n * f * f];
    let mut quart_axes = vec![0.0; n * f * f];
    for i in 0..n {
        let bead = &q[i * f..(i + 1) * f];
        for a in 0..f {
            let j = jet(pes, frame, calls, bead, &axis(f, a))?;
            for b in 0..f {
                hess[i * f * f + b * f + a] = j.hv[b];
                cube_axes[i * f * f + a * f + b] = j.cubic[b];
                quart_axes[i * f * f + a * f + b] = j.quartic[b];
            }
        }
    }
    if values.energy.iter().chain(&grad).any(|v| !v.is_finite()) {
        return Err(refuse(RpiPcRefusal::NonFinite {
            stage: std::borrow::Cow::Borrowed("field"),
        }));
    }
    Ok(Field {
        energy: values.energy,
        grad,
        hess,
        cube_axes,
        quart_axes,
    })
}

struct Block {
    i: usize,
    j: usize,
    m: Vec<f64>,
}

fn spring_blocks(ring: &Ring, a_coeff: f64, b_coeff: f64, blocks: &mut Vec<Block>) {
    let f = ring.f;
    let eye = |s: f64| -> Vec<f64> {
        let mut m = vec![0.0; f * f];
        for a in 0..f {
            m[a * f + a] = s;
        }
        m
    };
    for link in 0..ring.n {
        let s = if ring.link_a(link) { a_coeff } else { b_coeff };
        let (i, j) = (link, ring.next(link));
        blocks.push(Block { i, j: i, m: eye(s) });
        blocks.push(Block { i: j, j, m: eye(s) });
        blocks.push(Block { i, j, m: eye(-s) });
        blocks.push(Block {
            i: j,
            j: i,
            m: eye(-s),
        });
    }
}

fn hessian_blocks(ring: &Ring, field: &Field) -> Vec<Block> {
    let f = ring.f;
    let mut blocks = Vec::with_capacity(5 * ring.n);
    let (ia, ib) = (
        ring.da().recip(),
        if ring.nb() == 0 {
            0.0
        } else {
            ring.db().recip()
        },
    );
    spring_blocks(ring, ia, ib, &mut blocks);
    for i in 0..ring.n {
        let w = ring.weight(i);
        let m = field.hess[i * f * f..(i + 1) * f * f]
            .iter()
            .map(|h| w * h)
            .collect();
        blocks.push(Block { i, j: i, m });
    }
    blocks
}

fn reduce_dense(ring: &Ring, offsets: &[usize], m: usize, blocks: &[Block]) -> Vec<f64> {
    let f = ring.f;
    let mut out = vec![0.0; m * m];
    for block in blocks {
        for r in 0..ring.dims(block.i) {
            for s in 0..ring.dims(block.j) {
                let mut value = 0.0;
                for a in 0..f {
                    let left = ring.basis(block.i, a, r);
                    if left == 0.0 {
                        continue;
                    }
                    for b in 0..f {
                        value += left * block.m[a * f + b] * ring.basis(block.j, b, s);
                    }
                }
                out[(offsets[block.i] + r) * m + offsets[block.j] + s] += value;
            }
        }
    }
    out
}

/// Inverse and `ln det` of a symmetric positive-definite matrix.
fn cholesky_inverse(a: &[f64], m: usize, stage: &'static str) -> Result<(Vec<f64>, f64), SiError> {
    let non_finite = || {
        refuse(RpiPcRefusal::NonFinite {
            stage: stage.into(),
        })
    };
    if a.iter().any(|v| !v.is_finite()) {
        return Err(non_finite());
    }
    let factor = crate::spd_chol::symmetric_part(a, m).map_err(|refusal| match refusal {
        SpdFactorError::Pivot { column, .. } => refuse(RpiPcRefusal::NotMinimum {
            stage: stage.into(),
            info: i32::try_from(column + 1).unwrap_or(i32::MAX),
        }),
        SpdFactorError::NonFinite { .. } => non_finite(),
        SpdFactorError::Shape => SiError::value("the RPI+PC Hessian does not fit its ring"),
    })?;
    let inverse = factor.inverse().map_err(|_| non_finite())?;
    Ok((inverse, finite(factor.log_det(), stage)?))
}

/// `P G Pᵀ`, the Green function on full bead coordinates.
fn embed(ring: &Ring, offsets: &[usize], m: usize, g: &[f64]) -> Vec<f64> {
    let (f, nf) = (ring.f, ring.full());
    let mut half = vec![0.0; nf * m];
    for i in 0..ring.n {
        for a in 0..f {
            for r in 0..ring.dims(i) {
                let b = ring.basis(i, a, r);
                if b == 0.0 {
                    continue;
                }
                let src = &g[(offsets[i] + r) * m..(offsets[i] + r + 1) * m];
                let dst = &mut half[(i * f + a) * m..(i * f + a + 1) * m];
                for (d, s) in dst.iter_mut().zip(src) {
                    *d += b * s;
                }
            }
        }
    }
    let mut out = vec![0.0; nf * nf];
    for p in 0..nf {
        let row = &half[p * m..(p + 1) * m];
        for j in 0..ring.n {
            for b in 0..f {
                out[p * nf + j * f + b] = (0..ring.dims(j))
                    .map(|s| ring.basis(j, b, s) * row[offsets[j] + s])
                    .sum();
            }
        }
    }
    out
}

fn matvec(g: &[f64], v: &[f64]) -> Vec<f64> {
    let n = v.len();
    (0..n).map(|p| dot(&g[p * n..(p + 1) * n], v)).collect()
}

fn trace_gx(g: &[f64], nf: usize, f: usize, blocks: &[Block]) -> f64 {
    let mut sum = 0.0;
    for block in blocks {
        for a in 0..f {
            for b in 0..f {
                sum += g[(block.j * f + b) * nf + block.i * f + a] * block.m[a * f + b];
            }
        }
    }
    sum
}

fn trace_gxgx(g: &[f64], nf: usize, f: usize, blocks: &[Block]) -> f64 {
    let mut y = vec![0.0; nf * nf];
    for block in blocks {
        for p in 0..nf {
            let row = &g[p * nf + block.i * f..p * nf + (block.i + 1) * f];
            for b in 0..f {
                let value: f64 = row
                    .iter()
                    .enumerate()
                    .map(|(a, r)| r * block.m[a * f + b])
                    .sum();
                y[p * nf + block.j * f + b] += value;
            }
        }
    }
    let mut sum = 0.0;
    for p in 0..nf {
        for q in 0..nf {
            sum += y[p * nf + q] * y[q * nf + p];
        }
    }
    sum
}

/// Pre-cancellation magnitude of the reduced action gradient.
fn gradient_scale(ring: &Ring, q: &[f64], field: &Field) -> f64 {
    let f = ring.f;
    let mut scale = 0.0;
    for i in 0..ring.n {
        let (p, n) = (ring.prev(i), ring.next(i));
        for c in 0..f {
            scale += ring.spring(p) * (q[i * f + c].abs() + q[p * f + c].abs())
                + ring.spring(i) * (q[i * f + c].abs() + q[n * f + c].abs())
                + ring.weight(i) * field.grad[i * f + c].abs();
        }
    }
    scale
}

fn action_gradient(ring: &Ring, q: &[f64], field: &Field) -> Vec<f64> {
    let f = ring.f;
    let ia = ring.da().recip();
    let ib = if ring.nb() == 0 {
        0.0
    } else {
        ring.db().recip()
    };
    let la = laplacian(ring, q, true);
    let lb = laplacian(ring, q, false);
    (0..ring.full())
        .map(|k| ia * la[k] + ib * lb[k] + ring.weight(k / f) * field.grad[k])
        .collect()
}

/// `d^k(1/δa)/dτ^k` and `d^k(1/δb)/dτ^k` for `k = 0..=4`.
fn spring_derivatives(ring: &Ring) -> ([f64; 5], [f64; 5]) {
    let (na, nb) = (ring.na as f64, ring.nb() as f64);
    let ia = ring.da().recip();
    let ib = ring.db().recip();
    let a = [
        ia,
        -ia.powi(2) / na,
        2.0 * ia.powi(3) / na.powi(2),
        -6.0 * ia.powi(4) / na.powi(3),
        24.0 * ia.powi(5) / na.powi(4),
    ];
    let b = [
        ib,
        ib.powi(2) / nb,
        2.0 * ib.powi(3) / nb.powi(2),
        6.0 * ib.powi(4) / nb.powi(3),
        24.0 * ib.powi(5) / nb.powi(4),
    ];
    (a, b)
}

struct TimeParts {
    derivative: f64,
    allowance: f64,
    partial_second: f64,
    stau_x: Vec<f64>,
}

/// `∂S/∂τ`, `∂²S/∂τ²` and `∂²S/∂τ∂x̃` at fixed beads.
fn time_parts(ring: &Ring, q: &[f64], field: &Field) -> Result<TimeParts, SiError> {
    let f = ring.f;
    let (al, ga) = spring_derivatives(ring);
    let (na, nb) = (ring.na as f64, ring.nb() as f64);
    let la = laplacian(ring, q, true);
    let lb = laplacian(ring, q, false);
    let (ka, kb) = (0.5 * dot(q, &la), 0.5 * dot(q, &lb));
    // `Σ c_a/N_a − Σ c_b/N_b` vanishes, so the energies enter relative to
    // the first pinned bead and a constant shift of the surface cancels
    // before it can reach the derivative or its allowance.
    let reference = field.energy[0];
    let mut ua = 0.0;
    let mut ub = 0.0;
    let mut potential_scale = 0.0;
    for i in 0..ring.n {
        let relative = field.energy[i] - reference;
        ua += ring.ca(i) * relative;
        ub += ring.cb(i) * relative;
        potential_scale += (ring.ca(i) / na + ring.cb(i) / nb) * relative.abs();
    }
    let derivative = al[1] * ka + ga[1] * kb + ua / na - ub / nb;
    let allowance =
        rounding_gamma(8 * ring.full()) * (al[1].abs() * ka + ga[1].abs() * kb + potential_scale);
    let stau_x: Vec<f64> = (0..ring.full())
        .map(|k| {
            let i = k / f;
            al[1] * la[k] + ga[1] * lb[k] + (ring.ca(i) / na - ring.cb(i) / nb) * field.grad[k]
        })
        .collect();
    if stau_x.iter().any(|v| !v.is_finite()) {
        return Err(refuse(RpiPcRefusal::NonFinite {
            stage: std::borrow::Cow::Borrowed("mixed time derivative"),
        }));
    }
    Ok(TimeParts {
        derivative: finite(derivative, "time derivative")?,
        allowance: finite(allowance, "time allowance")?,
        partial_second: finite(al[2] * ka + ga[2] * kb, "time curvature")?,
        stau_x,
    })
}

/// Inverse, `ln |det|`, negative-eigenvalue count and 2-norm condition
/// number of a symmetric matrix.
///
/// The fixed-time bead Hessian of a valid instanton may be a saddle of the
/// pinned action [DLR 2026, Sec. IV B]; it is refused only when singular to
/// working precision.
fn symmetric_inverse(
    a: &[f64],
    m: usize,
    stage: &'static str,
) -> Result<(Vec<f64>, f64, usize, f64), SiError> {
    if a.iter().any(|v| !v.is_finite()) {
        return Err(refuse(RpiPcRefusal::NonFinite {
            stage: stage.into(),
        }));
    }
    let (values, vectors) = linalg::eigh(a, m)?;
    let largest = values.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let smallest = values.iter().fold(f64::INFINITY, |acc, v| acc.min(v.abs()));
    if smallest <= rounding_gamma(8 * m) * largest {
        return Err(refuse(RpiPcRefusal::Singular {
            stage: stage.into(),
            smallest,
            largest,
        }));
    }
    let mut modes = vec![0.0; m * m];
    for row in 0..m {
        for k in 0..m {
            modes[k * m + row] = vectors[row * m + k];
        }
    }
    let mut inverse = vec![0.0; m * m];
    for (k, value) in values.iter().enumerate() {
        let scale = value.recip();
        let mode = &modes[k * m..(k + 1) * m];
        for (row, target) in inverse.chunks_exact_mut(m).enumerate() {
            let left = mode[row] * scale;
            for (out, right) in target.iter_mut().zip(mode) {
                *out += left * right;
            }
        }
    }
    let logdet = values
        .iter()
        .map(|v| rgsafemath_core::ln_certified(v.abs()))
        .sum::<f64>();
    let negative = values.iter().filter(|v| **v < 0.0).count();
    Ok((
        inverse,
        finite(logdet, stage)?,
        negative,
        finite(largest / smallest, stage)?,
    ))
}

struct Stationary {
    field: Field,
    residual: f64,
    allowance: f64,
}

struct Measure {
    field: Field,
    gradient: Vec<f64>,
    time: TimeParts,
    residual: f64,
    allowance: f64,
    merit: f64,
}

impl Measure {
    fn converged(&self) -> bool {
        self.residual <= self.allowance && self.time.derivative.abs() <= self.time.allowance
    }

    fn refusal(&self) -> SiError {
        if self.residual > self.allowance {
            refuse(RpiPcRefusal::NonstationaryBeads {
                residual: self.residual,
                allowance: self.allowance,
            })
        } else {
            refuse(RpiPcRefusal::NonstationaryTime {
                derivative: self.time.derivative,
                allowance: self.time.allowance,
            })
        }
    }

    fn stationary(self) -> Stationary {
        Stationary {
            field: self.field,
            residual: self.residual,
            allowance: self.allowance,
        }
    }
}

fn measure<P: Pes>(
    pes: &mut P,
    frame: &Frame,
    calls: &mut u64,
    ring: &Ring,
    q: &[f64],
) -> Result<Measure, SiError> {
    let (offsets, m) = ring.offsets();
    let field = field(pes, frame, calls, q, ring.n)?;
    let gradient = ring.to_reduced(&offsets, m, &action_gradient(ring, q, &field));
    let residual = finite(dot(&gradient, &gradient).sqrt(), "bead gradient")?;
    let allowance = finite(
        rounding_gamma(8 * ring.full()) * gradient_scale(ring, q, &field),
        "bead allowance",
    )?;
    let time = time_parts(ring, q, &field)?;
    let merit = finite(
        residual * residual + time.derivative * time.derivative,
        "Newton merit",
    )?;
    Ok(Measure {
        field,
        gradient,
        time,
        residual,
        allowance,
        merit,
    })
}

/// The beads and `τ` as they stand, refused unless stationary.
fn stationary_at<P: Pes>(
    pes: &mut P,
    frame: &Frame,
    calls: &mut u64,
    ring: &Ring,
    q: &[f64],
) -> Result<Stationary, SiError> {
    let now = measure(pes, frame, calls, ring, q)?;
    if now.converged() {
        Ok(now.stationary())
    } else {
        Err(now.refusal())
    }
}

/// Newton on the bead gradient and `∂S/∂τ` together through the bordered
/// Hessian of `S(x̃, τ)`, halving steps until `‖∇S‖` decreases. The bead
/// block alone can be singular where the pinned path folds.
fn stationary<P: Pes>(
    pes: &mut P,
    frame: &Frame,
    calls: &mut u64,
    ring: &mut Ring,
    q: &mut [f64],
) -> Result<Stationary, SiError> {
    let (offsets, m) = ring.offsets();
    let mut now = measure(pes, frame, calls, ring, q)?;
    for _ in 0..MAX_NEWTON {
        if now.converged() {
            return Ok(now.stationary());
        }
        let jac = reduce_dense(ring, &offsets, m, &hessian_blocks(ring, &now.field));
        let border = ring.to_reduced(&offsets, m, &now.time.stau_x);
        let size = m + 1;
        let mut bordered = vec![0.0; size * size];
        for row in 0..m {
            bordered[row * size..row * size + m].copy_from_slice(&jac[row * m..(row + 1) * m]);
            bordered[row * size + m] = border[row];
            bordered[m * size + row] = border[row];
        }
        bordered[m * size + m] = now.time.partial_second;
        let mut rhs = now.gradient.clone();
        rhs.push(now.time.derivative);
        let factor = linalg::factor_symmetric(&bordered, size)?;
        let step = linalg::solve_symmetric(&factor, &rhs)?;
        let bead_step = ring.to_full(&offsets, &step[..m]);
        let mut fraction = 1.0;
        loop {
            let tau = ring.tau - fraction * step[m];
            if tau > 0.0 && tau < ring.total {
                let mut trial_ring = ring.clone();
                trial_ring.tau = tau;
                let trial: Vec<f64> = q
                    .iter()
                    .zip(&bead_step)
                    .map(|(x, s)| x - fraction * s)
                    .collect();
                let next = measure(pes, frame, calls, &trial_ring, &trial)?;
                if next.merit < now.merit {
                    q.copy_from_slice(&trial);
                    ring.tau = tau;
                    now = next;
                    break;
                }
            }
            fraction *= 0.5;
            if fraction < f64::EPSILON {
                return Err(now.refusal());
            }
        }
    }
    Err(now.refusal())
}

struct TimeFirst {
    second: f64,
    /// Rounding bound on `second`, which is a difference of two terms.
    second_bar: f64,
    x1: Vec<f64>,
    gf: Vec<f64>,
    logdet: f64,
    negative: usize,
}

/// `d²S/dτ²` and `dx̃/dτ` along the stationary family.
fn time_first(ring: &Ring, field: &Field, parts: &TimeParts) -> Result<TimeFirst, SiError> {
    let (offsets, m) = ring.offsets();
    let jac = reduce_dense(ring, &offsets, m, &hessian_blocks(ring, field));
    let (g, logdet, negative, condition) = symmetric_inverse(&jac, m, "instanton")?;
    let gf = embed(ring, &offsets, m, &g);
    let x1: Vec<f64> = matvec(&gf, &parts.stau_x).iter().map(|v| -v).collect();
    if x1.iter().any(|v| !v.is_finite()) {
        return Err(refuse(RpiPcRefusal::NonFinite {
            stage: std::borrow::Cow::Borrowed("dx/dtau"),
        }));
    }
    let second = parts.partial_second + dot(&parts.stau_x, &x1);
    // `x1` inherits the conditioning of the bead Hessian; `S_ττ` and
    // `S_τx·x1` cancel when the stationary family is nearly flat in `τ`.
    let second_bar = rounding_gamma(8 * ring.full())
        * (parts.partial_second.abs()
            + condition * dot(&parts.stau_x, &parts.stau_x).sqrt() * dot(&x1, &x1).sqrt());
    Ok(TimeFirst {
        second: finite(second, "time curvature")?,
        second_bar: finite(second_bar, "time curvature bound")?,
        x1,
        gf,
        logdet,
        negative,
    })
}

/// Full third-derivative tensors `T_i[a][b][c]` from polarized jets.
fn tensors<P: Pes>(
    pes: &mut P,
    frame: &Frame,
    calls: &mut u64,
    ring: &Ring,
    q: &[f64],
    field: &Field,
) -> Result<Vec<f64>, SiError> {
    let f = ring.f;
    let mut t = vec![0.0; ring.n * f * f * f];
    for i in 0..ring.n {
        let bead = &q[i * f..(i + 1) * f];
        let base = i * f * f * f;
        for a in 0..f {
            for c in 0..f {
                t[base + (a * f + a) * f + c] = field.cube_axes[i * f * f + a * f + c];
            }
            for b in (a + 1)..f {
                let mut plus = axis(f, a);
                plus[b] = 1.0;
                let mut minus = axis(f, a);
                minus[b] = -1.0;
                let jp = jet(pes, frame, calls, bead, &plus)?;
                let jm = jet(pes, frame, calls, bead, &minus)?;
                for c in 0..f {
                    let value = 0.25 * (jp.cubic[c] - jm.cubic[c]);
                    t[base + (a * f + b) * f + c] = value;
                    t[base + (b * f + a) * f + c] = value;
                }
            }
        }
    }
    Ok(t)
}

fn contract_t(t: &[f64], i: usize, f: usize, v: &[f64]) -> Vec<f64> {
    let base = i * f * f * f;
    let mut out = vec![0.0; f * f];
    for a in 0..f {
        for b in 0..f {
            out[a * f + b] = (0..f).map(|c| t[base + (a * f + b) * f + c] * v[c]).sum();
        }
    }
    out
}

/// `D⁴V(v, v, ·, ·)` from jets along `v ± e_a`.
fn quartic_matrix<P: Pes>(
    pes: &mut P,
    frame: &Frame,
    calls: &mut u64,
    bead: &[f64],
    v: &[f64],
    quart_axes: &[f64],
) -> Result<Vec<f64>, SiError> {
    let f = frame.f;
    let mut out = vec![0.0; f * f];
    for a in 0..f {
        let mut plus = v.to_vec();
        plus[a] += 1.0;
        let mut minus = v.to_vec();
        minus[a] -= 1.0;
        let jp = jet(pes, frame, calls, bead, &plus)?;
        let jm = jet(pes, frame, calls, bead, &minus)?;
        for b in 0..f {
            out[b * f + a] = (jp.quartic[b] - jm.quartic[b] - 2.0 * quart_axes[a * f + b]) / 6.0;
        }
    }
    Ok(out)
}

/// Scalar part of `L1` and `L2` once the fluctuation traces are known.
fn fluctuation_scalars(fd: f64, ia: f64, ib: f64, beads: [f64; 2], traces: [f64; 3]) -> (f64, f64) {
    let (naf, nbf) = (beads[0], beads[1]);
    let l1 = fd * (ia - ib) + traces[0];
    let l2 = -fd * ia * ia / naf - fd * ib * ib / nbf + traces[1] - traces[2];
    (l1, l2)
}

/// `d³S/dτ³` from the spring, kinetic and jet pieces.
fn action_third(spring: [f64; 2], kinetic: [f64; 2], dots: [f64; 2], cubic_orbit: f64) -> f64 {
    spring[0] * kinetic[0] + spring[1] * kinetic[1] + 3.0 * dots[0] + 3.0 * dots[1] + cubic_orbit
}

/// `d⁴S/dτ⁴` from the spring, kinetic, Laplacian and jet pieces.
fn action_fourth(
    spring: [f64; 2],
    kinetic: [f64; 2],
    sttt_x1: f64,
    lap: [f64; 4],
    tails: [f64; 3],
) -> f64 {
    spring[0] * kinetic[0]
        + spring[1] * kinetic[1]
        + 4.0 * sttt_x1
        + 6.0 * (lap[0] * lap[1] + lap[2] * lap[3])
        + 4.0 * tails[0]
        + tails[1]
        + 3.0 * tails[2]
}

/// `Φ`, `dΦ/dτ` and `d²Φ/dτ²` from the two endpoint factors.
fn flux_taylor(p1: f64, p2: f64, p1_1: f64, p2_1: f64, p1_2: f64, p2_2: f64) -> (f64, f64, f64) {
    let phi = p1 * p2;
    let phi_1 = p1_1 * p2 + p1 * p2_1;
    let phi_2 = p1_2 * p2 + 2.0 * p1_1 * p2_1 + p1 * p2_2;
    (phi, phi_1, phi_2)
}

/// Gradients of the two endpoint factors with respect to the bead coordinates.
fn endpoint_flux_gradients(
    f: usize,
    na: usize,
    n: usize,
    ia: f64,
    ib: f64,
    normal: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let nf = n * f;
    let last = n - 1;
    let mut grad_p1 = vec![0.0; nf];
    let mut grad_p2 = vec![0.0; nf];
    for c in 0..f {
        grad_p1[f + c] += ia * normal[c];
        grad_p1[c] += (ib - ia) * normal[c];
        grad_p1[last * f + c] -= ib * normal[c];
        grad_p2[na * f + c] += (ia - ib) * normal[c];
        grad_p2[(na - 1) * f + c] -= ia * normal[c];
        grad_p2[(na + 1) * f + c] += ib * normal[c];
    }
    (grad_p1, grad_p2)
}

/// `∇Φ = Φ₂ ∇Φ₁ + Φ₁ ∇Φ₂`.
fn flux_gradient(p1: f64, p2: f64, grad_p1: &[f64], grad_p2: &[f64]) -> Vec<f64> {
    grad_p1
        .iter()
        .zip(grad_p2)
        .map(|(g1, g2)| p2 * g1 + p1 * g2)
        .collect()
}

/// The flux diagram `−∇Φ · G y / (2 Φ) + ∇Φ₁ · G ∇Φ₂ / Φ`.
fn flux_diagram(
    gf: &[f64],
    y: &[f64],
    grad_phi: &[f64],
    grad_p1: &[f64],
    grad_p2: &[f64],
    phi: f64,
) -> Result<f64, SiError> {
    let gy = matvec(gf, y);
    finite(
        -dot(grad_phi, &gy) / (2.0 * phi) + dot(grad_p1, &matvec(gf, grad_p2)) / phi,
        "flux diagram",
    )
}

/// `Γx` from the quartic, tadpole, sunset and flux diagrams.
fn assemble_spatial(quartic: f64, tadpole: f64, sunset: f64, flux: f64) -> [f64; 3] {
    [-quartic / 8.0, tadpole / 8.0 + sunset / 12.0, flux]
}

/// `a1` and `a2` of the temporal prefactor.
fn laplace_prefactor(l1: f64, l2: f64, phi: f64, phi_1: f64, phi_2: f64) -> (f64, f64) {
    let a1 = -0.5 * l1 + phi_1 / phi;
    let a2 = 0.25 * l1 * l1 - 0.5 * l2 - l1 * phi_1 / phi + phi_2 / phi;
    (a1, a2)
}

/// `Γt` from `S2`, `S3`, `S4` and the prefactor coefficients.
fn temporal_coefficients(s2: f64, s3: f64, s4: f64, a1: f64, a2: f64) -> Result<[f64; 3], SiError> {
    Ok([
        finite(-s4 / (8.0 * s2 * s2), "temporal quartic")?,
        finite(5.0 * s3 * s3 / (24.0 * s2 * s2 * s2), "temporal cubic")?,
        finite(
            -a1 * s3 / (2.0 * s2 * s2) + a2 / (2.0 * s2),
            "temporal prefactor",
        )?,
    ])
}

/// `ln(k0 Zr,0)` from the normalization, the fluctuation determinant and the action.
fn ln_leading_flux(
    hbar: f64,
    counts: [usize; 5],
    steps: [f64; 2],
    logdet: f64,
    phi: f64,
    s2: f64,
    action: f64,
) -> Result<f64, SiError> {
    let (nf, na, nb, f, m) = (counts[0], counts[1], counts[2], counts[3], counts[4]);
    let (da, db) = (steps[0], steps[1]);
    let two_pi_hbar = 2.0 * PI * hbar;
    let ln_norm = -rgsafemath_core::ln_certified(4.0_f64)
        - 0.5 * nf as f64 * rgsafemath_core::ln_certified(two_pi_hbar)
        - 0.5 * (na * f) as f64 * rgsafemath_core::ln_certified(da)
        - 0.5 * (nb * f) as f64 * rgsafemath_core::ln_certified(db);
    let ln_a = ln_norm
        + rgsafemath_core::ln_certified(hbar)
        + 0.5 * m as f64 * rgsafemath_core::ln_certified(two_pi_hbar)
        - 0.5 * logdet
        + rgsafemath_core::ln_certified(-phi);
    finite(
        ln_a - rgsafemath_core::ln_certified(hbar)
            + 0.5 * rgsafemath_core::ln_certified(two_pi_hbar / s2.abs())
            - action / hbar,
        "leading flux",
    )
}

/// `Γ1 = Γx + Γt − Γr`.
fn first_order_gamma(spatial: &[f64; 3], temporal: &[f64; 3], reactant: &[f64; 2]) -> f64 {
    spatial.iter().sum::<f64>() + temporal.iter().sum::<f64>() - reactant.iter().sum::<f64>()
}

struct Spatial {
    quartic: f64,
    tadpole: f64,
    sunset: f64,
    y: Vec<f64>,
}

/// The quartic, tadpole and sunset contractions of Eqs. (28a), (28b) and (39).
fn spatial_ab<P: Pes>(
    pes: &mut P,
    frame: &Frame,
    calls: &mut u64,
    ring: &Ring,
    q: &[f64],
    gf: &[f64],
    t: &[f64],
) -> Result<Spatial, SiError> {
    let (f, nf, n) = (ring.f, ring.full(), ring.n);
    let block = |i: usize, j: usize| -> Vec<f64> {
        let mut out = vec![0.0; f * f];
        for a in 0..f {
            for b in 0..f {
                out[a * f + b] = gf[(i * f + a) * nf + j * f + b];
            }
        }
        out
    };
    let mut quartic = 0.0;
    let mut y = vec![0.0; nf];
    for i in 0..n {
        let bead = &q[i * f..(i + 1) * f];
        let gii = block(i, i);
        let (values, vectors) = linalg::eigh(&gii, f)?;
        let modes: Vec<Vec<f64>> = (0..f)
            .map(|k| (0..f).map(|a| vectors[a * f + k]).collect())
            .collect();
        let quarts: Vec<Vec<f64>> = modes
            .iter()
            .map(|u| Ok(jet(pes, frame, calls, bead, u)?.quartic))
            .collect::<Result<_, SiError>>()?;
        let mut local = 0.0;
        for k in 0..f {
            local += values[k] * values[k] * dot(&modes[k], &quarts[k]);
            for l in (k + 1)..f {
                let plus: Vec<f64> = modes[k].iter().zip(&modes[l]).map(|(a, b)| a + b).collect();
                let minus: Vec<f64> = modes[k].iter().zip(&modes[l]).map(|(a, b)| a - b).collect();
                let jp = jet(pes, frame, calls, bead, &plus)?;
                let jm = jet(pes, frame, calls, bead, &minus)?;
                let mixed: f64 = (0..f)
                    .map(|c| modes[l][c] * (jp.quartic[c] - jm.quartic[c] - 2.0 * quarts[l][c]))
                    .sum::<f64>()
                    / 6.0;
                local += 2.0 * values[k] * values[l] * mixed;
            }
        }
        quartic += ring.weight(i) * local;
        let base = i * f * f * f;
        for a in 0..f {
            let mut tad = 0.0;
            for b in 0..f {
                for c in 0..f {
                    tad += t[base + (a * f + b) * f + c] * gii[b * f + c];
                }
            }
            y[i * f + a] = ring.weight(i) * tad;
        }
    }
    let tadpole = dot(&y, &matvec(gf, &y));
    let mut sunset = 0.0;
    let mut z1 = vec![0.0; f * f * f];
    let mut z2 = vec![0.0; f * f * f];
    for i in 0..n {
        let ti = &t[i * f * f * f..(i + 1) * f * f * f];
        for j in 0..n {
            let tj = &t[j * f * f * f..(j + 1) * f * f * f];
            let g = block(i, j);
            for a in 0..f {
                for e in 0..f {
                    for h in 0..f {
                        z1[(a * f + e) * f + h] =
                            (0..f).map(|d| g[a * f + d] * tj[(d * f + e) * f + h]).sum();
                    }
                }
            }
            for a in 0..f {
                for b in 0..f {
                    for h in 0..f {
                        z2[(a * f + b) * f + h] =
                            (0..f).map(|e| g[b * f + e] * z1[(a * f + e) * f + h]).sum();
                    }
                }
            }
            let mut pair = 0.0;
            for a in 0..f {
                for b in 0..f {
                    for c in 0..f {
                        let z3: f64 = (0..f).map(|h| g[c * f + h] * z2[(a * f + b) * f + h]).sum();
                        pair += ti[(a * f + b) * f + c] * z3;
                    }
                }
            }
            sunset += ring.weight(i) * ring.weight(j) * pair;
        }
    }
    Ok(Spatial {
        quartic: finite(quartic, "quartic diagram")?,
        tadpole: finite(tadpole, "tadpole diagram")?,
        sunset: finite(sunset, "sunset diagram")?,
        y,
    })
}

/// Strictly opposite signs, compared directly: a product of two tiny
/// values can underflow to `±0`.
fn opposite(a: f64, b: f64) -> bool {
    (a < 0.0 && b > 0.0) || (a > 0.0 && b < 0.0)
}

/// Orbit crossings of the dividing plane, refined by bisection.
fn crossings(
    orbit_at: &mut dyn FnMut(f64) -> Result<Vec<f64>, SiError>,
    frame: &Frame,
    pin: &Pin,
    total: f64,
    samples: usize,
) -> Result<(f64, f64), SiError> {
    let mut side = |tau: f64| -> Result<f64, SiError> {
        let x = orbit_at(tau)?;
        if x.len() != frame.f {
            return Err(SiError::value("orbit sample length"));
        }
        Ok(dot(&pin.normal, &frame.weighted(&x)) - pin.level)
    };
    if samples < 2 {
        return Err(refuse(RpiPcRefusal::SurfaceCrossings { found: 0 }));
    }
    // The sample at `total` is the periodic image of the one at zero.
    let at = |k: usize| total * k as f64 / samples as f64;
    let values = (0..samples)
        .map(|k| side(at(k)))
        .collect::<Result<Vec<f64>, SiError>>()?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err(refuse(RpiPcRefusal::NonFinite {
            stage: std::borrow::Cow::Borrowed("surface crossing"),
        }));
    }
    let mut roots = Vec::new();
    for k in 0..samples {
        let (prev, here, next) = (
            values[(k + samples - 1) % samples],
            values[k],
            values[(k + 1) % samples],
        );
        if here == 0.0 {
            // An exactly sampled root crosses only when its neighbours
            // straddle the plane; a touching sample is not a crossing.
            if opposite(prev, next) {
                roots.push(at(k));
            }
            continue;
        }
        if !opposite(here, next) {
            continue;
        }
        let (mut lo, mut hi, mut s_lo) = (at(k), at(k + 1), here);
        loop {
            let mid = 0.5 * (lo + hi);
            if !(mid > lo && mid < hi) {
                break;
            }
            let s_mid = finite(side(mid)?, "surface crossing")?;
            if s_mid == 0.0 {
                lo = mid;
                hi = mid;
                break;
            }
            if (s_mid < 0.0) == (s_lo < 0.0) {
                lo = mid;
                s_lo = s_mid;
            } else {
                hi = mid;
            }
        }
        roots.push(0.5 * (lo + hi));
    }
    if roots.len() != 2 {
        return Err(refuse(RpiPcRefusal::SurfaceCrossings {
            found: roots.len(),
        }));
    }
    Ok((roots[0], roots[1]))
}

/// The bound reactant minimum `q`, in mass-weighted coordinates of `frame`,
/// by Newton in [`Phase::Orbit`], with its field re-measured and required
/// stationary in [`Phase::Hill`], the phase of the reactant fluctuations.
fn reactant_minimum<P: Pes>(
    pes: &mut P,
    frame: &Frame,
    calls: &mut u64,
    minimum: &[f64],
) -> Result<(Vec<f64>, Field), SiError> {
    let f = frame.f;
    if minimum.len() != f {
        return Err(SiError::value("reactant minimum length"));
    }
    // `‖∇V‖` against the rounding of `H q`, with `q` measured from the frame
    // origin on the dividing plane, so a rigid translation leaves it fixed.
    let gauge = |local: &Field, q: &[f64]| -> Result<(f64, f64), SiError> {
        let residual = finite(dot(&local.grad, &local.grad).sqrt(), "reactant gradient")?;
        let scale: f64 = (0..f)
            .map(|a| {
                (0..f)
                    .map(|b| (local.hess[a * f + b] * q[b]).abs())
                    .sum::<f64>()
            })
            .sum();
        Ok((
            residual,
            finite(rounding_gamma(8 * f) * scale, "reactant allowance")?,
        ))
    };
    let mut q = frame.weighted(minimum);
    let mut previous = f64::INFINITY;
    let mut converged = false;
    pes.set_phase(Phase::Orbit);
    for _ in 0..MAX_NEWTON {
        let local = field(pes, frame, calls, &q, 1)?;
        let (residual, allowance) = gauge(&local, &q)?;
        if residual <= allowance {
            converged = true;
            break;
        }
        if residual >= previous {
            return Err(refuse(RpiPcRefusal::NonstationaryBeads {
                residual,
                allowance,
            }));
        }
        previous = residual;
        let (inverse, _) = cholesky_inverse(&local.hess, f, "reactant minimum")?;
        let step = matvec(&inverse, &local.grad);
        for (x, s) in q.iter_mut().zip(&step) {
            *x -= s;
        }
    }
    if !converged {
        return Err(refuse(RpiPcRefusal::NonstationaryBeads {
            residual: previous,
            allowance: 0.0,
        }));
    }
    pes.set_phase(Phase::Hill);
    let local = field(pes, frame, calls, &q, 1)?;
    let (residual, allowance) = gauge(&local, &q)?;
    if residual > allowance {
        return Err(refuse(RpiPcRefusal::NonstationaryBeads {
            residual,
            allowance,
        }));
    }
    Ok((q, local))
}

fn reactant_terms<P: Pes>(
    pes: &mut P,
    frame: &Frame,
    calls: &mut u64,
    system: &RpiPcSystem<'_>,
    n: usize,
) -> Result<([f64; 2], Option<f64>), SiError> {
    let f = frame.f;
    let minimum = match system.reactant {
        Reactant::Translational => {
            if f != 1 {
                return Err(refuse(RpiPcRefusal::UnsupportedReactant { dimensions: f }));
            }
            return Ok(([0.0, 0.0], None));
        }
        Reactant::Bound { minimum } => minimum,
    };
    let (q, _) = reactant_minimum(pes, frame, calls, minimum)?;
    let total = system.beta * system.hbar;
    let ring = Ring {
        n,
        na: n,
        f,
        tau: total,
        total,
        pin: None,
    };
    let path: Vec<f64> = (0..n).flat_map(|_| q.iter().copied()).collect();
    let beads = field(pes, frame, calls, &path, n)?;
    let (offsets, m) = ring.offsets();
    let jac = reduce_dense(&ring, &offsets, m, &hessian_blocks(&ring, &beads));
    let (g, logdet) = cholesky_inverse(&jac, m, "reactant")?;
    let t = tensors(pes, frame, calls, &ring, &path, &beads)?;
    let spatial = spatial_ab(pes, frame, calls, &ring, &path, &g, &t)?;
    let action = total * beads.energy[0];
    let delta = ring.da();
    let ln_zr = -0.5 * (n * f) as f64 * rgsafemath_core::ln_certified(delta)
        - 0.5 * logdet
        - action / system.hbar;
    Ok((
        [
            -spatial.quartic / 8.0,
            spatial.tadpole / 8.0 + spatial.sunset / 12.0,
        ],
        Some(finite(ln_zr, "reactant partition function")?),
    ))
}

/// Pinned beads sampled from the orbit between its two plane crossings.
fn seed(
    system: &RpiPcSystem<'_>,
    orbit_at: &mut dyn FnMut(f64) -> Result<Vec<f64>, SiError>,
    beads: usize,
) -> Result<(Frame, Pin, Ring, Vec<f64>), SiError> {
    let frame = Frame::new(system.masses, system.surface.point)?;
    let f = frame.f;
    let pin = Pin::new(&frame, &system.surface)?;
    let total = system.beta * system.hbar;
    // Sampled on the bead grid: a crossing pair closer than one bead
    // spacing cannot be resolved by the beads either.
    let (t1, t2) = crossings(orbit_at, &frame, &pin, total, beads)?;
    let tau_a = t2 - t1;
    let na = ((beads as f64) * tau_a / total).round() as usize;
    if na < 2 || beads < na + 2 {
        return Err(refuse(RpiPcRefusal::SegmentTooShort {
            beads_a: na,
            beads_b: beads.saturating_sub(na),
        }));
    }
    let nb = beads - na;
    let ring = Ring {
        n: beads,
        na,
        f,
        tau: tau_a,
        total,
        pin: Some(pin.clone()),
    };
    let mut q = vec![0.0; beads * f];
    for i in 0..beads {
        let tau = if i <= na {
            t1 + tau_a * i as f64 / na as f64
        } else {
            t2 + (total - tau_a) * (i - na) as f64 / nb as f64
        };
        let x = orbit_at(tau.rem_euclid(total))?;
        q[i * f..(i + 1) * f].copy_from_slice(&frame.weighted(&x));
    }
    for i in [0, na] {
        let bead = &mut q[i * f..(i + 1) * f];
        let off = dot(&pin.normal, bead) - pin.level;
        for (x, n) in bead.iter_mut().zip(&pin.normal) {
            *x -= off * n;
        }
    }

    Ok((frame, pin, ring, q))
}

/// RPI+PC on `beads` beads sampled from `orbit_at`, a Cartesian path of
/// imaginary time on `[0, βħ)`.
pub fn rpipc_on_beads<P: Pes>(
    pes: &mut P,
    system: &RpiPcSystem<'_>,
    orbit_at: &mut dyn FnMut(f64) -> Result<Vec<f64>, SiError>,
    beads: usize,
) -> Result<RpiPcTerms, SiError> {
    if !(system.beta.is_finite()
        && system.beta > 0.0
        && system.hbar.is_finite()
        && system.hbar > 0.0)
    {
        return Err(SiError::value("RPI+PC needs positive beta and hbar"));
    }
    let (frame, pin, mut ring, mut q) = seed(system, orbit_at, beads)?;
    let (f, na, nb) = (frame.f, ring.na, ring.nb());
    let mut calls = 0u64;
    pes.set_phase(Phase::Orbit);
    stationary(pes, &frame, &mut calls, &mut ring, &mut q)?;
    // Fluctuations, jets and the stationarity they rely on come from the
    // true surface, whatever the Newton solve was answered with.
    pes.set_phase(Phase::Hill);
    let solved = stationary_at(pes, &frame, &mut calls, &ring, &q)?;
    let (current, residual, allowance) = (solved.field, solved.residual, solved.allowance);
    let parts = time_parts(&ring, &q, &current)?;
    let first = time_first(&ring, &current, &parts)?;

    let (nf, n) = (ring.full(), ring.n);
    let gf = &first.gf;
    let x1 = &first.x1;
    let (al, ga) = spring_derivatives(&ring);
    let (naf, nbf) = (na as f64, nb as f64);
    let (da, db) = (ring.da(), ring.db());
    let wd: Vec<f64> = (0..n)
        .map(|i| ring.ca(i) / naf - ring.cb(i) / nbf)
        .collect();
    let la_q = laplacian(&ring, &q, true);
    let lb_q = laplacian(&ring, &q, false);
    let (ka, kb) = (0.5 * dot(&q, &la_q), 0.5 * dot(&q, &lb_q));
    let action: f64 = al[0] * ka
        + ga[0] * kb
        + (0..n)
            .map(|i| ring.weight(i) * current.energy[i])
            .sum::<f64>();

    let t = tensors(pes, &frame, &mut calls, &ring, &q, &current)?;
    let mut cube1 = vec![0.0; nf];
    let mut quart1 = vec![0.0; nf];
    for i in 0..n {
        let j = jet(
            pes,
            &frame,
            &mut calls,
            &q[i * f..(i + 1) * f],
            &x1[i * f..(i + 1) * f],
        )?;
        cube1[i * f..(i + 1) * f].copy_from_slice(&j.cubic);
        quart1[i * f..(i + 1) * f].copy_from_slice(&j.quartic);
    }
    let la_x1 = laplacian(&ring, x1, true);
    let lb_x1 = laplacian(&ring, x1, false);
    let mut stau_xx = vec![0.0; nf];
    for i in 0..n {
        for a in 0..f {
            let hv: f64 = (0..f)
                .map(|b| current.hess[i * f * f + a * f + b] * x1[i * f + b])
                .sum();
            let k = i * f + a;
            stau_xx[k] = al[1] * la_x1[k] + ga[1] * lb_x1[k] + wd[i] * hv;
        }
    }
    let stt_x: Vec<f64> = (0..nf).map(|k| al[2] * la_q[k] + ga[2] * lb_q[k]).collect();
    let sttt_x: Vec<f64> = (0..nf).map(|k| al[3] * la_q[k] + ga[3] * lb_q[k]).collect();
    let r2: Vec<f64> = (0..nf)
        .map(|k| stt_x[k] + 2.0 * stau_xx[k] + ring.weight(k / f) * cube1[k])
        .collect();
    let x2: Vec<f64> = matvec(gf, &r2).iter().map(|v| -v).collect();
    let cubic_orbit: f64 = (0..n)
        .map(|i| ring.weight(i) * dot(&x1[i * f..(i + 1) * f], &cube1[i * f..(i + 1) * f]))
        .sum();
    let cubic_orbit_time: f64 = (0..n)
        .map(|i| wd[i] * dot(&x1[i * f..(i + 1) * f], &cube1[i * f..(i + 1) * f]))
        .sum();
    let quartic_orbit: f64 = (0..n)
        .map(|i| ring.weight(i) * dot(&x1[i * f..(i + 1) * f], &quart1[i * f..(i + 1) * f]))
        .sum();
    let s2 = first.second;
    let s3 = action_third(
        [al[3], ga[3]],
        [ka, kb],
        [dot(&stt_x, x1), dot(x1, &stau_xx)],
        cubic_orbit,
    );
    let s4 = action_fourth(
        [al[4], ga[4]],
        [ka, kb],
        dot(&sttt_x, x1),
        [
            al[2],
            laplacian_form(&ring, x1, x1, true),
            ga[2],
            laplacian_form(&ring, x1, x1, false),
        ],
        [cubic_orbit_time, quartic_orbit, dot(&r2, &x2)],
    );
    // Past a fold of the pinned path the negative curvature of the
    // (beads, τ) Hessian moves from `τ` into the bead block; its Schur
    // complement is `S2`, so exactly one of the two may be negative.
    let negative_modes = first.negative + usize::from(s2 < 0.0);
    if negative_modes != 1 || s2.abs() <= first.second_bar {
        return Err(refuse(RpiPcRefusal::TimeCurvature {
            second: s2,
            bound: first.second_bar,
            negative_modes,
        }));
    }

    let mut jdot = Vec::with_capacity(5 * n);
    let mut jddot = Vec::with_capacity(5 * n);
    spring_blocks(&ring, al[1], ga[1], &mut jdot);
    spring_blocks(&ring, al[2], ga[2], &mut jddot);
    for i in 0..n {
        let bead = &q[i * f..(i + 1) * f];
        let v1 = &x1[i * f..(i + 1) * f];
        let v2 = &x2[i * f..(i + 1) * f];
        let w = ring.weight(i);
        let t1m = contract_t(&t, i, f, v1);
        let t2m = contract_t(&t, i, f, v2);
        let quad = quartic_matrix(
            pes,
            &frame,
            &mut calls,
            bead,
            v1,
            &current.quart_axes[i * f * f..(i + 1) * f * f],
        )?;
        let hess = &current.hess[i * f * f..(i + 1) * f * f];
        jdot.push(Block {
            i,
            j: i,
            m: (0..f * f).map(|k| wd[i] * hess[k] + w * t1m[k]).collect(),
        });
        jddot.push(Block {
            i,
            j: i,
            m: (0..f * f)
                .map(|k| 2.0 * wd[i] * t1m[k] + w * quad[k] + w * t2m[k])
                .collect(),
        });
    }
    let fd = f as f64;
    let (ia, ib) = (da.recip(), db.recip());
    let (l1, l2) = fluctuation_scalars(
        fd,
        ia,
        ib,
        [naf, nbf],
        [
            trace_gx(gf, nf, f, &jdot),
            trace_gx(gf, nf, f, &jddot),
            trace_gxgx(gf, nf, f, &jdot),
        ],
    );

    let normal = &pin.normal;
    let gap = |v: &[f64], from: usize, to: usize| -> f64 {
        dot(normal, &v[to * f..(to + 1) * f]) - dot(normal, &v[from * f..(from + 1) * f])
    };
    let last = n - 1;
    let (d1a, d1b) = (gap(&q, 0, 1), gap(&q, last, 0));
    let (d2a, d2b) = (gap(&q, na - 1, na), gap(&q, na, na + 1));
    let p1 = d1a * ia + d1b * ib;
    let p2 = d2a * ia + d2b * ib;
    let p1_1 = d1a * al[1] + d1b * ga[1] + gap(x1, 0, 1) * ia + gap(x1, last, 0) * ib;
    let p2_1 = d2a * al[1] + d2b * ga[1] + gap(x1, na - 1, na) * ia + gap(x1, na, na + 1) * ib;
    let p1_2 = d1a * al[2]
        + d1b * ga[2]
        + 2.0 * (gap(x1, 0, 1) * al[1] + gap(x1, last, 0) * ga[1])
        + gap(&x2, 0, 1) * ia
        + gap(&x2, last, 0) * ib;
    let p2_2 = d2a * al[2]
        + d2b * ga[2]
        + 2.0 * (gap(x1, na - 1, na) * al[1] + gap(x1, na, na + 1) * ga[1])
        + gap(&x2, na - 1, na) * ia
        + gap(&x2, na, na + 1) * ib;
    let (phi, phi_1, phi_2) = flux_taylor(p1, p2, p1_1, p2_1, p1_2, p2_2);
    let phi = finite(phi, "flux factor")?;
    if phi >= 0.0 {
        return Err(refuse(RpiPcRefusal::FluxSign { phi }));
    }
    let (grad_p1, grad_p2) = endpoint_flux_gradients(f, na, n, ia, ib, normal);
    let grad_phi = flux_gradient(p1, p2, &grad_p1, &grad_p2);

    let spatial = spatial_ab(pes, &frame, &mut calls, &ring, &q, gf, &t)?;
    let spatial_c = flux_diagram(gf, &spatial.y, &grad_phi, &grad_p1, &grad_p2, phi)?;
    let gamma_x = assemble_spatial(spatial.quartic, spatial.tadpole, spatial.sunset, spatial_c);

    let (a1, a2) = laplace_prefactor(l1, l2, phi, phi_1, phi_2);
    let gamma_t = temporal_coefficients(s2, s3, s4, a1, a2)?;

    let (gamma_r, ln_reactant) = reactant_terms(pes, &frame, &mut calls, system, beads)?;

    let hbar = system.hbar;
    let (_, m) = ring.offsets();
    let ln_flux = ln_leading_flux(
        hbar,
        [nf, na, nb, f, m],
        [da, db],
        first.logdet,
        phi,
        s2,
        action,
    )?;
    let gamma = first_order_gamma(&gamma_x, &gamma_t, &gamma_r);
    Ok(RpiPcTerms {
        beads,
        beads_a: na,
        tau: ring.tau,
        action,
        ln_flux: finite(ln_flux, "leading flux")?,
        ln_reactant,
        spatial: gamma_x,
        temporal: gamma_t,
        reactant: gamma_r,
        gamma: finite(gamma, "first-order coefficient")?,
        time_derivatives: [s2, s3, s4],
        time_curvature_bound: first.second_bar,
        negative_modes: first.negative,
        jets: calls,
        residual,
        allowance,
    })
}

/// Extrapolation of a bead ladder in `h = 1/N²` from its last three rungs.
#[derive(Clone, Copy, Debug)]
pub struct LadderEstimate {
    /// Quadratic fit `L + a h + b h²` through the last three rungs, at `h = 0`.
    pub value: f64,
    /// Linear fit `L + a h` through the top two rungs, at `h = 0`.
    pub two_term: f64,
    /// The quadratic fit through the three rungs below the top one.
    pub previous: Option<f64>,
    /// The sum of `|value − two_term|` and `|value − previous|`. Each term
    /// bounds `value`'s distance from a different proxy for the true limit
    /// (a lower-order fit, and the same fit one rung back); by the triangle
    /// inequality the distance from `value` to the limit is at most the sum
    /// of its distances to those proxies plus their own (unknown) distances
    /// to the limit, so summing rather than taking the larger of the two is
    /// the conservative combination. An estimate of the extrapolation
    /// error, not an enclosure.
    pub bar: f64,
    /// Observed over `1/N²`-predicted ratio of successive differences.
    pub ratio: f64,
    /// `ratio` lies in `[1/2, 2]`: on doubling rungs an observed order of
    /// convergence between 1 and 3. A heuristic gate; near an order of 1 the
    /// quadratic extrapolant and its bar are optimistic.
    pub contracted: bool,
}

/// [`LadderEstimate`] of `values` on strictly increasing `beads`, using the
/// actual bead ratios rather than assuming doublings.
pub fn bead_extrapolate(beads: &[usize], values: &[f64]) -> Result<LadderEstimate, SiError> {
    if beads.len() != values.len() || beads.len() < 3 {
        return Err(SiError::value(
            "a bead ladder needs at least three rungs, one value per rung",
        ));
    }
    if beads.windows(2).any(|w| w[0] == 0 || w[1] <= w[0]) {
        return Err(SiError::value(
            "bead ladder rungs must be positive and strictly increasing",
        ));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(refuse(RpiPcRefusal::NonFinite {
            stage: std::borrow::Cow::Borrowed("bead ladder"),
        }));
    }
    let h: Vec<f64> = beads.iter().map(|&n| (n as f64).powi(-2)).collect();
    let quadratic = |k: usize| -> f64 {
        (k..k + 3)
            .map(|i| {
                values[i]
                    * (k..k + 3)
                        .filter(|&j| j != i)
                        .map(|j| h[j] / (h[j] - h[i]))
                        .product::<f64>()
            })
            .sum()
    };
    let k = beads.len() - 3;
    let (h, f) = (&h[k..], &values[k..]);
    let two_term = finite(
        f[2] + (f[2] - f[1]) * h[2] / (h[1] - h[2]),
        "bead extrapolant",
    )?;
    let value = finite(quadratic(k), "bead extrapolant")?;
    let previous = match k {
        0 => None,
        _ => Some(finite(quadratic(k - 1), "bead extrapolant")?),
    };
    let bar = previous.map_or((value - two_term).abs(), |p| {
        (value - two_term).abs() + (value - p).abs()
    });
    let df_hi = f[2] - f[1];
    let df_lo = f[1] - f[0];
    // A constant ladder has vanishing successive differences, so the observed
    // ratio is 0/0. It matches every power of h: the diagnostic ratio is 1
    // and the finite extrapolant stands. One vanished difference overflows
    // that diagnostic; value and two_term are already finite, so the
    // estimate is kept. Any other NaN ratio is refused.
    let ratio = if df_hi == 0.0 && df_lo == 0.0 {
        1.0
    } else {
        (df_hi / df_lo) / ((h[2] - h[1]) / (h[1] - h[0]))
    };
    if ratio.is_nan() {
        return Err(refuse(RpiPcRefusal::NonFinite {
            stage: std::borrow::Cow::Borrowed("bead ladder ratio"),
        }));
    }
    Ok(LadderEstimate {
        value,
        two_term,
        previous,
        bar,
        ratio,
        contracted: (0.5..=2.0).contains(&ratio),
    })
}

/// `⌈βħ ω_max⌉`, one bead per radian of the fastest harmonic frequency at
/// the saddle and, when bound, at the reactant minimum.
///
/// The saddle frequencies are those of [`Phase::Saddle`]. The reactant
/// frequencies are those of the converged minimum in [`Phase::Hill`], the
/// same minimum and phase as the reactant fluctuation terms.
pub fn resolving_beads<P: Pes>(
    pes: &mut P,
    system: &RpiPcSystem<'_>,
    x_ts: &[f64],
) -> Result<usize, SiError> {
    let frame = Frame::new(system.masses, x_ts)?;
    let (_, mut values, _) = saddle_modes(pes, &frame, x_ts, system.hbar)?;
    if let Reactant::Bound { minimum } = system.reactant {
        let frame = Frame::new(system.masses, system.surface.point)?;
        let mut calls = 0u64;
        let (_, local) = reactant_minimum(pes, &frame, &mut calls, minimum)?;
        values.extend(linalg::eigh(&local.hess, frame.f)?.0);
    }
    let fastest = values
        .iter()
        .fold(0.0_f64, |acc, v| acc.max(v.abs()))
        .sqrt();
    let count = (system.beta * system.hbar * fastest).ceil();
    if !(count.is_finite() && count >= 1.0 && count < usize::MAX as f64) {
        return Err(refuse(RpiPcRefusal::NonFinite {
            stage: std::borrow::Cow::Borrowed("resolving beads"),
        }));
    }
    Ok(count as usize)
}

/// An accepted bead ladder: every rung, and the extrapolants of
/// `ln(k0 Zr,0)` and `ħΓ1`.
#[derive(Clone, Debug)]
pub struct RpiPcLadder {
    pub rungs: Vec<RpiPcTerms>,
    pub lead: LadderEstimate,
    pub gamma: LadderEstimate,
}

/// Internal ceiling on the bead Hessian size (`beads * masses.len()`),
/// applied to `rpipc_ladder` on top of whatever `max_dense` the caller
/// passes. A ladder whose extrapolation never contracts, or whose bar
/// never reaches `target`, would otherwise double `beads` without limit:
/// `max_dense` cannot be relied on alone to stop that, because a caller
/// (deliberately, in some of this module's own tests of the convergence
/// refusals) may pass `usize::MAX`. This ceiling turns that case into the
/// same typed [`RpiPcRefusal::LadderBudget`] or [`RpiPcRefusal::LadderBar`]
/// / [`RpiPcRefusal::LadderUnconverged`] refusal `max_dense` already
/// produces, instead of looping — in release builds, each doubling's cost
/// is dominated by one dense symmetric eigendecomposition, so an unbounded
/// ladder is a hang, not just a slow one. `1 << 13` is comfortably above
/// the largest rung any ladder in this crate's own tests ever reaches to
/// converge (at most 2176, the bound proton ladder's fifth rung).
const LADDER_DENSE_SAFETY_CEILING: usize = 1 << 13;

/// RPI+PC on `start, 2 start, 4 start, …` beads until at least four rungs
/// stand, the last three pass the [`LadderEstimate::contracted`] gate (an
/// observed order between 1 and 3) and both extrapolation bars, which then
/// include the shift of the quadratic fit by one rung, are at most `target`.
///
/// Before the first rung, a grid too coarse to place both crossings with
/// two segments each, or on which the pinned beads cannot be made
/// stationary, is doubled without becoming a rung; after it, any refusal
/// ends the ladder. Refused once the next rung would make the bead Hessian
/// larger than `max_dense`, or [`LADDER_DENSE_SAFETY_CEILING`], whichever
/// is smaller. `observe` sees every rung.
pub fn rpipc_ladder<P: Pes>(
    pes: &mut P,
    system: &RpiPcSystem<'_>,
    orbit_at: &mut dyn FnMut(f64) -> Result<Vec<f64>, SiError>,
    start: usize,
    target: f64,
    max_dense: usize,
    observe: &mut dyn FnMut(&RpiPcTerms),
) -> Result<RpiPcLadder, SiError> {
    if !(target.is_finite() && target > 0.0) {
        return Err(SiError::value("ladder target must be positive"));
    }
    if start == 0 {
        return Err(SiError::value("ladder must start from at least one bead"));
    }
    let f = system.masses.len();
    let max_dense = max_dense.min(LADDER_DENSE_SAFETY_CEILING);
    let mut rungs: Vec<RpiPcTerms> = Vec::new();
    let mut beads = start;
    let mut last = None;
    loop {
        let fits = beads.checked_mul(f).is_some_and(|dense| dense <= max_dense);
        if !fits {
            return Err(match last {
                Some((lead, gamma)) => ladder_refusal(beads / 2, &lead, &gamma, target),
                None => refuse(RpiPcRefusal::LadderBudget {
                    beads,
                    max_dense,
                    rungs: rungs.len(),
                }),
            });
        }
        match rpipc_on_beads(pes, system, orbit_at, beads) {
            Ok(terms) => {
                observe(&terms);
                rungs.push(terms);
            }
            Err(SiError::RpiPc(
                RpiPcRefusal::SegmentTooShort { .. }
                | RpiPcRefusal::SurfaceCrossings { .. }
                | RpiPcRefusal::NonstationaryBeads { .. },
            )) if rungs.is_empty() => {}
            Err(error) => return Err(error),
        }
        if rungs.len() >= 4 {
            let counts: Vec<usize> = rungs.iter().map(|r| r.beads).collect();
            let lead = bead_extrapolate(
                &counts,
                &rungs.iter().map(|r| r.ln_flux).collect::<Vec<_>>(),
            )?;
            let gamma = bead_extrapolate(
                &counts,
                &rungs
                    .iter()
                    .map(|r| system.hbar * r.gamma)
                    .collect::<Vec<_>>(),
            )?;
            if lead.contracted && gamma.contracted && lead.bar <= target && gamma.bar <= target {
                return Ok(RpiPcLadder { rungs, lead, gamma });
            }
            last = Some((lead, gamma));
        }
        beads = beads
            .checked_mul(2)
            .ok_or_else(|| SiError::value("bead count overflowed"))?;
    }
}

fn ladder_refusal(
    beads: usize,
    lead: &LadderEstimate,
    gamma: &LadderEstimate,
    target: f64,
) -> SiError {
    if lead.contracted && gamma.contracted {
        refuse(RpiPcRefusal::LadderBar {
            beads,
            lead_bar: lead.bar,
            gamma_bar: gamma.bar,
            target,
        })
    } else {
        refuse(RpiPcRefusal::LadderUnconverged {
            beads,
            lead_ratio: lead.ratio,
            gamma_ratio: gamma.ratio,
        })
    }
}

/// Energy, mass-weighted Hessian eigenvalues and eigenvectors at a
/// stationary first-order saddle, evaluated in [`Phase::Saddle`].
///
/// `‖∇V‖` in mass-weighted coordinates must be at most
/// `γ_{8f} Σ_ab |H_ab| ℓ_b` with `ℓ_b = √(ħ/ω_b)` the zero-point length of
/// the unstable mode: the gradient `H δ` of a displacement of `γ_{8f}`
/// zero-point lengths. The allowance uses only the surface's own Hessian at
/// `x‡`, so a rigid translation or a change of units leaves it fixed; a
/// saddle known only more coarsely, for instance through the rounding of
/// large coordinates, is refused. Anything non-finite is refused.
fn saddle_modes<P: Pes>(
    pes: &mut P,
    frame: &Frame,
    x_ts: &[f64],
    hbar: f64,
) -> Result<(f64, Vec<f64>, Vec<f64>), SiError> {
    let f = frame.f;
    if x_ts.len() != f {
        return Err(SiError::value("saddle length"));
    }
    if !(hbar.is_finite() && hbar > 0.0) {
        return Err(SiError::value("saddle stationarity needs a positive hbar"));
    }
    let mut calls = 0u64;
    pes.set_phase(Phase::Saddle);
    let local = field(pes, frame, &mut calls, &frame.weighted(x_ts), 1)?;
    let residual = finite(dot(&local.grad, &local.grad).sqrt(), "saddle gradient")?;
    if local.hess.iter().any(|h| !h.is_finite()) {
        return Err(refuse(RpiPcRefusal::NonFinite {
            stage: std::borrow::Cow::Borrowed("saddle Hessian"),
        }));
    }
    let (values, vectors) = linalg::eigh(&local.hess, f)?;
    let negative = values.iter().filter(|v| **v < 0.0).count();
    if negative != 1 {
        return Err(SiError::index(1, negative));
    }
    let unstable = values.iter().fold(0.0_f64, |acc, v| acc.min(*v));
    let length = finite(
        (hbar / (-unstable).sqrt()).sqrt(),
        "saddle zero-point length",
    )?;
    let scale: f64 = local.hess.iter().map(|h| h.abs()).sum();
    let allowance = finite(rounding_gamma(8 * f) * scale * length, "saddle allowance")?;
    if residual > allowance {
        return Err(refuse(RpiPcRefusal::NonstationarySaddle {
            residual,
            allowance,
        }));
    }
    Ok((local.energy[0], values, vectors))
}

/// The unstable mass-weighted mode at a first-order saddle, the normal of
/// the dividing plane through it. `hbar` sets the zero-point length of the
/// stationarity test.
pub fn saddle_normal<P: Pes>(
    pes: &mut P,
    masses: &[f64],
    x_ts: &[f64],
    hbar: f64,
) -> Result<Vec<f64>, SiError> {
    let frame = Frame::new(masses, x_ts)?;
    let (_, _, vectors) = saddle_modes(pes, &frame, x_ts, hbar)?;
    let f = frame.f;
    Ok((0..f).map(|a| vectors[a * f]).collect())
}

/// `2π/(ħ ω_b)`, the crossover `β` below which the saddle is the only
/// periodic orbit, from the unstable curvature `−ω_b²` at a stationary saddle.
pub fn crossover_beta<P: Pes>(
    pes: &mut P,
    masses: &[f64],
    x_ts: &[f64],
    hbar: f64,
) -> Result<f64, SiError> {
    let frame = Frame::new(masses, x_ts)?;
    let (_, values, _) = saddle_modes(pes, &frame, x_ts, hbar)?;
    let unstable = values.iter().fold(0.0_f64, |acc, v| acc.min(*v));
    finite(2.0 * PI / (hbar * (-unstable).sqrt()), "crossover beta")
}

/// `ln(Z‡ e^{−βV‡} / (2πβħ))`, the transition-state flux of `κ = k/k_TST`.
///
/// `Z‡` is the quantum harmonic partition function of the stable saddle
/// modes, from axis jets of the mass-weighted Hessian at `x_ts`.
pub fn ln_tst_flux<P: Pes>(
    pes: &mut P,
    masses: &[f64],
    x_ts: &[f64],
    beta: f64,
    hbar: f64,
) -> Result<f64, SiError> {
    let frame = Frame::new(masses, x_ts)?;
    let (energy, values, _) = saddle_modes(pes, &frame, x_ts, hbar)?;
    let mut ln_z = 0.0;
    for value in values.iter().filter(|v| **v > 0.0) {
        let half = 0.5 * beta * hbar * value.sqrt();
        ln_z -=
            half + rgsafemath_core::ln1p_certified(-rgsafemath_core::exp_certified(-2.0 * half));
    }
    let ln_flux = ln_z - beta * energy - rgsafemath_core::ln_certified(2.0 * PI * beta * hbar);
    finite(ln_flux, "transition-state flux")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cold::{
        cold_ln_kappa, cold_ln_kappa_with_sector_options, ColdOptions, ColdSystem, QuarterSymmetry,
    };
    use crate::quantum_rate::{semiclassical_eckart_rate, AsymmetricEckart, Eckart};
    use crate::sector_det::SectorOptions;
    use crate::spectral::KB_DEFAULT;

    #[test]
    fn a_flat_bead_ladder_does_not_return_a_nan_ratio() {
        let flat = bead_extrapolate(&[2, 4, 8], &[1.0, 1.0, 1.0]).expect("constant ladder");
        assert!(flat.value.is_finite(), "{}", flat.value);
        assert!((flat.value - 1.0).abs() < 1.0e-12, "{}", flat.value);
        assert_eq!(flat.ratio, 1.0);
        assert!(flat.contracted);
        assert!(flat.bar.is_finite() && flat.bar < 1.0e-12, "{}", flat.bar);
        // Two equal rungs, then a step: the extrapolant stays finite while
        // the diagnostic ratio overflows. That must not abort the ladder.
        let step = bead_extrapolate(&[2, 4, 8], &[1.0, 1.0, 2.0]).expect("finite extrapolant");
        assert!(step.value.is_finite(), "{}", step.value);
        assert!(
            (step.value - 2.422222222222222).abs() < 1.0e-12,
            "{}",
            step.value
        );
        assert_eq!(step.ratio, f64::INFINITY);
        assert!(!step.contracted);
        assert!(matches!(
            bead_extrapolate(&[2, 4, 8], &[1.0, 1.0, f64::INFINITY]),
            Err(SiError::RpiPc(RpiPcRefusal::NonFinite {
                stage: std::borrow::Cow::Borrowed("bead ladder")
            }))
        ));
        assert!(matches!(
            bead_extrapolate(&[2, 4, 8], &[1.0, f64::NAN, 1.0]),
            Err(SiError::RpiPc(RpiPcRefusal::NonFinite {
                stage: std::borrow::Cow::Borrowed("bead ladder")
            }))
        ));
    }

    #[test]
    fn a_vanished_bead_difference_has_an_exact_extrapolant() {
        let lower = bead_extrapolate(&[2, 4, 8], &[1.0, 1.0, 2.0]).expect("vanished lower");
        assert_eq!(lower.value, 2.422222222222222);
        assert_eq!(lower.two_term, 2.3333333333333335);
        assert_eq!(lower.bar, 0.08888888888888857);
        assert!(lower.previous.is_none());
        assert_eq!(lower.ratio, f64::INFINITY);
        assert!(!lower.contracted);

        let lower_down =
            bead_extrapolate(&[2, 4, 8], &[2.0, 2.0, 1.0]).expect("vanished lower, descending");
        assert_eq!(lower_down.value, 0.5777777777777776);
        assert_eq!(lower_down.two_term, 0.6666666666666667);
        assert_eq!(lower_down.bar, 0.08888888888888913);
        assert_eq!(lower_down.ratio, f64::NEG_INFINITY);
        assert!(!lower_down.contracted);

        let upper = bead_extrapolate(&[2, 4, 8], &[1.0, 2.0, 2.0]).expect("vanished upper");
        assert_eq!(upper.value, 1.9777777777777774);
        assert_eq!(upper.two_term, 2.0);
        assert_eq!(upper.bar, 0.022222222222222587);
        assert_eq!(upper.ratio.to_bits(), 0.0_f64.to_bits());
        assert!(!upper.contracted);

        let upper_down =
            bead_extrapolate(&[2, 4, 8], &[2.0, 1.0, 1.0]).expect("vanished upper, descending");
        assert_eq!(upper_down.value, 1.0222222222222221);
        assert_eq!(upper_down.two_term, 1.0);
        assert_eq!(upper_down.bar, 0.022222222222222143);
        assert_eq!(upper_down.ratio.to_bits(), (-0.0_f64).to_bits());
        assert!(!upper_down.contracted);

        let summed = bead_extrapolate(&[2, 4, 8, 16], &[0.0, 1.0, 2.0, 2.0]).expect("summed bar");
        let previous = summed.previous.expect("one rung back");
        assert_eq!(summed.value, 1.9777777777777774);
        assert_eq!(summed.two_term, 2.0);
        assert_eq!(previous, 2.3999999999999995);
        assert_eq!(
            summed.bar,
            (summed.value - summed.two_term).abs() + (summed.value - previous).abs()
        );
        assert_eq!(summed.bar, 0.44444444444444464);
        assert_eq!(summed.ratio.to_bits(), 0.0_f64.to_bits());
    }

    /// Cold rate of the DLR asymmetric Eckart at `β = 4π`.
    ///
    /// The `ωh ≤ 1` ladder is seven panels. Its Neville diagonal reverses
    /// between levels 3 and 4 (gaps `6.94e-2`, `3.70e-3`, `1.36e-3`,
    /// `9.59e-5`), so the geometric tail at level 5 is about `5.6e-5` and
    /// sector-det returns [`crate::SectorRefusal::UnboundedGap`] against the
    /// `5e-5` budget. One doubling, fourteen panels, is a new table: the
    /// level-5 gap is `8.1e-8` and the tail is about `2e-9`. The same gap
    /// test certifies it. The refused table is not kept.
    fn asymmetric_eckart_cold<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
    ) -> Result<crate::cold::ColdRate, SiError> {
        cold_ln_kappa_with_sector_options(
            pes,
            system,
            beta,
            ColdOptions::default(),
            SectorOptions {
                unbounded_grid_doublings: 1,
                ..SectorOptions::default()
            },
            QuarterSymmetry::HalfPeriod,
        )
    }

    /// The symmetric Eckart ladder to `target` from its resolving bead count.
    fn eckart_ladder(ratio: f64, target: f64) -> (RpiPcLadder, f64, f64) {
        let crossover = 300.0;
        let mut pes = Eckart::from_opacity(12.0, crossover).unwrap();
        let temperature = ratio * crossover;
        let beta = 1.0 / (KB_DEFAULT * temperature);
        let masses = [1.0];
        let origin = [0.0];
        let cold = ColdSystem {
            masses: &masses,
            x_ts: &origin,
            e_ts: pes.barrier,
            molecule: false,
            periodic: false,
        };
        let rate = cold_ln_kappa(&mut pes, &cold, beta).unwrap();
        let mut orbit = spectral_orbit(&rate, beta, 1).unwrap();
        let system = RpiPcSystem {
            masses: &masses,
            surface: DividingSurface {
                point: &origin,
                normal: &[1.0],
            },
            reactant: Reactant::Translational,
            beta,
            hbar: 1.0,
        };
        let start = resolving_beads(&mut pes, &system, &origin).unwrap();
        let ladder = rpipc_ladder(
            &mut pes,
            &system,
            &mut orbit,
            start,
            target,
            usize::MAX,
            &mut |_| {},
        )
        .unwrap();
        let offset = beta * pes.barrier + (2.0 * PI * beta).ln();
        let analytic = semiclassical_eckart_rate(&pes, temperature).unwrap();
        (ladder, offset, analytic)
    }

    /// `ħΓ1 = π²/48` and the analytic RPI rate, each inside its ladder bar.
    #[test]
    fn symmetric_eckart_matches_the_analytic_correction() {
        let analytic_gamma = PI * PI / 48.0;
        let target = 1.0e-7;
        for ratio in [0.3, 0.5, 0.8] {
            let (ladder, offset, analytic) = eckart_ladder(ratio, target);
            let (lead, gamma) = (ladder.lead, ladder.gamma);
            assert!(lead.bar <= target && gamma.bar <= target);
            assert!(
                (gamma.value - analytic_gamma).abs() <= gamma.bar,
                "{ratio}: {gamma:?}"
            );
            assert!(
                (lead.value + offset - analytic).abs() <= lead.bar,
                "{ratio}: {} {analytic} {lead:?}",
                lead.value + offset
            );
            assert!(ladder.rungs.iter().all(|r| r.negative_modes == 0));
        }
    }

    /// `τ = ħ s` maps mass `m` at `ħ` onto mass `m/ħ²` at `ħ = 1` with the
    /// same `β`, so `ħΓ1`, `S/ħ` and the orbit period in units of `ħ` agree.
    #[test]
    fn non_unit_hbar_matches_the_rescaled_mass_system() {
        let crossover = 300.0;
        let hbar = 0.5;
        let beads = 256;
        // Twice the crossover β of the unit-mass surface at this ħ.
        let beta = 1.0 / (KB_DEFAULT * 0.5 * crossover * hbar);
        let terms = |mass: f64, hbar: f64| -> RpiPcTerms {
            let mut pes = Eckart::from_opacity(12.0, crossover).unwrap();
            let masses = [mass];
            let origin = [0.0];
            let cold = ColdSystem {
                masses: &masses,
                x_ts: &origin,
                e_ts: pes.barrier,
                molecule: false,
                periodic: false,
            };
            let rate = cold_ln_kappa(&mut pes, &cold, beta * hbar).unwrap();
            let mut orbit = spectral_orbit(&rate, beta * hbar, 1).unwrap();
            let system = RpiPcSystem {
                masses: &masses,
                surface: DividingSurface {
                    point: &origin,
                    normal: &[1.0],
                },
                reactant: Reactant::Translational,
                beta,
                hbar,
            };
            rpipc_on_beads(&mut pes, &system, &mut orbit, beads).unwrap()
        };
        let scaled = terms(1.0, hbar);
        let reference = terms(1.0 / (hbar * hbar), 1.0);
        assert_eq!(scaled.beads_a, reference.beads_a);
        let close = |a: f64, b: f64| (a - b).abs() <= 1.0e-9 * b.abs();
        assert!(
            close(hbar * scaled.gamma, reference.gamma),
            "{} {}",
            hbar * scaled.gamma,
            reference.gamma
        );
        assert!(close(scaled.action / hbar, reference.action));
        assert!(close(scaled.tau / hbar, reference.tau));
    }

    /// Answers the Newton phase with a wrong Hessian and wrong jets, and the
    /// fluctuation and saddle phases truthfully.
    struct PhaseProbe<P> {
        inner: P,
        phase: Option<Phase>,
        seen: Vec<Phase>,
    }

    impl<P> PhaseProbe<P> {
        fn current(&mut self) -> Phase {
            let phase = self.phase.expect("surface called before any phase was set");
            if self.seen.last() != Some(&phase) {
                self.seen.push(phase);
            }
            phase
        }
    }

    impl<P: Pes> Pes for PhaseProbe<P> {
        fn evaluate(
            &mut self,
            xs: &[f64],
            n_geom: usize,
            n_dof: usize,
            deriv: u8,
        ) -> crate::pes::PesDeriv {
            self.current();
            self.inner.evaluate(xs, n_geom, n_dof, deriv)
        }

        fn directional(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            let phase = self.current();
            let mut product = self.inner.directional(x, v)?;
            if phase == Phase::Orbit {
                product.value.iter_mut().for_each(|h| *h *= 1.25);
                product.cubic.iter_mut().for_each(|c| *c *= 3.0);
                product.quartic.iter_mut().for_each(|c| *c *= 3.0);
            }
            Ok(product)
        }

        fn set_phase(&mut self, phase: Phase) {
            self.phase = Some(phase);
        }

        fn spatial_dimension(&self) -> Option<usize> {
            self.inner.spatial_dimension()
        }

        fn periodic(&self) -> bool {
            self.inner.periodic()
        }

        fn rigid_symmetry(
            &self,
            x: &[f64],
            masses: &[f64],
        ) -> Result<crate::rigid::RigidSymmetry, crate::error::SiError> {
            self.inner.rigid_symmetry(x, masses)
        }
    }

    #[test]
    fn fluctuations_and_jets_come_from_the_hill_phase() {
        let crossover = 300.0;
        let beta = 1.0 / (KB_DEFAULT * 0.5 * crossover);
        let masses = [1.0];
        let origin = [0.0];
        let plain = Eckart::from_opacity(12.0, crossover).unwrap();
        let mut seed_pes = plain.clone();
        let cold = ColdSystem {
            masses: &masses,
            x_ts: &origin,
            e_ts: plain.barrier,
            molecule: false,
            periodic: false,
        };
        let rate = cold_ln_kappa(&mut seed_pes, &cold, beta).unwrap();
        let system = RpiPcSystem {
            masses: &masses,
            surface: DividingSurface {
                point: &origin,
                normal: &[1.0],
            },
            reactant: Reactant::Translational,
            beta,
            hbar: 1.0,
        };
        let mut orbit = spectral_orbit(&rate, beta, 1).unwrap();
        let reference = rpipc_on_beads(&mut plain.clone(), &system, &mut orbit, 256).unwrap();
        let mut probe = PhaseProbe {
            inner: plain,
            phase: None,
            seen: Vec::new(),
        };
        let mut orbit = spectral_orbit(&rate, beta, 1).unwrap();
        let probed = rpipc_on_beads(&mut probe, &system, &mut orbit, 256).unwrap();
        assert_eq!(probe.seen, [Phase::Orbit, Phase::Hill]);
        // The two Newton paths stop at different points inside the
        // stationarity allowance; a leaked Orbit Hessian would move ħΓ1 by
        // tens of percent.
        let close = |a: f64, b: f64| (a - b).abs() <= 1.0e-7 * b.abs();
        assert!(
            close(probed.gamma, reference.gamma),
            "{} {}",
            probed.gamma,
            reference.gamma
        );
        assert!(close(probed.ln_flux, reference.ln_flux));
        assert!(close(probed.tau, reference.tau));
    }

    /// A surface moved rigidly by `shift` and raised by `offset`.
    struct Shifted<P> {
        inner: P,
        shift: f64,
        offset: f64,
    }

    impl<P: Pes> Pes for Shifted<P> {
        fn evaluate(
            &mut self,
            xs: &[f64],
            n_geom: usize,
            n_dof: usize,
            deriv: u8,
        ) -> crate::pes::PesDeriv {
            let moved: Vec<f64> = xs.iter().map(|x| x - self.shift).collect();
            let mut out = self.inner.evaluate(&moved, n_geom, n_dof, deriv);
            out.energy.iter_mut().for_each(|e| *e += self.offset);
            out
        }

        fn directional(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            let moved: Vec<f64> = x.iter().map(|x| x - self.shift).collect();
            self.inner.directional(&moved, v)
        }

        fn spatial_dimension(&self) -> Option<usize> {
            self.inner.spatial_dimension()
        }

        fn periodic(&self) -> bool {
            self.inner.periodic()
        }

        fn rigid_symmetry(
            &self,
            x: &[f64],
            masses: &[f64],
        ) -> Result<crate::rigid::RigidSymmetry, crate::error::SiError> {
            self.inner.rigid_symmetry(x, masses)
        }
    }

    #[test]
    fn stationarity_allowances_ignore_origin_and_energy_shifts() {
        let pes = AsymmetricEckart {
            barrier: 13.5 / PI,
            asymptote: -18.0 / PI,
            width: 8.0 / (3.0 * PI).sqrt(),
            mass: 1.0,
        };
        let (x_ts, e_ts) = pes.top().unwrap();
        let beta = 4.0 * PI;
        let masses = [1.0];
        let rate = asymmetric_eckart_cold(
            &mut pes.clone(),
            &ColdSystem {
                masses: &masses,
                x_ts: &[x_ts],
                e_ts,
                molecule: false,
                periodic: false,
            },
            beta,
        )
        .unwrap();
        let run = |shift: f64, offset: f64| -> RpiPcTerms {
            let mut moved = Shifted {
                inner: pes.clone(),
                shift,
                offset,
            };
            let plane = [x_ts + shift];
            let system = RpiPcSystem {
                masses: &masses,
                surface: DividingSurface {
                    point: &plane,
                    normal: &[1.0],
                },
                reactant: Reactant::Translational,
                beta,
                hbar: 1.0,
            };
            let mut base = spectral_orbit(&rate, beta, 1).unwrap();
            let mut orbit = |tau: f64| -> Result<Vec<f64>, SiError> {
                Ok(base(tau)?.iter().map(|x| x + shift).collect())
            };
            rpipc_on_beads(&mut moved, &system, &mut orbit, 256).unwrap()
        };
        let (shift, offset) = (1024.0, 10.0);
        let reference = run(0.0, 0.0);
        let moved = run(shift, offset);
        let close = |a: f64, b: f64, rel: f64| (a - b).abs() <= rel * b.abs();
        assert!(
            close(moved.allowance, reference.allowance, 1.0e-6),
            "{} {}",
            moved.allowance,
            reference.allowance
        );
        assert!(
            close(moved.gamma, reference.gamma, 1.0e-7),
            "{} {}",
            moved.gamma,
            reference.gamma
        );
        assert!(close(
            moved.ln_flux + beta * offset,
            reference.ln_flux,
            1.0e-9
        ));
    }

    #[test]
    fn saddle_helpers_refuse_a_nonstationary_point() {
        let mut pes = AsymmetricEckart {
            barrier: 13.5 / PI,
            asymptote: -18.0 / PI,
            width: 8.0 / (3.0 * PI).sqrt(),
            mass: 1.0,
        };
        let (x_ts, _) = pes.top().unwrap();
        let masses = [1.0];
        assert!(saddle_normal(&mut pes, &masses, &[x_ts], 1.0).is_ok());
        assert!(ln_tst_flux(&mut pes, &masses, &[x_ts], 4.0 * PI, 1.0).is_ok());
        // Still one negative curvature, but off the top of the barrier.
        let off = [x_ts + 1.0e-3];
        assert!(matches!(
            saddle_normal(&mut pes, &masses, &off, 1.0),
            Err(SiError::RpiPc(RpiPcRefusal::NonstationarySaddle { .. }))
        ));
        assert!(matches!(
            ln_tst_flux(&mut pes, &masses, &off, 4.0 * PI, 1.0),
            Err(SiError::RpiPc(RpiPcRefusal::NonstationarySaddle { .. }))
        ));
    }

    #[test]
    fn bead_extrapolation_uses_the_actual_rung_ratios() {
        let (limit, a, b) = (2.5, 3.0, -40.0);
        let ladder = |beads: &[usize]| -> Vec<f64> {
            beads
                .iter()
                .map(|&n| limit + a * (n as f64).powi(-2) + b * (n as f64).powi(-4))
                .collect()
        };
        for beads in [[64, 128, 256], [64, 128, 192], [50, 70, 130]] {
            let fit = bead_extrapolate(&beads, &ladder(&beads)).unwrap();
            assert!((fit.value - limit).abs() < 1.0e-12, "{beads:?} {fit:?}");
            assert!(fit.contracted, "{beads:?} {fit:?}");
            assert!(fit.bar > 0.0);
        }
        let quadratic: Vec<f64> = [64, 128, 192]
            .iter()
            .map(|&n: &usize| limit + a * (n as f64).powi(-2))
            .collect();
        let fit = bead_extrapolate(&[64, 128, 192], &quadratic).unwrap();
        assert!((fit.two_term - limit).abs() < 1.0e-12, "{fit:?}");
        let zigzag = bead_extrapolate(&[64, 128, 256], &[1.0, 1.1, 1.0]).unwrap();
        assert!(!zigzag.contracted);
        assert!(bead_extrapolate(&[64, 128], &[1.0, 1.1]).is_err());
        assert!(bead_extrapolate(&[64, 128, 128], &[1.0, 1.1, 1.2]).is_err());
        assert!(bead_extrapolate(&[64, 32, 128], &[1.0, 1.1, 1.2]).is_err());
        assert!(matches!(
            bead_extrapolate(&[64, 128, 256], &[1.0, f64::NAN, 1.2]),
            Err(SiError::RpiPc(RpiPcRefusal::NonFinite { .. }))
        ));
    }

    #[test]
    fn exactly_sampled_crossings_are_the_sample_times() {
        let frame = Frame::new(&[1.0], &[0.0]).unwrap();
        let surface = DividingSurface {
            point: &[0.0],
            normal: &[1.0],
        };
        let pin = Pin::new(&frame, &surface).unwrap();
        // Zero exactly at τ = 1/4 and 3/4, both sample times of an 8-grid.
        let mut triangle = |tau: f64| Ok(vec![1.0 - 4.0 * (tau - 0.5).abs()]);
        let roots = crossings(&mut triangle, &frame, &pin, 1.0, 8).unwrap();
        assert_eq!(roots, (0.25, 0.75));
        let mut touching = |tau: f64| Ok(vec![(1.0 - 4.0 * (tau - 0.5).abs()).abs()]);
        assert!(matches!(
            crossings(&mut touching, &frame, &pin, 1.0, 8),
            Err(SiError::RpiPc(RpiPcRefusal::SurfaceCrossings { found: 0 }))
        ));
    }

    /// Neighbouring samples of size `1e-200` multiply to `±0`; the signs
    /// themselves still bracket the crossings.
    #[test]
    fn tiny_crossings_survive_underflowing_products() {
        let frame = Frame::new(&[1.0], &[0.0]).unwrap();
        let surface = DividingSurface {
            point: &[0.0],
            normal: &[1.0],
        };
        let pin = Pin::new(&frame, &surface).unwrap();
        let tiny = 1.0e-200;
        assert_eq!(tiny * -tiny, 0.0);
        let mut sampled = |tau: f64| Ok(vec![tiny * (1.0 - 4.0 * (tau - 0.5).abs())]);
        assert_eq!(
            crossings(&mut sampled, &frame, &pin, 1.0, 8).unwrap(),
            (0.25, 0.75)
        );
        let mut between = |tau: f64| Ok(vec![tiny * (0.9 - 4.0 * (tau - 0.5).abs())]);
        let (first, second) = crossings(&mut between, &frame, &pin, 1.0, 8).unwrap();
        assert!((first - 0.275).abs() < 1.0e-12, "{first}");
        assert!((second - 0.725).abs() < 1.0e-12, "{second}");
    }

    #[test]
    fn a_non_finite_bisection_midpoint_refuses() {
        let frame = Frame::new(&[1.0], &[0.0]).unwrap();
        let surface = DividingSurface {
            point: &[0.0],
            normal: &[1.0],
        };
        let pin = Pin::new(&frame, &surface).unwrap();
        // Every bead-grid sample is finite; only the first midpoint, halfway
        // between the samples at 0.25 and 0.375, is not.
        let mut poisoned = |tau: f64| {
            Ok(vec![if tau == 0.3125 {
                f64::NAN
            } else {
                0.9 - 4.0 * (tau - 0.5).abs()
            }])
        };
        match crossings(&mut poisoned, &frame, &pin, 1.0, 8) {
            Err(SiError::RpiPc(RpiPcRefusal::NonFinite { stage })) => {
                assert_eq!(stage, "surface crossing")
            }
            other => panic!("expected a non-finite refusal, got {other:?}"),
        }
    }

    /// `V = −(x − c)²/2` with unit mass: `ω_b = 1`, saddle at `c`.
    struct Parabola {
        center: f64,
    }

    impl Pes for Parabola {
        fn evaluate(
            &mut self,
            xs: &[f64],
            _n_geom: usize,
            _n_dof: usize,
            deriv: u8,
        ) -> crate::pes::PesDeriv {
            let d: Vec<f64> = xs.iter().map(|x| x - self.center).collect();
            crate::pes::PesDeriv {
                energy: d.iter().map(|d| -0.5 * d * d).collect(),
                gradient: (deriv >= 1).then(|| d.iter().map(|d| -d).collect()),
                hessian: (deriv >= 2).then(|| vec![-1.0; xs.len()]),
            }
        }

        fn directional(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            Ok(crate::pes::DirectionalProduct {
                value: v.iter().map(|v| -v).collect(),
                cubic: vec![0.0; x.len()],
                quartic: vec![0.0; x.len()],
                ops: 1,
                scale: v.iter().fold(0.0_f64, |m, v| m.max(v.abs())),
            })
        }
    }

    /// A point one length unit off the saddle is refused wherever the
    /// saddle sits, with the same allowance; the saddle itself is accepted.
    #[test]
    fn saddle_stationarity_ignores_the_coordinate_origin() {
        let masses = [1.0];
        let mut allowances = Vec::new();
        for center in [0.0, 1.0e15] {
            let mut pes = Parabola { center };
            assert!(saddle_normal(&mut pes, &masses, &[center], 1.0).is_ok());
            match saddle_normal(&mut pes, &masses, &[center + 1.0], 1.0) {
                Err(SiError::RpiPc(RpiPcRefusal::NonstationarySaddle {
                    residual,
                    allowance,
                })) => {
                    assert_eq!(residual, 1.0);
                    allowances.push(allowance);
                }
                other => panic!("{center}: {other:?}"),
            }
            assert!(matches!(
                crossover_beta(&mut pes, &masses, &[center + 1.0], 1.0),
                Err(SiError::RpiPc(RpiPcRefusal::NonstationarySaddle { .. }))
            ));
            assert!(saddle_normal(&mut pes, &masses, &[center], f64::NAN).is_err());
        }
        assert_eq!(allowances[0], allowances[1]);
        assert!(allowances[0] < 1.0e-12, "{}", allowances[0]);
    }

    /// Answers Hessians at a quarter of their value in [`Phase::Saddle`].
    struct SaddleSoftened<P> {
        inner: P,
        phase: Option<Phase>,
    }

    impl<P: Pes> Pes for SaddleSoftened<P> {
        fn evaluate(
            &mut self,
            xs: &[f64],
            n_geom: usize,
            n_dof: usize,
            deriv: u8,
        ) -> crate::pes::PesDeriv {
            let mut out = self.inner.evaluate(xs, n_geom, n_dof, deriv);
            if self.phase == Some(Phase::Saddle) {
                if let Some(h) = out.hessian.as_mut() {
                    h.iter_mut().for_each(|h| *h *= 0.25);
                }
            }
            out
        }

        fn directional(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            let mut product = self.inner.directional(x, v)?;
            if self.phase == Some(Phase::Saddle) {
                product.value.iter_mut().for_each(|h| *h *= 0.25);
            }
            Ok(product)
        }

        fn set_phase(&mut self, phase: Phase) {
            self.phase = Some(phase);
        }

        fn spatial_dimension(&self) -> Option<usize> {
            self.inner.spatial_dimension()
        }

        fn periodic(&self) -> bool {
            self.inner.periodic()
        }

        fn rigid_symmetry(
            &self,
            x: &[f64],
            masses: &[f64],
        ) -> Result<crate::rigid::RigidSymmetry, crate::error::SiError> {
            self.inner.rigid_symmetry(x, masses)
        }
    }

    /// The bound reactant's resolving frequency comes from its converged
    /// minimum in the Hill phase, not from whatever phase the saddle left.
    #[test]
    fn resolving_beads_reads_the_reactant_in_its_fluctuation_phase() {
        use crate::doublewell::{coupled_masses, CoupledWell};
        let masses = coupled_masses();
        let x_ts = [0.0, 0.0];
        let beta = 1.0 / (KB_DEFAULT * crate::spectral::pre_codata_kelvin(150.0));
        let normal = saddle_normal(&mut CoupledWell::new(1.0), &masses, &x_ts, 1.0).unwrap();
        let system = RpiPcSystem {
            masses: &masses,
            surface: DividingSurface {
                point: &x_ts,
                normal: &normal,
            },
            reactant: Reactant::Bound {
                minimum: &[-5.0, 5.0],
            },
            beta,
            hbar: 1.0,
        };
        let mut plain = CoupledWell::new(1.0);
        let saddle_frame = Frame::new(&masses, &x_ts).unwrap();
        let (_, saddle, _) = saddle_modes(&mut plain, &saddle_frame, &x_ts, 1.0).unwrap();
        let plane_frame = Frame::new(&masses, &x_ts).unwrap();
        let mut calls = 0u64;
        let (_, well) =
            reactant_minimum(&mut plain, &plane_frame, &mut calls, &[-5.0, 5.0]).unwrap();
        let fastest = |values: &[f64], scale: f64| {
            values
                .iter()
                .fold(0.0_f64, |m, v| m.max((scale * v).abs()))
                .sqrt()
        };
        let reactant = fastest(&linalg::eigh(&well.hess, 2).unwrap().0, 1.0);
        let softened_saddle = fastest(&saddle, 0.25);
        assert!(reactant > softened_saddle, "{reactant} {softened_saddle}");
        let expected = (beta * reactant).ceil() as usize;
        // `resolving_beads` itself takes the fastest frequency over the
        // combined saddle-and-reactant eigenvalue list (production code,
        // not a floor): see its `values.iter().fold(.., f64::max)` above.
        // `leaked` recomputes that same combination under the hypothesis
        // this test refutes — that the Saddle-phase 0.25x Hessian softening
        // never switched off for the reactant call, so BOTH halves of the
        // list would be softened: the saddle half is softened either way
        // (`softened_saddle`), and the reactant half would gain the same
        // factor, turning its frequency from `reactant` into
        // `sqrt(0.25) * reactant == 0.5 * reactant`. `.max` here mirrors
        // `resolving_beads`'s own combination, not a clamp on either term.
        let leaked = (beta * (0.5 * reactant).max(softened_saddle)).ceil() as usize;
        assert_ne!(expected, leaked);
        let mut probe = SaddleSoftened {
            inner: CoupledWell::new(1.0),
            phase: None,
        };
        assert_eq!(
            resolving_beads(&mut probe, &system, &x_ts).unwrap(),
            expected
        );
        assert_eq!(probe.phase, Some(Phase::Hill));
    }

    fn asymmetric_terms(shift: f64, beads: usize) -> (RpiPcTerms, f64) {
        let mut pes = AsymmetricEckart {
            barrier: 13.5 / PI,
            asymptote: -18.0 / PI,
            width: 8.0 / (3.0 * PI).sqrt(),
            mass: 1.0,
        };
        let (x_ts, e_ts) = pes.top().unwrap();
        let beta = 4.0 * PI;
        let masses = [1.0];
        let top = [x_ts];
        let cold = ColdSystem {
            masses: &masses,
            x_ts: &top,
            e_ts,
            molecule: false,
            periodic: false,
        };
        let rate = asymmetric_eckart_cold(&mut pes, &cold, beta).unwrap();
        let mut orbit = spectral_orbit(&rate, beta, 1).unwrap();
        let plane = [x_ts + shift];
        let system = RpiPcSystem {
            masses: &masses,
            surface: DividingSurface {
                point: &plane,
                normal: &[1.0],
            },
            reactant: Reactant::Translational,
            beta,
            hbar: 1.0,
        };
        let terms = rpipc_on_beads(&mut pes, &system, &mut orbit, beads).unwrap();
        let k0 = (terms.ln_flux + 0.5 * (2.0 * PI * beta).ln()).exp();
        (terms, k0)
    }

    /// On a plane far down the asymmetric barrier the resolving grid cannot
    /// make the pinned beads stationary; the ladder doubles past it and the
    /// first rung is the first grid that can.
    #[test]
    fn ladder_doubles_past_an_unresolved_first_grid() {
        let mut pes = AsymmetricEckart {
            barrier: 13.5 / PI,
            asymptote: -18.0 / PI,
            width: 8.0 / (3.0 * PI).sqrt(),
            mass: 1.0,
        };
        let (x_ts, e_ts) = pes.top().unwrap();
        let beta = 4.0 * PI;
        let masses = [1.0];
        let top = [x_ts];
        let cold = ColdSystem {
            masses: &masses,
            x_ts: &top,
            e_ts,
            molecule: false,
            periodic: false,
        };
        let rate = asymmetric_eckart_cold(&mut pes, &cold, beta).unwrap();
        let mut orbit = spectral_orbit(&rate, beta, 1).unwrap();
        let system = RpiPcSystem {
            masses: &masses,
            surface: DividingSurface {
                point: &[-4.0],
                normal: &[1.0],
            },
            reactant: Reactant::Translational,
            beta,
            hbar: 1.0,
        };
        let start = resolving_beads(&mut pes, &system, &top).unwrap();
        assert!(matches!(
            rpipc_on_beads(&mut pes, &system, &mut orbit, start),
            Err(SiError::RpiPc(RpiPcRefusal::NonstationaryBeads { .. }))
        ));
        let mut seen = Vec::new();
        let refused = rpipc_ladder(
            &mut pes,
            &system,
            &mut orbit,
            start,
            1.0e-7,
            8 * start,
            &mut |terms| seen.push(terms.beads),
        );
        assert_eq!(seen, [2 * start, 4 * start, 8 * start]);
        assert!(matches!(
            refused,
            Err(SiError::RpiPc(RpiPcRefusal::LadderBudget { rungs: 3, .. }))
        ));
    }

    /// DLR 2026 Table I: `k0 = 3.674e-8`, `k1 = 4.04e-8`, `ħΓ1 = 10%` for
    /// every dividing surface.
    #[test]
    fn asymmetric_eckart_is_dividing_surface_independent() {
        let mut gammas = Vec::new();
        for shift in [-0.1, 0.0, 0.3] {
            let (coarse, coarse_k0) = asymmetric_terms(shift, 256);
            let (fine, fine_k0) = asymmetric_terms(shift, 512);
            let gamma = fine.gamma + (fine.gamma - coarse.gamma) / 3.0;
            let k0 = fine_k0 + (fine_k0 - coarse_k0) / 3.0;
            assert!((k0 * 1.0e8 - 3.674).abs() < 5.0e-4, "{shift}: {k0}");
            assert!(
                (k0 * (1.0 + gamma) * 1.0e8 - 4.04).abs() < 5.0e-3,
                "{shift}: {gamma}"
            );
            gammas.push(gamma);
        }
        let spread = gammas
            .iter()
            .fold(0.0_f64, |m, g| m.max((g - gammas[0]).abs()));
        assert!(spread < 1.0e-3, "{gammas:?}");
    }

    /// Past the fold at `x‡ ≲ −1.2` the pinned path is a saddle of the bead
    /// action; DLR 2026 Table I still gives `ħΓ1 = 10%` at `x‡ = −2.5`.
    #[test]
    fn folded_dividing_surface_keeps_one_negative_mode() {
        let x_ts = 8.0 / (3.0 * PI).sqrt() * (-1.0_f64 / 3.0).atanh();
        let (coarse, _) = asymmetric_terms(-2.5 - x_ts, 512);
        let (fine, fine_k0) = asymmetric_terms(-2.5 - x_ts, 1024);
        let gamma = fine.gamma + (fine.gamma - coarse.gamma) / 3.0;
        assert_eq!(fine.negative_modes, 1);
        assert!(fine.time_derivatives[0] > 0.0);
        assert!((gamma - 0.10).abs() < 1.0e-3, "{gamma}");
        assert!((fine_k0 * 1.0e8 - 3.674).abs() < 5.0e-4, "{fine_k0}");
    }

    #[derive(Clone)]
    struct QuarticOscillator {
        omega: f64,
        lambda: f64,
    }

    impl Pes for QuarticOscillator {
        fn evaluate(
            &mut self,
            xs: &[f64],
            n_geom: usize,
            n_dof: usize,
            deriv: u8,
        ) -> crate::pes::PesDeriv {
            assert_eq!(xs.len(), n_geom * n_dof);
            let w2 = self.omega * self.omega;
            crate::pes::PesDeriv {
                energy: xs
                    .iter()
                    .map(|x| 0.5 * w2 * x * x + self.lambda * x.powi(4))
                    .collect(),
                gradient: (deriv >= 1).then(|| {
                    xs.iter()
                        .map(|x| w2 * x + 4.0 * self.lambda * x.powi(3))
                        .collect()
                }),
                hessian: None,
            }
        }

        fn directional(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            let w2 = self.omega * self.omega;
            Ok(crate::pes::DirectionalProduct {
                value: x
                    .iter()
                    .zip(v)
                    .map(|(x, v)| (w2 + 12.0 * self.lambda * x * x) * v)
                    .collect(),
                cubic: x
                    .iter()
                    .zip(v)
                    .map(|(x, v)| 24.0 * self.lambda * x * v * v)
                    .collect(),
                quartic: v.iter().map(|v| 24.0 * self.lambda * v.powi(3)).collect(),
                ops: 8,
                scale: w2,
            })
        }
    }

    /// First-order `ln Z` of `ω²x²/2 + λx⁴` is `−3βλσ⁴`, `σ² = coth(βω/2)/(2ω)`.
    #[test]
    fn bound_reactant_matches_first_order_quartic_partition_function() {
        let (omega, lambda, beta) = (1.0_f64, 1.0e-2_f64, 3.0_f64);
        let sigma2 = (0.5 * beta * omega).tanh().recip() / (2.0 * omega);
        let exact = -3.0 * beta * lambda * sigma2 * sigma2;
        let ln_z0 = -(2.0 * (0.5 * beta * omega).sinh()).ln();
        let mut pes = QuarticOscillator { omega, lambda };
        let masses = [1.0];
        let frame = Frame::new(&masses, &[0.0]).unwrap();
        let system = RpiPcSystem {
            masses: &masses,
            surface: DividingSurface {
                point: &[0.0],
                normal: &[1.0],
            },
            reactant: Reactant::Bound { minimum: &[0.0] },
            beta,
            hbar: 1.0,
        };
        let mut errors = Vec::new();
        for beads in [32, 64, 128] {
            let mut calls = 0;
            let (gamma, ln_z) =
                reactant_terms(&mut pes, &frame, &mut calls, &system, beads).unwrap();
            let total = gamma[0] + gamma[1];
            errors.push(((total - exact).abs(), (ln_z.unwrap() - ln_z0).abs()));
        }
        for pair in errors.windows(2) {
            let (coarse, fine) = (pair[0], pair[1]);
            assert!(
                fine.0 < 0.3 * coarse.0 && fine.1 < 0.3 * coarse.1,
                "{errors:?}"
            );
        }
        assert!(errors[2].0 < 1.0e-3 * exact.abs(), "{errors:?}");
    }

    /// Leading order on beads against the external proton referee at 150 K,
    /// inside the ladder bar.
    #[test]
    fn proton_leading_order_extrapolates_to_the_referee() {
        use crate::doublewell::{coupled_masses, CoupledWell};
        let masses = coupled_masses();
        let mut pes = CoupledWell::new(1.0);
        let x_ts = [0.0, 0.0];
        let e_ts = pes.evaluate(&x_ts, 1, 2, 0).energy[0];
        let beta = 1.0 / (KB_DEFAULT * crate::spectral::pre_codata_kelvin(150.0));
        let cold = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts,
            molecule: false,
            periodic: false,
        };
        let rate = cold_ln_kappa(&mut pes, &cold, beta).unwrap();
        let normal = saddle_normal(&mut pes, &masses, &x_ts, 1.0).unwrap();
        let tst = ln_tst_flux(&mut pes, &masses, &x_ts, beta, 1.0).unwrap();
        let system = RpiPcSystem {
            masses: &masses,
            surface: DividingSurface {
                point: &x_ts,
                normal: &normal,
            },
            reactant: Reactant::Bound {
                minimum: &[-5.0, 5.0],
            },
            beta,
            hbar: 1.0,
        };
        let start = resolving_beads(&mut pes, &system, &x_ts).unwrap();
        let mut orbit = spectral_orbit(&rate, beta, 2).unwrap();
        let target = 1.0e-5;
        let ladder = rpipc_ladder(
            &mut pes,
            &system,
            &mut orbit,
            start,
            target,
            usize::MAX,
            &mut |_| {},
        )
        .unwrap();
        let lead = ladder.lead;
        assert!(lead.bar <= target);
        assert!(
            (lead.value - tst - 1114.397094521986).abs() <= lead.bar,
            "{} {lead:?}",
            lead.value - tst
        );
    }

    /// Bead action at fixed `τ`, beads Newton-solved from `q`.
    fn fixed_time_action<P: Pes>(pes: &mut P, frame: &Frame, ring: &Ring, q: &mut [f64]) -> f64 {
        let (offsets, m) = ring.offsets();
        let mut calls = 0;
        for _ in 0..MAX_NEWTON {
            let current = field(pes, frame, &mut calls, q, ring.n).unwrap();
            let gradient = ring.to_reduced(&offsets, m, &action_gradient(ring, q, &current));
            let residual = dot(&gradient, &gradient).sqrt();
            if residual <= rounding_gamma(8 * ring.full()) * gradient_scale(ring, q, &current) {
                let la = laplacian(ring, q, true);
                let lb = laplacian(ring, q, false);
                return 0.5 * dot(q, &la) / ring.da()
                    + 0.5 * dot(q, &lb) / ring.db()
                    + (0..ring.n)
                        .map(|i| ring.weight(i) * current.energy[i])
                        .sum::<f64>();
            }
            let jac = reduce_dense(ring, &offsets, m, &hessian_blocks(ring, &current));
            let factor = linalg::factor_symmetric(&jac, m).unwrap();
            let step = ring.to_full(
                &offsets,
                &linalg::solve_symmetric(&factor, &gradient).unwrap(),
            );
            for (x, d) in q.iter_mut().zip(&step) {
                *x -= d;
            }
        }
        panic!("fixed-time beads did not converge");
    }

    /// Finite differences of `S(τ)` on stationary beads at `τ* + k h`.
    fn time_stencil<P: Pes>(
        pes: &mut P,
        system: &RpiPcSystem<'_>,
        orbit: &mut dyn FnMut(f64) -> Result<Vec<f64>, SiError>,
        beads: usize,
        fraction: f64,
    ) -> ([f64; 3], [f64; 3]) {
        let (frame, _, mut ring, mut q) = seed(system, orbit, beads).unwrap();
        let mut calls = 0;
        let solved = stationary(pes, &frame, &mut calls, &mut ring, &mut q).unwrap();
        let parts = time_parts(&ring, &q, &solved.field).unwrap();
        let first = time_first(&ring, &solved.field, &parts).unwrap();
        let terms = {
            let mut sampler = |tau: f64| orbit(tau);
            rpipc_on_beads(pes, system, &mut sampler, beads).unwrap()
        };
        let h = fraction * ring.tau.min(ring.total - ring.tau);
        let actions: Vec<f64> = (-3..=3)
            .map(|k| {
                let mut shifted = ring.clone();
                shifted.tau = ring.tau + k as f64 * h;
                let mut path: Vec<f64> = q
                    .iter()
                    .zip(&first.x1)
                    .map(|(x, v)| x + k as f64 * h * v)
                    .collect();
                fixed_time_action(pes, &frame, &shifted, &mut path)
            })
            .collect();
        let a = |k: i32| actions[(k + 3) as usize];
        let s2 = (2.0 * a(-3) - 27.0 * a(-2) + 270.0 * a(-1) - 490.0 * a(0) + 270.0 * a(1)
            - 27.0 * a(2)
            + 2.0 * a(3))
            / (180.0 * h * h);
        let s3 = (a(-3) - 8.0 * a(-2) + 13.0 * a(-1) - 13.0 * a(1) + 8.0 * a(2) - a(3))
            / (8.0 * h * h * h);
        let s4 = (-a(-3) + 12.0 * a(-2) - 39.0 * a(-1) + 56.0 * a(0) - 39.0 * a(1) + 12.0 * a(2)
            - a(3))
            / (6.0 * h.powi(4));
        ([s2, s3, s4], terms.time_derivatives)
    }

    #[test]
    fn time_derivatives_match_finite_differences_of_the_bead_action() {
        let mut pes = AsymmetricEckart {
            barrier: 13.5 / PI,
            asymptote: -18.0 / PI,
            width: 8.0 / (3.0 * PI).sqrt(),
            mass: 1.0,
        };
        let (x_ts, e_ts) = pes.top().unwrap();
        let beta = 4.0 * PI;
        let masses = [1.0];
        let top = [x_ts];
        let cold = ColdSystem {
            masses: &masses,
            x_ts: &top,
            e_ts,
            molecule: false,
            periodic: false,
        };
        let rate = asymmetric_eckart_cold(&mut pes, &cold, beta).unwrap();
        let plane = [0.5];
        let system = RpiPcSystem {
            masses: &masses,
            surface: DividingSurface {
                point: &plane,
                normal: &[1.0],
            },
            reactant: Reactant::Translational,
            beta,
            hbar: 1.0,
        };
        let mut orbit = spectral_orbit(&rate, beta, 1).unwrap();
        let (numeric, implicit) = time_stencil(&mut pes, &system, &mut orbit, 128, 2.0e-2);
        for (n, i) in numeric.iter().zip(&implicit) {
            assert!((n - i).abs() < 1.0e-5 * i.abs(), "{numeric:?} {implicit:?}");
        }
    }

    /// `d²S/dτ²` collapses towards zero as the proton well cools, which is
    /// what drives the temporal quartic term.
    #[test]
    fn proton_time_derivatives_match_finite_differences() {
        use crate::doublewell::{coupled_masses, CoupledWell};
        let masses = coupled_masses();
        let mut pes = CoupledWell::new(1.0);
        let x_ts = [0.0, 0.0];
        let e_ts = pes.evaluate(&x_ts, 1, 2, 0).energy[0];
        let normal = saddle_normal(&mut pes, &masses, &x_ts, 1.0).unwrap();
        for temperature in [150.0, 100.0] {
            let beta = 1.0 / (KB_DEFAULT * crate::spectral::pre_codata_kelvin(temperature));
            let cold = ColdSystem {
                masses: &masses,
                x_ts: &x_ts,
                e_ts,
                molecule: false,
                periodic: false,
            };
            let rate = cold_ln_kappa(&mut pes, &cold, beta).unwrap();
            let system = RpiPcSystem {
                masses: &masses,
                surface: DividingSurface {
                    point: &x_ts,
                    normal: &normal,
                },
                reactant: Reactant::Bound {
                    minimum: &[-5.0, 5.0],
                },
                beta,
                hbar: 1.0,
            };
            let mut orbit = spectral_orbit(&rate, beta, 2).unwrap();
            let (numeric, implicit) = time_stencil(&mut pes, &system, &mut orbit, 256, 2.0e-2);
            assert!(
                (numeric[0] - implicit[0]).abs() < 1.0e-6 * implicit[0].abs(),
                "{numeric:?} {implicit:?}"
            );
            assert!(
                (numeric[2] - implicit[2]).abs() < 1.0e-4 * implicit[2].abs(),
                "{numeric:?} {implicit:?}"
            );
        }
    }

    #[test]
    fn rounding_gamma_matches_its_closed_form_at_a_few_counts() {
        assert_eq!(rounding_gamma(0), 0.0);
        let unit = 256.0 * f64::EPSILON;
        let expected = unit / (1.0 - unit);
        assert_eq!(rounding_gamma(256), expected);
        // Monotone increasing in `count`, and strictly positive for any
        // nonzero count (both properties a `%` or `*` in place of the `/`
        // would break).
        assert!(rounding_gamma(1) > 0.0);
        assert!(rounding_gamma(1_000_000) > rounding_gamma(1_000));
    }

    #[test]
    fn flux_correction_scales_the_spatial_and_temporal_sum_by_hbar() {
        let terms = RpiPcTerms {
            beads: 0,
            beads_a: 0,
            tau: 0.0,
            action: 0.0,
            ln_flux: 0.0,
            ln_reactant: None,
            spatial: [1.0, 2.0, 3.0],
            temporal: [0.5, -0.5, 4.0],
            reactant: [0.0, 0.0],
            gamma: 0.0,
            time_derivatives: [0.0, 0.0, 0.0],
            time_curvature_bound: 0.0,
            negative_modes: 0,
            jets: 0,
            residual: 0.0,
            allowance: 0.0,
        };
        // spatial sum = 6, temporal sum = 4, total = 10.
        assert_eq!(terms.flux_correction(1.0), 10.0);
        assert_eq!(terms.flux_correction(2.0), 20.0);
        assert_eq!(terms.flux_correction(0.0), 0.0);
        assert_eq!(terms.flux_correction(-1.0), -10.0);
    }

    #[test]
    fn frame_direction_and_weighted_wrap_a_multi_bead_batch_by_f() {
        let frame = Frame::new(&[1.0, 4.0], &[10.0, -10.0]).unwrap();
        // Two beads (f = 2) back to back: direction only mass-weights, it
        // never shifts by `origin`, and wraps every batch index `k` by `f`.
        let v = [1.0, 1.0, 2.0, 2.0];
        let direction = frame.direction(&v);
        assert_eq!(direction, vec![1.0, 0.5, 2.0, 1.0]);

        // `weighted` is the left inverse of `cartesian` through the origin
        // shift and the wrapped mass weights.
        let x = [10.0 + 2.0, -10.0 + 1.0, 10.0 - 4.0, -10.0 + 6.0];
        let weighted = frame.weighted(&x);
        assert_eq!(weighted, vec![2.0, 2.0, -4.0, 12.0]);
        let back = frame.cartesian(&weighted);
        for (a, b) in back.iter().zip(x.iter()) {
            assert!((a - b).abs() < 1.0e-12, "{back:?} vs {x:?}");
        }
    }

    #[test]
    fn jet_refuses_a_directional_product_of_the_wrong_length() {
        // Which one of `value`, `cubic`, `quartic` comes back one entry
        // short of `x.len()`; the other two are always the right length.
        // Exercising each position independently (rather than always
        // shorting `value`) distinguishes each `||` in the three-way check
        // from an `&&` in its place: with only `value` short, the first
        // `||`'s left operand alone already forces a refusal, so a mutant
        // on the *second* `||` would still agree; shorting `cubic` instead
        // isolates that second `||`.
        struct Lopsided(usize);
        impl Pes for Lopsided {
            fn evaluate(
                &mut self,
                xs: &[f64],
                _n_geom: usize,
                _n_dof: usize,
                _deriv: u8,
            ) -> crate::pes::PesDeriv {
                crate::pes::PesDeriv {
                    energy: vec![0.0; xs.len()],
                    gradient: None,
                    hessian: None,
                }
            }
            fn directional(
                &mut self,
                x: &[f64],
                v: &[f64],
            ) -> Result<crate::pes::DirectionalProduct, SiError> {
                let full = x.len();
                let short = full.saturating_sub(1);
                Ok(crate::pes::DirectionalProduct {
                    value: vec![0.0; if self.0 == 0 { short } else { full }],
                    cubic: vec![0.0; if self.0 == 1 { short } else { full }],
                    quartic: vec![0.0; if self.0 == 2 { short } else { full }],
                    ops: 1,
                    scale: v.iter().fold(0.0_f64, |m, v| m.max(v.abs())),
                })
            }
        }
        let frame = Frame::new(&[1.0, 1.0], &[0.0, 0.0]).unwrap();
        for short_field in 0..3 {
            let mut calls = 0u64;
            let result = jet(
                &mut Lopsided(short_field),
                &frame,
                &mut calls,
                &[0.0, 0.0],
                &[1.0, 1.0],
            );
            assert!(
                matches!(result, Err(SiError::RpiPc(RpiPcRefusal::MissingJet))),
                "expected a missing-jet refusal with field {short_field} short"
            );
        }
    }

    #[test]
    fn spectral_orbit_refuses_a_non_positive_or_non_finite_period() {
        let crossover = 300.0;
        let mut pes = Eckart::from_opacity(12.0, crossover).unwrap();
        let beta = 1.0 / (KB_DEFAULT * 0.8 * crossover);
        let masses = [1.0];
        let origin = [0.0];
        let cold = ColdSystem {
            masses: &masses,
            x_ts: &origin,
            e_ts: pes.barrier,
            molecule: false,
            periodic: false,
        };
        let rate = cold_ln_kappa(&mut pes, &cold, beta).unwrap();
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                spectral_orbit(&rate, bad, 1).is_err(),
                "period {bad} should be refused"
            );
        }
        assert!(spectral_orbit(&rate, beta, 1).is_ok());
    }

    #[test]
    fn ring_spring_is_the_reciprocal_segment_time_on_each_side_of_the_pin() {
        let ring = Ring {
            n: 10,
            na: 6,
            f: 1,
            tau: 3.0,
            total: 10.0,
            pin: None,
        };
        // da = tau / na = 0.5, db = (total - tau) / (n - na) = 7 / 4 = 1.75.
        assert_eq!(ring.spring(0), ring.da().recip());
        assert_eq!(ring.spring(5), ring.da().recip());
        assert_eq!(ring.spring(6), ring.db().recip());
        assert_eq!(ring.spring(9), ring.db().recip());
        assert!((ring.spring(0) - 2.0).abs() < 1.0e-12);
        assert!((ring.spring(6) - (4.0 / 7.0)).abs() < 1.0e-12);
    }

    #[test]
    fn ring_prev_and_next_wrap_around_the_ring() {
        let ring = Ring {
            n: 5,
            na: 5,
            f: 1,
            tau: 1.0,
            total: 1.0,
            pin: None,
        };
        assert_eq!(ring.prev(0), 4);
        assert_eq!(ring.prev(3), 2);
        assert_eq!(ring.next(4), 0);
        assert_eq!(ring.next(1), 2);
    }

    fn bits(got: f64, expect: f64) {
        assert_eq!(
            got.to_bits(),
            expect.to_bits(),
            "{got:.16e} vs {expect:.16e}"
        );
    }

    fn close(got: f64, expect: f64) {
        assert!((got - expect).abs() <= 1.0e-12, "{got:.20} vs {expect:.20}");
    }

    /// Totally symmetric fourth-derivative components used by the diagram oracle.
    fn quartic_component(a: usize, b: usize, c: usize, d: usize) -> f64 {
        let mut idx = [a, b, c, d];
        idx.sort_unstable();
        match idx {
            [0, 0, 0, 0] => 2.0,
            [0, 0, 0, 1] => 1.0,
            [0, 0, 1, 1] => 5.0,
            [0, 1, 1, 1] => 3.0,
            [1, 1, 1, 1] => 4.0,
            _ => unreachable!("two Cartesian indices"),
        }
    }

    /// Multidimensional asymmetric diagrams.
    ///
    /// Two Cartesian directions, three beads, a position-dependent quartic
    /// tensor and a cubic tensor that is not symmetric in its indices. The
    /// reference contraction was summed independently (integer tensor
    /// arithmetic, cross-checked against the eigen polarization). Weights
    /// are `3, 2, 3`. The sunset term is not zero.
    #[test]
    fn independent_spatial_diagrams_match_the_tensor_contraction() {
        struct Diagram;
        impl Pes for Diagram {
            fn evaluate(
                &mut self,
                _xs: &[f64],
                n_geom: usize,
                n_dof: usize,
                _deriv: u8,
            ) -> crate::pes::PesDeriv {
                crate::pes::PesDeriv {
                    energy: vec![0.0; n_geom],
                    gradient: Some(vec![0.0; n_geom * n_dof]),
                    hessian: None,
                }
            }

            fn directional(
                &mut self,
                x: &[f64],
                v: &[f64],
            ) -> Result<crate::pes::DirectionalProduct, SiError> {
                let scale = 2.0 + 3.0 * x[0] + 5.0 * x[1];
                let mut quartic = vec![0.0; 2];
                for c in 0..2 {
                    let mut acc = 0.0;
                    for a in 0..2 {
                        for b in 0..2 {
                            for d in 0..2 {
                                acc += quartic_component(a, b, c, d) * v[a] * v[b] * v[d];
                            }
                        }
                    }
                    quartic[c] = scale * acc;
                }
                Ok(crate::pes::DirectionalProduct {
                    value: vec![0.0; 2],
                    cubic: vec![0.0; 2],
                    quartic,
                    ops: 1,
                    scale: 1.0,
                })
            }
        }

        let gf = vec![
            4.0, 1.0, 2.0, 0.0, 1.0, 3.0, //
            1.0, 5.0, 0.0, 2.0, 0.0, 1.0, //
            2.0, 0.0, 6.0, 1.0, 2.0, 0.0, //
            0.0, 2.0, 1.0, 7.0, 1.0, 2.0, //
            1.0, 0.0, 2.0, 1.0, 3.0, 1.0, //
            3.0, 1.0, 0.0, 2.0, 1.0, 8.0,
        ];
        let mut t = vec![0.0; 3 * 8];
        for (i, value) in t.iter_mut().enumerate() {
            *value = (i + 1) as f64;
        }
        let q = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let ring = Ring {
            n: 3,
            na: 2,
            f: 2,
            tau: 4.0,
            total: 8.0,
            pin: None,
        };
        assert_eq!(
            (0..3).map(|i| ring.weight(i)).collect::<Vec<_>>(),
            vec![3.0, 2.0, 3.0]
        );
        let frame = Frame::new(&[1.0, 1.0], &[0.0, 0.0]).unwrap();
        let grad_phi = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let grad_p1 = vec![2.0, 0.0, 1.0, 3.0, 0.0, 4.0];
        let grad_p2 = vec![1.0, 1.0, 0.0, 2.0, 3.0, 1.0];
        let phi = -8.0;
        for orientation in crate::linalg::EigenvectorOrientation::ALL {
            let (spatial, calls) = crate::linalg::with_eigenvector_orientation(orientation, || {
                let mut pes = Diagram;
                let mut calls = 0u64;
                let spatial = spatial_ab(&mut pes, &frame, &mut calls, &ring, &q, &gf, &t).unwrap();
                (spatial, calls)
            });
            assert!(calls > 0, "{orientation:?}");
            assert!(
                (spatial.quartic - 37104.0).abs() < 1.0e-6,
                "{orientation:?} quartic {}",
                spatial.quartic
            );
            let y = [87.0, 219.0, 318.0, 438.0, 744.0, 900.0];
            for (got, expect) in spatial.y.iter().zip(y) {
                bits(*got, expect);
            }
            bits(spatial.tadpole, 16_678_935.0);
            bits(spatial.sunset, 12_619_617.0);
            assert!(spatial.sunset.abs() > 1.0);
            let flux = flux_diagram(&gf, &spatial.y, &grad_phi, &grad_p1, &grad_p2, phi).unwrap();
            bits(flux, 7810.875);
            let gamma_x = assemble_spatial(spatial.quartic, spatial.tadpole, spatial.sunset, flux);
            assert!((gamma_x[0] - (-4638.0)).abs() < 1.0e-6, "{}", gamma_x[0]);
            bits(gamma_x[1], 3_136_501.625);
            bits(gamma_x[2], 7810.875);
        }
    }

    /// Hand values for the temporal, flux, normalization and total-gamma
    /// arithmetic. Every factor is away from `0` and `1`, so replacing an
    /// operation changes the value.
    #[test]
    fn independent_temporal_flux_and_normalization_arithmetic() {
        let (l1, l2) = fluctuation_scalars(2.0, 3.0, 5.0, [4.0, 2.0], [7.0, 11.0, 13.0]);
        bits(l1, 3.0);
        bits(l2, -31.5);
        bits(action_third([1.0, 2.0], [3.0, 4.0], [5.0, 6.0], 7.0), 51.0);
        bits(
            action_fourth(
                [1.0, 2.0],
                [3.0, 4.0],
                5.0,
                [6.0, 7.0, 8.0, 9.0],
                [2.0, 3.0, 4.0],
            ),
            738.0,
        );
        let (phi, phi_1, phi_2) = flux_taylor(3.0, -2.0, 4.0, 5.0, -1.0, 6.0);
        bits(phi, -6.0);
        bits(phi_1, 7.0);
        bits(phi_2, 60.0);
        // f = 3, na = 2, so na*f, na+f and na/f are different indices.
        let (grad_p1, grad_p2) = endpoint_flux_gradients(3, 2, 5, 3.0, 5.0, &[2.0, 7.0, 1.0]);
        assert_eq!(
            grad_p1,
            vec![4.0, 14.0, 2.0, 6.0, 21.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -10.0, -35.0, -5.0]
        );
        assert_eq!(
            grad_p2,
            vec![
                0.0, 0.0, 0.0, -6.0, -21.0, -3.0, -4.0, -14.0, -2.0, 10.0, 35.0, 5.0, 0.0, 0.0, 0.0
            ]
        );
        let grad_phi = flux_gradient(3.0, -2.0, &grad_p1, &grad_p2);
        assert_eq!(
            grad_phi,
            vec![
                -8.0, -28.0, -4.0, -30.0, -105.0, -15.0, -12.0, -42.0, -6.0, 30.0, 105.0, 15.0,
                20.0, 70.0, 10.0
            ]
        );
        let (a1, a2) = laplace_prefactor(3.0, 5.0, -4.0, 2.0, 6.0);
        bits(a1, -2.0);
        bits(a2, -0.25);
        // s2 = 3, so 2*s2 is not 2+s2 and s2*s2 is not s2+s2.
        let temporal = temporal_coefficients(3.0, 5.0, 7.0, 2.0, 4.0).unwrap();
        close(temporal[0], -7.0 / 72.0);
        close(temporal[1], 125.0 / 648.0);
        close(temporal[2], 1.0 / 9.0);
        // f = 3 and m = 5, so a product is not the same number as the quotient.
        let ln_flux =
            ln_leading_flux(3.0, [3, 2, 5, 3, 5], [2.0, 4.0], 2.0, -2.0, 3.0, 4.0).unwrap();
        close(ln_flux, -11.647701875690167);
        bits(
            first_order_gamma(&[1.0, -2.0, 3.0], &[4.0, 5.0, -6.0], &[7.0, -8.0]),
            6.0,
        );
    }

    /// The extrapolation bar is the sum of the two proxy gaps. On three
    /// rungs there is no previous fit, so the bar is the single gap. On
    /// four rungs both gaps are present and neither is `0` or `1`.
    #[test]
    fn independent_extrapolation_bar_sums_the_proxy_gaps() {
        let poly = |n: usize| {
            let h = (n as f64).powi(-2);
            1.0 + 2.0 * h + 3.0 * h * h + 4.0 * h * h * h
        };
        let three = [4usize, 8, 16];
        let fit3 = bead_extrapolate(&three, &three.map(poly)).unwrap();
        assert!(fit3.previous.is_none());
        close(fit3.value, 1.0000152587890625);
        close(fit3.two_term, 0.999812126159668);
        close(fit3.bar, 0.00020313262939453125);
        let four = [2usize, 4, 8, 16];
        let fit4 = bead_extrapolate(&four, &four.map(poly)).unwrap();
        let previous = fit4.previous.unwrap();
        close(fit4.value, 1.0000152587890625);
        close(fit4.two_term, 0.999812126159668);
        close(previous, 1.0009765625);
        let gap_two = (fit4.value - fit4.two_term).abs();
        let gap_prev = (fit4.value - previous).abs();
        bits(fit4.bar, gap_two + gap_prev);
        close(fit4.bar, 0.0011644363403320312);
        assert!(gap_two > 0.0 && gap_prev > 0.0);
        close(fit4.ratio, 0.9135177566045908);
    }

    #[test]
    fn independent_beta_and_hbar_must_be_finite_and_positive() {
        struct Silent;
        impl Pes for Silent {
            fn evaluate(
                &mut self,
                _xs: &[f64],
                n_geom: usize,
                n_dof: usize,
                deriv: u8,
            ) -> crate::pes::PesDeriv {
                crate::pes::PesDeriv {
                    energy: vec![0.0; n_geom],
                    gradient: (deriv >= 1).then(|| vec![0.0; n_geom * n_dof]),
                    hessian: None,
                }
            }
        }
        let masses = [1.0];
        let origin = [0.0];
        let refuse = |beta: f64, hbar: f64| {
            let system = RpiPcSystem {
                masses: &masses,
                surface: DividingSurface {
                    point: &origin,
                    normal: &[1.0],
                },
                reactant: Reactant::Translational,
                beta,
                hbar,
            };
            let mut pes = Silent;
            let mut orbit = |_tau: f64| Ok(vec![0.0]);
            rpipc_on_beads(&mut pes, &system, &mut orbit, 4)
                .unwrap_err()
                .to_string()
        };
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let text = refuse(bad, 1.0);
            assert!(
                text.contains("positive beta and hbar"),
                "beta {bad}: {text}"
            );
            let text = refuse(1.0, bad);
            assert!(
                text.contains("positive beta and hbar"),
                "hbar {bad}: {text}"
            );
        }
    }

    #[test]
    fn independent_crossover_beta_and_tst_flux() {
        struct DiagSaddle {
            energy: f64,
            curv: Vec<f64>,
        }
        impl Pes for DiagSaddle {
            fn evaluate(
                &mut self,
                _xs: &[f64],
                n_geom: usize,
                n_dof: usize,
                deriv: u8,
            ) -> crate::pes::PesDeriv {
                crate::pes::PesDeriv {
                    energy: vec![self.energy; n_geom],
                    gradient: (deriv >= 1).then(|| vec![0.0; n_geom * n_dof]),
                    hessian: None,
                }
            }

            fn directional(
                &mut self,
                _x: &[f64],
                v: &[f64],
            ) -> Result<crate::pes::DirectionalProduct, SiError> {
                Ok(crate::pes::DirectionalProduct {
                    value: self.curv.iter().zip(v).map(|(c, v)| c * v).collect(),
                    cubic: vec![0.0; v.len()],
                    quartic: vec![0.0; v.len()],
                    ops: 1,
                    scale: 1.0,
                })
            }
        }
        let masses = [1.0, 1.0, 1.0];
        let origin = [0.0, 0.0, 0.0];
        let mut pes = DiagSaddle {
            energy: 0.0,
            curv: vec![-4.0, 0.0, 9.0],
        };
        let beta_c = crossover_beta(&mut pes, &masses, &origin, 1.0).unwrap();
        bits(beta_c, PI);
        let ln_flux = ln_tst_flux(&mut pes, &masses, &origin, 1.0, 1.0).unwrap();
        close(ln_flux, -3.286807885466644);
        // beta = 2, hbar = 3 and V = 5, so a product is not the quotient
        // and -beta*V is not zero. Stable curvature 9 gives omega = 3.
        // ln Z = -9 - ln(1 - exp(-18)), then subtract beta*V and ln(12*pi).
        let mut shifted = DiagSaddle {
            energy: 5.0,
            curv: vec![-4.0, 0.0, 9.0],
        };
        let ln_flux = ln_tst_flux(&mut shifted, &masses, &origin, 2.0, 3.0).unwrap();
        close(ln_flux, -22.62963652040742);
        assert!(crossover_beta(&mut pes, &masses, &origin, 0.0)
            .unwrap_err()
            .to_string()
            .contains("positive hbar"));
        let system = RpiPcSystem {
            masses: &masses,
            surface: DividingSurface {
                point: &origin,
                normal: &[1.0, 0.0, 0.0],
            },
            reactant: Reactant::Translational,
            beta: 1.0,
            hbar: 1.0,
        };
        assert_eq!(resolving_beads(&mut pes, &system, &origin).unwrap(), 3);
        let separated = RpiPcSystem {
            beta: 2.0,
            hbar: 3.0,
            ..system
        };
        // ceil(beta * hbar * omega_max) = ceil(2 * 3 * 3) = 18.
        assert_eq!(resolving_beads(&mut pes, &separated, &origin).unwrap(), 18);
        let mut unit = DiagSaddle {
            energy: 0.0,
            curv: vec![-1.0, 0.25, 0.25],
        };
        let ceiling = RpiPcSystem {
            beta: usize::MAX as f64,
            ..system
        };
        // omega_max = 1, so the count is exactly `usize::MAX as f64` and
        // the strict upper bound refuses it.
        let text = resolving_beads(&mut unit, &ceiling, &origin)
            .unwrap_err()
            .to_string();
        assert!(text.contains("resolving beads"), "{text}");
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let system = RpiPcSystem {
                beta: bad,
                ..system
            };
            let text = resolving_beads(&mut pes, &system, &origin)
                .unwrap_err()
                .to_string();
            assert!(text.contains("resolving beads"), "beta {bad}: {text}");
        }
    }

    #[test]
    fn independent_ladder_refuses_a_non_positive_target_or_empty_start() {
        struct Silent;
        impl Pes for Silent {
            fn evaluate(
                &mut self,
                _xs: &[f64],
                n_geom: usize,
                _n_dof: usize,
                _deriv: u8,
            ) -> crate::pes::PesDeriv {
                crate::pes::PesDeriv {
                    energy: vec![0.0; n_geom],
                    gradient: None,
                    hessian: None,
                }
            }
        }
        let masses = [1.0];
        let origin = [0.0];
        let system = RpiPcSystem {
            masses: &masses,
            surface: DividingSurface {
                point: &origin,
                normal: &[1.0],
            },
            reactant: Reactant::Translational,
            beta: 1.0,
            hbar: 1.0,
        };
        let mut pes = Silent;
        let mut orbit = |_tau: f64| Ok(vec![0.0]);
        let text = rpipc_ladder(&mut pes, &system, &mut orbit, 0, 1.0e-3, 8, &mut |_| {})
            .unwrap_err()
            .to_string();
        assert!(text.contains("at least one bead"), "{text}");
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let text = rpipc_ladder(&mut pes, &system, &mut orbit, 4, bad, 8, &mut |_| {})
                .unwrap_err()
                .to_string();
            assert!(text.contains("target must be positive"), "{bad}: {text}");
        }
    }
}
