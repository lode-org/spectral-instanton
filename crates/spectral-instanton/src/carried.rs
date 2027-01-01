//! Nodal curvature for [`crate::cold::ColdCurvature::Carried`] and
//! [`crate::cold::ColdCurvature::Interpolated`].
//!
//! The Newton Jacobian reads Hessians at the orbit's nodes. Between surface
//! refreshes they are carried by Bofill updates on secant pairs that the
//! residual evaluations already supply. Such a matrix is a model, labelled
//! [`Provenance::Carried`], and no bound is claimed for it: it only steers
//! Newton, whose every test reads the true residual. The Morse index and the
//! Störmer frequency bound read [`Provenance::Enclosed`] Hessians, one
//! directional product per mass-weighted column at every node, each with the
//! surface's reported roundoff.

use crate::cbe::{rounding_gamma, SaddleModes};
use crate::chirp::cosine_coefficients;
use crate::counter::CallCounter;
use crate::error::SiError;
use crate::linalg;
use crate::pes::{whole_hessian, Pes};

/// Where a set of nodal Hessians came from.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Provenance {
    /// Bofill updates of earlier matrices, or matrices interpolated between
    /// nodes: a Newton model with no error bound.
    Carried,
    /// Surface products at every node. For a molecule the rigid-motion
    /// columns come from the computed gradient, so no bound is claimed.
    Surface,
    /// `d` directional products at every node; `errors[t]` bounds
    /// `‖W_t − W_t^exact‖₂` for the mass-weighted Hessian `W_t`.
    Enclosed(Vec<f64>),
}

/// Mass-weighted Hessians `W_t = M^{-1/2} H(x_t) M^{-1/2}` at the nodes of one
/// path, with the mass-weighted geometry `M^{1/2} x_t` and gradient
/// `M^{-1/2} ∇V(x_t)` they belong to.
#[derive(Clone)]
pub(crate) struct NodalCurvature {
    pub d: usize,
    pub q: Vec<f64>,
    pub f: Vec<f64>,
    pub hessians: Vec<Vec<f64>>,
    pub provenance: Provenance,
}

/// Outcome of one Bofill update.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Secant {
    Updated,
    /// The secant's gradient change is not above the rounding of the
    /// subtraction that formed it, or the model already satisfies it; the
    /// matrix is kept.
    Unresolved,
    /// A coefficient or entry of the update is not finite; the matrix is kept
    /// and the caller rebuilds from the surface.
    Failed,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn symmetrize(w: &mut [f64], d: usize) {
    for a in 0..d {
        for b in (a + 1)..d {
            let mean = 0.5 * (w[a * d + b] + w[b * d + a]);
            w[a * d + b] = mean;
            w[b * d + a] = mean;
        }
    }
}

fn add_products(counter: &mut CallCounter, products: u64) -> Result<(), SiError> {
    counter.hessian = counter
        .hessian
        .checked_add(products)
        .ok_or_else(|| SiError::runtime("the HVP count overflowed"))?;
    Ok(())
}

fn check_path(masses: &[f64], path: &[f64], gradient: &[f64]) -> Result<usize, SiError> {
    let d = masses.len();
    if d == 0 || path.is_empty() || path.len() % d != 0 || gradient.len() != path.len() {
        return Err(SiError::value(
            "the nodal path does not match the coordinates",
        ));
    }
    if !masses.iter().all(|m| m.is_finite() && *m > 0.0) {
        return Err(SiError::value("a nodal mass is not finite and positive"));
    }
    Ok(d)
}

/// The mass-weighted unit vector of each coordinate as a displacement.
fn weighted_axes(masses: &[f64]) -> Vec<Vec<f64>> {
    let d = masses.len();
    let mut axes = vec![vec![0.0; d]; d];
    for (b, axis) in axes.iter_mut().enumerate() {
        axis[b] = masses[b].sqrt().recip();
    }
    axes
}

impl NodalCurvature {
    pub(crate) fn nodes(&self) -> usize {
        self.hessians.len()
    }

    pub(crate) fn is_model(&self) -> bool {
        self.provenance == Provenance::Carried
    }

    pub(crate) fn weigh(path: &[f64], gradient: &[f64], masses: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let d = masses.len();
        let q = path
            .iter()
            .enumerate()
            .map(|(i, x)| x * masses[i % d].sqrt())
            .collect();
        let f = gradient
            .iter()
            .enumerate()
            .map(|(i, g)| g / masses[i % d].sqrt())
            .collect();
        (q, f)
    }

    /// The nodes 0, 2, 4 and so on.
    pub(crate) fn every_second(&self) -> Self {
        let half = |values: &[f64]| {
            let nodes = values.chunks_exact(self.d).step_by(2);
            nodes.flatten().copied().collect()
        };
        Self {
            d: self.d,
            q: half(&self.q),
            f: half(&self.f),
            hessians: self.hessians.iter().step_by(2).cloned().collect(),
            provenance: self.provenance.clone(),
        }
    }

    /// These nodes with one of `others` between each two of them, the inverse of
    /// [`Self::every_second`].
    pub(crate) fn interleaved(&self, others: &Self) -> Self {
        let d = self.d;
        let between = |own: &[f64], others: &[f64]| {
            let mut all = Vec::with_capacity(own.len() + others.len());
            for (t, node) in own.chunks_exact(d).enumerate() {
                all.extend_from_slice(node);
                all.extend(others.iter().skip(t * d).take(d));
            }
            all
        };
        let mut hessians = Vec::with_capacity(self.hessians.len() + others.hessians.len());
        for (t, hessian) in self.hessians.iter().enumerate() {
            hessians.push(hessian.clone());
            hessians.extend(others.hessians.get(t).cloned());
        }
        Self {
            d,
            q: between(&self.q, &others.q),
            f: between(&self.f, &others.f),
            hessians,
            provenance: self.provenance.clone(),
        }
    }

    /// Surface Hessians at every node, one product per column, or the
    /// products of [`invariant_hessian`] for a molecule. Bitwise-identical
    /// geometries share one evaluation.
    pub(crate) fn surface<P: Pes>(
        pes: &mut P,
        masses: &[f64],
        molecule: bool,
        path: &[f64],
        gradient: &[f64],
        counter: &mut CallCounter,
    ) -> Result<Self, SiError> {
        let d = check_path(masses, path, gradient)?;
        let (q, f) = Self::weigh(path, gradient, masses);
        let mut hessians: Vec<Vec<f64>> = Vec::with_capacity(path.len() / d);
        let at_nodes = path.chunks_exact(d).zip(gradient.chunks_exact(d));
        let once = at_nodes
            .clone()
            .enumerate()
            .filter(|(t, (x, _))| !(0..*t).any(|u| path[u * d..(u + 1) * d] == **x));
        let mut once = once.map(|(_, node)| node);
        if molecule {
            expect_invariant_hessians(pes, &mut once);
        } else {
            pes.expect_products(&mut once.flat_map(|(x, _)| {
                let axes = weighted_axes(masses).into_iter();
                axes.map(|v| (x.to_vec(), v))
            }));
        }
        for (t, (geometry, g)) in at_nodes.enumerate() {
            if let Some(u) = (0..t).find(|u| path[u * d..(u + 1) * d] == *geometry) {
                let copy = hessians[u].clone();
                hessians.push(copy);
                continue;
            }
            let mut w = if molecule {
                let mut products = 0u64;
                let h = invariant_hessian(pes, geometry, g, &mut products)?;
                add_products(counter, products)?;
                (0..d * d)
                    .map(|ab| h[ab] / (masses[ab / d] * masses[ab % d]).sqrt())
                    .collect()
            } else {
                let mut w = vec![0.0; d * d];
                for (b, direction) in weighted_axes(masses).iter().enumerate() {
                    let column = pes.product(geometry, direction)?;
                    if column.len() != d {
                        return Err(SiError::value("directional product length"));
                    }
                    add_products(counter, 1)?;
                    for a in 0..d {
                        w[a * d + b] = column[a] / masses[a].sqrt();
                    }
                }
                w
            };
            symmetrize(&mut w, d);
            hessians.push(w);
        }
        Ok(Self {
            d,
            q,
            f,
            hessians,
            provenance: Provenance::Surface,
        })
    }

    /// The surface's own [`Pes::whole_hessian`] at every node, or `None` from
    /// a surface without one. Bitwise-identical geometries share one.
    pub(crate) fn whole<P: Pes>(
        pes: &mut P,
        masses: &[f64],
        path: &[f64],
        gradient: &[f64],
    ) -> Result<Option<Self>, SiError> {
        let mut d = masses.len();
        let mut hessians: Vec<Vec<f64>> = Vec::new();
        for (t, geometry) in path.chunks_exact(d.max(1)).enumerate() {
            if let Some(u) = (0..t).find(|u| path[u * d..(u + 1) * d] == *geometry) {
                let copy = hessians[u].clone();
                hessians.push(copy);
                continue;
            }
            let Some(mut w) = whole_hessian(pes, geometry)? else {
                return Ok(None);
            };
            d = check_path(masses, path, gradient)?;
            for (ab, value) in w.iter_mut().enumerate() {
                *value /= (masses[ab / d] * masses[ab % d]).sqrt();
            }
            hessians.push(w);
        }
        let (q, f) = Self::weigh(path, gradient, masses);
        Ok(Some(Self {
            d,
            q,
            f,
            hessians,
            provenance: Provenance::Surface,
        }))
    }

    /// The Hessians of [`Self::whole`], or those of [`Self::surface`] from a
    /// surface that makes no whole ones.
    pub(crate) fn measured<P: Pes>(
        pes: &mut P,
        masses: &[f64],
        molecule: bool,
        path: &[f64],
        gradient: &[f64],
        counter: &mut CallCounter,
    ) -> Result<Self, SiError> {
        match Self::whole(pes, masses, path, gradient)? {
            Some(whole) => Ok(whole),
            None => Self::surface(pes, masses, molecule, path, gradient, counter),
        }
    }

    /// Hessians at every node from `d` directional products each, with a
    /// bound on each mass-weighted Hessian's spectral-norm error.
    ///
    /// The surface's `roundoff` bounds every component of its physical
    /// product, so mass-weighted column `b` is off by at most
    /// `√d · roundoff_b / √m_min` in the 2-norm; the Frobenius sum over
    /// columns bounds the spectral norm, and symmetrizing does not increase
    /// the distance to a symmetric matrix. The scaling of the direction and
    /// of the image, and the average, are `γ_5` of `‖W‖_F`.
    pub(crate) fn enclosed<P: Pes>(
        pes: &mut P,
        masses: &[f64],
        path: &[f64],
        gradient: &[f64],
        counter: &mut CallCounter,
    ) -> Result<Self, SiError> {
        let d = check_path(masses, path, gradient)?;
        let (q, f) = Self::weigh(path, gradient, masses);
        let lightest = masses.iter().fold(f64::INFINITY, |a, m| a.min(*m)).sqrt();
        let gamma = rounding_gamma(5)?;
        let mut hessians: Vec<Vec<f64>> = Vec::with_capacity(path.len() / d);
        let mut errors: Vec<f64> = Vec::with_capacity(path.len() / d);
        for (t, geometry) in path.chunks_exact(d).enumerate() {
            if let Some(u) = (0..t).find(|u| path[u * d..(u + 1) * d] == *geometry) {
                let (copy, error) = (hessians[u].clone(), errors[u]);
                hessians.push(copy);
                errors.push(error);
                continue;
            }
            let mut w = vec![0.0; d * d];
            let mut columns = 0.0_f64;
            for b in 0..d {
                let mut direction = vec![0.0; d];
                direction[b] = masses[b].sqrt().recip();
                let jet = pes.directional(geometry, &direction)?;
                if jet.value.len() != d {
                    return Err(SiError::value("directional product length"));
                }
                add_products(counter, 1)?;
                let column = jet.roundoff() / lightest;
                columns += d as f64 * column * column;
                for a in 0..d {
                    w[a * d + b] = jet.value[a] / masses[a].sqrt();
                }
            }
            symmetrize(&mut w, d);
            let frobenius = w.iter().map(|v| v * v).sum::<f64>().sqrt();
            let error = columns.sqrt() + gamma * frobenius;
            if !error.is_finite() || w.iter().any(|v| !v.is_finite()) {
                return Err(SiError::runtime(
                    "a nodal Hessian or its error bound is not finite",
                ));
            }
            hessians.push(w);
            errors.push(error);
        }
        Ok(Self {
            d,
            q,
            f,
            hessians,
            provenance: Provenance::Enclosed(errors),
        })
    }

    /// The saddle's Hessian rebuilt from its Ritz pairs, to seed the carry.
    /// It is a model: the rigid motions of a molecule are given zero curvature.
    pub(crate) fn at_saddle(
        saddle: &SaddleModes,
        x_ts: &[f64],
        masses: &[f64],
        molecule: bool,
    ) -> Option<Self> {
        let d = masses.len();
        if !(molecule || saddle.values.len() == d)
            || x_ts.len() != d
            || saddle.vectors.len() != saddle.values.len()
        {
            return None;
        }
        let mut w = vec![0.0; d * d];
        for (value, v) in saddle.values.iter().zip(&saddle.vectors) {
            for a in 0..d {
                for b in 0..d {
                    w[a * d + b] += value * v[a] * v[b];
                }
            }
        }
        let (q, f) = Self::weigh(x_ts, &vec![0.0; d], masses);
        Some(Self {
            d,
            q,
            f,
            hessians: vec![w],
            provenance: Provenance::Carried,
        })
    }

    /// Each node of `path` takes the matrix of the nearest node of `from` in
    /// the mass-weighted metric, updated by [`bofill`] on the secant between
    /// them. A node whose geometry is bitwise that of its source keeps the
    /// source's matrix and label; one updated node makes the set a model. A
    /// node whose secant [`is_noise`] keeps the matrix and also the position of
    /// its source, so that the next secant is measured from there and is longer.
    /// `None` when an update fails.
    pub(crate) fn carried(
        from: &Self,
        path: &[f64],
        gradient: &[f64],
        masses: &[f64],
    ) -> Result<Option<Self>, SiError> {
        let d = check_path(masses, path, gradient)?;
        if d != from.d || from.nodes() == 0 {
            return Err(SiError::value(
                "the carried curvature does not match the coordinates",
            ));
        }
        let (mut q, mut f) = Self::weigh(path, gradient, masses);
        let nodes = path.len() / d;
        let steepest = f
            .chunks_exact(d)
            .map(|at| dot(at, at).sqrt())
            .fold(0.0, f64::max);
        let noise = (GRADIENT_NOISE * steepest).max(NOISE_MARGIN * path_noise(&f, d)?);
        let mut hessians = Vec::with_capacity(nodes);
        let mut sources = Vec::with_capacity(nodes);
        let mut moved = false;
        for t in 0..nodes {
            let qt = &q[t * d..(t + 1) * d];
            let ft = &f[t * d..(t + 1) * d];
            let mut best = 0usize;
            let mut best_distance = f64::INFINITY;
            for u in 0..from.nodes() {
                let distance: f64 = qt
                    .iter()
                    .zip(&from.q[u * d..(u + 1) * d])
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum();
                if distance < best_distance {
                    best_distance = distance;
                    best = u;
                }
            }
            let qu = &from.q[best * d..(best + 1) * d];
            let fu = &from.f[best * d..(best + 1) * d];
            let mut h = from.hessians[best].clone();
            if qt != qu {
                moved = true;
                let s: Vec<f64> = qt.iter().zip(qu).map(|(a, b)| a - b).collect();
                let y: Vec<f64> = ft.iter().zip(fu).map(|(a, b)| a - b).collect();
                if is_noise(&h, &s, &y, noise) {
                    q[t * d..(t + 1) * d].copy_from_slice(qu);
                    f[t * d..(t + 1) * d].copy_from_slice(fu);
                } else if bofill(&mut h, &s, &y, dot(fu, fu).sqrt(), dot(ft, ft).sqrt())
                    == Secant::Failed
                {
                    return Ok(None);
                }
            }
            hessians.push(h);
            sources.push(best);
        }
        let provenance = match (&from.provenance, moved) {
            (_, true) | (Provenance::Carried, false) => Provenance::Carried,
            (Provenance::Surface, false) => Provenance::Surface,
            (Provenance::Enclosed(errors), false) => {
                Provenance::Enclosed(sources.iter().map(|u| errors[*u]).collect())
            }
        };
        Ok(Some(Self {
            d,
            q,
            f,
            hessians,
            provenance,
        }))
    }

    /// `H(x_t) v` in Cartesian coordinates.
    pub(crate) fn product(&self, t: usize, v: &[f64], masses: &[f64]) -> Vec<f64> {
        let d = self.d;
        let h = &self.hessians[t];
        let w: Vec<f64> = v.iter().zip(masses).map(|(v, m)| v * m.sqrt()).collect();
        (0..d)
            .map(|a| masses[a].sqrt() * (0..d).map(|b| h[a * d + b] * w[b]).sum::<f64>())
            .collect()
    }
}

/// Noise of a surface's gradient, by the largest one on the path, where
/// [`path_noise`] finds less. The SCF of an electronic-structure code leaves
/// about this much.
const GRADIENT_NOISE: f64 = 1.0e-6;

/// The largest error of a gradient difference by the noise of [`path_noise`],
/// which is the size of a typical error. SCF cycles end at different depths, so
/// some geometries are far noisier than others.
pub(crate) const NOISE_MARGIN: f64 = 10.0;

/// Typical noise of the gradients `f` at the nodes of a path, as a norm.
///
/// Along an orbit the gradient is a smooth function, and its cosine
/// coefficients fall to rounding. Noise is as large in the last ones as in the
/// first, and an orbit has twice the nodes that its own series needs. The last
/// quarter is read in two halves and the smaller one counts, because a series
/// that still falls there is not noise. An error that is smooth along the path
/// does not show.
pub(crate) fn path_noise(f: &[f64], d: usize) -> Result<f64, SiError> {
    let panels = (f.len() / d).saturating_sub(1);
    if panels < 6 {
        return Ok(0.0);
    }
    let coeff = cosine_coefficients(f, panels, d, panels)?;
    let quarter = (panels / 4).max(2);
    let (early, late) = coeff[(panels - quarter) * d..].split_at(quarter.div_ceil(2) * d);
    let level = |part: &[f64]| (dot(part, part) * d as f64 / part.len() as f64).sqrt();
    Ok(level(early).min(level(late)) * (0.5 * panels as f64).sqrt())
}

/// The part of a Hessian that `noise / |s|` may reach before a secant is refused.
const NOISE_IN_HESSIAN: f64 = 0.1;

/// Whether an update of `h` to the secant `h s = y` could take noise of the
/// gradient for curvature: `s` is so short that the noise divided by it is a
/// large part of `h`, and `h` predicts `y` to within the noise.
fn is_noise(h: &[f64], s: &[f64], y: &[f64], noise: f64) -> bool {
    let norm = |v: &[f64]| dot(v, v).sqrt();
    let miss: Vec<f64> = y
        .iter()
        .zip(h.chunks_exact(s.len()))
        .map(|(y, row)| y - dot(row, s))
        .collect();
    noise > NOISE_IN_HESSIAN * norm(h) * norm(s) && norm(&miss) <= noise
}

/// Bofill's update of the symmetric `h` to the secant `h s = y`.
///
/// `ξ = y − h s`, `φ = (ξᵀs)² / (‖ξ‖² ‖s‖²)` and `Δ = φ ξξᵀ/(ξᵀs) +
/// (1 − φ) [(ξsᵀ + sξᵀ)/sᵀs − (ξᵀs) ssᵀ/(sᵀs)²]`. `y` is the difference of
/// gradients of norms `from_norm` and `to_norm`; the subtraction alone may
/// move it by `u(from_norm + to_norm)` in the 2-norm and each stored gradient
/// by as much again, so a `y` within twice that carries no curvature. The
/// test and the update are homogeneous: scaling `h`, `y` and the gradients
/// by one power of two and `s` by another changes neither the outcome nor
/// the rounding of `Δ` beyond that scaling.
pub(crate) fn bofill(h: &mut [f64], s: &[f64], y: &[f64], from_norm: f64, to_norm: f64) -> Secant {
    let d = s.len();
    if h.len() != d * d || y.len() != d {
        return Secant::Failed;
    }
    let ss = dot(s, s);
    let yy = dot(y, y).sqrt();
    let rounding = 2.0 * f64::EPSILON * (from_norm + to_norm);
    if !(ss > 0.0 && ss.is_finite() && yy.is_finite() && rounding.is_finite()) {
        return Secant::Failed;
    }
    if yy <= rounding {
        return Secant::Unresolved;
    }
    let xi: Vec<f64> = (0..d)
        .map(|a| y[a] - (0..d).map(|b| h[a * d + b] * s[b]).sum::<f64>())
        .collect();
    let xs = dot(&xi, s);
    let xx = dot(&xi, &xi);
    if !(xx.is_finite() && xs.is_finite()) {
        return Secant::Failed;
    }
    if xx == 0.0 {
        return Secant::Unresolved;
    }
    let phi = xs * xs / (xx * ss);
    let sr1 = if xs != 0.0 { phi / xs } else { 0.0 };
    let psb = 1.0 - phi;
    if !(phi.is_finite() && sr1.is_finite()) {
        return Secant::Failed;
    }
    let mut updated = h.to_vec();
    for a in 0..d {
        for b in 0..d {
            updated[a * d + b] += sr1 * xi[a] * xi[b]
                + psb * ((xi[a] * s[b] + s[a] * xi[b]) / ss - xs * s[a] * s[b] / (ss * ss));
        }
    }
    if updated.iter().any(|v| !v.is_finite()) {
        return Secant::Failed;
    }
    h.copy_from_slice(&updated);
    Secant::Updated
}

/// The three translations and the three rotations about the centre of `x`, each
/// with the image that the Hessian of a surface invariant under them has, see
/// [`invariant_hessian`].
#[allow(clippy::type_complexity)]
pub(crate) fn rigid_columns(
    x: &[f64],
    gradient: &[f64],
) -> Result<Vec<(Vec<f64>, Vec<f64>)>, SiError> {
    let d = x.len();
    if d % 3 != 0 || gradient.len() != d {
        return Err(SiError::value(
            "a rigid-body Hessian needs three coordinates per atom and a gradient",
        ));
    }
    let nat = d / 3;
    let mut centre = [0.0; 3];
    for a in 0..nat {
        for c in 0..3 {
            centre[c] += x[3 * a + c] / nat as f64;
        }
    }
    let cross = |e: usize, v: [f64; 3]| -> [f64; 3] {
        match e {
            0 => [0.0, -v[2], v[1]],
            1 => [v[2], 0.0, -v[0]],
            _ => [-v[1], v[0], 0.0],
        }
    };
    let mut columns: Vec<(Vec<f64>, Vec<f64>)> = Vec::with_capacity(6);
    for axis in 0..3 {
        let mut t = vec![0.0; d];
        for a in 0..nat {
            t[3 * a + axis] = 1.0;
        }
        columns.push((t, vec![0.0; d]));
    }
    for axis in 0..3 {
        let mut r = vec![0.0; d];
        let mut image = vec![0.0; d];
        for a in 0..nat {
            let arm = cross(
                axis,
                [
                    x[3 * a] - centre[0],
                    x[3 * a + 1] - centre[1],
                    x[3 * a + 2] - centre[2],
                ],
            );
            let force = cross(
                axis,
                [gradient[3 * a], gradient[3 * a + 1], gradient[3 * a + 2]],
            );
            r[3 * a..3 * a + 3].copy_from_slice(&arm);
            image[3 * a..3 * a + 3].copy_from_slice(&force);
        }
        columns.push((r, image));
    }
    Ok(columns)
}

/// Relative error that the rounding of the gradient may leave in the Hessian
/// along a rotation.
const ROTATION_ROUNDING: f64 = 1.0e-12;

/// The rigid motions of [`rigid_columns`], orthonormal, each beside its image.
///
/// Near a line one rotation hardly moves the atoms. Its image divided by its
/// length carries the rounding of the gradient divided by that length, so a
/// rotation this short is left out, and its direction is asked of the surface
/// like any other. That is below `γ / `[`ROTATION_ROUNDING`] of the longest
/// rotation, 0.8 % for three atoms and 3.2 % for twelve.
pub(crate) fn rigid_basis(
    x: &[f64],
    gradient: &[f64],
) -> Result<Vec<(Vec<f64>, Vec<f64>)>, SiError> {
    let d = x.len();
    let mut columns = rigid_columns(x, gradient)?;
    let mut rotations = columns.split_off(3);
    let length = |v: &[f64]| dot(v, v).sqrt();
    let mut basis: Vec<(Vec<f64>, Vec<f64>)> = Vec::with_capacity(d);
    for (mut v, image) in columns {
        let norm = length(&v);
        v.iter_mut().for_each(|value| *value /= norm);
        basis.push((v, image));
    }
    let longest = rotations
        .iter()
        .fold(0.0, |most, (v, _)| length(v).max(most));
    let short = rounding_gamma(4 * d)? / ROTATION_ROUNDING * longest;
    // The longest one goes first, so that only a short one can be left at last.
    while !rotations.is_empty() {
        for (v, image) in &mut rotations {
            for _pass in 0..2 {
                for (q, q_image) in &basis {
                    let c = dot(q, v);
                    for i in 0..d {
                        v[i] -= c * q[i];
                        image[i] -= c * q_image[i];
                    }
                }
            }
        }
        rotations.sort_by(|(a, _), (b, _)| length(a).total_cmp(&length(b)));
        let Some((mut v, mut image)) = rotations.pop() else {
            break;
        };
        let norm = length(&v);
        if !(norm > short) {
            break;
        }
        v.iter_mut().for_each(|value| *value /= norm);
        image.iter_mut().for_each(|value| *value /= norm);
        basis.push((v, image));
    }
    Ok(basis)
}

/// Announce the products of one [`invariant_hessian`] at each of `nodes`, a
/// geometry with its gradient, so that a surface with batches works them all
/// out together. The Hessians are to be asked for next, in the same order and
/// each geometry once. Returns what [`Pes::expect_products`] returns.
pub(crate) fn expect_invariant_hessians<'a, P: Pes>(
    pes: &mut P,
    nodes: &mut dyn Iterator<Item = (&'a [f64], &'a [f64])>,
) -> bool {
    pes.expect_products(&mut nodes.flat_map(|(x, gradient)| {
        // `invariant_hessian` refuses a geometry without directions.
        let (basis, images) = invariant_directions(x, gradient).unwrap_or_default();
        let asked = basis.into_iter().skip(images.len());
        asked.map(|v| (x.to_vec(), v))
    }))
}

/// An orthonormal basis for [`invariant_hessian`], and the image of its rigid
/// directions, which come first.
#[allow(clippy::type_complexity)]
fn invariant_directions(
    x: &[f64],
    gradient: &[f64],
) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>), SiError> {
    let d = x.len();
    let rigid = rigid_basis(x, gradient)?;
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(d);
    let mut images: Vec<Vec<f64>> = Vec::with_capacity(d);
    for (v, image) in rigid {
        basis.push(v);
        images.push(image);
    }
    while basis.len() < d {
        let mut best: Option<(f64, Vec<f64>)> = None;
        for axis in 0..d {
            let mut v = vec![0.0; d];
            v[axis] = 1.0;
            for _pass in 0..2 {
                for q in &basis {
                    let c = dot(q, &v);
                    for i in 0..d {
                        v[i] -= c * q[i];
                    }
                }
            }
            let norm = dot(&v, &v);
            if best.as_ref().is_none_or(|(old, _)| norm > *old) {
                best = Some((norm, v));
            }
        }
        let (norm, mut v) =
            best.ok_or_else(|| SiError::runtime("the rigid complement has no candidate"))?;
        if norm.is_nan() || norm <= 0.0 {
            return Err(SiError::runtime(
                "the rigid complement lost its independent direction",
            ));
        }
        let norm = norm.sqrt();
        v.iter_mut().for_each(|value| *value /= norm);
        basis.push(v);
    }
    Ok((basis, images))
}

/// Cartesian Hessian at `x` of a surface invariant under rigid motions, from
/// `d − 6` directional products (`d − 5` for a collinear `x`).
///
/// Invariance gives `H t = 0` for every translation `t`, and differentiating
/// `∇V(x)ᵀ L x = 0` gives `H L(x − c) = L ∇V(x)` for every rotation
/// generator `L` and centre `c`. Only the orthogonal complement of those
/// columns is asked of the surface. The rigid columns inherit the computed
/// gradient's error, which the surface does not report.
pub(crate) fn invariant_hessian<P: Pes + ?Sized>(
    pes: &mut P,
    x: &[f64],
    gradient: &[f64],
    products: &mut u64,
) -> Result<Vec<f64>, SiError> {
    let mut hessian = invariant_columns(pes, x, gradient, products)?;
    symmetrize(&mut hessian, x.len());
    Ok(hessian)
}

/// [`invariant_hessian`] before its symmetric part is taken. The rest is the
/// error of the products.
pub(crate) fn invariant_columns<P: Pes + ?Sized>(
    pes: &mut P,
    x: &[f64],
    gradient: &[f64],
    products: &mut u64,
) -> Result<Vec<f64>, SiError> {
    let directions = invariant_directions(x, gradient)?;
    let asked = directions.0.iter().skip(directions.1.len());
    pes.expect_products(&mut asked.map(|v| (x.to_vec(), v.clone())));
    matrix_along(directions, |v| {
        let image = pes.product(x, v)?;
        *products = products
            .checked_add(1)
            .ok_or_else(|| SiError::runtime("the HVP count overflowed"))?;
        Ok(image)
    })
}

/// [`invariant_hessian`] from any map that is linear in its direction. With a
/// zero `gradient` the rigid motions have no image.
pub(crate) fn invariant_matrix(
    x: &[f64],
    gradient: &[f64],
    product: impl FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
) -> Result<Vec<f64>, SiError> {
    let mut hessian = matrix_along(invariant_directions(x, gradient)?, product)?;
    symmetrize(&mut hessian, x.len());
    Ok(hessian)
}

/// The matrix of a linear map from its images of the basis of
/// [`invariant_directions`]. `product` gives those that are not known.
fn matrix_along(
    (basis, mut images): (Vec<Vec<f64>>, Vec<Vec<f64>>),
    mut product: impl FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
) -> Result<Vec<f64>, SiError> {
    let d = basis.len();
    for v in basis.iter().skip(images.len()) {
        let image = product(v)?;
        if image.len() != d {
            return Err(SiError::value("directional product length"));
        }
        images.push(image);
    }
    let mut hessian = vec![0.0; d * d];
    for (q, image) in basis.iter().zip(&images) {
        for a in 0..d {
            for b in 0..d {
                hessian[a * d + b] += image[a] * q[b];
            }
        }
    }
    Ok(hessian)
}

/// Upper bound on the largest curvature magnitude of `Bᵀ W B`, the
/// mass-weighted Hessian `w` restricted to the orthonormal `d × dim` basis
/// `basis` that the determinant propagates, given `‖W − W_exact‖₂ ≤ error`.
pub(crate) fn propagated_curvature(
    w: &[f64],
    error: f64,
    basis: &[f64],
    d: usize,
    dim: usize,
) -> Result<f64, SiError> {
    if w.len() != d * d || basis.len() != d * dim || error.is_nan() || error < 0.0 {
        return Err(SiError::value(
            "the propagated curvature does not match its basis",
        ));
    }
    let mut wb = vec![0.0; d * dim];
    for a in 0..d {
        for j in 0..dim {
            wb[a * dim + j] = (0..d).map(|b| w[a * d + b] * basis[b * dim + j]).sum();
        }
    }
    let mut restricted = vec![0.0; dim * dim];
    for i in 0..dim {
        for j in 0..dim {
            restricted[i * dim + j] = (0..d).map(|a| basis[a * dim + i] * wb[a * dim + j]).sum();
        }
    }
    symmetrize(&mut restricted, dim);
    let values = linalg::eigvalsh_values(&restricted, dim)?;
    let highest = crate::cold::finite_max_abs(&values)
        .ok_or_else(|| SiError::runtime("a propagated curvature eigenvalue is not finite"))?;
    let frobenius = restricted.iter().map(|v| v * v).sum::<f64>().sqrt();
    let arithmetic = rounding_gamma(2 * d + dim * dim + 2)?
        * (frobenius + w.iter().map(|v| v * v).sum::<f64>().sqrt());
    let bound = highest + error + arithmetic;
    if !bound.is_finite() {
        return Err(SiError::runtime(
            "the propagated curvature bound is not finite",
        ));
    }
    Ok(bound)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_nodes_between_every_second_one_complete_them() {
        let nodes = |first: usize, step: usize, count: usize| {
            let at: Vec<f64> = (0..count).map(|t| (first + step * t) as f64).collect();
            NodalCurvature {
                d: 2,
                q: at.iter().flat_map(|t| [*t, -t]).collect(),
                f: at.iter().flat_map(|t| [0.5 * t, 2.0 * t]).collect(),
                hessians: at.iter().map(|t| vec![*t; 4]).collect(),
                provenance: Provenance::Surface,
            }
        };
        let all = nodes(0, 1, 9);
        let (even, odd) = (nodes(0, 2, 5), nodes(1, 2, 4));
        for (made, expected) in [(even.interleaved(&odd), &all), (all.every_second(), &even)] {
            assert_eq!(made.q, expected.q);
            assert_eq!(made.f, expected.f);
            assert_eq!(made.hessians, expected.hessians);
        }
    }

    #[test]
    fn bofill_meets_the_secant_and_scales_by_powers_of_two() {
        let d = 3;
        let h = vec![2.0, 0.3, -0.1, 0.3, 1.0, 0.2, -0.1, 0.2, -0.5];
        let s = vec![0.01, -0.02, 0.005];
        let y = vec![0.03, -0.01, 0.002];
        let mut updated = h.clone();
        assert_eq!(bofill(&mut updated, &s, &y, 1.0, 1.1), Secant::Updated);
        for a in 0..d {
            let hs: f64 = (0..d).map(|b| updated[a * d + b] * s[b]).sum();
            assert!((hs - y[a]).abs() <= 1e-14, "{hs} vs {}", y[a]);
        }
        // `h → h/4`, `s → 2s`, `y → y/2`, gradients halved.
        let mut scaled: Vec<f64> = h.iter().map(|v| v / 4.0).collect();
        let s2: Vec<f64> = s.iter().map(|v| 2.0 * v).collect();
        let y2: Vec<f64> = y.iter().map(|v| v / 2.0).collect();
        assert_eq!(bofill(&mut scaled, &s2, &y2, 0.5, 0.55), Secant::Updated);
        for (a, b) in scaled.iter().zip(&updated) {
            assert_eq!(*a * 4.0, *b);
        }
    }

    #[test]
    fn bofill_keeps_the_matrix_when_the_secant_is_at_rounding() {
        let h = vec![1.0, 0.0, 0.0, 1.0];
        let s = vec![1e-3, 0.0];
        let y = vec![f64::EPSILON, 0.0];
        let mut kept = h.clone();
        assert_eq!(bofill(&mut kept, &s, &y, 1.0, 1.0), Secant::Unresolved);
        assert_eq!(kept, h);
        let mut failed = h.clone();
        assert_eq!(
            bofill(&mut failed, &s, &[f64::NAN, 0.0], 1.0, 1.0),
            Secant::Failed
        );
        assert_eq!(failed, h);
    }

    #[test]
    fn a_short_move_does_not_carry_the_noise_of_the_gradient() {
        let masses = vec![1.0, 1.0];
        let h = vec![2.0, 0.5, 0.5, -1.0];
        let force = |x: &[f64], noise: f64| {
            vec![
                1.0 + h[0] * x[0] + h[1] * x[1] + noise,
                h[2] * x[0] + h[3] * x[1] - noise,
            ]
        };
        let start = [0.1, 0.2];
        let (q, f) = NodalCurvature::weigh(&start, &force(&start, 0.0), &masses);
        let from = NodalCurvature {
            d: 2,
            q,
            f,
            hessians: vec![h.clone()],
            provenance: Provenance::Surface,
        };
        let moved = [0.1 + 1e-9, 0.2];
        let carried = |noise| {
            NodalCurvature::carried(&from, &moved, &force(&moved, noise), &masses)
                .unwrap()
                .unwrap()
        };
        let kept = carried(1e-7);
        assert_eq!(kept.hessians, vec![h.clone()]);
        assert_eq!((kept.q, kept.f), (from.q.clone(), from.f.clone()));
        assert_eq!(kept.provenance, Provenance::Carried);
        // What the noise cannot explain is curvature.
        assert_ne!(carried(1e-4).hessians, vec![h.clone()]);
    }

    /// Gradients of size 1 at the nodes of a smooth path, with `error` on top.
    fn gradients_on_a_path(panels: usize, error: impl Fn(usize) -> f64) -> Vec<f64> {
        (0..=panels)
            .flat_map(|t| {
                let c = (std::f64::consts::PI * t as f64 / panels as f64).cos();
                let e = error(t);
                [(1.5 * c).sin() + e, (-c * c).exp() - e]
            })
            .collect()
    }

    /// Errors of size 1 that differ from node to node without a pattern.
    fn jumps(t: usize) -> f64 {
        let at = (t * t * 7 + t * 13) % 31;
        (at as f64 - 15.0) / 9.0
    }

    #[test]
    fn the_gradients_of_a_path_show_their_own_noise() {
        let noise = |panels, error: &dyn Fn(usize) -> f64| {
            path_noise(&gradients_on_a_path(panels, error), 2).unwrap()
        };
        for panels in [48, 96] {
            assert!(noise(panels, &|_| 0.0) < 1e-13);
            for size in [1e-8, 1e-5] {
                let mean = (0..=panels)
                    .map(|t| 2.0 * (size * jumps(t)).powi(2))
                    .sum::<f64>()
                    / (panels + 1) as f64;
                let measured = noise(panels, &|t| size * jumps(t)) / mean.sqrt();
                assert!(
                    (0.4..=2.0).contains(&measured),
                    "{panels} {size}: {measured}"
                );
            }
            // An error without jumps looks like the surface.
            let smooth = |t: usize| {
                let c = (std::f64::consts::PI * t as f64 / panels as f64).cos();
                1e-5 * (4.0 * c).sin()
            };
            assert!(noise(panels, &smooth) < 1e-10);
        }
        // A series that still falls at its end is not noise of the size of its
        // terms: the last ones bound it.
        let steep = |panels: usize| {
            let f: Vec<f64> = (0..=panels)
                .map(|t| {
                    let c = (std::f64::consts::PI * t as f64 / panels as f64).cos();
                    1.0 / (1.0 + 4.0 * c * c)
                })
                .collect();
            path_noise(&f, 1).unwrap()
        };
        assert!(steep(24) < 1e-4, "{}", steep(24));
        assert_eq!(path_noise(&[1.0; 6], 1).unwrap(), 0.0);
    }

    #[test]
    fn a_noisy_path_needs_a_longer_move_for_a_secant() {
        let panels = 48;
        let masses = vec![1.0, 1.0];
        let path = |shift: f64| -> Vec<f64> {
            (0..=panels)
                .flat_map(|t| {
                    let c = (std::f64::consts::PI * t as f64 / panels as f64).cos();
                    [c + shift, 0.0]
                })
                .collect()
        };
        // On this surface the gradient is the position, so the Hessian is 1.
        let gradient = |shift: f64, size: f64, from: usize| -> Vec<f64> {
            path(shift)
                .iter()
                .enumerate()
                .map(|(at, x)| x + size * jumps(at / 2 + from))
                .collect()
        };
        let h = vec![1.0, 0.0, 0.0, 1.0];
        let updated = |shift: f64, size: f64| {
            let (q, f) = NodalCurvature::weigh(&path(0.0), &gradient(0.0, size, 0), &masses);
            let from = NodalCurvature {
                d: 2,
                q,
                f,
                hessians: vec![h.clone(); panels + 1],
                provenance: Provenance::Surface,
            };
            let to =
                NodalCurvature::carried(&from, &path(shift), &gradient(shift, size, 5), &masses)
                    .unwrap()
                    .unwrap();
            to.hessians.iter().filter(|now| **now != h).count()
        };
        // Errors of 1e-5 on a move of 1e-5 are ten times the fixed limit.
        assert_eq!(updated(1e-5, 1e-5), 0);
        // The same errors do not hide a move of 0.01.
        assert!(updated(1e-2, 1e-5) > panels / 2);
    }

    #[test]
    fn carried_labels_only_unmoved_nodes_with_their_source() {
        let masses = vec![1.0, 4.0];
        let path = vec![0.1, 0.2, 0.3, 0.4];
        let gradient = vec![1.0, 2.0, 3.0, 4.0];
        let from = NodalCurvature {
            d: 2,
            q: NodalCurvature::weigh(&path, &gradient, &masses).0,
            f: NodalCurvature::weigh(&path, &gradient, &masses).1,
            hessians: vec![vec![1.0, 0.0, 0.0, 2.0], vec![3.0, 0.0, 0.0, 4.0]],
            provenance: Provenance::Enclosed(vec![1e-12, 2e-12]),
        };
        let same = NodalCurvature::carried(&from, &path, &gradient, &masses)
            .unwrap()
            .unwrap();
        assert_eq!(same.provenance, Provenance::Enclosed(vec![1e-12, 2e-12]));
        let moved_path = vec![0.1, 0.2, 0.3, 0.41];
        let moved_gradient = vec![1.0, 2.0, 3.0, 4.2];
        let moved = NodalCurvature::carried(&from, &moved_path, &moved_gradient, &masses)
            .unwrap()
            .unwrap();
        assert_eq!(moved.provenance, Provenance::Carried);
        assert!(moved.is_model());
    }

    /// Keeps the pairs that were announced and those that were asked for.
    #[derive(Default)]
    struct Listener {
        announced: Vec<Vec<(Vec<f64>, Vec<f64>)>>,
        asked: Vec<(Vec<f64>, Vec<f64>)>,
    }

    impl Pes for Listener {
        fn evaluate(&mut self, _: &[f64], n_geom: usize, _: usize, _: u8) -> crate::pes::PesDeriv {
            crate::pes::PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            self.asked.push((x.to_vec(), v.to_vec()));
            Ok(v.to_vec())
        }

        fn expect_products(
            &mut self,
            pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>,
        ) -> bool {
            self.announced.push(pairs.collect());
            true
        }
    }

    #[test]
    fn the_products_of_all_invariant_hessians_are_announced_in_the_order_of_the_calls() {
        let bent = [0.0, 0.0, 0.0, 1.8, 0.1, 0.0, -0.4, 1.7, 0.2];
        let line = [0.0, 0.0, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 3.5];
        let gradient = [0.01, 0.0, 0.0, -0.01, 0.02, 0.0, 0.0, -0.02, 0.0];
        let (path, gradients) = ([bent, line].concat(), [gradient, [0.0; 9]].concat());
        let mut surface = Listener::default();
        let mut nodes = path.chunks_exact(9).zip(gradients.chunks_exact(9));
        assert!(expect_invariant_hessians(&mut surface, &mut nodes.clone()));
        let mut products = 0;
        nodes
            .try_for_each(|(x, g)| invariant_hessian(&mut surface, x, g, &mut products).map(|_| ()))
            .unwrap();
        // Three vibrations of the bent molecule and four of the line.
        assert_eq!((products, surface.asked.len()), (7, 7));
        assert_eq!(surface.announced[0], surface.asked);

        // An orbit that comes back over a geometry asks for it once.
        let masses = [1.0; 9];
        let (path, gradients) = (
            [bent, line, bent].concat(),
            [gradient, [0.0; 9], gradient].concat(),
        );
        for (molecule, count) in [(true, 7), (false, 18)] {
            let mut surface = Listener::default();
            let mut counter = CallCounter::default();
            NodalCurvature::surface(
                &mut surface,
                &masses,
                molecule,
                &path,
                &gradients,
                &mut counter,
            )
            .unwrap();
            assert_eq!(surface.asked.len(), count);
            assert_eq!(surface.announced[0], surface.asked);
        }
    }

    /// One directional jet, the same value at every column.
    struct FixedJet {
        value: Vec<f64>,
    }

    impl crate::pes::Pes for FixedJet {
        fn evaluate(&mut self, _: &[f64], n_geom: usize, _: usize, _: u8) -> crate::pes::PesDeriv {
            crate::pes::PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn directional(
            &mut self,
            _: &[f64],
            _: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            Ok(crate::pes::DirectionalProduct::quadratic(
                self.value.clone(),
                1,
                1.0,
            ))
        }
    }

    fn enclose_one(value: Vec<f64>) -> Result<NodalCurvature, SiError> {
        let mut pes = FixedJet { value };
        let mut counter = CallCounter::default();
        let curvature = NodalCurvature::enclosed(&mut pes, &[1.0], &[0.5], &[0.25], &mut counter)?;
        assert_eq!(counter.hessian, 1);
        Ok(curvature)
    }

    fn shown(result: Result<NodalCurvature, SiError>) -> String {
        match result {
            Ok(_) => "Ok".to_string(),
            Err(error) => format!("{error:?}"),
        }
    }

    /// Springs between all pairs of three atoms, away from their rest lengths.
    struct Springs;

    impl Springs {
        /// Gradient at `x` and what the Hessian there makes of `v`.
        fn at(x: &[f64], v: &[f64]) -> (Vec<f64>, Vec<f64>) {
            let (mut gradient, mut image) = (vec![0.0; 9], vec![0.0; 9]);
            for (i, j, stiffness, rest) in [(0, 1, 0.3, 1.6), (1, 2, 0.2, 1.9), (0, 2, 0.1, 3.0)] {
                let apart = |w: &[f64]| [0, 1, 2].map(|c| w[3 * i + c] - w[3 * j + c]);
                let (r, w) = (apart(x), apart(v));
                let length = dot(&r, &r).sqrt();
                let across = stiffness * (1.0 - rest / length);
                let along = (stiffness - across) * dot(&r, &w) / (length * length);
                for c in 0..3 {
                    let (force, bent) = (across * r[c], across * w[c] + along * r[c]);
                    gradient[3 * i + c] += force;
                    gradient[3 * j + c] -= force;
                    image[3 * i + c] += bent;
                    image[3 * j + c] -= bent;
                }
            }
            (gradient, image)
        }
    }

    impl Pes for Springs {
        fn evaluate(&mut self, _: &[f64], _: usize, _: usize, _: u8) -> crate::PesDeriv {
            unreachable!("only products are asked for")
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            Ok(Self::at(x, v).1)
        }
    }

    /// Rounding puts a turned line of atoms off its axis, the more the farther it is from the
    /// origin. Taken for a rotation, that would divide the error of the gradient by almost
    /// nothing. Every molecule that counts as linear needs the product, and so does one that is
    /// almost linear.
    #[test]
    fn a_line_of_atoms_is_straight_in_every_direction_and_place() -> Result<(), SiError> {
        let directions = [
            0.0, 1.0e-16, 1.0e-15, 1.0e-14, 1.0e-12, 1.0e-10, 1.0e-6, 1.0e-3, 0.5,
        ];
        for turned in directions {
            for off in [0.0, 1.0e-15, 1.0e-9, 3.0e-6, 1.0e-4] {
                for far in [0.0, 1.0, 2.0e2, 1.0e4] {
                    let (sine, cosine) = f64::sin_cos(turned);
                    let x: Vec<f64> = [(-1.7, off), (0.1, -off), (1.8, off)]
                        .iter()
                        .flat_map(|(s, off)| {
                            [
                                s * cosine + 0.3 * far,
                                s * sine + off - 0.7 * far,
                                0.6 * far,
                            ]
                        })
                        .collect();
                    let case = format!("turned by {turned:e}, off by {off:e}, {far:e} away");
                    let linear = crate::spectral::molecule_is_linear(&x, &[1.0; 9])?;
                    assert_eq!(linear, off < 1.0e-4, "{case}");
                    let (mut gradient, _) = Springs::at(&x, &x);
                    for (i, value) in gradient.iter_mut().enumerate() {
                        *value += 1.0e-6 * (((5 * i + 1) % 7) as f64 / 3.0 - 1.0);
                    }
                    let mut products = 0;
                    let hessian = invariant_hessian(&mut Springs, &x, &gradient, &mut products)?;
                    assert_eq!(products, 4, "{case}");
                    for b in 0..9 {
                        let mut one = vec![0.0; 9];
                        one[b] = 1.0;
                        for (a, exact) in Springs::at(&x, &one).1.iter().enumerate() {
                            let error = hessian[9 * a + b] - exact;
                            assert!(error.abs() < 1.0e-5, "{case}: {error:e}");
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn enclosed_refuses_a_directional_product_of_the_wrong_length() {
        for value in [Vec::new(), vec![2.0, 2.0]] {
            let refused = enclose_one(value);
            match &refused {
                Err(SiError::Value(message)) => assert_eq!(message, "directional product length"),
                _ => panic!(
                    "a directional product of the wrong length must be SiError::Value, got {}",
                    shown(refused)
                ),
            }
        }
    }

    #[test]
    fn enclosed_refuses_a_hessian_that_is_not_finite() {
        for value in [f64::INFINITY, f64::NAN] {
            let refused = enclose_one(vec![value]);
            match &refused {
                Err(SiError::Runtime(message)) => {
                    assert_eq!(message, "a nodal Hessian or its error bound is not finite")
                }
                _ => panic!(
                    "a nodal Hessian that is not finite must be SiError::Runtime, got {}",
                    shown(refused)
                ),
            }
        }
    }

    #[test]
    fn enclosed_refuses_an_error_bound_that_is_not_finite() {
        // The entry is finite, but its square overflows the Frobenius norm.
        let refused = enclose_one(vec![f64::MAX]);
        match &refused {
            Err(SiError::Runtime(message)) => {
                assert_eq!(message, "a nodal Hessian or its error bound is not finite")
            }
            _ => panic!(
                "an error bound that is not finite must be SiError::Runtime, got {}",
                shown(refused)
            ),
        }
    }

    #[test]
    fn enclosed_pins_the_hessian_entry_and_its_error_bound() -> Result<(), SiError> {
        let nodal = enclose_one(vec![2.0])?;
        assert_eq!(nodal.hessians[0][0].to_bits(), 2.0_f64.to_bits());
        assert_eq!(nodal.q[0].to_bits(), 0.5_f64.to_bits());
        assert_eq!(nodal.f[0].to_bits(), 0.25_f64.to_bits());
        // Mass 1, product 2, one operation at scale 1.
        // The error bound is eps + 2 * gamma_5, gamma_5 = 5 eps / (1 - 5 eps).
        let Provenance::Enclosed(errors) = &nodal.provenance else {
            panic!("enclosed provenance, got {:?}", nodal.provenance);
        };
        assert_eq!(errors[0].to_bits(), 0x3ce6000000000006);
        Ok(())
    }
}
