//! Directional jets of a gradient-only surface from central differences.
//!
//! A surface reached through a force callback (rgpot, an electronic
//! structure code) returns energies and gradients only. [`FdJetPes`] wraps
//! any such [`Pes`] and answers [`Pes::directional`] and [`Pes::product`] from
//! batched gradient stencils, so the multidimensional engines run on it
//! unchanged. The jets are differences, not dual numbers: their bar is the
//! measured gap between the step `t` and step `2t` stencils plus the
//! rounding of the gradient differences, which estimates the truncation and
//! rounding error but does not enclose noise in the surface itself.
//!
//! The Hessians behind [`Pes::product`] are central differences at step `h`.
//! [`HessianStepPair`] serves the same Hessians at step `2h`, so a rate can be
//! formed twice and the gap between the two carried into its bar. The wrapper
//! reports no directional second derivative, so Hessian products, the saddle
//! modes included, are taken from those two caches.

use std::collections::HashMap;

use crate::error::{FdJetRefusal, SiError};
use crate::pes::{DirectionalProduct, Pes, PesDeriv};

/// `ops` of a jet whose `scale` is already an absolute bar: `2^52 eps = 1`,
/// so [`DirectionalProduct::roundoff`] returns `scale`.
const BAR_OPS: u64 = 1 << 52;

/// Stencil offsets in units of the step, the centre last.
const OFFSETS: [f64; 7] = [-4.0, -2.0, -1.0, 1.0, 2.0, 4.0, 0.0];

/// A surface whose Hessians are differences at a step `h` that it can also
/// serve at `2h`.
pub trait HessianStepPair: Pes {
    /// Serve every later Hessian and Hessian product at step `2h` (`true`)
    /// or `h` (`false`).
    fn serve_doubled_step(&mut self, doubled: bool);
}

fn refuse(r: FdJetRefusal) -> SiError {
    SiError::fd_jet(r)
}

fn key(row: &[f64]) -> Vec<u64> {
    row.iter().map(|v| v.to_bits()).collect()
}

/// The product of `factors`, or `None` when it overflows `usize`.
fn checked_len(factors: &[usize]) -> Option<usize> {
    factors.iter().try_fold(1_usize, |a, f| a.checked_mul(*f))
}

/// `len` NaNs, or a single NaN when `len` is `None` or the allocator
/// refuses it, so the answer is never mistaken for finite data.
fn nan_answer(len: Option<usize>) -> Vec<f64> {
    let mut out = Vec::new();
    match len {
        Some(n) if out.try_reserve_exact(n).is_ok() => {
            out.resize(n, f64::NAN);
            out
        }
        _ => vec![f64::NAN],
    }
}

/// Finite-difference jets over a gradient surface with `n_dof` coordinates
/// per geometry.
pub struct FdJetPes<P> {
    pub inner: P,
    n_dof: usize,
    /// Displacement length `t` of the directional stencil, in the units of
    /// the coordinates.
    step: f64,
    /// Displacement `h` of the central-difference Hessian behind
    /// [`Pes::product`].
    hessian_step: f64,
    hessians: HashMap<Vec<u64>, Vec<f64>>,
    doubled_hessians: HashMap<Vec<u64>, Vec<f64>>,
    doubled: bool,
    prepared_only: bool,
    refusal: Option<SiError>,
    gradients: u64,
    largest_bar: f64,
    largest_step_gap: f64,
}

impl<P: Pes> FdJetPes<P> {
    pub fn new(inner: P, n_dof: usize, step: f64, hessian_step: f64) -> Result<Self, SiError> {
        if n_dof == 0
            || checked_len(&[2, n_dof, n_dof]).is_none()
            || !(step.is_finite() && step > 0.0 && hessian_step.is_finite() && hessian_step > 0.0)
        {
            return Err(refuse(FdJetRefusal::Settings));
        }
        Ok(Self {
            inner,
            n_dof,
            step,
            hessian_step,
            hessians: HashMap::new(),
            doubled_hessians: HashMap::new(),
            doubled: false,
            prepared_only: false,
            refusal: None,
            gradients: 0,
            largest_bar: 0.0,
            largest_step_gap: 0.0,
        })
    }

    /// Answer Hessians and products only at geometries passed to
    /// [`Self::prepare`]; any other geometry is a
    /// [`FdJetRefusal::CacheMiss`] and the inner surface is not called.
    pub fn prepared_only(mut self) -> Self {
        self.prepared_only = true;
        self
    }

    /// Forms the Hessian at the served step of every geometry of `xs` not
    /// yet cached, in one batched inner call, and returns how many it formed.
    /// This is the fallible entry point: a caller runs it before a solve that
    /// reaches the surface through [`Pes::evaluate`], which cannot return an
    /// error.
    pub fn prepare(&mut self, xs: &[f64]) -> Result<usize, SiError> {
        self.geometries(xs, xs.len() / self.n_dof, self.n_dof)?;
        self.form_hessians(xs, self.doubled)
    }

    /// The first refusal met by a call without an error channel since the
    /// last take. That call was answered with NaN blocks.
    pub fn take_refusal(&mut self) -> Option<SiError> {
        self.refusal.take()
    }

    /// Gradient evaluations requested from the inner surface, cached or not.
    pub fn gradients(&self) -> u64 {
        self.gradients
    }

    /// Hessians formed at step `h`.
    pub fn hessians(&self) -> usize {
        self.hessians.len()
    }

    /// Hessians formed at step `2h`.
    pub fn doubled_hessians(&self) -> usize {
        self.doubled_hessians.len()
    }

    /// Largest jet bar returned so far.
    pub fn largest_bar(&self) -> f64 {
        self.largest_bar
    }

    /// Largest `|H_h − H_2h|` entry over the geometries formed at both steps.
    pub fn largest_step_gap(&self) -> f64 {
        self.largest_step_gap
    }

    fn geometries(&self, xs: &[f64], n_geom: usize, n_dof: usize) -> Result<usize, SiError> {
        if n_dof != self.n_dof || n_geom == 0 || checked_len(&[n_geom, n_dof]) != Some(xs.len()) {
            return Err(refuse(FdJetRefusal::Shape {
                expected_dof: self.n_dof,
                n_dof,
                n_geom,
                len: xs.len(),
            }));
        }
        Ok(n_geom)
    }

    fn shape(&self, n_geom: usize, len: usize) -> SiError {
        refuse(FdJetRefusal::Shape {
            expected_dof: self.n_dof,
            n_dof: self.n_dof,
            n_geom,
            len,
        })
    }

    fn batch_gradients(&mut self, xs: &[f64]) -> Result<Vec<f64>, SiError> {
        let n = xs.len() / self.n_dof;
        let out = self.inner.evaluate(xs, n, self.n_dof, 1);
        self.gradients += n as u64;
        let g = out.gradient.ok_or_else(|| {
            refuse(FdJetRefusal::InnerGradient {
                expected: xs.len(),
                found: None,
            })
        })?;
        if g.len() != xs.len() {
            return Err(refuse(FdJetRefusal::InnerGradient {
                expected: xs.len(),
                found: Some(g.len()),
            }));
        }
        if g.iter().any(|v| !v.is_finite()) {
            return Err(refuse(FdJetRefusal::NonFinite {
                stage: std::borrow::Cow::Borrowed("inner_gradient"),
            }));
        }
        Ok(g)
    }

    fn cache(&self, doubled: bool) -> &HashMap<Vec<u64>, Vec<f64>> {
        if doubled {
            &self.doubled_hessians
        } else {
            &self.hessians
        }
    }

    /// Fills the cache at step `h` (or `2h` when `doubled`) for every
    /// geometry of `x` not yet in it, with one batched call over all their
    /// displacements.
    fn form_hessians(&mut self, x: &[f64], doubled: bool) -> Result<usize, SiError> {
        let d = self.n_dof;
        let h = if doubled {
            2.0 * self.hessian_step
        } else {
            self.hessian_step
        };
        let mut missing: Vec<&[f64]> = Vec::new();
        for row in x.chunks(d) {
            if !self.cache(doubled).contains_key(&key(row)) && !missing.contains(&row) {
                missing.push(row);
            }
        }
        if missing.is_empty() {
            return Ok(0);
        }
        let width = checked_len(&[missing.len(), 2, d, d])
            .ok_or_else(|| self.shape(missing.len(), x.len()))?;
        let mut xs = Vec::with_capacity(width);
        for row in &missing {
            for axis in 0..d {
                for sign in [1.0, -1.0] {
                    let mut p = row.to_vec();
                    p[axis] += sign * h;
                    xs.extend_from_slice(&p);
                }
            }
        }
        let g = self.batch_gradients(&xs)?;
        let mut formed = Vec::with_capacity(missing.len());
        for m in 0..missing.len() {
            let mut hess = vec![0.0; d * d];
            for axis in 0..d {
                let plus = &g[((m * d + axis) * 2) * d..][..d];
                let minus = &g[((m * d + axis) * 2 + 1) * d..][..d];
                for r in 0..d {
                    hess[r * d + axis] = (plus[r] - minus[r]) / (2.0 * h);
                }
            }
            for r in 0..d {
                for c in (r + 1)..d {
                    let mean = 0.5 * (hess[r * d + c] + hess[c * d + r]);
                    hess[r * d + c] = mean;
                    hess[c * d + r] = mean;
                }
            }
            // Finite gradients can still overflow in the difference or the
            // symmetrizing sum; nothing of the batch is cached then.
            if hess.iter().any(|v| !v.is_finite()) {
                return Err(refuse(FdJetRefusal::NonFinite {
                    stage: std::borrow::Cow::Borrowed("hessian"),
                }));
            }
            formed.push(hess);
        }
        for (row, hess) in missing.iter().zip(formed) {
            let mut largest = self.largest_step_gap;
            if let Some(other) = self.cache(!doubled).get(&key(row)) {
                for (a, b) in hess.iter().zip(other) {
                    let gap = (a - b).abs();
                    if gap > largest {
                        largest = gap;
                    }
                }
            }
            self.largest_step_gap = largest;
            if doubled {
                self.doubled_hessians.insert(key(row), hess);
            } else {
                self.hessians.insert(key(row), hess);
            }
        }
        Ok(missing.len())
    }

    /// The served Hessian of each of the `n_geom` geometries of `x` (checked
    /// by the caller), row-major `(n_geom, n_dof, n_dof)`. Forms the missing
    /// ones unless the surface is prepared-only.
    fn hessian_blocks(&mut self, x: &[f64], n_geom: usize) -> Result<Vec<f64>, SiError> {
        let d = self.n_dof;
        if !self.prepared_only {
            self.form_hessians(x, self.doubled)?;
        }
        let width = checked_len(&[n_geom, d, d]).ok_or_else(|| self.shape(n_geom, x.len()))?;
        let mut blocks = Vec::with_capacity(width);
        for (geometry, row) in x.chunks(d).enumerate() {
            let h = self
                .cache(self.doubled)
                .get(&key(row))
                .ok_or_else(|| refuse(FdJetRefusal::CacheMiss { geometry }))?;
            blocks.extend_from_slice(h);
        }
        Ok(blocks)
    }
}

impl<P: Pes> HessianStepPair for FdJetPes<P> {
    fn serve_doubled_step(&mut self, doubled: bool) {
        self.doubled = doubled;
    }
}

impl<P: Pes> Pes for FdJetPes<P> {
    /// Hessian products are central differences. Certificate majorants stay on
    /// the trait default: they bound the inner analytic Hessian, and this
    /// product is a different operator.
    ///
    /// Values and gradients come from the inner surface. A Hessian request
    /// that cannot be answered is recorded for [`FdJetPes::take_refusal`] and
    /// answered with NaN blocks of the requested shape, not `None`: callers
    /// substitute zeros for, or unwrap, a missing Hessian, and every one of
    /// them refuses a non-finite one. A requested shape whose length
    /// overflows or cannot be allocated is answered with a single NaN.
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        if deriv < 2 {
            return self.inner.evaluate(xs, n_geom, n_dof, deriv);
        }
        let nan = |factors: &[usize]| nan_answer(checked_len(factors));
        if let Err(e) = self.geometries(xs, n_geom, n_dof) {
            self.refusal.get_or_insert(e);
            return PesDeriv {
                energy: nan(&[n_geom]),
                gradient: Some(nan(&[n_geom, n_dof])),
                hessian: Some(nan(&[n_geom, n_dof, n_dof])),
            };
        }
        let mut out = self.inner.evaluate(xs, n_geom, n_dof, 1);
        out.hessian = Some(match self.hessian_blocks(xs, n_geom) {
            Ok(blocks) => blocks,
            Err(e) => {
                self.refusal.get_or_insert(e);
                nan(&[n_geom, n_dof, n_dof])
            }
        });
        out
    }

    /// `false`: Hessian products go through [`Pes::product`] and its step-`h`
    /// and step-`2h` caches, so a step pair forms the saddle modes at both
    /// steps. [`Pes::directional`] stays available for callers that need its
    /// cubic and quartic jets.
    fn has_directional_second_derivative(&self) -> bool {
        false
    }

    fn averages_over_a_step(&self) -> bool {
        true
    }

    /// `H(x) v` from the cached central-difference Hessian of each geometry.
    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let d = self.n_dof;
        let n = self.geometries(x, x.len() / d, d)?;
        if v.len() != x.len() {
            return Err(refuse(FdJetRefusal::Shape {
                expected_dof: d,
                n_dof: d,
                n_geom: n,
                len: v.len(),
            }));
        }
        let blocks = self.hessian_blocks(x, n)?;
        let mut out = vec![0.0; x.len()];
        for (b, dir) in v.chunks(d).enumerate() {
            let h = &blocks[b * d * d..(b + 1) * d * d];
            for r in 0..d {
                out[b * d + r] = (0..d).map(|c| h[r * d + c] * dir[c]).sum();
            }
        }
        Ok(out)
    }

    /// `H v`, `D³V(v, v)` and `D⁴V(v, v, v)` from gradients at
    /// `x + s v`, `s ∈ {0, ±τ, ±2τ, ±4τ}`, `τ = t/|v|` per geometry: the
    /// fourth-order first and second differences and the second-order third
    /// difference at step `τ`. The bar is the largest gap to the same
    /// stencils at `2τ` plus the rounding of the differences.
    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        let d = self.n_dof;
        let n = self.geometries(x, x.len() / d, d)?;
        if v.len() != x.len() {
            return Err(refuse(FdJetRefusal::Shape {
                expected_dof: d,
                n_dof: d,
                n_geom: n,
                len: v.len(),
            }));
        }
        // A zero direction has zero jets and takes no step; a direction whose
        // norm or step is not finite is refused rather than read as zero.
        let taus: Vec<f64> = v
            .chunks(d)
            .map(|dir| {
                let mut scale = 0.0_f64;
                for c in dir {
                    if c.abs() > scale {
                        scale = c.abs();
                    }
                }
                if scale == 0.0 && dir.iter().all(|c| *c == 0.0) {
                    return Ok(0.0);
                }
                let norm = scale * dir.iter().map(|c| (c / scale).powi(2)).sum::<f64>().sqrt();
                let tau = self.step / norm;
                if norm.is_finite() && tau.is_finite() {
                    Ok(tau)
                } else {
                    Err(refuse(FdJetRefusal::NonFinite {
                        stage: std::borrow::Cow::Borrowed("direction"),
                    }))
                }
            })
            .collect::<Result<_, _>>()?;
        let width = checked_len(&[x.len(), OFFSETS.len()]).ok_or_else(|| self.shape(n, x.len()))?;
        let mut xs = Vec::with_capacity(width);
        for b in 0..n {
            let (row, dir) = (&x[b * d..(b + 1) * d], &v[b * d..(b + 1) * d]);
            for k in OFFSETS {
                xs.extend(row.iter().zip(dir).map(|(xi, vi)| xi + k * taus[b] * vi));
            }
        }
        let g = self.batch_gradients(&xs)?;
        let mut value = vec![0.0; x.len()];
        let mut cubic = vec![0.0; x.len()];
        let mut quartic = vec![0.0; x.len()];
        let mut bar = 0.0_f64;
        for b in 0..n {
            let tau = taus[b];
            if tau == 0.0 {
                continue;
            }
            let at = |slot: usize, r: usize| g[(b * OFFSETS.len() + slot) * d + r];
            let mut g_max = 0.0_f64;
            let mut gap_max = 0.0_f64;
            for r in 0..d {
                let (m4, m2, m1, p1, p2, p4, c) = (
                    at(0, r),
                    at(1, r),
                    at(2, r),
                    at(3, r),
                    at(4, r),
                    at(5, r),
                    at(6, r),
                );
                let h1 = (8.0 * (p1 - m1) - (p2 - m2)) / (12.0 * tau);
                let h2 = (8.0 * (p2 - m2) - (p4 - m4)) / (24.0 * tau);
                let c1 = (-p2 + 16.0 * p1 - 30.0 * c + 16.0 * m1 - m2) / (12.0 * tau * tau);
                let c2 = (-p4 + 16.0 * p2 - 30.0 * c + 16.0 * m2 - m4) / (48.0 * tau * tau);
                let q1 = ((p2 - m2) - 2.0 * (p1 - m1)) / (2.0 * tau.powi(3));
                let q2 = ((p4 - m4) - 2.0 * (p2 - m2)) / (16.0 * tau.powi(3));
                value[b * d + r] = h1;
                cubic[b * d + r] = c1;
                quartic[b * d + r] = q1;
                for gap in [(h1 - h2).abs(), (c1 - c2).abs(), (q1 - q2).abs()] {
                    if gap.is_nan() || gap > gap_max {
                        gap_max = gap;
                    }
                }
                for s in [m4, m2, m1, p1, p2, p4, c] {
                    if s.abs() > g_max {
                        g_max = s.abs();
                    }
                }
            }
            let rounding =
                64.0 * f64::EPSILON * g_max * (1.0 / tau + 1.0 / (tau * tau) + 1.0 / tau.powi(3));
            let bead_bar = gap_max + rounding;
            if bead_bar.is_nan() || bead_bar > bar {
                bar = bead_bar;
            }
        }
        if !bar.is_finite() {
            return Err(refuse(FdJetRefusal::NonFinite {
                stage: std::borrow::Cow::Borrowed("jet_bar"),
            }));
        }
        if bar > self.largest_bar {
            self.largest_bar = bar;
        }
        Ok(DirectionalProduct {
            value,
            cubic,
            quartic,
            ops: BAR_OPS,
            scale: bar,
        })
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cbe::{CbePes, CBE_TEST_LOCK};
    use crate::doublewell::DoubleWell;

    fn within(fd: &[f64], exact: &[f64], bar: f64, what: &str) {
        assert_eq!(fd.len(), exact.len(), "{what}");
        for (i, (a, b)) in fd.iter().zip(exact).enumerate() {
            assert!(
                (a - b).abs() <= bar,
                "{what}[{i}]: {a:e} vs {b:e}, bar {bar:e}"
            );
        }
    }

    /// The double well with a NaN gradient beyond `x = limit`.
    struct NanBeyond {
        inner: DoubleWell,
        limit: f64,
    }

    impl Pes for NanBeyond {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let mut out = self.inner.evaluate(xs, n_geom, n_dof, deriv);
            if let Some(g) = out.gradient.as_mut() {
                for (gi, xi) in g.iter_mut().zip(xs) {
                    if *xi > self.limit {
                        *gi = f64::NAN;
                    }
                }
            }
            out
        }
    }

    fn all_nan(v: &Option<Vec<f64>>, len: usize) {
        let v = v.as_ref().expect("a NaN block, not None");
        assert_eq!(v.len(), len);
        assert!(v.iter().all(|x| x.is_nan()));
    }

    #[test]
    fn double_well_jets_match_the_analytic_jets_inside_the_bar() {
        let mut exact = DoubleWell::new(2.0);
        let mut fd = FdJetPes::new(DoubleWell::new(2.0), 1, 1e-2, 1e-4).unwrap();
        for (x, v) in [(0.7, 1.3), (-3.1, 0.4), (6.5, -2.0)] {
            let a = exact.directional(&[x], &[v]).unwrap();
            let b = fd.directional(&[x], &[v]).unwrap();
            let bar = b.roundoff() + a.roundoff();
            assert!(bar < 1e-6, "bar {bar:e}");
            within(&b.value, &a.value, bar, "value");
            within(&b.cubic, &a.cubic, bar, "cubic");
            within(&b.quartic, &a.quartic, bar, "quartic");
            let hv = fd.product(&[x], &[v]).unwrap();
            within(&hv, &a.value, 1e-6, "product");
        }
        assert_eq!(fd.hessians(), 3);
    }

    /// The inner CoupledWell has closed-form majorants. The difference
    /// product is another operator, so none of them may pass through.
    #[test]
    fn a_coupled_well_behind_difference_jets_has_no_certificate_bound() {
        use crate::doublewell::CoupledWell;
        use crate::error::{MissingBound, Uncertified};
        use crate::pes::BernsteinOrbit;
        let coeff = [0.1_f64, 0.02];
        let orbit = BernsteinOrbit {
            rho: 1.2,
            coeff: &coeff,
            k_count: 1,
            dim: 2,
            theta_star: 1.0,
            sigma: 1.0,
        };
        let mut inner = CoupledWell::new(1.0);
        assert!(inner.certified_bernstein_hessian_bound(&orbit).is_ok());
        assert!(inner.certified_real_hessian_bound(&orbit).is_ok());
        assert!(inner.coupled_well_mpfr_v0().is_ok());
        let mut fd = FdJetPes::new(CoupledWell::new(1.0), 2, 1e-2, 1e-4).unwrap();
        match fd.certified_bernstein_hessian_bound(&orbit) {
            Err(SiError::Uncertified(Uncertified::MissingBound(
                MissingBound::OrbitEllipseHvpOrHessian,
            ))) => {}
            other => panic!("expected the orbit-ellipse refusal, got {other:?}"),
        }
        match fd.certified_real_hessian_bound(&orbit) {
            Err(SiError::Uncertified(Uncertified::MissingBound(
                MissingBound::RealSegmentHessian,
            ))) => {}
            other => panic!("expected the real-segment refusal, got {other:?}"),
        }
        match fd.coupled_well_mpfr_v0() {
            Err(SiError::Uncertified(Uncertified::MissingBound(
                MissingBound::CoupledWellMpfrHvp,
            ))) => {}
            other => panic!("expected the CoupledWell HVP refusal, got {other:?}"),
        }
    }

    #[test]
    fn a_zero_direction_has_zero_jets() {
        let mut fd = FdJetPes::new(DoubleWell::new(2.0), 1, 1e-2, 1e-4).unwrap();
        let j = fd.directional(&[0.7, 1.1], &[0.0, 1.0]).unwrap();
        assert_eq!((j.value[0], j.cubic[0], j.quartic[0]), (0.0, 0.0, 0.0));
        assert!(j.value[1] != 0.0);
    }

    #[test]
    fn a_non_finite_direction_is_refused_not_read_as_zero() {
        let mut fd = FdJetPes::new(DoubleWell::new(2.0), 1, 1e-2, 1e-4).unwrap();
        for bad in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MIN_POSITIVE * f64::EPSILON,
        ] {
            match fd.directional(&[0.7, 1.1], &[1.0, bad]) {
                Err(SiError::FdJet(FdJetRefusal::NonFinite {
                    stage: std::borrow::Cow::Borrowed("direction"),
                })) => {}
                other => panic!("{bad:e}: {other:?}"),
            }
        }
    }

    /// Finite entries whose norm overflows give the finite step `t/|v| = 0`;
    /// that direction is refused on its norm, not served as zero jets.
    #[test]
    fn an_infinite_direction_norm_with_a_finite_step_is_refused() {
        let surface = Overflowing {
            a: 1.0,
            step: false,
        };
        let mut fd = FdJetPes::new(surface, 4, 1e-2, 1e-4).unwrap();
        let v = [1e308; 4];
        let norm = 1e308 * 4.0_f64.sqrt();
        assert!(!norm.is_finite() && (1e-2 / norm).is_finite());
        match fd.directional(&[0.0; 4], &v) {
            Err(SiError::FdJet(FdJetRefusal::NonFinite {
                stage: std::borrow::Cow::Borrowed("direction"),
            })) => {}
            other => panic!("{other:?}"),
        }
        assert_eq!(fd.gradients(), 0);
    }

    #[test]
    fn bad_shapes_and_steps_refuse() {
        let settings = |r: Result<FdJetPes<DoubleWell>, SiError>| match r {
            Err(SiError::FdJet(FdJetRefusal::Settings)) => {}
            Err(e) => panic!("{e:?}"),
            Ok(_) => panic!("accepted"),
        };
        settings(FdJetPes::new(DoubleWell::new(2.0), 0, 1e-2, 1e-4));
        settings(FdJetPes::new(DoubleWell::new(2.0), 1, f64::NAN, 1e-4));
        settings(FdJetPes::new(DoubleWell::new(2.0), 1, 1e-2, -1.0));
        let mut fd = FdJetPes::new(DoubleWell::new(2.0), 2, 1e-2, 1e-4).unwrap();
        match fd.directional(&[0.1, 0.2, 0.3], &[1.0, 0.0, 0.0]) {
            Err(SiError::FdJet(FdJetRefusal::Shape {
                expected_dof: 2,
                len: 3,
                ..
            })) => {}
            other => panic!("{other:?}"),
        }
        match fd.product(&[0.1, 0.2], &[1.0]) {
            Err(SiError::FdJet(FdJetRefusal::Shape {
                expected_dof: 2,
                len: 1,
                ..
            })) => {}
            other => panic!("{other:?}"),
        }
    }

    /// A Hessian request of the wrong shape neither panics nor calls the
    /// inner surface: it answers NaN blocks of the requested shape and
    /// records the typed shape refusal, which `prepare` returns directly.
    #[test]
    fn a_shape_mismatch_answers_nan_blocks_and_a_typed_refusal() {
        let mut fd = FdJetPes::new(DoubleWell::new(2.0), 2, 1e-2, 1e-4).unwrap();
        for (xs, n_geom, n_dof) in [(vec![0.1, 0.2, 0.3], 1, 3), (vec![0.1, 0.2, 0.3], 2, 2)] {
            let out = fd.evaluate(&xs, n_geom, n_dof, 2);
            assert!(out.energy.iter().all(|e| e.is_nan()));
            all_nan(&out.gradient, n_geom * n_dof);
            all_nan(&out.hessian, n_geom * n_dof * n_dof);
            match fd.take_refusal() {
                Some(SiError::FdJet(FdJetRefusal::Shape {
                    expected_dof: 2,
                    n_dof: got,
                    n_geom: g,
                    len: 3,
                })) if got == n_dof && g == n_geom => {}
                other => panic!("{other:?}"),
            }
        }
        assert_eq!(fd.gradients(), 0);
        assert!(fd.take_refusal().is_none());
        match fd.prepare(&[0.1, 0.2, 0.3]) {
            Err(SiError::FdJet(FdJetRefusal::Shape {
                expected_dof: 2,
                len: 3,
                ..
            })) => {}
            other => panic!("{other:?}"),
        }
        assert_eq!(fd.hessians(), 0);
    }

    /// Shapes whose lengths overflow `usize` are refused with typed refusals
    /// and never panic or allocate: a coordinate count whose Hessian
    /// stencil overflows is a settings refusal, and a request whose
    /// `n_geom · n_dof` overflows (including one that wraps onto the true
    /// length) is a shape refusal answered with single NaNs.
    #[test]
    fn an_overflowing_shape_is_refused_without_panic_or_allocation() {
        let half = 1_usize << (usize::BITS / 2);
        match FdJetPes::new(DoubleWell::new(2.0), half, 1e-2, 1e-4) {
            Err(SiError::FdJet(FdJetRefusal::Settings)) => {}
            Err(e) => panic!("{e:?}"),
            Ok(_) => panic!("accepted"),
        }
        let mut fd = FdJetPes::new(DoubleWell::new(2.0), 2, 1e-2, 1e-4).unwrap();
        let wraps = usize::MAX / 2 + 2;
        assert_eq!(wraps.wrapping_mul(2), 2);
        for n_geom in [wraps, usize::MAX] {
            let out = fd.evaluate(&[0.1, 0.2], n_geom, 2, 2);
            assert!(out.energy.len() == 1 && out.energy[0].is_nan());
            all_nan(&out.gradient, 1);
            all_nan(&out.hessian, 1);
            match fd.take_refusal() {
                Some(SiError::FdJet(FdJetRefusal::Shape {
                    expected_dof: 2,
                    n_dof: 2,
                    n_geom: g,
                    len: 2,
                })) if g == n_geom => {}
                other => panic!("{other:?}"),
            }
        }
        assert_eq!((fd.gradients(), fd.hessians()), (0, 0));
    }

    /// Prepared-only: a geometry outside `prepare` is a typed cache miss on
    /// both entry points, and the inner surface is not called for it.
    #[test]
    fn a_cache_miss_answers_nan_blocks_and_a_typed_refusal() {
        let mut fd = FdJetPes::new(DoubleWell::new(2.0), 1, 1e-2, 1e-4)
            .unwrap()
            .prepared_only();
        assert_eq!(fd.prepare(&[0.7, -0.3]).unwrap(), 2);
        assert_eq!(fd.prepare(&[0.7]).unwrap(), 0);
        let gradients = fd.gradients();
        let out = fd.evaluate(&[0.7, -0.3], 2, 1, 2);
        assert!(out.hessian.as_ref().unwrap().iter().all(|h| h.is_finite()));
        assert!(fd.take_refusal().is_none());
        let out = fd.evaluate(&[0.7, 1.9], 2, 1, 2);
        all_nan(&out.hessian, 2);
        assert!(out.gradient.unwrap().iter().all(|g| g.is_finite()));
        match fd.take_refusal() {
            Some(SiError::FdJet(FdJetRefusal::CacheMiss { geometry: 1 })) => {}
            other => panic!("{other:?}"),
        }
        match fd.product(&[1.9], &[1.0]) {
            Err(SiError::FdJet(FdJetRefusal::CacheMiss { geometry: 0 })) => {}
            other => panic!("{other:?}"),
        }
        assert_eq!(fd.gradients(), gradients, "no stencil after prepare");
    }

    /// A failure while forming a Hessian is a typed refusal from `prepare`
    /// and NaN blocks plus the same refusal from `evaluate`.
    #[test]
    fn a_non_finite_inner_gradient_refuses_the_hessian() {
        let surface = NanBeyond {
            inner: DoubleWell::new(2.0),
            limit: 1.0,
        };
        let mut fd = FdJetPes::new(surface, 1, 1e-2, 1e-4).unwrap();
        match fd.prepare(&[0.2, 1.0]) {
            Err(SiError::FdJet(FdJetRefusal::NonFinite {
                stage: std::borrow::Cow::Borrowed("inner_gradient"),
            })) => {}
            other => panic!("{other:?}"),
        }
        let out = fd.evaluate(&[1.0], 1, 1, 2);
        all_nan(&out.hessian, 1);
        match fd.take_refusal() {
            Some(SiError::FdJet(FdJetRefusal::NonFinite {
                stage: std::borrow::Cow::Borrowed("inner_gradient"),
            })) => {}
            other => panic!("{other:?}"),
        }
    }

    /// `V = a x₀ x₁` in two coordinates, or with `step` set, a one-coordinate
    /// surface whose gradient jumps from `-a` to `a` at the origin.
    struct Overflowing {
        a: f64,
        step: bool,
    }

    impl Pes for Overflowing {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, _deriv: u8) -> PesDeriv {
            let gradient = if self.step {
                xs.iter().map(|x| self.a.copysign(*x)).collect()
            } else {
                xs.chunks(2)
                    .flat_map(|x| [self.a * x[1], self.a * x[0]])
                    .collect()
            };
            assert_eq!(xs.len(), n_geom * n_dof);
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: Some(gradient),
                hessian: None,
            }
        }
    }

    /// Finite gradients whose central difference, or whose symmetrizing sum
    /// of two finite entries, overflows: `prepare` refuses, nothing is cached
    /// at either geometry of the batch, and `evaluate` answers NaN blocks.
    #[test]
    fn an_overflowing_difference_hessian_is_refused_before_it_is_cached() {
        let cases = [
            (
                Overflowing {
                    a: 1.5e308,
                    step: false,
                },
                2,
                vec![0.0, 0.0, 0.5, 0.5],
            ),
            (
                Overflowing {
                    a: 1.0e308,
                    step: true,
                },
                1,
                vec![0.0, 3.0],
            ),
        ];
        for (surface, d, x) in cases {
            let mut fd = FdJetPes::new(surface, d, 1e-2, 1e-4).unwrap();
            match fd.prepare(&x) {
                Err(SiError::FdJet(FdJetRefusal::NonFinite {
                    stage: std::borrow::Cow::Borrowed("hessian"),
                })) => {}
                other => panic!("d={d}: {other:?}"),
            }
            assert_eq!((fd.hessians(), fd.largest_step_gap()), (0, 0.0), "d={d}");
            let out = fd.evaluate(&x, x.len() / d, d, 2);
            all_nan(&out.hessian, x.len() * d);
            match fd.take_refusal() {
                Some(SiError::FdJet(FdJetRefusal::NonFinite {
                    stage: std::borrow::Cow::Borrowed("hessian"),
                })) => {}
                other => panic!("d={d}: {other:?}"),
            }
            match fd.product(&x[..d], &vec![1.0; d]) {
                Err(SiError::FdJet(FdJetRefusal::NonFinite {
                    stage: std::borrow::Cow::Borrowed("hessian"),
                })) => {}
                other => panic!("d={d}: {other:?}"),
            }
            assert_eq!(fd.hessians(), 0, "d={d}");
        }
    }

    /// The two routes to an existing caller. Through `evaluate`, which has no
    /// error channel, the Galerkin Jacobian is all NaN rather than the zero
    /// matrix that a missing Hessian becomes, and the cache miss stays
    /// readable. Through `product`, `two_loop` refuses with a typed error.
    #[test]
    fn an_unprepared_hessian_reaches_callers_as_a_refusal() {
        let mut fd = FdJetPes::new(DoubleWell::new(6.0), 1, 1e-2, 1e-4)
            .unwrap()
            .prepared_only();
        let beta_c = 2.0 * std::f64::consts::PI / 0.4;
        let mut counter = crate::counter::CallCounter::default();
        let m = crate::galerkin::dealias_m(4);
        let coeff = [0.0, 1.0, 0.2, 0.05];
        let got = crate::galerkin::galerkin_cc(
            &coeff,
            4,
            1.2 * beta_c,
            &[1.0],
            &mut fd,
            &mut counter,
            true,
            m,
        )
        .unwrap();
        assert!(got.residual.iter().all(|r| r.is_finite()));
        let jac = got.jac.expect("a Jacobian");
        assert!(!jac.is_empty() && jac.iter().all(|j| !j.is_finite()));
        match fd.take_refusal() {
            Some(SiError::FdJet(FdJetRefusal::CacheMiss { geometry: 0 })) => {}
            other => panic!("{other:?}"),
        }
        match crate::twoloop::two_loop(&mut fd, 1, 1.0, 0.0, 1.2 * beta_c, &mut counter) {
            Err(SiError::TwoLoop(crate::error::TwoLoopRefusal::OrbitSolveFailed { .. })) => {}
            other => panic!("{other:?}"),
        }
    }

    /// The doubled step serves `H_2h` from its own cache. On the quartic
    /// double well the central difference is exact up to rounding for a
    /// quartic, so the gap is the `h²/6 V''''` truncation term.
    #[test]
    fn the_doubled_step_serves_its_own_hessian() {
        let mut exact = DoubleWell::new(2.0);
        let mut fd = FdJetPes::new(DoubleWell::new(2.0), 1, 1e-2, 1e-2).unwrap();
        let x = [0.7];
        let fine = fd.product(&x, &[1.0]).unwrap()[0];
        fd.serve_doubled_step(true);
        let coarse = fd.product(&x, &[1.0]).unwrap()[0];
        fd.serve_doubled_step(false);
        assert_eq!(fd.product(&x, &[1.0]).unwrap()[0], fine);
        assert_eq!((fd.hessians(), fd.doubled_hessians()), (1, 1));
        let truth = exact.directional(&x, &[1.0]).unwrap().value[0];
        assert!((coarse - truth).abs() > (fine - truth).abs());
        let ratio = (coarse - truth) / (fine - truth);
        assert!((ratio - 4.0).abs() < 1e-3, "h² ratio {ratio}");
        assert_eq!(fd.largest_step_gap(), (coarse - fine).abs());
    }

    /// The saddle modes of a step pair are formed from the `h` and `2h`
    /// Hessian caches, not from the directional stencil, whose step is
    /// neither: the two spectra differ by the Hessian step error, which the
    /// step-pair bar then carries.
    #[test]
    fn the_saddle_modes_of_a_step_pair_come_from_the_step_caches() {
        let mut fd = FdJetPes::new(DoubleWell::new(2.0), 1, 1e-2, 1e-2).unwrap();
        assert!(!fd.has_directional_second_derivative());
        let saddle = [0.0];
        let modes = |fd: &mut FdJetPes<DoubleWell>| {
            crate::cbe::saddle_modes(fd, &saddle, &[1.0], crate::spectral::ExternalMotion::None)
                .unwrap()
                .values
        };
        let fine = modes(&mut fd);
        fd.serve_doubled_step(true);
        let coarse = modes(&mut fd);
        fd.serve_doubled_step(false);
        assert_eq!((fd.hessians(), fd.doubled_hessians()), (1, 1));
        let truth = DoubleWell::new(2.0)
            .directional(&saddle, &[1.0])
            .unwrap()
            .value[0];
        assert_eq!(fine, vec![fd.product(&saddle, &[1.0]).unwrap()[0]]);
        let ratio = (coarse[0] - truth) / (fine[0] - truth);
        assert!((ratio - 4.0).abs() < 1e-3, "h² ratio {ratio}");
    }

    /// Two CBE geometries in one batch against the forward-mode jets of the
    /// analytic gradient, on one library handle: a second `CbePes::open`
    /// re-initialises the shared surface state.
    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn cbe_jets_match_the_dual_number_jets_inside_the_bar() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let bytes = std::fs::read(root.join("testdata/cbe_saddle_x.f64")).expect("saddle");
        let saddle: Vec<f64> = bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().expect("f64")))
            .collect();
        let d = saddle.len();
        let mut x = saddle.clone();
        x.extend(
            saddle
                .iter()
                .enumerate()
                .map(|(i, s)| s + 0.02 * ((i as f64) * 0.7).sin()),
        );
        let v: Vec<f64> = (0..2 * d).map(|i| ((i as f64) * 1.3 + 0.2).cos()).collect();
        let exact = CbePes::open_located().expect("libcbe");
        let a = exact.directional(&x, &v).unwrap();
        let hv_exact = exact.product(&x, &v).unwrap();
        let mut fd = FdJetPes::new(exact, d, 1e-2, 1e-4).unwrap();
        let b = fd.directional(&x, &v).unwrap();
        let bar = b.roundoff() + a.roundoff();
        let scale = a.quartic.iter().map(|q| q.abs()).fold(0.0, f64::max);
        assert!(
            bar < 1e-2 * scale,
            "bar {bar:e} against quartic scale {scale:e}"
        );
        within(&b.value, &a.value, bar, "value");
        within(&b.cubic, &a.cubic, bar, "cubic");
        within(&b.quartic, &a.quartic, bar, "quartic");
        let hv = fd.product(&x, &v).unwrap();
        within(&hv, &hv_exact, 1e-6, "product");
        assert_eq!(fd.hessians(), 2);
        assert_eq!(fd.gradients(), (2 * 7 + 2 * 2 * d) as u64);
    }
}
