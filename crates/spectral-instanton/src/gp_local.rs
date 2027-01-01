//! A local Gaussian-process surface along the instanton orbit, refined by
//! true calls until `ln kappa` stops moving.
//!
//! After Laude, Calderini, Tew and Richardson, Faraday Discuss. 212, 237
//! (2018). The process is [`GpCurvaturePes`], which calls gpridge through
//! its C API for every fit, mean, Hessian action and variance; nothing here
//! is a Gaussian process. One round is:
//!
//! 1. the rate engine solves the orbit and its fluctuation determinant on
//!    the process alone, so the round costs no true call;
//! 2. the process reports its posterior variance, of the energy and of each
//!    gradient component, at the geometries of that orbit;
//! 3. every run of nodes whose standard deviation exceeds `bar / beta` (the
//!    action moves by `beta` times an energy error) gets one true energy and
//!    gradient at its most uncertain node, the process is refitted, and the
//!    variance is read again at the same nodes until none exceeds it. A node
//!    the process already holds ends the sweep: the process cannot be made
//!    surer there.
//!
//! The loop stops when no node was uncertain, or a sweep ended on a held
//! node, and the rate moved by no more than the bar since the last round.
//! A round the engine refuses (a query outside the kernel's support, a
//! continuation that finds no branch) acquires at the geometry it reached and
//! goes on. Neither test reads a referee.
//!
//! The adapters are coordinate geometry. [`LinearChart`] puts a surface of
//! `d` coordinates into the `D = 3 n_atoms` Cartesian layout the process
//! requires, flat in the orthogonal directions, and takes the answers back.

use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;

use crate::cbe::saddle_modes;
use crate::counter::CallCounter;
use crate::error::SiError;
use crate::goal_acquisition::select_rate_directed_nodes;
use crate::gpridge::{GpCurvaturePes, GpStats, GpTimers, TRAINS_SECOND_DERIVATIVES};
use crate::hill::action_tolerance;
use crate::orbit::{scan_until_slope_rises, OrbitSeed};
use crate::pes::{DirectionalProduct, Pes, PesDeriv, Phase};

/// An orthonormal affine chart `R = origin + A q` from `d` coordinates into
/// `D`. `basis` is `A`, row-major `D x d`.
#[derive(Debug, Clone)]
pub struct LinearChart {
    origin: Vec<f64>,
    basis: Vec<f64>,
    d: usize,
}

impl LinearChart {
    pub fn new(origin: Vec<f64>, basis: Vec<f64>, d: usize) -> Result<Self, SiError> {
        let big = origin.len();
        if d == 0 || big < d || basis.len() != big * d {
            return Err(SiError::value(
                "chart: basis must be D x d with D >= d >= 1",
            ));
        }
        if origin.iter().chain(&basis).any(|v| !v.is_finite()) {
            return Err(SiError::runtime("chart: a coefficient is not finite"));
        }
        let tolerance = big as f64 * f64::EPSILON;
        for a in 0..d {
            for b in 0..=a {
                let mut dot = 0.0;
                for row in 0..big {
                    dot += basis[row * d + a] * basis[row * d + b];
                }
                let want = if a == b { 1.0 } else { 0.0 };
                if (dot - want).abs() > tolerance {
                    return Err(SiError::value("chart: the columns are not orthonormal"));
                }
            }
        }
        Ok(Self { origin, basis, d })
    }

    pub fn ambient(&self) -> usize {
        self.origin.len()
    }

    pub fn reduced(&self) -> usize {
        self.d
    }

    fn lift_point(&self, q: &[f64], out: &mut Vec<f64>) {
        for (origin, row) in self.origin.iter().zip(self.basis.chunks(self.d)) {
            out.push(origin + row.iter().zip(q).map(|(b, x)| b * x).sum::<f64>());
        }
    }

    /// `A v`.
    fn lift_vector(&self, v: &[f64]) -> Vec<f64> {
        self.basis
            .chunks(self.d)
            .map(|row| row.iter().zip(v).map(|(b, x)| b * x).sum())
            .collect()
    }

    /// `A^T w`.
    fn project_vector(&self, w: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.d];
        for (row, weight) in self.basis.chunks(self.d).zip(w) {
            for (slot, b) in out.iter_mut().zip(row) {
                *slot += b * weight;
            }
        }
        out
    }

    /// `q = A^T (R - origin)`.
    fn project_point(&self, r: &[f64]) -> Vec<f64> {
        let shifted: Vec<f64> = r.iter().zip(&self.origin).map(|(x, o)| x - o).collect();
        self.project_vector(&shifted)
    }

    /// `A^T H A` for a row-major `D x D` matrix.
    fn project_matrix(&self, h: &[f64]) -> Vec<f64> {
        let big = self.ambient();
        let mut ha = vec![0.0; big * self.d];
        for (h_row, target) in h.chunks(big).zip(ha.chunks_mut(self.d)) {
            for (h_entry, basis_row) in h_row.iter().zip(self.basis.chunks(self.d)) {
                for (slot, b) in target.iter_mut().zip(basis_row) {
                    *slot += h_entry * b;
                }
            }
        }
        let mut out = vec![0.0; self.d * self.d];
        for (basis_row, ha_row) in self.basis.chunks(self.d).zip(ha.chunks(self.d)) {
            for (out_row, b) in out.chunks_mut(self.d).zip(basis_row) {
                for (slot, t) in out_row.iter_mut().zip(ha_row) {
                    *slot += b * t;
                }
            }
        }
        out
    }

    /// `A M A^T` for a row-major `d x d` matrix.
    fn lift_matrix(&self, m: &[f64]) -> Vec<f64> {
        let big = self.ambient();
        let mut out = vec![0.0; big * big];
        for i in 0..big {
            for j in 0..big {
                let mut s = 0.0;
                for a in 0..self.d {
                    for b in 0..self.d {
                        s += self.basis[i * self.d + a]
                            * m[a * self.d + b]
                            * self.basis[j * self.d + b];
                    }
                }
                out[i * big + j] = s;
            }
        }
        out
    }
}

fn map_rows(
    chart: &LinearChart,
    v: &[f64],
    f: impl Fn(&LinearChart, &[f64]) -> Vec<f64>,
    from: usize,
) -> Vec<f64> {
    if v.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for row in v.chunks(from) {
        out.extend(f(chart, row));
    }
    out
}

/// Chart coordinates are an affine slice, not the inner Cartesian frame.
const CHART_IS_NOT_A_FRAME: &str = "a chart is not a Cartesian frame";

/// The surface of `d` coordinates seen at `D` coordinates, constant along the
/// orthogonal directions of the chart: `F(R) = V(A^T (R - origin))`.
pub struct ChartedOracle<O: Pes> {
    inner: O,
    chart: LinearChart,
}

impl<O: Pes> ChartedOracle<O> {
    pub fn new(inner: O, chart: LinearChart) -> Self {
        Self { inner, chart }
    }
}

impl<O: Pes> Pes for ChartedOracle<O> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        assert_eq!(
            n_dof,
            self.chart.ambient(),
            "ChartedOracle: n_dof differs from the chart"
        );
        let mut qs = Vec::with_capacity(n_geom * self.chart.d);
        for row in xs.chunks(n_dof) {
            qs.extend(self.chart.project_point(row));
        }
        let got = self.inner.evaluate(&qs, n_geom, self.chart.d, deriv);
        let gradient = got.gradient.map(|g| {
            let mut out = Vec::with_capacity(n_geom * n_dof);
            for row in g.chunks(self.chart.d) {
                out.extend(self.chart.lift_vector(row));
            }
            out
        });
        let hessian = got.hessian.map(|h| {
            let mut out = Vec::with_capacity(n_geom * n_dof * n_dof);
            for block in h.chunks(self.chart.d * self.chart.d) {
                out.extend(self.chart.lift_matrix(block));
            }
            out
        });
        PesDeriv {
            energy: got.energy,
            gradient,
            hessian,
        }
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        if x.len() != self.chart.ambient() || v.len() != x.len() {
            return Err(SiError::value("ChartedOracle: directional length"));
        }
        let q = self.chart.project_point(x);
        let vq = self.chart.project_vector(v);
        let product = self.inner.directional(&q, &vq)?;
        let lift = |w: &[f64]| {
            if w.is_empty() {
                Vec::new()
            } else {
                self.chart.lift_vector(w)
            }
        };
        Ok(DirectionalProduct {
            value: lift(&product.value),
            cubic: lift(&product.cubic),
            quartic: lift(&product.quartic),
            ops: product.ops,
            scale: product.scale,
        })
    }

    fn set_phase(&mut self, phase: Phase) {
        self.inner.set_phase(phase);
    }

    fn spatial_dimension(&self) -> Option<usize> {
        // Ambient coordinates are the chart's embedding, not the inner frame.
        None
    }

    fn rigid_symmetry(
        &self,
        x: &[f64],
        masses: &[f64],
    ) -> Result<crate::rigid::RigidSymmetry, crate::error::SiError> {
        let _ = (x, masses);
        // Projecting the point still leaves the ambient masses, and the
        // embedding has flat directions the inner cell does not. The count
        // is not the inner count.
        Err(SiError::value(CHART_IS_NOT_A_FRAME))
    }
}

/// A `D`-coordinate surface seen at the `d` coordinates of the chart.
pub struct ChartedPes<'a, P: Pes> {
    inner: &'a mut P,
    chart: &'a LinearChart,
}

impl<'a, P: Pes> ChartedPes<'a, P> {
    pub fn new(inner: &'a mut P, chart: &'a LinearChart) -> Self {
        Self { inner, chart }
    }
}

impl<P: Pes> Pes for ChartedPes<'_, P> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        assert_eq!(
            n_dof, self.chart.d,
            "ChartedPes: n_dof differs from the chart"
        );
        let big = self.chart.ambient();
        let mut rs = Vec::with_capacity(n_geom * big);
        for row in xs.chunks(n_dof) {
            self.chart.lift_point(row, &mut rs);
        }
        let got = self.inner.evaluate(&rs, n_geom, big, deriv);
        let gradient = got
            .gradient
            .map(|g| map_rows(self.chart, &g, LinearChart::project_vector, big));
        let hessian = got
            .hessian
            .map(|h| map_rows(self.chart, &h, LinearChart::project_matrix, big * big));
        PesDeriv {
            energy: got.energy,
            gradient,
            hessian,
        }
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        if x.len() != self.chart.d || v.len() != x.len() {
            return Err(SiError::value("ChartedPes: directional length"));
        }
        let mut r = Vec::with_capacity(self.chart.ambient());
        self.chart.lift_point(x, &mut r);
        let w = self.chart.lift_vector(v);
        let product = self.inner.directional(&r, &w)?;
        let project = |u: &[f64]| {
            if u.is_empty() {
                Vec::new()
            } else {
                self.chart.project_vector(u)
            }
        };
        Ok(DirectionalProduct {
            value: project(&product.value),
            cubic: project(&product.cubic),
            quartic: project(&product.quartic),
            ops: product.ops,
            scale: product.scale,
        })
    }

    fn has_directional_second_derivative(&self) -> bool {
        self.inner.has_directional_second_derivative()
    }

    fn set_phase(&mut self, phase: Phase) {
        self.inner.set_phase(phase);
    }

    fn spatial_dimension(&self) -> Option<usize> {
        // Chart coordinates are not a Cartesian block of the inner surface.
        None
    }

    fn rigid_symmetry(
        &self,
        x: &[f64],
        masses: &[f64],
    ) -> Result<crate::rigid::RigidSymmetry, crate::error::SiError> {
        let _ = (x, masses);
        // The lift is an ambient geometry. This call has the chart masses,
        // not one mass per ambient atom, so the lifted count is not determined.
        Err(SiError::value(CHART_IS_NOT_A_FRAME))
    }
}

/// Energies and gradients remembered by geometry, so a scan that asks twice
/// for the same true point pays once. Derivative order 2 passes through.
pub struct MemoPes<'a, P: Pes> {
    inner: &'a mut P,
    seen: HashMap<Vec<u64>, (f64, Vec<f64>)>,
    pub forwarded: u64,
}

impl<'a, P: Pes> MemoPes<'a, P> {
    pub fn new(inner: &'a mut P) -> Self {
        Self {
            inner,
            seen: HashMap::new(),
            forwarded: 0,
        }
    }
}

impl<P: Pes> MemoPes<'_, P> {
    /// The values from memory, with `ask` for the points that are not in it.
    fn remembered(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
        ask: impl FnOnce(&mut P, &[f64], usize, u8) -> Result<PesDeriv, SiError>,
    ) -> Result<PesDeriv, SiError> {
        if deriv >= 2 {
            self.forwarded += n_geom as u64;
            return ask(self.inner, xs, n_geom, deriv);
        }
        let key = |row: &[f64]| -> Vec<u64> { row.iter().map(|v| v.to_bits()).collect() };
        let mut missing = Vec::new();
        let mut missing_rows = Vec::new();
        let mut queued: std::collections::HashSet<Vec<u64>> = std::collections::HashSet::new();
        for (i, row) in xs.chunks(n_dof).enumerate() {
            let k = key(row);
            if !self.seen.contains_key(&k) && queued.insert(k) {
                missing.extend_from_slice(row);
                missing_rows.push(i);
            }
        }
        if !missing_rows.is_empty() {
            let m = missing_rows.len();
            self.forwarded += m as u64;
            let got = ask(self.inner, &missing, m, 1)?;
            let gradient = got.gradient.ok_or_else(|| {
                SiError::runtime("MemoPes: the surface answered deriv 1 without a gradient")
            })?;
            for (j, row) in missing.chunks(n_dof).enumerate() {
                self.seen.insert(
                    key(row),
                    (got.energy[j], gradient[j * n_dof..(j + 1) * n_dof].to_vec()),
                );
            }
        }
        let mut energy = Vec::with_capacity(n_geom);
        let mut gradient = Vec::with_capacity(n_geom * n_dof);
        for row in xs.chunks(n_dof) {
            let (e, g) = &self.seen[&key(row)];
            energy.push(*e);
            gradient.extend_from_slice(g);
        }
        Ok(PesDeriv {
            energy,
            gradient: if deriv >= 1 { Some(gradient) } else { None },
            hessian: None,
        })
    }
}

#[deny(clippy::missing_trait_methods)]
impl<P: Pes> Pes for MemoPes<'_, P> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.remembered(xs, n_geom, n_dof, deriv, |inner, xs, n_geom, deriv| {
            Ok(inner.evaluate(xs, n_geom, n_dof, deriv))
        })
        .unwrap_or_else(|error| panic!("{error}"))
    }

    fn try_evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<PesDeriv, SiError> {
        self.remembered(xs, n_geom, n_dof, deriv, |inner, xs, n_geom, deriv| {
            inner.try_evaluate(xs, n_geom, n_dof, deriv)
        })
    }

    fn settled(&mut self, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        self.inner.settled(x)
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        self.inner.product(x, v)
    }

    fn independent_product(&mut self, x: &[f64], v: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        self.inner.independent_product(x, v)
    }

    fn check_orbit(&mut self, at: &dyn Fn(f64) -> Vec<f64>) -> Result<(), SiError> {
        self.inner.check_orbit(at)
    }

    fn lengthen_steps(&mut self, x: &[f64], v: &[f64]) -> Result<bool, SiError> {
        self.inner.lengthen_steps(x, v)
    }

    fn force_differences(
        &mut self,
        x: &[f64],
        v: &[f64],
        widths: &[f64],
    ) -> Result<Option<Vec<crate::pes::ForceDifference>>, SiError> {
        self.inner.force_differences(x, v, widths)
    }

    fn shorten_a_mixed_step(&mut self) -> Result<bool, SiError> {
        self.inner.shorten_a_mixed_step()
    }

    fn product_step(&self) -> Option<f64> {
        self.inner.product_step()
    }

    fn whole_hessian(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        self.inner.whole_hessian(x)
    }

    fn products(
        &mut self,
        points: &[f64],
        directions: &[f64],
        n_points: usize,
        n_dof: usize,
        n_directions: usize,
    ) -> Result<Vec<f64>, SiError> {
        self.inner
            .products(points, directions, n_points, n_dof, n_directions)
    }

    fn expect_products(&mut self, pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>) -> bool {
        self.inner.expect_products(pairs)
    }

    fn expect_independent_products(
        &mut self,
        pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>,
    ) -> bool {
        self.inner.expect_independent_products(pairs)
    }

    fn energies_of_product(&mut self) -> Vec<[f64; 3]> {
        self.inner.energies_of_product()
    }

    fn redraw_noise(&mut self, draw: u64) -> bool {
        self.inner.redraw_noise(draw)
    }

    fn measure_again(&mut self) {
        self.inner.measure_again();
    }

    fn measure_noisy_points(&mut self, share: f64) -> Result<bool, SiError> {
        self.inner.measure_noisy_points(share)
    }

    fn expect_hessians(
        &mut self,
        points: &mut dyn Iterator<Item = (f64, Result<Vec<f64>, SiError>)>,
        half: f64,
    ) -> Result<(), SiError> {
        self.inner.expect_hessians(points, half)
    }

    fn expect_jumps(&mut self, jumps: &[(f64, f64)]) {
        self.inner.expect_jumps(jumps);
    }

    fn noise_is_open(&self) -> bool {
        self.inner.noise_is_open()
    }

    fn products_are_smooth(&self) -> bool {
        self.inner.products_are_smooth()
    }

    fn product_noise(&self) -> Option<f64> {
        self.inner.product_noise()
    }

    fn charge_noise(&mut self, noise: f64) {
        self.inner.charge_noise(noise);
    }

    fn curvature_without_surface_calls(&self) -> bool {
        self.inner.curvature_without_surface_calls()
    }

    fn curvature_depends_on_phase(&self) -> bool {
        self.inner.curvature_depends_on_phase()
    }

    fn values_without_surface_calls(&self) -> bool {
        self.inner.values_without_surface_calls()
    }

    fn enclosed_product(
        &mut self,
        x: &[maryada::Interval],
        v: &[maryada::Interval],
    ) -> Result<crate::pes::EnclosedProduct, SiError> {
        self.inner.enclosed_product(x, v)
    }

    fn taylor_jet(
        &mut self,
        x: &[f64],
        v: &[f64],
        order: usize,
    ) -> Result<Vec<maryada::Interval>, crate::pes::TaylorRefusal> {
        self.inner.taylor_jet(x, v, order)
    }

    fn generation(&self) -> u64 {
        self.inner.generation()
    }

    fn linear_product(&self) -> bool {
        self.inner.linear_product()
    }

    fn certified_bernstein_hessian_bound(
        &mut self,
        orbit: &crate::pes::BernsteinOrbit<'_>,
    ) -> Result<f64, SiError> {
        self.inner.certified_bernstein_hessian_bound(orbit)
    }

    fn certified_real_hessian_bound(
        &mut self,
        orbit: &crate::pes::BernsteinOrbit<'_>,
    ) -> Result<f64, SiError> {
        self.inner.certified_real_hessian_bound(orbit)
    }

    fn coupled_well_mpfr_v0(&self) -> Result<f64, SiError> {
        self.inner.coupled_well_mpfr_v0()
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        self.inner.directional(x, v)
    }

    fn has_directional_second_derivative(&self) -> bool {
        self.inner.has_directional_second_derivative()
    }

    fn set_phase(&mut self, phase: Phase) {
        self.inner.set_phase(phase);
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

/// The process alone: every phase the engine sets is answered from the
/// fit, and the geometries of its last orbit batch are kept for the
/// acquisition. A non-finite answer is latched and the round fails.
pub struct SurrogateView<'a, O: Pes> {
    gp: &'a mut GpCurvaturePes<O>,
    phase: Phase,
    orbit: Vec<f64>,
    orbit_n: usize,
    failure: Option<SiError>,
    pub evaluations: u64,
    pub points: u64,
    pub products: u64,
    pub spent: std::time::Duration,
    true_curvature: bool,
    pub true_products: u64,
    calls: u64,
    budget: u64,
}

/// The payload that unwinds out of a rate engine which keeps calling the
/// surface past the round's budget. `resume_unwind` does not run the panic
/// hook, so nothing is printed; [`local_gp_rate`] turns it into
/// [`SiError::BudgetExhausted`].
struct BudgetStop;

impl<'a, O: Pes> SurrogateView<'a, O> {
    /// `budget` is the most calls (evaluations and products) the engine may
    /// make on the view before it is stopped.
    pub fn new(gp: &'a mut GpCurvaturePes<O>, budget: u64) -> Self {
        gp.set_phase(Phase::Surrogate);
        Self {
            gp,
            phase: Phase::Saddle,
            orbit: Vec::new(),
            orbit_n: 0,
            failure: None,
            evaluations: 0,
            points: 0,
            products: 0,
            spent: std::time::Duration::ZERO,
            true_curvature: false,
            true_products: 0,
            calls: 0,
            budget,
        }
    }

    fn charge(&mut self) {
        self.calls += 1;
        if self.calls > self.budget {
            std::panic::resume_unwind(Box::new(BudgetStop));
        }
    }

    /// Hessian products and second derivatives come from the true surface,
    /// each product counted; energies and gradients stay on the process.
    pub fn with_true_curvature(mut self) -> Self {
        self.true_curvature = true;
        self
    }

    fn latch(&mut self, what: &str) {
        if self.failure.is_none() {
            self.failure = Some(SiError::runtime(format!(
                "surrogate answered a non-finite {what}"
            )));
        }
    }
}

impl<O: Pes> Pes for SurrogateView<'_, O> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.charge();
        let started = std::time::Instant::now();
        let got = if self.true_curvature && deriv >= 2 {
            self.true_products += n_geom as u64;
            let asked = Instant::now();
            let got = self.gp.oracle().evaluate(xs, n_geom, n_dof, deriv);
            self.gp.timers.oracle += asked.elapsed();
            got
        } else {
            self.gp.evaluate(xs, n_geom, n_dof, deriv)
        };
        self.spent += started.elapsed();
        self.evaluations += 1;
        self.points += n_geom as u64;
        let bad = got.energy.iter().any(|v| !v.is_finite())
            || got.gradient.iter().flatten().any(|v| !v.is_finite())
            || got.hessian.iter().flatten().any(|v| !v.is_finite());
        if bad {
            self.latch("value");
        }
        if self.phase == Phase::Orbit && deriv >= 1 {
            self.orbit = xs.to_vec();
            self.orbit_n = n_geom;
        }
        got
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        self.charge();
        let started = std::time::Instant::now();
        let product = if self.true_curvature {
            self.true_products += 1;
            let asked = Instant::now();
            let product = self.gp.oracle().directional(x, v);
            self.gp.timers.oracle += asked.elapsed();
            product?
        } else {
            self.gp.directional(x, v)?
        };
        self.spent += started.elapsed();
        self.products += 1;
        if product.value.iter().any(|w| !w.is_finite()) {
            self.latch("directional product");
        }
        Ok(product)
    }

    fn has_directional_second_derivative(&self) -> bool {
        self.gp.has_directional_second_derivative()
    }

    fn set_phase(&mut self, phase: Phase) {
        self.phase = phase;
    }

    fn spatial_dimension(&self) -> Option<usize> {
        self.gp.spatial_dimension()
    }

    fn periodic(&self) -> bool {
        self.gp.periodic()
    }

    fn rigid_symmetry(
        &self,
        x: &[f64],
        masses: &[f64],
    ) -> Result<crate::rigid::RigidSymmetry, crate::error::SiError> {
        self.gp.rigid_symmetry(x, masses)
    }
}

/// A true energy and gradient batch the true engine evaluated on the orbit.
struct TrueBatch {
    xs: Vec<f64>,
    n: usize,
    energy: Vec<f64>,
    gradient: Vec<f64>,
}

/// The true surface, for one validation pass: every call the engine makes is
/// answered by the oracle and counted, and the first and last orbit batches
/// are kept so a failed pass can add its true points to the fit.
pub struct TrueView<'a, O: Pes> {
    gp: &'a mut GpCurvaturePes<O>,
    phase: Phase,
    failure: Option<SiError>,
    first: Option<TrueBatch>,
    last: Option<TrueBatch>,
    pub forces: u64,
    pub products: u64,
    calls: u64,
    budget: u64,
}

impl<'a, O: Pes> TrueView<'a, O> {
    /// `budget` is the most calls (evaluations and products) the pass may make.
    pub fn new(gp: &'a mut GpCurvaturePes<O>, budget: u64) -> Self {
        Self {
            gp,
            phase: Phase::Saddle,
            failure: None,
            first: None,
            last: None,
            forces: 0,
            products: 0,
            calls: 0,
            budget,
        }
    }

    fn charge(&mut self) {
        self.calls += 1;
        if self.calls > self.budget {
            std::panic::resume_unwind(Box::new(BudgetStop));
        }
    }

    fn latch(&mut self, what: &str) {
        if self.failure.is_none() {
            self.failure = Some(SiError::runtime(format!(
                "true surface answered a non-finite {what}"
            )));
        }
    }
}

impl<O: Pes> Pes for TrueView<'_, O> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.charge();
        let asked = Instant::now();
        let got = self.gp.oracle().evaluate(xs, n_geom, n_dof, deriv);
        self.gp.timers.oracle += asked.elapsed();
        if deriv >= 1 {
            self.forces += n_geom as u64;
        }
        if deriv >= 2 {
            self.products += n_geom as u64;
        }
        let bad = got.energy.iter().any(|v| !v.is_finite())
            || got.gradient.iter().flatten().any(|v| !v.is_finite())
            || got.hessian.iter().flatten().any(|v| !v.is_finite());
        if bad {
            self.latch("value");
        } else if self.phase == Phase::Orbit && deriv >= 1 {
            if let Some(gradient) = &got.gradient {
                let batch = TrueBatch {
                    xs: xs.to_vec(),
                    n: n_geom,
                    energy: got.energy.clone(),
                    gradient: gradient.clone(),
                };
                if self.first.is_none() {
                    self.first = Some(TrueBatch {
                        xs: batch.xs.clone(),
                        n: batch.n,
                        energy: batch.energy.clone(),
                        gradient: batch.gradient.clone(),
                    });
                }
                self.last = Some(batch);
            }
        }
        got
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        self.charge();
        let asked = Instant::now();
        let product = self.gp.oracle().directional(x, v);
        self.gp.timers.oracle += asked.elapsed();
        let product = product?;
        self.products += 1;
        if product.value.iter().any(|w| !w.is_finite()) {
            self.latch("directional product");
        }
        Ok(product)
    }

    fn has_directional_second_derivative(&self) -> bool {
        self.gp.oracle_has_directional_second_derivative()
    }

    fn set_phase(&mut self, phase: Phase) {
        self.phase = phase;
        self.gp.oracle().set_phase(phase);
    }

    fn spatial_dimension(&self) -> Option<usize> {
        self.gp.spatial_dimension()
    }

    fn periodic(&self) -> bool {
        self.gp.periodic()
    }

    fn rigid_symmetry(
        &self,
        x: &[f64],
        masses: &[f64],
    ) -> Result<crate::rigid::RigidSymmetry, crate::error::SiError> {
        self.gp.rigid_symmetry(x, masses)
    }
}

/// True gradients on the amplitude ladder of two-cosine orbits along the
/// saddle's unstable mode, until the true action slope rises: the first true
/// points of the process. `pes` answers the saddle phase from the saddle
/// quadratic and the orbit phase from the true surface. Returns the rungs
/// scanned.
pub fn seed_from_mode_scan<P: Pes>(
    pes: &mut P,
    x_ts: &[f64],
    masses: &[f64],
    beta: f64,
) -> Result<usize, SiError> {
    let mut counter = CallCounter::default();
    pes.set_phase(Phase::Saddle);
    let motion = if x_ts.len() >= 3 && x_ts.len() % 3 == 0 {
        crate::spectral::ExternalMotion::Molecule {
            linear: crate::spectral::molecule_is_linear(x_ts, masses)?,
        }
    } else {
        crate::spectral::ExternalMotion::None
    };
    let modes = saddle_modes(pes, x_ts, masses, motion)?;
    let curvature = pes.directional(x_ts, &modes.mode)?;
    if curvature.value.len() != modes.mode.len() {
        return Err(SiError::value("the saddle product does not match the mode"));
    }
    let mut rayleigh = 0.0;
    for (component, slope) in modes.mode.iter().zip(&curvature.value) {
        rayleigh += component * slope;
    }
    let seed = OrbitSeed::Saddle {
        x_ts,
        rayleigh,
        mode: &modes.mode,
    };
    scan_until_slope_rises(&seed, masses, beta, pes, &mut counter, action_tolerance())
}

/// Where the fluctuation curvature of a solve comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CurvatureSource {
    /// The process, in every round.
    Process,
    /// True Hessian products, in every round.
    True,
    /// The process until the loop settles, then true Hessian products until a
    /// solve leaves no node uncertain.
    FinalTrue,
}

impl CurvatureSource {
    fn name(self) -> &'static str {
        match self {
            CurvatureSource::Process => "process",
            CurvatureSource::True => "true",
            CurvatureSource::FinalTrue => "final-true",
        }
    }
}

/// A rate may rest on the process's Hessians only if the model was fitted to
/// second derivatives. `trained` says whether it was. The process's
/// energies and gradients carry a variance the loop acquires against; its
/// Hessians do not, so a loop that settles on them settles on nothing.
pub fn require_trained_curvature(source: CurvatureSource, trained: bool) -> Result<(), SiError> {
    if source == CurvatureSource::Process && !trained {
        return Err(SiError::UntrainedCurvature {
            source: source.name().into(),
        });
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
pub struct LocalGpOptions {
    /// Bar on `ln kappa`, for the variance test and the change test.
    pub bar: f64,
    /// Rounds after which the loop returns unconverged.
    pub max_rounds: usize,
    /// Variance sweeps per round before the round gives up.
    pub max_sweeps: usize,
    pub curvature: CurvatureSource,
    /// Inverse temperature, `hbar = 1`.
    pub beta: f64,
    /// Most surrogate calls (evaluations plus Hessian products) one round's
    /// solve may make. A solve that spends it is stopped and the loop
    /// returns [`SiError::BudgetExhausted`].
    pub round_budget: u64,
    /// Which variance the sweep compares with the energy bar.
    pub acquisition: AcquisitionCriterion,
    /// Validation passes against the true engine that may fail before the
    /// loop returns [`SiError::ValidationRefused`]. At least one.
    pub max_validations: usize,
}

/// The variance of a node that the acquisition sweep compares with the energy
/// bar `bar / beta`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum AcquisitionCriterion {
    /// The larger of the energy variance (energy^2) and every gradient
    /// component variance (energy^2 per length^2). The two are in different
    /// units, so this is not a statement about the energy error; it is the
    /// criterion under which the hybrid held the bar on H + CH4 at 300 K, and
    /// it stays the default until [`AcquisitionCriterion::EnergyScale`] has
    /// been shown on every row.
    #[default]
    Conservative,
    /// The energy variance plus the variance of the energy increment a
    /// gradient error causes over the step to a neighbouring node, in
    /// energy^2 and independent of the length unit.
    EnergyScale,
    /// The standard deviation of the orbit action under the joint posterior
    /// covariance of the node energies, compared with `bar` itself. The
    /// action is taken as the trapezoid sum of the node energies over the
    /// half orbit, times two. Nodes are bought greedily by the drop in that
    /// variance their energy and gradient cause, so a node whose error does
    /// not reach the rate is left alone. The variance is the latent one at
    /// fixed hyperparameters and leaves out the fluctuation factor. It needs
    /// `gpr_model_posterior_covariance_batch_checked` (gpridge C ABI 1.27).
    RateDirected,
}

/// Trapezoid weights of `n` nodes over a half orbit, scaled so the sum of
/// `weight * energy` is the potential part of the action over `beta`.
fn orbit_action_weights(n: usize, beta: f64) -> Vec<f64> {
    if n < 2 {
        return vec![beta; n];
    }
    let interior = beta / (n - 1) as f64;
    let mut weights = vec![interior; n];
    weights[0] = 0.5 * interior;
    weights[n - 1] = 0.5 * interior;
    weights
}

#[derive(Debug, Clone)]
pub struct LocalGpRound {
    /// The rate of a round whose fluctuation curvature was true. `None` when
    /// the engine refused, or when the curvature came from the process.
    pub ln_kappa: Option<f64>,
    /// The rate of a round on the process's own Hessians: a diagnostic of
    /// where the loop would have stopped, never a result.
    pub untrained_ln_kappa: Option<f64>,
    /// The round's fluctuation curvature came from true products.
    pub true_curvature: bool,
    /// The variance sweep stopped on a node the process already holds.
    pub floor: bool,
    /// Why the engine returned no rate on the process as it stood.
    pub refusal: Option<String>,
    pub nodes: usize,
    /// Largest posterior energy standard deviation over the orbit nodes.
    pub max_sigma: f64,
    pub acquired: usize,
    pub true_gradients: u64,
    pub observations: u64,
    pub fits: u64,
    pub wall_s: f64,
    /// Time in each kind of gpridge or true call during the round.
    pub timers: GpTimers,
    /// What the round spent outside those calls: the rate engine's own work
    /// (orbit solve, determinant) and the acquisition bookkeeping.
    pub engine_s: f64,
}

/// One validation pass: the true engine, started at the orbit the surrogate
/// settled on, corrects it and recomputes `ln kappa`.
#[derive(Debug, Clone)]
pub struct LocalGpValidation {
    /// The surrogate's settled rate the pass is checked against.
    pub hybrid: f64,
    /// The true engine's rate, `None` when it refused.
    pub validated: Option<f64>,
    /// `|hybrid - validated|`.
    pub gap: Option<f64>,
    pub passed: bool,
    /// True gradient points the pass evaluated (energies and gradients).
    pub true_forces: u64,
    /// True Hessian products the pass evaluated: directional products and
    /// the points of any second-derivative evaluation.
    pub true_products: u64,
    /// Observations the failed pass added to the fit.
    pub added: usize,
    /// Why the true engine returned no rate.
    pub refusal: Option<String>,
    pub wall_s: f64,
}

#[derive(Debug, Clone)]
pub struct LocalGpReport {
    /// Set only by a validation pass that agreed with the settled surrogate
    /// rate to within the bar: the true engine's own rate. Never the
    /// surrogate's unchecked rate and never from the process's Hessians.
    pub ln_kappa: Option<f64>,
    /// The surrogate rate of the last true-curvature round that acquired
    /// nothing after it: the rate a validation pass checked, or, in a loop
    /// that ended unconverged, one no pass has checked.
    pub hybrid_ln_kappa: Option<f64>,
    pub converged: bool,
    pub validations: Vec<LocalGpValidation>,
    pub rounds: Vec<LocalGpRound>,
    pub stats: GpStats,
    /// True Hessian products the rounds asked for, when the curvature is not the process's.
    pub true_products: u64,
    /// Time in each kind of gpridge or true call over the whole loop.
    pub timers: GpTimers,
}

/// Indices of the largest variance in each contiguous run of nodes whose
/// standard deviation exceeds `sigma`.
fn run_maxima(variance: &[f64], sigma: f64) -> Vec<usize> {
    let limit = sigma * sigma;
    let mut picks = Vec::new();
    let mut best: Option<usize> = None;
    for (i, &v) in variance.iter().enumerate() {
        if v > limit {
            best = match best {
                Some(b) if variance[b] >= v => Some(b),
                _ => Some(i),
            };
        } else if let Some(b) = best.take() {
            picks.push(b);
        }
    }
    if let Some(b) = best {
        picks.push(b);
    }
    picks
}
/// The larger of the energy variance and every gradient-component variance of
/// each node. The energy variance is in energy^2 and a gradient variance in
/// energy^2 per length^2, so the maximum is not a quantity in either unit; it
/// is [`AcquisitionCriterion::Conservative`].
fn conservative_variance(
    n: usize,
    d: usize,
    energy_variance: &[f64],
    gradient_variance: &[f64],
) -> Vec<f64> {
    let mut variance = Vec::with_capacity(n);
    for (i, &energy) in energy_variance.iter().enumerate() {
        let mut largest = energy;
        for &component in &gradient_variance[i * d..(i + 1) * d] {
            if component > largest {
                largest = component;
            }
        }
        variance.push(largest);
    }
    variance
}

/// The variance of the error in the energy at each orbit node, in energy^2.
///
/// ln kappa moves by beta times an energy error, so the nodes are judged by
/// an energy variance against the energy bar bar / beta. A gradient variance
/// is in energy^2 per length^2 and enters that comparison only through the
/// step it acts over: a gradient error `dg` at a node moves the energy
/// increment to a neighbouring node by `dg . dx`, whose variance, the
/// components being independent, is the sum over the components of the
/// gradient variance times the squared step. The energy variance of the node
/// and the larger of its two increments are independent errors in the energy
/// scale, so they add. A single node has no neighbour and no increment.
fn energy_scale_variance(
    nodes: &[f64],
    n: usize,
    d: usize,
    energy_variance: &[f64],
    gradient_variance: &[f64],
) -> Vec<f64> {
    let increment = |i: usize, j: usize| -> f64 {
        let mut total = 0.0;
        for c in 0..d {
            let step = nodes[j * d + c] - nodes[i * d + c];
            total += gradient_variance[i * d + c] * step * step;
        }
        total
    };
    let mut scaled = Vec::with_capacity(n);
    for (i, &energy) in energy_variance.iter().enumerate() {
        let mut across = 0.0;
        if i > 0 {
            across = increment(i, i - 1);
        }
        if i + 1 < n {
            let forward = increment(i, i + 1);
            if forward > across {
                across = forward;
            }
        }
        scaled.push(energy + across);
    }
    scaled
}

/// Refine `gp` until `solve` reports a `ln kappa` that further true points
/// no longer move, then check that rate against the true engine.
///
/// `seed` gives the process its first true points (the saddle is already in
/// it). `solve` runs the rate engine on the view and returns `ln kappa`.
///
/// A settled loop is not converged. `validate` runs the true engine on a
/// [`TrueView`], started at the orbit the settled round solved, and returns
/// its `ln kappa`. The loop reports `converged` only if that rate is within
/// `bar` of the surrogate's, and then reports the true engine's rate. A pass
/// that disagrees, or that the engine refuses, adds the true points it
/// evaluated on the orbit to the fit, and the loop goes on. After
/// `max_validations` failed passes it returns [`SiError::ValidationRefused`]; a
/// pass that spends the round budget returns [`SiError::BudgetExhausted`].
pub fn local_gp_rate<O: Pes>(
    gp: &mut GpCurvaturePes<O>,
    options: LocalGpOptions,
    seed: impl FnOnce(&mut GpCurvaturePes<O>) -> Result<(), SiError>,
    mut solve: impl FnMut(&mut SurrogateView<'_, O>) -> Result<f64, SiError>,
    mut validate: impl FnMut(&mut TrueView<'_, O>) -> Result<f64, SiError>,
) -> Result<LocalGpReport, SiError> {
    let LocalGpOptions {
        bar,
        max_rounds,
        max_sweeps,
        curvature,
        beta,
        round_budget,
        acquisition,
        max_validations,
    } = options;
    if !(bar.is_finite() && bar > 0.0 && beta.is_finite() && beta > 0.0) {
        return Err(SiError::value(
            "local gp: bar and beta must be positive and finite",
        ));
    }
    if round_budget == 0 {
        return Err(SiError::value(
            "local gp: the round budget must be at least one call",
        ));
    }
    if max_validations == 0 {
        return Err(SiError::value(
            "local gp: max_validations must be at least one",
        ));
    }
    require_trained_curvature(curvature, TRAINS_SECOND_DERIVATIVES)?;
    let sigma = bar / beta;
    let d = gp.n_dof();
    seed(gp)?;
    let mut rounds: Vec<LocalGpRound> = Vec::new();
    let mut true_products = 0u64;
    let mut final_stage = false;
    let mut previous: Option<f64> = None;
    let mut trusted: Option<f64> = None;
    let mut validations: Vec<LocalGpValidation> = Vec::new();
    for _ in 0..max_rounds {
        let started = Instant::now();
        let timers_before = gp.timers;
        let mut view = SurrogateView::new(gp, round_budget);
        let true_round = curvature == CurvatureSource::True
            || (curvature == CurvatureSource::FinalTrue && final_stage);
        if true_round {
            view = view.with_true_curvature();
        }
        let outcome = match catch_unwind(AssertUnwindSafe(|| solve(&mut view))) {
            Ok(outcome) => outcome,
            Err(payload) if payload.is::<BudgetStop>() => {
                return Err(SiError::BudgetExhausted {
                    what: std::borrow::Cow::Borrowed("surrogate calls in one round"),
                    spent: view.calls,
                    limit: round_budget,
                });
            }
            Err(_) => return Err(SiError::runtime("local gp: the surrogate solve panicked")),
        };
        let failure = view.failure.take();
        let nodes = std::mem::take(&mut view.orbit);
        let n = view.orbit_n;
        let (evaluations, points, products, spent) =
            (view.evaluations, view.points, view.products, view.spent);
        true_products += view.true_products;
        drop(view);
        if let Some(failure) = failure {
            return Err(failure);
        }
        let (solved, unsupported, refusal) = match outcome {
            Ok(value) if value.is_finite() => (Some(value), None, None),
            Ok(_) => return Err(SiError::runtime("local gp: ln kappa is not finite")),
            Err(SiError::OutsidePredictionSupport(point)) if point.len() == d => (
                None,
                Some(point),
                Some("outside kernel support".to_string()),
            ),
            Err(error) if is_recorded_refusal(&error) => (None, None, Some(error.to_string())),
            Err(other) => return Err(other),
        };
        if nodes.len() != n * d {
            return Err(SiError::runtime(
                "local gp: the orbit batch does not match the dimension",
            ));
        }
        let mut max_sigma = f64::NAN;
        let mut first_picks = 0;
        let mut acquired = 0;
        let mut sweeps = 0;
        let mut floor = false;
        if n > 0 {
            loop {
                let (worst, worst_sigma, picks) = if acquisition
                    == AcquisitionCriterion::RateDirected
                {
                    let covariance = gp.posterior_covariance(&nodes, n)?;
                    let chosen = select_rate_directed_nodes(
                        &covariance,
                        n,
                        d,
                        &orbit_action_weights(n, beta),
                        bar,
                        n,
                    )?;
                    let worst = chosen.picks.first().copied().unwrap_or(0);
                    (worst, chosen.goal_std, chosen.picks)
                } else {
                    let (energy_variance, gradient_variance) = gp.predict_variance(&nodes, n)?;
                    let variance = if acquisition == AcquisitionCriterion::EnergyScale {
                        energy_scale_variance(&nodes, n, d, &energy_variance, &gradient_variance)
                    } else {
                        conservative_variance(n, d, &energy_variance, &gradient_variance)
                    };
                    let mut worst = 0;
                    for (i, &v) in variance.iter().enumerate() {
                        if v > variance[worst] {
                            worst = i;
                        }
                    }
                    (worst, variance[worst].sqrt(), run_maxima(&variance, sigma))
                };
                if sweeps == 0 {
                    max_sigma = worst_sigma;
                }
                if sweeps == 0 {
                    first_picks = picks.len();
                }
                let mut xs = Vec::new();
                for &i in &picks {
                    xs.extend_from_slice(&nodes[i * d..(i + 1) * d]);
                }
                if sweeps == 0 {
                    if let Some(point) = &unsupported {
                        xs.extend_from_slice(point);
                    }
                    if xs.is_empty() && solved.is_none() {
                        xs.extend_from_slice(&nodes[worst * d..(worst + 1) * d]);
                    }
                }
                if xs.is_empty() {
                    break;
                }
                if sweeps == max_sweeps {
                    return Err(SiError::runtime(
                        "local gp: the variance at the orbit nodes did not fall below the target within the sweep limit",
                    ));
                }
                let before = gp.stats.observations;
                gp.acquire(&xs, xs.len() / d)?;
                let fresh = (gp.stats.observations - before) as usize;
                acquired += fresh;
                sweeps += 1;
                eprintln!(
                    "  sweep {sweeps}: {} uncertain runs, {fresh} new rows, {} observations, fit {:.1} s so far",
                    picks.len(), gp.stats.observations, gp.timers.fit.as_secs_f64(),
                );
                if fresh == 0 {
                    floor = true;
                    break;
                }
            }
        } else if let Some(point) = &unsupported {
            gp.acquire(point, 1)?;
            acquired += 1;
        }
        let moved = solved.and_then(|s| previous.map(|p| (s - p).abs()));
        let settled = solved.is_some()
            && acquired == 0
            && (moved.is_some_and(|m| m <= bar)
                || (final_stage && previous.is_none() && first_picks == 0));
        eprintln!(
            "round {}: surrogate {} evaluate calls ({} points), {} products, {:.1} s in the surrogate, {:.1} s total; ln kappa {:?}, {} nodes, max sigma {:e}, acquired {}, floor {}, refusal {:?}",
            rounds.len() + 1, evaluations, points, products, spent.as_secs_f64(), started.elapsed().as_secs_f64(),
            solved, n, max_sigma, acquired, floor, refusal,
        );
        let spent_in_calls = gp.timers.since(&timers_before);
        let wall = started.elapsed();
        rounds.push(LocalGpRound {
            ln_kappa: solved.filter(|_| true_round),
            untrained_ln_kappa: solved.filter(|_| !true_round),
            true_curvature: true_round,
            nodes: n,
            max_sigma,
            acquired,
            floor,
            refusal,
            true_gradients: gp.stats.true_gradient_calls,
            observations: gp.stats.observations,
            fits: gp.stats.fits,
            wall_s: wall.as_secs_f64(),
            timers: spent_in_calls,
            engine_s: wall.saturating_sub(spent_in_calls.total()).as_secs_f64(),
        });
        if let Some(value) = solved {
            previous = Some(value);
        }
        if true_round {
            trusted = solved.filter(|_| acquired == 0);
        }
        if settled {
            if curvature == CurvatureSource::FinalTrue && !final_stage {
                final_stage = true;
                previous = None;
                continue;
            }
            let Some(hybrid) = trusted else {
                return Err(SiError::UntrainedCurvature {
                    source: curvature.name().into(),
                });
            };
            let pass = validation_pass(gp, &mut validate, hybrid, bar, round_budget)?;
            let passed = pass.passed;
            let validated = pass.validated;
            validations.push(pass);
            if passed {
                return Ok(LocalGpReport {
                    ln_kappa: validated,
                    hybrid_ln_kappa: Some(hybrid),
                    converged: true,
                    validations,
                    rounds,
                    stats: gp.stats,
                    true_products,
                    timers: gp.timers,
                });
            }
            trusted = None;
            if validations.len() >= max_validations {
                return Err(SiError::ValidationRefused {
                    passes: validations.len(),
                    hybrid,
                    validated,
                    bar,
                });
            }
        }
    }
    if max_rounds == 0 {
        return Err(SiError::value("local gp: max_rounds must be at least one"));
    }
    Ok(LocalGpReport {
        ln_kappa: None,
        hybrid_ln_kappa: trusted,
        converged: false,
        validations,
        rounds,
        stats: gp.stats,
        true_products,
        timers: gp.timers,
    })
}

/// Whether a failed solve is recorded as a refusal of this round instead of
/// ending the run. A sector refusal is one: the extrapolation of a determinant
/// left a gap that is not finite, not bounded, or no longer falls.
fn is_recorded_refusal(error: &SiError) -> bool {
    matches!(
        error,
        SiError::Runtime(_)
            | SiError::Continuation(_)
            | SiError::ColdContinuation(_)
            | SiError::Coarse(_)
            | SiError::Resumed(_)
            | SiError::Index { .. }
            | SiError::MorseBorder { .. }
            | SiError::OptimizerNotConverged { .. }
            | SiError::Sector(_)
    )
}

/// One validation pass of `validate` on the true surface, and, if it did not
/// agree with `hybrid` to within `bar`, the true points it evaluated on the
/// orbit joined to the fit.
fn validation_pass<O: Pes>(
    gp: &mut GpCurvaturePes<O>,
    validate: &mut impl FnMut(&mut TrueView<'_, O>) -> Result<f64, SiError>,
    hybrid: f64,
    bar: f64,
    budget: u64,
) -> Result<LocalGpValidation, SiError> {
    let started = Instant::now();
    let mut view = TrueView::new(gp, budget);
    let outcome = match catch_unwind(AssertUnwindSafe(|| validate(&mut view))) {
        Ok(outcome) => outcome,
        Err(payload) if payload.is::<BudgetStop>() => {
            return Err(SiError::BudgetExhausted {
                what: std::borrow::Cow::Borrowed("true calls in one validation pass"),
                spent: view.calls,
                limit: budget,
            });
        }
        Err(_) => return Err(SiError::runtime("local gp: the validation pass panicked")),
    };
    let failure = view.failure.take();
    let (true_forces, true_products) = (view.forces, view.products);
    let (first, last) = (view.first.take(), view.last.take());
    drop(view);
    if let Some(failure) = failure {
        return Err(failure);
    }
    let (validated, refusal) = match outcome {
        Ok(value) if value.is_finite() => (Some(value), None),
        Ok(_) => {
            return Err(SiError::runtime(
                "local gp: the validated ln kappa is not finite",
            ))
        }
        Err(error) if is_recorded_refusal(&error) => (None, Some(error.to_string())),
        Err(other) => return Err(other),
    };
    let gap = validated.map(|v| (v - hybrid).abs());
    let passed = gap.is_some_and(|g| g <= bar);
    let mut added = 0;
    if !passed {
        let before = gp.stats.observations;
        for batch in [first, last].into_iter().flatten() {
            gp.learn_points(&batch.xs, batch.n, &batch.energy, &batch.gradient);
        }
        added = (gp.stats.observations - before) as usize;
    }
    Ok(LocalGpValidation {
        hybrid,
        validated,
        gap,
        passed,
        true_forces,
        true_products,
        added,
        refusal,
        wall_s: started.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::doublewell::CoupledWell;
    use crate::error::{ContinuationFailure, SectorRefusal};

    #[test]
    fn a_sector_refusal_is_recorded_like_the_runtime_refusal_it_replaced() {
        assert!(is_recorded_refusal(&SiError::runtime("stalled gap")));
        assert!(is_recorded_refusal(&SiError::sector(
            SectorRefusal::Stalled {
                level: 5,
                gap: 2.0e-4,
                previous: 1.0e-4,
                roundoff: None,
                tol: 5.0e-5,
            }
        )));
        assert!(is_recorded_refusal(&SiError::sector(
            SectorRefusal::NonFiniteGap { level: 3 }
        )));
        assert!(is_recorded_refusal(&SiError::sector(
            SectorRefusal::UnboundedGap {
                level: 5,
                gap: 2.0e-4,
                floor: 1.0e-4,
            }
        )));
        assert!(!is_recorded_refusal(&SiError::value("a bad input")));
    }

    #[test]
    fn a_cold_branch_refusal_is_recorded() {
        let failure = ContinuationFailure::StepBelowBranchResolution {
            step: 1.25e-19,
            beta: 2.1e3,
            cosines: 96,
        };
        assert!(is_recorded_refusal(&SiError::ColdContinuation(failure)));
    }

    fn plane_chart() -> LinearChart {
        let mut basis = vec![0.0; 9 * 2];
        basis[3 * 2] = 1.0;
        basis[7 * 2 + 1] = 1.0;
        LinearChart::new(vec![0.0; 9], basis, 2).expect("an orthonormal chart")
    }

    #[test]
    fn chart_refuses_a_skewed_or_non_finite_basis() {
        let mut basis = vec![0.0; 9 * 2];
        basis[0] = 1.0;
        basis[1] = 0.5;
        basis[2 * 2 + 1] = 1.0;
        assert!(LinearChart::new(vec![0.0; 9], basis, 2).is_err());
        let mut origin = vec![0.0; 9];
        origin[4] = f64::NAN;
        let mut good = vec![0.0; 9 * 2];
        good[0] = 1.0;
        good[3] = 1.0;
        assert!(LinearChart::new(origin, good, 2).is_err());
    }

    #[test]
    fn charted_oracle_is_the_surface_flat_in_the_orthogonal_directions() {
        let chart = plane_chart();
        let mut direct = CoupledWell::new(1.0);
        let mut lifted = ChartedOracle::new(CoupledWell::new(1.0), chart.clone());
        let q = [0.3, -0.2];
        let mut r = vec![0.0; 9];
        r[3] = q[0];
        r[7] = q[1];
        r[0] = 5.0;
        r[8] = -2.0;
        let want = direct.evaluate(&q, 1, 2, 2);
        let got = lifted.evaluate(&r, 1, 9, 2);
        assert_eq!(got.energy[0], want.energy[0]);
        let g = got.gradient.expect("gradient");
        let wg = want.gradient.expect("gradient");
        assert_eq!(g[3], wg[0]);
        assert_eq!(g[7], wg[1]);
        for (i, v) in g.iter().enumerate() {
            if i != 3 && i != 7 {
                assert_eq!(*v, 0.0);
            }
        }
        let h = got.hessian.expect("hessian");
        let wh = want.hessian.expect("hessian");
        assert_eq!(h[3 * 9 + 3], wh[0]);
        assert_eq!(h[3 * 9 + 7], wh[1]);
        assert_eq!(h[7 * 9 + 7], wh[3]);
        assert_eq!(
            h.iter().filter(|v| **v != 0.0).count(),
            wh.iter().filter(|v| **v != 0.0).count()
        );
    }

    #[test]
    fn charted_pes_undoes_the_lift_of_a_surface() {
        let chart = plane_chart();
        let mut lifted = ChartedOracle::new(CoupledWell::new(1.0), chart.clone());
        let mut back = ChartedPes::new(&mut lifted, &chart);
        let mut direct = CoupledWell::new(1.0);
        let q = [0.25, 0.4, -0.1, 0.05];
        let want = direct.evaluate(&q, 2, 2, 2);
        let got = back.evaluate(&q, 2, 2, 2);
        assert_eq!(got.energy, want.energy);
        for (a, b) in got
            .gradient
            .expect("gradient")
            .iter()
            .zip(want.gradient.expect("gradient"))
        {
            assert!((a - b).abs() <= 1e-15);
        }
        for (a, b) in got
            .hessian
            .expect("hessian")
            .iter()
            .zip(want.hessian.expect("hessian"))
        {
            assert!((a - b).abs() <= 1e-15);
        }
    }

    /// A declared Cartesian frame, used only for its symmetry count.
    struct DeclaredFrame {
        spatial: usize,
        cell: bool,
    }

    impl Pes for DeclaredFrame {
        fn spatial_dimension(&self) -> Option<usize> {
            Some(self.spatial)
        }

        fn periodic(&self) -> bool {
            self.cell
        }

        fn evaluate(&mut self, xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            let _ = xs;
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }
    }

    fn axis_chart(ambient: usize, reduced: usize) -> LinearChart {
        let mut basis = vec![0.0; ambient * reduced];
        for axis in 0..reduced {
            basis[axis * reduced + axis] = 1.0;
        }
        LinearChart::new(vec![0.0; ambient], basis, reduced)
            .expect("the first axes are orthonormal")
    }

    fn chart_frame_message(err: SiError) -> String {
        match err {
            SiError::Value(message) => message,
            other => panic!("expected a chart-frame refusal, got {other}"),
        }
    }

    #[test]
    fn a_two_dimensional_chart_is_not_one_free_atom() {
        let chart = axis_chart(4, 2);
        let mut lifted = Vec::new();
        chart.lift_point(&[0.0, 1.0], &mut lifted);
        assert_eq!(lifted, [0.0, 1.0, 0.0, 0.0]);
        let mut inner = DeclaredFrame {
            spatial: 2,
            cell: false,
        };
        let pair = inner
            .rigid_symmetry(&lifted, &[1.0, 1.0, 1.0, 1.0])
            .expect("the lifted pair");
        assert_eq!(pair.translations, 2);
        assert_eq!(pair.rotations, 1);
        let one_atom = inner
            .rigid_symmetry(&[0.0, 1.0], &[1.0, 1.0])
            .expect("one chart atom");
        assert_eq!(one_atom.translations, 2);
        assert_eq!(one_atom.rotations, 0);

        {
            let charted = ChartedPes::new(&mut inner, &chart);
            assert_eq!(charted.spatial_dimension(), None);
            assert!(!charted.periodic());
            assert_eq!(
                chart_frame_message(
                    charted
                        .rigid_symmetry(&[0.0, 1.0], &[1.0, 1.0])
                        .expect_err("chart coordinates")
                ),
                "a chart is not a Cartesian frame"
            );
        }

        let oracle = ChartedOracle::new(
            DeclaredFrame {
                spatial: 2,
                cell: false,
            },
            chart,
        );
        assert_eq!(oracle.spatial_dimension(), None);
        assert_eq!(
            chart_frame_message(
                oracle
                    .rigid_symmetry(&[0.0, 1.0], &[1.0, 1.0])
                    .expect_err("chart coordinates")
            ),
            "a chart is not a Cartesian frame"
        );
    }

    #[test]
    fn a_periodic_chart_does_not_report_the_inner_translation() {
        let chart = axis_chart(3, 1);
        let inner = DeclaredFrame {
            spatial: 1,
            cell: true,
        };
        let cell = inner
            .rigid_symmetry(&[0.0, 0.0, 0.0], &[1.0, 1.0, 1.0])
            .expect("the inner cell");
        assert_eq!(cell.translations, 1);
        assert_eq!(cell.rotations, 0);
        let oracle = ChartedOracle::new(inner, chart);
        assert_eq!(oracle.spatial_dimension(), None);
        assert!(!oracle.periodic());
        assert_eq!(
            chart_frame_message(
                oracle
                    .rigid_symmetry(&[0.0, 0.0, 0.0], &[1.0, 1.0, 1.0])
                    .expect_err("ambient chart")
            ),
            "a chart is not a Cartesian frame"
        );
    }

    #[test]
    fn a_periodic_charted_pes_does_not_report_the_cell() {
        let chart = axis_chart(3, 1);
        let mut inner = DeclaredFrame {
            spatial: 1,
            cell: true,
        };
        assert!(inner.periodic());
        let charted = ChartedPes::new(&mut inner, &chart);
        assert!(!charted.periodic());
        assert_eq!(charted.spatial_dimension(), None);
    }

    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn a_three_dimensional_chart_of_cbe_is_not_one_atom() {
        let _serial = crate::cbe::CBE_TEST_LOCK.lock().expect("CBE test lock");
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let mut cbe = crate::cbe::CbePes::open_located().expect("libcbe");
        assert_eq!(cbe.spatial_dimension(), Some(3));
        let one_atom = cbe
            .rigid_symmetry(&[0.0, 0.0, 0.0], &[1.0, 1.0, 1.0])
            .expect("one Cartesian atom");
        assert_eq!(one_atom.translations, 3);
        assert_eq!(one_atom.rotations, 0);
        match cbe.rigid_symmetry(&[0.0; 18], &[1.0; 18]) {
            Err(err @ SiError::Degenerate) => {
                assert_eq!(err.to_string(), "the free geometry is coincident");
            }
            other => panic!("eighteen coincident coordinates were counted, got {other:?}"),
        }
        let chart = axis_chart(18, 3);
        let charted = ChartedPes::new(&mut cbe, &chart);
        assert_eq!(charted.spatial_dimension(), None);
        assert_eq!(
            chart_frame_message(
                charted
                    .rigid_symmetry(&[0.0, 0.0, 0.0], &[1.0, 1.0, 1.0])
                    .expect_err("chart coordinates")
            ),
            "a chart is not a Cartesian frame"
        );
        drop(charted);
        let oracle = ChartedOracle::new(cbe, chart);
        assert_eq!(oracle.spatial_dimension(), None);
        assert_eq!(
            chart_frame_message(
                oracle
                    .rigid_symmetry(&[0.0, 0.0, 0.0], &[1.0, 1.0, 1.0])
                    .expect_err("chart coordinates")
            ),
            "a chart is not a Cartesian frame"
        );
    }

    #[test]
    fn memo_forwards_each_geometry_once() {
        let mut well = CoupledWell::new(1.0);
        let mut memo = MemoPes::new(&mut well);
        let xs = [0.1, 0.2, 0.3, 0.4, 0.1, 0.2];
        let first = memo.evaluate(&xs, 3, 2, 1);
        assert_eq!(memo.forwarded, 2);
        let again = memo.evaluate(&xs, 3, 2, 1);
        assert_eq!(memo.forwarded, 2);
        assert_eq!(first.energy, again.energy);
        assert_eq!(first.gradient, again.gradient);
        assert_eq!(first.energy[0], first.energy[2]);
        let _ = memo.evaluate(&xs, 3, 2, 2);
        assert_eq!(memo.forwarded, 5);
    }

    #[test]
    fn run_maxima_takes_one_node_per_uncertain_run() {
        let variance = [0.0, 4.0, 9.0, 1.0, 0.0, 0.0, 16.0, 25.0, 0.0, 36.0];
        assert_eq!(run_maxima(&variance, 1.5), vec![2, 7, 9]);
        assert!(run_maxima(&variance, 7.0).is_empty());
        assert!(run_maxima(&[], 1.0).is_empty());
    }

    use crate::gpridge::{GpCurvaturePes, HillPolicy};
    use std::path::Path;

    thread_local! {
        static PHASES_SET_ON_DIMER: std::cell::RefCell<Vec<Phase>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    /// Lennard-Jones dimer with epsilon and sigma one, value and gradient.
    struct Dimer {
        poison: bool,
    }

    impl Pes for Dimer {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, _deriv: u8) -> PesDeriv {
            let mut energy = Vec::new();
            let mut gradient = Vec::new();
            for x in xs.chunks(n_dof) {
                let mut bond = [0.0; 3];
                for axis in 0..3 {
                    bond[axis] = x[3 + axis] - x[axis];
                }
                let r2: f64 = bond.iter().map(|b| b * b).sum();
                let inv = r2.sqrt().recip();
                let inv6 = inv.powi(6);
                energy.push(if self.poison {
                    f64::NAN
                } else {
                    4.0 * (inv6 * inv6 - inv6)
                });
                let slope = 24.0 * inv * (inv6 - 2.0 * inv6 * inv6);
                let mut g = vec![0.0; n_dof];
                for axis in 0..3 {
                    g[3 + axis] = slope * bond[axis] * inv;
                    g[axis] = -g[3 + axis];
                }
                gradient.extend(g);
            }
            assert_eq!(energy.len(), n_geom);
            PesDeriv {
                energy,
                gradient: Some(gradient),
                hessian: None,
            }
        }

        fn has_directional_second_derivative(&self) -> bool {
            true
        }

        fn set_phase(&mut self, phase: Phase) {
            PHASES_SET_ON_DIMER.with(|seen| seen.borrow_mut().push(phase));
        }

        fn directional(&mut self, _x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let value = v
                .iter()
                .map(|w| if self.poison { f64::NAN } else { *w })
                .collect();
            Ok(DirectionalProduct {
                value,
                cubic: Vec::new(),
                quartic: Vec::new(),
                ops: 1,
                scale: 1.0,
            })
        }
    }

    fn dimer_minimum() -> (Vec<f64>, Vec<f64>) {
        let r0 = 2f64.powf(1.0 / 6.0);
        let x = vec![0.0, 0.0, 0.0, r0, 0.0, 0.0];
        let mut well = Dimer { poison: false };
        let step = 1e-5;
        let mut h = vec![0.0; 36];
        for column in 0..6 {
            let mut up = x.clone();
            let mut down = x.clone();
            up[column] += step;
            down[column] -= step;
            let gu = well.evaluate(&up, 1, 6, 1).gradient.expect("gradient");
            let gd = well.evaluate(&down, 1, 6, 1).gradient.expect("gradient");
            for row in 0..6 {
                h[row * 6 + column] = (gu[row] - gd[row]) / (2.0 * step);
            }
        }
        for row in 0..6 {
            for column in 0..row {
                let mean = 0.5 * (h[row * 6 + column] + h[column * 6 + row]);
                h[row * 6 + column] = mean;
                h[column * 6 + row] = mean;
            }
        }
        (x, h)
    }

    fn tight(cfg: &mut crate::gpridge::GprModelConfig) {
        cfg.sigma2 = 1e-20;
        cfg.jitter_sigma2 = 1e-20;
    }

    fn path_nodes(x: &[f64]) -> Vec<f64> {
        let mut nodes = Vec::new();
        for i in 0..7 {
            let t = 0.05 * (i as f64 - 3.0);
            let mut node = x.to_vec();
            node[3] += t;
            node[4] += 0.3 * t;
            nodes.extend(node);
        }
        nodes
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn the_loop_refines_until_no_orbit_node_is_uncertain() {
        let capi = std::env::var("GPR_CAPI").expect("GPR_CAPI");
        let (x, h) = dimer_minimum();
        let mut gp = GpCurvaturePes::new(
            Dimer { poison: false },
            Path::new(&capi),
            &x,
            -1.0,
            &h,
            HillPolicy::Gp,
            tight,
        )
        .expect("gpridge");
        let nodes = path_nodes(&x);
        let ends = [nodes[..6].to_vec(), nodes[6 * 6..].to_vec()].concat();
        let options = LocalGpOptions {
            bar: 1e-3,
            max_rounds: 6,
            max_sweeps: 40,
            curvature: CurvatureSource::True,
            beta: 1.0,
            round_budget: 1_000_000,
            acquisition: AcquisitionCriterion::Conservative,
            max_validations: 3,
        };
        let report = local_gp_rate(
            &mut gp,
            options,
            |gp| gp.acquire(&ends, 2),
            |view| {
                view.set_phase(Phase::Orbit);
                let got = view.evaluate(&nodes, 7, 6, 1);
                Ok(got.energy.iter().sum())
            },
            |view| {
                view.set_phase(Phase::Orbit);
                let got = view.evaluate(&nodes, 7, 6, 1);
                Ok(got.energy.iter().sum())
            },
        )
        .expect("the loop runs");
        assert!(report.converged);
        let truth: f64 = Dimer { poison: false }
            .evaluate(&nodes, 7, 6, 0)
            .energy
            .iter()
            .sum();
        let rate = report.ln_kappa.expect("a rate");
        assert!(
            (rate - truth).abs() < 21.0 * options.bar / options.beta,
            "{rate} vs {truth}"
        );
        let (energy_variance, _) = gp.predict_variance(&nodes, 7).expect("variance");
        for v in energy_variance {
            assert!(v.sqrt() <= options.bar / options.beta);
        }
        assert_eq!(
            report.stats.true_gradient_calls,
            gp.stats.true_gradient_calls
        );
        assert!(report.stats.true_gradient_calls >= 2);
    }

    /// A noisy process holds every orbit node above the energy bar, so a
    /// sweep that has acquired every new node ends on the variance floor.
    /// The second round brings three nodes the first round never saw.
    fn rounds_that_acquire_then_hit_the_floor(
        max_rounds: usize,
        curvature: CurvatureSource,
    ) -> LocalGpReport {
        let capi = std::env::var("GPR_CAPI").expect("GPR_CAPI");
        let (x, h) = dimer_minimum();
        let mut gp = GpCurvaturePes::new(
            Dimer { poison: false },
            Path::new(&capi),
            &x,
            -1.0,
            &h,
            HillPolicy::Gp,
            |cfg| {
                cfg.sigma2 = 1e-4;
                cfg.jitter_sigma2 = 1e-4;
            },
        )
        .expect("gpridge");
        let path = path_nodes(&x);
        let ends = [path[..6].to_vec(), path[6 * 6..].to_vec()].concat();
        let mut longer = path.clone();
        for k in 1..=3 {
            let mut node = x.clone();
            node[1] += 0.4 * k as f64;
            longer.extend(node);
        }
        let options = LocalGpOptions {
            bar: 5e-3,
            max_rounds,
            max_sweeps: 40,
            curvature,
            beta: 1.0,
            round_budget: 1_000_000,
            acquisition: AcquisitionCriterion::Conservative,
            max_validations: 3,
        };
        let mut round = 0;
        local_gp_rate(
            &mut gp,
            options,
            |gp| gp.acquire(&ends, 2),
            |view| {
                view.set_phase(Phase::Orbit);
                let nodes = if round == 0 { &path } else { &longer };
                round += 1;
                view.evaluate(nodes, nodes.len() / 6, 6, 1);
                Ok(0.0)
            },
            |_| Ok(0.0),
        )
        .expect("the loop runs")
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_round_is_settled_only_if_nothing_was_acquired_after_its_rate() {
        let report = rounds_that_acquire_then_hit_the_floor(8, CurvatureSource::True);
        assert!(report.converged);
        let last = report.rounds.last().expect("a round");
        assert_eq!(
            last.acquired, 0,
            "the settled rate predates {} new observations",
            last.acquired
        );
        assert_eq!(
            report.rounds.len(),
            3,
            "the rounds that acquired must be followed by one recomputed round that settles, \
             whose rate is compared with the rate of the round before it"
        );
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_final_true_round_that_still_picks_nodes_is_not_settled_on_its_first_round() {
        let report = rounds_that_acquire_then_hit_the_floor(8, CurvatureSource::FinalTrue);
        assert!(report.converged);
        let first_true = report
            .rounds
            .iter()
            .position(|r| r.true_curvature)
            .expect("a true-curvature round");
        assert_eq!(report.rounds[first_true].acquired, 0);
        assert_eq!(
            report.rounds.len(),
            first_true + 2,
            "the first true round has no rate to be compared with and the process still \
             holds nodes above the bar, so a second true round must settle it"
        );
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn an_unconverged_loop_reports_no_rate_that_predates_an_acquisition() {
        let report = rounds_that_acquire_then_hit_the_floor(2, CurvatureSource::True);
        assert!(!report.converged);
        let last = report.rounds.last().expect("a round");
        assert!(last.acquired > 0, "the last round must have acquired");
        assert!(
            report.ln_kappa.is_none(),
            "{:?} was computed before {} observations joined the fit",
            report.ln_kappa,
            last.acquired
        );
    }

    /// A tight process holding every other orbit node, and the largest
    /// energy-scale variance over the seven nodes, computed here from the
    /// posterior variances without the code under test.
    fn held_every_other_node() -> (GpCurvaturePes<Dimer>, Vec<f64>, f64) {
        let capi = std::env::var("GPR_CAPI").expect("GPR_CAPI");
        let (x, h) = dimer_minimum();
        let mut gp = GpCurvaturePes::new(
            Dimer { poison: false },
            Path::new(&capi),
            &x,
            -1.0,
            &h,
            HillPolicy::Gp,
            tight,
        )
        .expect("gpridge");
        let nodes = path_nodes(&x);
        let held: Vec<f64> = [0, 2, 4, 6]
            .iter()
            .flat_map(|&i| nodes[i * 6..(i + 1) * 6].to_vec())
            .collect();
        gp.acquire(&held, 4).expect("true points");
        let (energy_variance, gradient_variance) =
            gp.predict_variance(&nodes, 7).expect("variance");
        let step = |i: usize, j: usize| -> f64 {
            (0..6)
                .map(|c| {
                    gradient_variance[i * 6 + c] * (nodes[j * 6 + c] - nodes[i * 6 + c]).powi(2)
                })
                .sum()
        };
        let mut expected_max = 0.0;
        for (i, &energy) in energy_variance.iter().enumerate() {
            let mut across = 0.0;
            if i > 0 && step(i, i - 1) > across {
                across = step(i, i - 1);
            }
            if i < 6 && step(i, i + 1) > across {
                across = step(i, i + 1);
            }
            if energy + across > expected_max {
                expected_max = energy + across;
            }
        }
        let energy_max = energy_variance.iter().cloned().fold(0.0, f64::max);
        let gradient_max = gradient_variance.iter().cloned().fold(0.0, f64::max);
        assert!(
            expected_max > 1.01 * energy_max,
            "the gradient term {expected_max:e} must add to the energy variance {energy_max:e}"
        );
        assert!(
            gradient_max > 1.5 * 1.5 * expected_max,
            "the raw gradient variance {gradient_max:e} must exceed the squared bar"
        );
        (gp, nodes, expected_max)
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn acquisition_compares_an_energy_scale_variance_with_the_energy_bar() {
        let (mut gp, nodes, expected_max) = held_every_other_node();
        let options = LocalGpOptions {
            bar: 1.5 * expected_max.sqrt(),
            max_rounds: 1,
            max_sweeps: 3,
            curvature: CurvatureSource::True,
            beta: 1.0,
            round_budget: 1_000_000,
            acquisition: AcquisitionCriterion::EnergyScale,
            max_validations: 3,
        };
        let report = local_gp_rate(
            &mut gp,
            options,
            |_| Ok(()),
            |view| {
                view.set_phase(Phase::Orbit);
                view.evaluate(&nodes, 7, 6, 1);
                Ok(0.0)
            },
            |_| Ok(0.0),
        )
        .expect("the loop runs");
        let round = &report.rounds[0];
        assert!(
            (round.max_sigma - expected_max.sqrt()).abs() <= 1e-9 * expected_max.sqrt(),
            "max_sigma {:e} is not the energy-scale deviation {:e}",
            round.max_sigma,
            expected_max.sqrt()
        );
        assert_eq!(
            round.acquired, 0,
            "a node whose energy-scale variance is under the energy bar was acquired"
        );
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn the_energy_bar_is_the_bar_over_beta() {
        let (mut gp, nodes, expected_max) = held_every_other_node();
        let beta = 4.0;
        let options = LocalGpOptions {
            bar: beta * 0.5 * expected_max.sqrt(),
            max_rounds: 1,
            max_sweeps: 40,
            curvature: CurvatureSource::True,
            beta,
            round_budget: 1_000_000,
            acquisition: AcquisitionCriterion::EnergyScale,
            max_validations: 3,
        };
        let report = local_gp_rate(
            &mut gp,
            options,
            |_| Ok(()),
            |view| {
                view.set_phase(Phase::Orbit);
                view.evaluate(&nodes, 7, 6, 1);
                Ok(0.0)
            },
            |_| Ok(0.0),
        )
        .expect("the loop runs");
        assert!(
            report.rounds[0].acquired > 0,
            "a node above the energy bar bar / beta was not acquired"
        );
    }

    #[test]
    fn the_orbit_action_weights_are_the_trapezoid_rule_over_beta() {
        let weights = orbit_action_weights(5, 2.0);
        assert_eq!(weights, vec![0.25, 0.5, 0.5, 0.5, 0.25]);
        assert_eq!(orbit_action_weights(1, 2.0), vec![2.0]);
        assert!(orbit_action_weights(0, 2.0).is_empty());
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn the_rate_directed_sweep_lowers_the_action_deviation_to_the_bar() {
        let (mut gp, nodes, _) = held_every_other_node();
        let beta = 4.0;
        let weights = orbit_action_weights(7, beta);
        let deviation = |gp: &mut GpCurvaturePes<Dimer>| -> f64 {
            let covariance = gp.posterior_covariance(&nodes, 7).expect("covariance");
            let order = 7 * 7;
            assert_eq!(covariance.len(), order * order);
            for i in 0..order {
                for j in 0..i {
                    let (a, b) = (covariance[i * order + j], covariance[j * order + i]);
                    assert!(
                        (a - b).abs() <= 1e-9 * (1.0 + a.abs()),
                        "asymmetric at {i} {j}"
                    );
                }
            }
            select_rate_directed_nodes(&covariance, 7, 6, &weights, 0.0, 0)
                .expect("selection")
                .goal_std
        };
        let start = deviation(&mut gp);
        assert!(start > 0.0, "the held nodes leave no action variance");
        let bar = 0.25 * start;
        let options = LocalGpOptions {
            bar,
            max_rounds: 1,
            max_sweeps: 40,
            curvature: CurvatureSource::True,
            beta,
            round_budget: 1_000_000,
            acquisition: AcquisitionCriterion::RateDirected,
            max_validations: 3,
        };
        let report = local_gp_rate(
            &mut gp,
            options,
            |_| Ok(()),
            |view| {
                view.set_phase(Phase::Orbit);
                view.evaluate(&nodes, 7, 6, 1);
                Ok(0.0)
            },
            |_| Ok(0.0),
        )
        .expect("the loop runs");
        let end = deviation(&mut gp);
        eprintln!(
            "action deviation {start:e} -> {end:e}, bar {bar:e}, acquired {}, floor {}",
            report.rounds[0].acquired, report.rounds[0].floor
        );
        assert!(report.rounds[0].acquired > 0);
        assert!(
            end <= bar || report.rounds[0].floor,
            "{end:e} above {bar:e}"
        );
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_rate_that_moved_more_than_the_bar_is_not_settled_and_one_within_it_is() {
        let (mut gp, nodes, expected_max) = held_every_other_node();
        let bar = 1.5 * expected_max.sqrt();
        let rates = [0.0, 1.5 * bar, 1.5 * bar];
        let mut call = 0;
        let options = LocalGpOptions {
            bar,
            max_rounds: rates.len(),
            max_sweeps: 3,
            curvature: CurvatureSource::True,
            beta: 1.0,
            round_budget: 1_000_000,
            acquisition: AcquisitionCriterion::EnergyScale,
            max_validations: 3,
        };
        let report = local_gp_rate(
            &mut gp,
            options,
            |_| Ok(()),
            |view| {
                view.set_phase(Phase::Orbit);
                view.evaluate(&nodes, 7, 6, 1);
                call += 1;
                Ok(rates[call - 1])
            },
            |_| Ok(1.5 * bar),
        )
        .expect("the loop runs");
        assert!(report.converged);
        assert_eq!(
            report.rounds.len(),
            3,
            "a move of 1.5 bar must not settle, a move of 0 must"
        );
        assert_eq!(report.ln_kappa, Some(1.5 * bar));
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_loop_out_of_rounds_reports_its_unchecked_rate_only_as_the_hybrid_one() {
        let (mut gp, nodes, expected_max) = held_every_other_node();
        let bar = 1.5 * expected_max.sqrt();
        let mut call = 0;
        let options = LocalGpOptions {
            bar,
            max_rounds: 3,
            max_sweeps: 3,
            curvature: CurvatureSource::True,
            beta: 1.0,
            round_budget: 1_000_000,
            acquisition: AcquisitionCriterion::EnergyScale,
            max_validations: 3,
        };
        let report = local_gp_rate(
            &mut gp,
            options,
            |_| Ok(()),
            |view| {
                view.set_phase(Phase::Orbit);
                view.evaluate(&nodes, 7, 6, 1);
                call += 1;
                Ok(5.0 * bar * call as f64)
            },
            |_| Ok(0.0),
        )
        .expect("the loop runs");
        assert!(!report.converged);
        assert!(report.validations.is_empty());
        assert_eq!(report.ln_kappa, None, "no pass has checked the rate");
        assert_eq!(report.hybrid_ln_kappa, Some(5.0 * bar * 3.0));
    }

    fn validation_options(bar: f64, max_validations: usize) -> LocalGpOptions {
        LocalGpOptions {
            bar,
            max_rounds: 8,
            max_sweeps: 3,
            curvature: CurvatureSource::True,
            beta: 1e-3,
            round_budget: 1_000_000,
            acquisition: AcquisitionCriterion::Conservative,
            max_validations,
        }
    }

    /// The failure measured on H + CH4 at 300 K: the surrogate rate sits 3.18e-4
    /// from the true engine's, more than the bar of 1e-4. It must not be
    /// reported as converged, and the refusal is typed.
    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_rate_off_by_more_than_the_bar_is_not_reported_converged() {
        let (mut gp, nodes, _) = held_every_other_node();
        let (truth, bar, bias) = (1.0, 1e-4, 3.18e-4);
        let outcome = local_gp_rate(
            &mut gp,
            validation_options(bar, 3),
            |_| Ok(()),
            |view| {
                view.set_phase(Phase::Orbit);
                view.evaluate(&nodes, 7, 6, 1);
                Ok(truth + bias)
            },
            |view| {
                view.set_phase(Phase::Orbit);
                view.evaluate(&nodes, 7, 6, 1);
                Ok(truth)
            },
        );
        match outcome {
            Err(SiError::ValidationRefused {
                passes,
                hybrid,
                validated,
                bar: refused,
            }) => {
                assert_eq!(passes, 3);
                assert_eq!(hybrid, truth + bias);
                assert_eq!(validated, Some(truth));
                assert_eq!(refused, bar);
            }
            Ok(report) => panic!(
                "converged = {} with ln kappa {:?}, {:e} from the true {truth}, for a bar of {bar:e}",
                report.converged,
                report.ln_kappa,
                (report.ln_kappa.unwrap_or(truth) - truth).abs()
            ),
            Err(other) => panic!("expected the validation refusal, got {other:?}"),
        }
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_failed_validation_adds_its_true_points_and_the_loop_goes_on_to_pass() {
        let (mut gp, nodes, _) = held_every_other_node();
        let (truth, bar, bias) = (1.0, 1e-4, 3.18e-4);
        let mut call = 0;
        let mut pass = 0;
        let report = local_gp_rate(
            &mut gp,
            validation_options(bar, 3),
            |_| Ok(()),
            |view| {
                view.set_phase(Phase::Orbit);
                view.evaluate(&nodes, 7, 6, 1);
                call += 1;
                Ok(if call <= 2 { truth + bias } else { truth })
            },
            |view| {
                pass += 1;
                let shift = 1e-3 * f64::from(pass);
                let moved: Vec<f64> = nodes.iter().map(|x| x + shift).collect();
                let apart: Vec<f64> = nodes[..12].iter().map(|x| x + shift + 5e-4).collect();
                assert!(view.has_directional_second_derivative());
                view.evaluate(&nodes[6..12], 1, 6, 1);
                PHASES_SET_ON_DIMER.with(|seen| seen.borrow_mut().clear());
                view.set_phase(Phase::Orbit);
                assert_eq!(
                    PHASES_SET_ON_DIMER.with(|seen| seen.borrow().clone()),
                    vec![Phase::Orbit],
                    "the phase reaches the true surface"
                );
                view.evaluate(&moved, 7, 6, 1);
                view.evaluate(&nodes[..6], 1, 6, 0);
                view.evaluate(&apart, 2, 6, 2);
                view.directional(&nodes[..6], &[1.0; 6])?;
                Ok(truth)
            },
        )
        .expect("the second validation agrees");
        assert!(report.converged);
        assert_eq!(report.ln_kappa, Some(truth));
        assert_eq!(report.hybrid_ln_kappa, Some(truth));
        assert_eq!(report.validations.len(), 2);
        let (first, second) = (&report.validations[0], &report.validations[1]);
        assert!(!first.passed && second.passed);
        assert_eq!(first.hybrid, truth + bias);
        assert_eq!(first.validated, Some(truth));
        assert!((first.gap.expect("a gap") - bias).abs() < 1e-12);
        assert_eq!(second.gap, Some(0.0));
        assert_eq!(
            first.added, 9,
            "the seven nodes and the two Hessian points, not the saddle-phase point"
        );
        assert_eq!(second.added, 0, "a passing pass adds nothing");
        let last_round = report.rounds.last().expect("a round").observations;
        assert_eq!(
            report.stats.observations, last_round,
            "the passing pass joined nothing to the fit the last round used"
        );
        assert!(last_round >= first.added as u64);
        for pass in &report.validations {
            assert_eq!(
                pass.true_forces, 10,
                "a saddle-phase point, seven nodes and two points; the energy alone is no force"
            );
            assert_eq!(
                pass.true_products, 3,
                "the two points asked for their Hessian and one directional product"
            );
            assert!(pass.refusal.is_none());
        }
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_gap_between_one_and_two_bars_is_not_a_pass() {
        let (mut gp, nodes, _) = held_every_other_node();
        let (truth, bar) = (1.0, 1e-4);
        let outcome = local_gp_rate(
            &mut gp,
            validation_options(bar, 2),
            |_| Ok(()),
            |view| {
                view.set_phase(Phase::Orbit);
                view.evaluate(&nodes, 7, 6, 1);
                Ok(truth)
            },
            |_| Ok(truth + 1.5 * bar),
        );
        assert!(
            matches!(outcome, Err(SiError::ValidationRefused { passes: 2, .. })),
            "{outcome:?}"
        );
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_loop_out_of_rounds_after_a_failed_validation_reports_no_rate() {
        let (truth, bar, bias) = (1.0, 1e-4, 3.18e-4);
        let rounds_solved = std::cell::Cell::new(0usize);
        let at_first_validation = std::cell::Cell::new(0usize);
        let (mut gp, nodes, _) = held_every_other_node();
        let probe = local_gp_rate(
            &mut gp,
            validation_options(bar, 1),
            |_| Ok(()),
            |view| {
                view.set_phase(Phase::Orbit);
                view.evaluate(&nodes, 7, 6, 1);
                rounds_solved.set(rounds_solved.get() + 1);
                Ok(truth + bias)
            },
            |_| {
                at_first_validation.set(rounds_solved.get());
                Ok(truth)
            },
        );
        assert!(matches!(probe, Err(SiError::ValidationRefused { .. })));
        let (mut gp, nodes, _) = held_every_other_node();
        let options = LocalGpOptions {
            max_rounds: at_first_validation.get(),
            ..validation_options(bar, 3)
        };
        let report = local_gp_rate(
            &mut gp,
            options,
            |_| Ok(()),
            |view| {
                view.set_phase(Phase::Orbit);
                view.evaluate(&nodes, 7, 6, 1);
                Ok(truth + bias)
            },
            |_| Ok(truth),
        )
        .expect("the rounds ran out before the loop could refuse");
        assert!(!report.converged);
        assert_eq!(report.validations.len(), 1);
        assert_eq!(report.ln_kappa, None);
        assert_eq!(
            report.hybrid_ln_kappa, None,
            "a rate the true engine disagreed with is not reported"
        );
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_non_finite_true_answer_in_a_validation_fails_closed() {
        let capi = std::env::var("GPR_CAPI").expect("GPR_CAPI");
        let (x, h) = dimer_minimum();
        let nodes = path_nodes(&x);
        for energy in [true, false] {
            let mut gp = GpCurvaturePes::new(
                Dimer { poison: true },
                Path::new(&capi),
                &x,
                -1.0,
                &h,
                HillPolicy::Gp,
                |_| {},
            )
            .expect("gpridge");
            let outcome = local_gp_rate(
                &mut gp,
                validation_options(1e-4, 2),
                |_| Ok(()),
                |_| Ok(1.0),
                |view| {
                    view.set_phase(Phase::Orbit);
                    if energy {
                        view.evaluate(&nodes[..6], 1, 6, 1);
                    } else {
                        view.directional(&nodes[..6], &[1.0; 6])?;
                    }
                    Ok(1.0)
                },
            );
            match outcome {
                Err(SiError::Runtime(message)) => {
                    assert!(message.contains("non-finite"), "{message}");
                }
                other => panic!("expected a non-finite refusal, got {other:?}"),
            }
        }
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Taint {
        Nothing,
        Energy,
        Gradient,
        Hessian,
        Product,
    }

    /// The dimer with one part of its answers made non-finite, and a
    /// directional second derivative it may or may not claim to have.
    struct Probe {
        inner: Dimer,
        taint: Taint,
        directional: bool,
    }

    impl Pes for Probe {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let mut got = self.inner.evaluate(xs, n_geom, n_dof, deriv);
            if deriv >= 2 {
                got.hessian = Some(vec![1.0; n_geom * n_dof * n_dof]);
            }
            match self.taint {
                Taint::Energy => got.energy[0] = f64::NAN,
                Taint::Gradient => got.gradient.as_mut().expect("gradient")[0] = f64::NAN,
                Taint::Hessian => got.hessian.as_mut().expect("hessian")[0] = f64::NAN,
                Taint::Nothing | Taint::Product => {}
            }
            got
        }

        fn has_directional_second_derivative(&self) -> bool {
            self.directional
        }

        fn set_phase(&mut self, phase: Phase) {
            self.inner.set_phase(phase);
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let mut product = self.inner.directional(x, v)?;
            if self.taint == Taint::Product {
                product.value[0] = f64::NAN;
            }
            Ok(product)
        }
    }

    fn probe_gp(taint: Taint, directional: bool) -> (GpCurvaturePes<Probe>, Vec<f64>) {
        let capi = std::env::var("GPR_CAPI").expect("GPR_CAPI");
        let (x, h) = dimer_minimum();
        let gp = GpCurvaturePes::new(
            Probe {
                inner: Dimer { poison: false },
                taint,
                directional,
            },
            Path::new(&capi),
            &x,
            -1.0,
            &h,
            HillPolicy::Gp,
            |_| {},
        )
        .expect("gpridge");
        (gp, path_nodes(&x))
    }

    /// A validation that asks the true surface for a value with a Hessian and
    /// for one directional product.
    fn ask_everything(
        gp: &mut GpCurvaturePes<Probe>,
        nodes: &[f64],
    ) -> Result<LocalGpReport, SiError> {
        local_gp_rate(
            gp,
            validation_options(1e-4, 2),
            |_| Ok(()),
            |_| Ok(1.0),
            |view| {
                view.set_phase(Phase::Orbit);
                view.evaluate(&nodes[..6], 1, 6, 2);
                view.directional(&nodes[..6], &[1.0; 6])?;
                Ok(1.0)
            },
        )
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_non_finite_in_any_one_part_of_a_true_answer_fails_the_validation_closed() {
        for (taint, what) in [
            (Taint::Energy, "value"),
            (Taint::Gradient, "value"),
            (Taint::Hessian, "value"),
            (Taint::Product, "directional product"),
        ] {
            let (mut gp, nodes) = probe_gp(taint, true);
            match ask_everything(&mut gp, &nodes) {
                Err(SiError::Runtime(message)) => {
                    assert!(
                        message.contains("non-finite") && message.contains(what),
                        "{message}"
                    );
                }
                other => panic!("a non-finite part of the answer passed: {other:?}"),
            }
        }
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_finite_true_answer_in_every_part_is_not_latched_as_a_failure() {
        let (mut gp, nodes) = probe_gp(Taint::Nothing, true);
        let report = ask_everything(&mut gp, &nodes).expect("a finite answer is accepted");
        assert!(report.converged);
        assert_eq!(report.validations.len(), 1);
        let pass = &report.validations[0];
        assert!(pass.passed);
        assert_eq!(
            (pass.true_forces, pass.true_products),
            (1, 2),
            "one point with its Hessian, and one directional product"
        );
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_true_view_claims_a_directional_product_only_if_the_surface_has_one() {
        for claim in [true, false] {
            let (mut gp, nodes) = probe_gp(Taint::Nothing, claim);
            assert_eq!(gp.oracle_has_directional_second_derivative(), claim);
            let seen = std::cell::Cell::new(None);
            local_gp_rate(
                &mut gp,
                validation_options(1e-4, 2),
                |_| Ok(()),
                |_| Ok(1.0),
                |view| {
                    view.set_phase(Phase::Orbit);
                    view.evaluate(&nodes[..6], 1, 6, 1);
                    seen.set(Some(view.has_directional_second_derivative()));
                    Ok(1.0)
                },
            )
            .expect("the validation");
            assert_eq!(seen.get(), Some(claim), "a surface that claims {claim}");
        }
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_panic_in_a_validation_that_is_not_the_budget_stop_is_not_budget_exhaustion() {
        let (mut gp, nodes) = probe_gp(Taint::Nothing, true);
        let outcome = local_gp_rate(
            &mut gp,
            validation_options(1e-4, 2),
            |_| Ok(()),
            |_| Ok(1.0),
            |view| -> Result<f64, SiError> {
                view.set_phase(Phase::Orbit);
                view.evaluate(&nodes[..6], 1, 6, 1);
                panic!("a fault in the validation that is not the budget");
            },
        );
        match outcome {
            Err(SiError::Runtime(message)) => assert!(message.contains("panicked"), "{message}"),
            Err(SiError::BudgetExhausted { .. }) => {
                panic!("a panic that is not the budget stop was reported as the budget")
            }
            other => panic!("expected the panic to be a runtime failure, got {other:?}"),
        }
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_validation_that_never_ends_in_directional_products_is_stopped_at_the_call_budget() {
        let (mut gp, nodes, _) = held_every_other_node();
        let options = LocalGpOptions {
            round_budget: 30,
            ..validation_options(1e-4, 2)
        };
        let outcome = local_gp_rate(
            &mut gp,
            options,
            |_| Ok(()),
            |view| {
                view.set_phase(Phase::Orbit);
                view.evaluate(&nodes, 7, 6, 1);
                Ok(1.0)
            },
            |view| loop {
                view.directional(&nodes[..6], &[1.0; 6])?;
            },
        );
        match outcome {
            Err(SiError::BudgetExhausted { what, spent, limit }) => {
                assert!(what.contains("validation"), "{what}");
                assert_eq!((spent, limit), (31, 30));
            }
            other => panic!("expected the budget refusal, got {other:?}"),
        }
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_passing_validation_reports_the_true_engine_rate_not_the_surrogates() {
        let (mut gp, nodes, _) = held_every_other_node();
        let (truth, bar) = (1.0, 1e-4);
        let report = local_gp_rate(
            &mut gp,
            validation_options(bar, 3),
            |_| Ok(()),
            |view| {
                view.set_phase(Phase::Orbit);
                view.evaluate(&nodes, 7, 6, 1);
                Ok(truth)
            },
            |_| Ok(truth + 0.5 * bar),
        )
        .expect("a validation inside the bar");
        assert!(report.converged);
        assert_eq!(report.ln_kappa, Some(truth + 0.5 * bar));
        assert_eq!(report.hybrid_ln_kappa, Some(truth));
        assert_eq!(report.validations.len(), 1);
        assert!((report.validations[0].gap.expect("a gap") - 0.5 * bar).abs() < 1e-12);
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_validation_the_true_engine_refuses_is_a_failed_pass_and_never_ok() {
        let (mut gp, nodes, _) = held_every_other_node();
        let outcome = local_gp_rate(
            &mut gp,
            validation_options(1e-4, 2),
            |_| Ok(()),
            |view| {
                view.set_phase(Phase::Orbit);
                view.evaluate(&nodes, 7, 6, 1);
                Ok(1.0)
            },
            |view| {
                view.set_phase(Phase::Orbit);
                view.evaluate(&nodes, 7, 6, 1);
                Err(SiError::runtime("the corrector did not converge"))
            },
        );
        match outcome {
            Err(SiError::ValidationRefused {
                passes, validated, ..
            }) => {
                assert_eq!(passes, 2);
                assert_eq!(validated, None);
            }
            other => panic!("expected the validation refusal, got {other:?}"),
        }
        assert!(
            gp.stats.observations >= 7,
            "the refused pass's true points join the fit"
        );
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn an_error_that_is_not_an_engine_refusal_propagates_out_of_the_validation() {
        let (mut gp, nodes, _) = held_every_other_node();
        let outcome = local_gp_rate(
            &mut gp,
            validation_options(1e-4, 2),
            |_| Ok(()),
            |view| {
                view.set_phase(Phase::Orbit);
                view.evaluate(&nodes, 7, 6, 1);
                Ok(1.0)
            },
            |_| Err(SiError::Value("bad request".to_string())),
        );
        assert!(matches!(outcome, Err(SiError::Value(_))), "{outcome:?}");
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_validation_that_is_not_finite_fails_closed() {
        for bad in [f64::NAN, f64::INFINITY] {
            let (mut gp, nodes, _) = held_every_other_node();
            let outcome = local_gp_rate(
                &mut gp,
                validation_options(1e-4, 2),
                |_| Ok(()),
                |view| {
                    view.set_phase(Phase::Orbit);
                    view.evaluate(&nodes, 7, 6, 1);
                    Ok(1.0)
                },
                |_| Ok(bad),
            );
            assert!(matches!(outcome, Err(SiError::Runtime(_))), "{outcome:?}");
        }
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_validation_that_never_ends_is_stopped_at_the_call_budget() {
        let (mut gp, nodes, _) = held_every_other_node();
        let options = LocalGpOptions {
            round_budget: 30,
            ..validation_options(1e-4, 2)
        };
        let outcome = local_gp_rate(
            &mut gp,
            options,
            |_| Ok(()),
            |view| {
                view.set_phase(Phase::Orbit);
                view.evaluate(&nodes, 7, 6, 1);
                Ok(1.0)
            },
            |view| {
                view.set_phase(Phase::Orbit);
                loop {
                    view.evaluate(&nodes, 7, 6, 1);
                }
            },
        );
        match outcome {
            Err(SiError::BudgetExhausted { what, spent, limit }) => {
                assert!(what.contains("validation"), "{what}");
                assert_eq!(limit, 30);
                assert_eq!(spent, 31);
            }
            other => panic!("expected the budget refusal, got {other:?}"),
        }
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_loop_with_no_validations_allowed_is_refused_up_front() {
        let (mut gp, _, _) = held_every_other_node();
        let outcome = local_gp_rate(
            &mut gp,
            validation_options(1e-4, 0),
            |_| Ok(()),
            |_| Ok(1.0),
            |_| Ok(1.0),
        );
        assert!(matches!(outcome, Err(SiError::Value(_))), "{outcome:?}");
    }

    #[test]
    fn the_conservative_variance_is_the_largest_of_the_energy_and_gradient_variances() {
        let got = conservative_variance(2, 3, &[0.5, 0.1], &[0.2, 0.9, 0.3, 0.05, 0.04, 0.02]);
        assert_eq!(got, vec![0.9, 0.1]);
    }

    #[test]
    fn the_energy_scale_variance_does_not_depend_on_the_length_unit() {
        let nodes = [0.0, 0.0, 1.0, 2.0, 3.0, 2.0];
        let energy = [0.5, 0.25, 0.125];
        let gradient = [4.0, 1.0, 2.0, 3.0, 5.0, 7.0];
        let got = energy_scale_variance(&nodes, 3, 2, &energy, &gradient);
        // node 0: 0.5 + 4*1 + 1*4 = 8.5; node 1: 0.25 + max(back 2*1+3*4,
        // forward 2*4+3*0) = 0.25 + 14; node 2: 0.125 + 5*4 + 7*0 = 20.125
        assert_eq!(got, vec![8.5, 14.25, 20.125]);
        let scale = 7.0;
        let long: Vec<f64> = nodes.iter().map(|v| v * scale).collect();
        let soft: Vec<f64> = gradient.iter().map(|v| v / (scale * scale)).collect();
        let rescaled = energy_scale_variance(&long, 3, 2, &energy, &soft);
        for (a, b) in got.iter().zip(&rescaled) {
            assert!((a - b).abs() <= 1e-12 * a.abs(), "{a} vs {b}");
        }
        assert_eq!(
            energy_scale_variance(&nodes[..2], 1, 2, &energy[..1], &gradient[..2]),
            vec![0.5]
        );
    }

    #[test]
    fn untrained_curvature_is_refused_before_any_true_call() {
        assert!(matches!(
            require_trained_curvature(CurvatureSource::Process, false),
            Err(SiError::UntrainedCurvature {
                source: std::borrow::Cow::Borrowed("process")
            })
        ));
        assert!(require_trained_curvature(CurvatureSource::Process, true).is_ok());
        assert!(require_trained_curvature(CurvatureSource::True, false).is_ok());
        assert!(require_trained_curvature(CurvatureSource::FinalTrue, false).is_ok());
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn the_process_curvature_loop_returns_the_typed_refusal_not_a_rate() {
        let capi = std::env::var("GPR_CAPI").expect("GPR_CAPI");
        let (x, h) = dimer_minimum();
        let nodes = path_nodes(&x);
        let mut gp = GpCurvaturePes::new(
            Dimer { poison: false },
            Path::new(&capi),
            &x,
            -1.0,
            &h,
            HillPolicy::Gp,
            tight,
        )
        .expect("gpridge");
        let options = LocalGpOptions {
            bar: 1e-3,
            max_rounds: 6,
            max_sweeps: 40,
            curvature: CurvatureSource::Process,
            beta: 1.0,
            round_budget: 1_000_000,
            acquisition: AcquisitionCriterion::Conservative,
            max_validations: 3,
        };
        let mut seeded = false;
        let mut solved = false;
        let refused = local_gp_rate(
            &mut gp,
            options,
            |gp| {
                seeded = true;
                gp.acquire(&nodes[..6], 1)
            },
            |_| {
                solved = true;
                Ok(0.0)
            },
            |_| Ok(0.0),
        );
        assert!(
            matches!(
                refused,
                Err(SiError::UntrainedCurvature {
                    source: std::borrow::Cow::Borrowed("process")
                })
            ),
            "{refused:?}"
        );
        assert!(
            !seeded && !solved,
            "no true call and no solve before the refusal"
        );
        assert_eq!(gp.stats.true_gradient_calls, 0);
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_rate_on_true_curvature_that_is_not_finite_fails_closed() {
        let capi = std::env::var("GPR_CAPI").expect("GPR_CAPI");
        let (x, h) = dimer_minimum();
        let nodes = path_nodes(&x);
        for curvature in [CurvatureSource::True, CurvatureSource::FinalTrue] {
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut gp = GpCurvaturePes::new(
                    Dimer { poison: false },
                    Path::new(&capi),
                    &x,
                    -1.0,
                    &h,
                    HillPolicy::Gp,
                    |_| {},
                )
                .expect("gpridge");
                let options = LocalGpOptions {
                    bar: 1e-4,
                    max_rounds: 3,
                    max_sweeps: 10,
                    curvature,
                    beta: 1.0,
                    round_budget: 1_000_000,
                    acquisition: AcquisitionCriterion::Conservative,
                    max_validations: 3,
                };
                let got = local_gp_rate(
                    &mut gp,
                    options,
                    |gp| gp.acquire(&nodes[..6], 1),
                    |_| Ok(bad),
                    |_| Ok(0.0),
                );
                assert!(got.is_err(), "{curvature:?} {bad}");
            }
        }
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_loop_that_ends_unconverged_on_process_curvature_reports_no_rate() {
        let capi = std::env::var("GPR_CAPI").expect("GPR_CAPI");
        let (x, h) = dimer_minimum();
        let nodes = path_nodes(&x);
        let ends = [nodes[..6].to_vec(), nodes[6 * 6..].to_vec()].concat();
        let mut gp = GpCurvaturePes::new(
            Dimer { poison: false },
            Path::new(&capi),
            &x,
            -1.0,
            &h,
            HillPolicy::Gp,
            tight,
        )
        .expect("gpridge");
        let options = LocalGpOptions {
            bar: 1e-3,
            max_rounds: 1,
            max_sweeps: 40,
            curvature: CurvatureSource::FinalTrue,
            beta: 1.0,
            round_budget: 1_000_000,
            acquisition: AcquisitionCriterion::Conservative,
            max_validations: 3,
        };
        let report = local_gp_rate(
            &mut gp,
            options,
            |gp| gp.acquire(&ends, 2),
            |view| {
                view.set_phase(Phase::Orbit);
                let got = view.evaluate(&nodes, 7, 6, 1);
                Ok(got.energy.iter().sum())
            },
            |_| Ok(0.0),
        )
        .expect("the loop runs");
        assert!(!report.converged);
        assert!(
            report.ln_kappa.is_none(),
            "a rate from process curvature must not be reported"
        );
        let round = &report.rounds[0];
        assert!(
            !round.true_curvature && round.ln_kappa.is_none() && round.untrained_ln_kappa.is_some()
        );
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_solve_that_never_ends_is_stopped_at_the_round_budget() {
        let capi = std::env::var("GPR_CAPI").expect("GPR_CAPI");
        let (x, h) = dimer_minimum();
        let nodes = path_nodes(&x);
        let ends = [nodes[..6].to_vec(), nodes[6 * 6..].to_vec()].concat();
        let mut gp = GpCurvaturePes::new(
            Dimer { poison: false },
            Path::new(&capi),
            &x,
            -1.0,
            &h,
            HillPolicy::Gp,
            tight,
        )
        .expect("gpridge");
        let options = LocalGpOptions {
            bar: 1e-3,
            max_rounds: 6,
            max_sweeps: 40,
            curvature: CurvatureSource::True,
            beta: 1.0,
            round_budget: 25,
            acquisition: AcquisitionCriterion::Conservative,
            max_validations: 3,
        };
        let stopped = local_gp_rate(
            &mut gp,
            options,
            |gp| gp.acquire(&ends, 2),
            |view| {
                view.set_phase(Phase::Orbit);
                loop {
                    view.evaluate(&nodes, 7, 6, 1);
                }
            },
            |_| Ok(0.0),
        );
        match stopped {
            Err(SiError::BudgetExhausted { spent, limit, .. }) => {
                assert_eq!(limit, 25);
                assert_eq!(spent, 26, "the call after the budget is the one stopped");
            }
            other => panic!("expected the budget refusal, got {other:?}"),
        }
        let zero = LocalGpOptions {
            round_budget: 0,
            ..options
        };
        assert!(matches!(
            local_gp_rate(&mut gp, zero, |_| Ok(()), |_| Ok(0.0), |_| Ok(0.0)),
            Err(SiError::Value(_))
        ));
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_non_finite_rate_or_true_answer_fails_closed() {
        let capi = std::env::var("GPR_CAPI").expect("GPR_CAPI");
        let (x, h) = dimer_minimum();
        let nodes = path_nodes(&x);
        let options = LocalGpOptions {
            bar: 1e-4,
            max_rounds: 3,
            max_sweeps: 10,
            curvature: CurvatureSource::True,
            beta: 1.0,
            round_budget: 1_000_000,
            acquisition: AcquisitionCriterion::Conservative,
            max_validations: 3,
        };

        let mut gp = GpCurvaturePes::new(
            Dimer { poison: false },
            Path::new(&capi),
            &x,
            -1.0,
            &h,
            HillPolicy::Gp,
            |_| {},
        )
        .expect("gpridge");
        let seeded = local_gp_rate(
            &mut gp,
            options,
            |gp| gp.acquire(&nodes[..6], 1),
            |_| Ok(f64::NAN),
            |_| Ok(0.0),
        );
        assert!(seeded.is_err());

        let mut poisoned = GpCurvaturePes::new(
            Dimer { poison: true },
            Path::new(&capi),
            &x,
            -1.0,
            &h,
            HillPolicy::Gp,
            |_| {},
        )
        .expect("gpridge");
        let refused = poisoned
            .acquire(&nodes[..6], 1)
            .expect_err("a NaN energy is refused");
        assert!(refused.to_string().contains("non-finite"));
        assert_eq!(poisoned.stats.observations, 0);
    }
}
