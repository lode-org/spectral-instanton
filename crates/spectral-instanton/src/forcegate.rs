//! Every geometry goes through one rgpot callback.
//!
//! rgpot-core returns forces. A repeated geometry is answered from the
//! callback's cache and is not evaluated again. A Hessian-vector product is
//! the closure installed with [`RgpotGate::set_product`]; without
//! one, [`RgpotGate::hvp`] refuses. A dense Hessian is the matrix installed
//! with [`RgpotGate::set_hessian`], or otherwise the central difference of the
//! gradient at the comparison step, counted once per matrix.
//! A non-finite matrix, a non-finite step, or a step that is not positive is
//! refused. An error from the infallible [`Pes::evaluate`] boundary is latched
//! for [`RgpotGate::take_failure`].

use std::collections::{HashMap, HashSet};
use std::os::raw::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::error::SiError;
use crate::pes::{Pes, PesDeriv};
use crate::workflow::remedy::Remedies;
use rgpot_core::potential::{PotentialCallback, PotentialImpl};
use rgpot_core::status::rgpot_status_t;
use rgpot_core::tensor::{
    rgpot_tensor_cpu_f64_2d, rgpot_tensor_cpu_f64_matrix3, rgpot_tensor_cpu_i32_1d,
    rgpot_tensor_data, rgpot_tensor_free, rgpot_tensor_owned_cpu_f64_2d,
};
use rgpot_core::types::{rgpot_force_input_t, rgpot_force_out_t};

/// Largest difference of a mixed second derivative and its transpose that counts as noise,
/// by the largest entry. Differences of converged gradients stay below 0.001, and a gradient
/// of another electronic state gives about 1.
pub(crate) const LARGEST_ASYMMETRY: f64 = 0.05;

/// Largest difference in hartree between the change of an energy over a short step and the
/// integral of the gradients that counts as noise. AM1 of hydroxymethylene stays below 3e-6,
/// and another electronic state is 0.2 away.
pub(crate) const LARGEST_ENERGY_JUMP: f64 = 1.0e-4;
/// Hartree/bohr. What an electronic-structure code leaves in a gradient is smaller.
pub(crate) const SMALLEST_GRADIENT_JUMP: f64 = 1.0e-4;
/// The same two by the size of the energy and of the gradient. A search that goes astray can ask
/// for geometries far away from the molecule, with energies of which the last digit is larger
/// than the two above.
const ROUNDING: f64 = 1.0e-10;

/// The same between two neighbours on a path, in hartree. They can be far apart, so it is
/// larger. A pair above it is only taken again.
const LARGEST_PATH_JUMP: f64 = 1.0e-2;
/// The same by the range of the energies on the path. Few points on a high barrier miss more.
const LARGEST_PATH_SHARE: f64 = 0.2;

/// Displacement in bohr to the second geometry of [`RgpotGate::settled`].
const NEIGHBOUR: f64 = 1.0e-3;

/// Shift in bohr of a geometry that is calculated again. It changes the rounding, on which the
/// state depends, and not the energy.
const NUDGE: f64 = 1.0e-9;

/// What gradients mean that do not belong to one surface.
pub(crate) const WRONG_STATE: &str = "Either the surface goes over to another electronic state at some geometries, or the forces are not the derivatives of the energy";

/// Steps of [`RgpotGate::checked_hessian`] after the first one, by that one.
const OTHER_STEPS: [f64; 3] = [0.9, 1.1, 0.8];

type OrbitCheck = Box<dyn FnMut(&dyn Fn(f64) -> Vec<f64>) -> Result<(), SiError> + Send>;

fn geometry_key(x: &[f64]) -> Vec<u64> {
    x.iter().map(|x| x.to_bits()).collect()
}

/// Columns that are the likely origin of an asymmetry above [`LARGEST_ASYMMETRY`]: those
/// with at least half of the largest total difference from their row.
fn asymmetric_columns(hess: &[f64], d: usize) -> Vec<usize> {
    let largest = hess.iter().fold(0.0_f64, |most, h| most.max(h.abs()));
    let apart = |row: usize, column: usize| (hess[row * d + column] - hess[column * d + row]).abs();
    let entries = (0..d).flat_map(|row| (0..row).map(move |column| (row, column)));
    if !entries
        .into_iter()
        .any(|(row, column)| apart(row, column) > LARGEST_ASYMMETRY * largest)
    {
        return Vec::new();
    }
    let totals: Vec<f64> = (0..d)
        .map(|column| (0..d).map(|row| apart(row, column)).sum())
        .collect();
    let most = totals.iter().fold(0.0_f64, |most, &total| most.max(total));
    (0..d).filter(|&c| totals[c] >= 0.5 * most).collect()
}

type Values = Vec<(f64, Vec<f64>)>;
type Batch = Box<dyn FnMut(&[Vec<f64>]) -> Result<Values, SiError> + Send>;
/// Geometries and the directions along which their Hessians are asked for.
pub(crate) type Pairs<'a> = &'a mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>;
/// The first argument is true for independent products.
type Expected = Box<dyn FnMut(bool, Pairs) -> bool + Send>;

struct Hook<F> {
    eval: F,
    n_dof: usize,
    calls: u64,
    hits: u64,
    hessians: u64,
    cache: HashMap<Vec<u64>, (f64, Vec<f64>)>,
    last: Option<(f64, Vec<f64>)>,
    failed: Option<SiError>,
}

/// Force evaluations dispatched by [`PotentialImpl::calculate`].
pub struct RgpotGate<F> {
    hook: Box<Hook<F>>,
    pot: PotentialImpl,
    product: Option<Box<dyn FnMut(&[f64], &[f64]) -> Result<Vec<f64>, SiError> + Send>>,
    independent: Option<Box<dyn FnMut(&[f64], &[f64]) -> Result<Vec<f64>, SiError> + Send>>,
    energies: Option<Box<dyn FnMut() -> Vec<[f64; 3]> + Send>>,
    orbit_check: Option<OrbitCheck>,
    mixed_step: Option<Box<dyn FnMut() -> Result<bool, SiError> + Send>>,
    hessian: Option<Box<dyn FnMut(&[f64]) -> Result<Vec<f64>, SiError> + Send>>,
    batch: Option<Batch>,
    expected: Option<Expected>,
    product_calls: u64,
    failed: Option<SiError>,
    /// Last directional product's op-count rounding bar. Zero until a jet records one.
    roundoff: Arc<AtomicU64>,
    spatial_dimension: Option<usize>,
    periodic: bool,
    remedies: Remedies,
}

impl<F> RgpotGate<F>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError>,
{
    pub fn new(eval: F) -> Self {
        let hook = Box::new(Hook {
            eval,
            n_dof: 0,
            calls: 0,
            hits: 0,
            hessians: 0,
            cache: HashMap::new(),
            last: None,
            failed: None,
        });
        let ptr = (&*hook) as *const Hook<F> as *mut c_void;
        let pot = PotentialImpl::new(trampoline::<F> as PotentialCallback, ptr, None);
        Self {
            hook,
            pot,
            product: None,
            independent: None,
            energies: None,
            orbit_check: None,
            mixed_step: None,
            hessian: None,
            batch: None,
            expected: None,
            product_calls: 0,
            failed: None,
            roundoff: Arc::new(AtomicU64::new(0)),
            spatial_dimension: None,
            periodic: false,
            remedies: Remedies::default(),
        }
    }

    /// Which settings its surface has. A new gate has none.
    pub(crate) fn set_remedies(&mut self, remedies: Remedies) {
        self.remedies = remedies;
    }

    fn refused(&self, reason: String) -> SiError {
        SiError::runtime(self.remedies.added_to(reason))
    }

    pub(crate) fn remedies(&self) -> Remedies {
        self.remedies
    }

    /// Declare a free molecule or a periodic cell.
    ///
    /// `None` leaves the gate anchored. [`crate::saddle_index`] leaves the free
    /// translations and rotations of a declared layout out of its count. The
    /// cold rate accepts a declared dimension for a one-dimensional free
    /// molecule, a periodic cell, or a pure translation. Dimension three stays
    /// on the system frame.
    pub fn with_layout(mut self, spatial_dimension: Option<usize>, periodic: bool) -> Self {
        self.spatial_dimension = spatial_dimension;
        self.periodic = periodic;
        self
    }

    /// Slot a jet writes with `ops * eps * scale` after each product.
    pub fn roundoff_slot(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.roundoff)
    }

    pub fn product_roundoff(&self) -> f64 {
        f64::from_bits(self.roundoff.load(Ordering::Relaxed))
    }

    /// Curvature closure. A later call replaces the one stored here.
    pub fn set_product<H>(&mut self, product: H)
    where
        H: FnMut(&[f64], &[f64]) -> Result<Vec<f64>, SiError> + Send + 'static,
    {
        self.product = Some(Box::new(product));
    }

    /// Curvature closure for [`Pes::independent_product`]. A later call
    /// replaces the one stored here.
    pub fn set_independent_product<H>(&mut self, product: H)
    where
        H: FnMut(&[f64], &[f64]) -> Result<Vec<f64>, SiError> + Send + 'static,
    {
        self.independent = Some(Box::new(product));
    }

    /// Closure for [`Pes::energies_of_product`]. A later call replaces the one stored here.
    pub(crate) fn set_energies_of_product<H>(&mut self, energies: H)
    where
        H: FnMut() -> Vec<[f64; 3]> + Send + 'static,
    {
        self.energies = Some(Box::new(energies));
    }

    /// Closure for [`Pes::check_orbit`]. A later call replaces the one stored here.
    pub(crate) fn set_orbit_check<H>(&mut self, check: H)
    where
        H: FnMut(&dyn Fn(f64) -> Vec<f64>) -> Result<(), SiError> + Send + 'static,
    {
        self.orbit_check = Some(Box::new(check));
    }

    /// Closure for [`Pes::shorten_a_mixed_step`]. A later call replaces the one stored here.
    pub(crate) fn set_mixed_step<H>(&mut self, shorten: H)
    where
        H: FnMut() -> Result<bool, SiError> + Send + 'static,
    {
        self.mixed_step = Some(Box::new(shorten));
    }

    /// Exact energy Hessian. A later call replaces the one stored here.
    /// [`Self::central_hessian`] uses it and does not difference forces.
    pub fn set_hessian<H>(&mut self, hessian: H)
    where
        H: FnMut(&[f64]) -> Result<Vec<f64>, SiError> + Send + 'static,
    {
        self.hessian = Some(Box::new(hessian));
    }

    /// Energies and gradients at many geometries at once, for those of a
    /// [`Pes::evaluate`] that are not in the cache.
    pub(crate) fn set_batch<B>(&mut self, batch: B)
    where
        B: FnMut(&[Vec<f64>]) -> Result<Values, SiError> + Send + 'static,
    {
        self.batch = Some(Box::new(batch));
    }

    /// Receives [`Pes::expect_products`] with `false` and
    /// [`Pes::expect_independent_products`] with `true`.
    pub(crate) fn set_expected<E>(&mut self, expected: E)
    where
        E: FnMut(bool, Pairs) -> bool + Send + 'static,
    {
        self.expected = Some(Box::new(expected));
    }

    /// Fills the cache with the geometries of `xs` in one batch and returns
    /// how many those are. After a batch that failed, [`Self::one`] asks for
    /// each and finds the one that is refused.
    fn evaluate_together(&mut self, xs: &[f64], n_dof: usize) -> u64 {
        let Some(batch) = self.batch.as_mut() else {
            return 0;
        };
        let mut seen = HashSet::new();
        let new: Vec<Vec<f64>> = xs
            .chunks_exact(n_dof.max(1))
            .filter(|x| {
                !self.hook.cache.contains_key(&geometry_key(x)) && seen.insert(geometry_key(x))
            })
            .map(<[f64]>::to_vec)
            .collect();
        if new.len() < 2 {
            return 0;
        }
        let Ok(values) = batch(&new) else {
            return 0;
        };
        if values.len() != new.len() || values.iter().any(|(_, g)| g.len() != n_dof) {
            return 0;
        }
        let answered = new.len() as u64;
        self.hook.calls += answered;
        let keys = new.iter().map(|x| geometry_key(x));
        self.hook.cache.extend(keys.zip(values));
        answered
    }

    /// Energies with gradients that the surface was asked for, also those that failed.
    pub fn calls(&self) -> u64 {
        self.hook.calls
    }

    pub fn hits(&self) -> u64 {
        self.hook.hits
    }

    pub fn hessians(&self) -> u64 {
        self.hook.hessians
    }

    /// Drop cached energies and gradients. The next geometry is evaluated
    /// again. Call counters are left as they are.
    pub fn clear_geometry_cache(&mut self) {
        self.hook.cache.clear();
    }

    pub fn product_calls(&self) -> u64 {
        self.product_calls
    }

    /// Take an error latched by the infallible [`Pes::evaluate`] boundary.
    ///
    /// `Pes::product` can return its error directly. Batch evaluation cannot,
    /// so it returns finite placeholders and requires the caller to fail the
    /// calculation after reading this latch. The stored error keeps its
    /// variant. A callback that crossed the rgpot status boundary is already
    /// [`SiError::Runtime`].
    pub fn take_failure(&mut self) -> Option<SiError> {
        self.failed.take()
    }

    /// Energy and `dV` for one geometry. A second call with the same
    /// coordinates does not evaluate the surface again.
    pub fn one(&mut self, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        self.hook.n_dof = x.len();
        self.hook.failed = None;
        let n_atoms = x.len().div_ceil(3).max(1);
        let mut pos = vec![0.0; n_atoms * 3];
        pos[..x.len()].copy_from_slice(x);
        let mut kinds = vec![1_i32; n_atoms];
        let mut cell = [0.0; 9];
        cell[0] = 100.0;
        cell[4] = 100.0;
        cell[8] = 100.0;
        let input = rgpot_force_input_t {
            positions: unsafe { rgpot_tensor_cpu_f64_2d(pos.as_mut_ptr(), n_atoms as i64, 3) },
            atomic_numbers: unsafe { rgpot_tensor_cpu_i32_1d(kinds.as_mut_ptr(), n_atoms as i64) },
            box_matrix: unsafe { rgpot_tensor_cpu_f64_matrix3(cell.as_mut_ptr()) },
        };
        let mut output = rgpot_force_out_t {
            forces: std::ptr::null_mut(),
            energy: 0.0,
            variance: 0.0,
        };
        let status = unsafe { self.pot.calculate(&input, &mut output) };
        unsafe {
            rgpot_tensor_free(input.positions);
            rgpot_tensor_free(input.atomic_numbers);
            rgpot_tensor_free(input.box_matrix);
        }
        if status != rgpot_status_t::RGPOT_SUCCESS {
            unsafe { rgpot_tensor_free(output.forces) };
            let why = self
                .hook
                .failed
                .clone()
                .unwrap_or_else(|| SiError::runtime(format!("rgpot status {status:?}")));
            return Err(why);
        }
        unsafe { rgpot_tensor_free(output.forces) };
        self.hook
            .last
            .clone()
            .ok_or_else(|| SiError::runtime("rgpot callback returned no gradient"))
    }

    /// [`Self::one`] for a geometry whose energy a result rests on alone. The energy has to fit
    /// that of a second geometry close by. When it does not, one of the two is of another
    /// electronic state, and both are taken again after a shift that is too small to matter.
    pub fn settled(&mut self, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let moved = |by: f64| -> Vec<f64> { x.iter().map(|x| x + by).collect() };
        for again in 0..=OTHER_STEPS.len() {
            let nudge = again as f64 * NUDGE;
            let here = self.one(&moved(nudge))?;
            let there = self.one(&moved(nudge + NEIGHBOUR))?;
            let slopes: f64 = here.1.iter().chain(&there.1).sum();
            if !((there.0 - here.0 - 0.5 * NEIGHBOUR * slopes).abs() > LARGEST_ENERGY_JUMP) {
                self.hook.cache.insert(geometry_key(x), here.clone());
                return Ok(here);
            }
        }
        Err(self.refused(format!(
            "the energies of the engine at two geometries {NEIGHBOUR} bohr apart do not fit its gradients there, after {} attempts. {WRONG_STATE}",
            1 + OTHER_STEPS.len(),
        )))
    }

    /// Points of a path that come from another electronic state are taken again. The energies
    /// of two neighbours have to fit their gradients, up to [`LARGEST_PATH_JUMP`]. On a path
    /// with few points a pair can miss that because it is far apart, so the fit only says which
    /// points to take again. What most of the calls agree on is the value of the point.
    fn settle_path(&mut self, xs: &[f64], points: &mut [(f64, Vec<f64>)]) -> Result<(), SiError> {
        let n_dof = xs.len() / points.len().max(1);
        let geometry = |i: usize| &xs[i * n_dof..(i + 1) * n_dof];
        let limit = |points: &[(f64, Vec<f64>)]| {
            let (low, high) = points
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), point| {
                    (low.min(point.0), high.max(point.0))
                });
            LARGEST_PATH_JUMP.max(LARGEST_PATH_SHARE * (high - low))
        };
        let mut largest = limit(points);
        let mut settled = vec![false; points.len()];
        let mut left = 0;
        while left + 1 < points.len() {
            let [a, b] = [&points[left], &points[left + 1]];
            let steps = geometry(left + 1).iter().zip(geometry(left));
            let slopes = a.1.iter().zip(&b.1).map(|(a, b)| a + b);
            let integral: f64 = steps
                .zip(slopes)
                .map(|((b, a), slope)| (b - a) * slope)
                .sum();
            let apart = (b.0 - a.0 - 0.5 * integral).abs() > largest;
            let Some(at) = [left, left + 1]
                .into_iter()
                .find(|&at| apart && !settled[at])
            else {
                left += 1;
                continue;
            };
            settled[at] = true;
            let mut calls = vec![points[at].clone()];
            for again in 1..=3 {
                let nudge = f64::from(again) * NUDGE;
                let moved: Vec<f64> = geometry(at).iter().map(|x| x + nudge).collect();
                calls.push(self.one(&moved)?);
            }
            let energy = LARGEST_ENERGY_JUMP.max(ROUNDING * calls[0].0.abs());
            let steepest = (calls[0].1.iter()).fold(0.0_f64, |most, slope| most.max(slope.abs()));
            let slope = SMALLEST_GRADIENT_JUMP.max(ROUNDING * steepest);
            let agree = |point: &(f64, Vec<f64>)| {
                let same = |other: &&(f64, Vec<f64>)| {
                    let mut slopes = other.1.iter().zip(&point.1);
                    (other.0 - point.0).abs() <= energy
                        && slopes.all(|(a, b)| (a - b).abs() <= slope)
                };
                calls.iter().filter(same).count() >= 3
            };
            let Some(value) = calls.iter().find(|point| agree(point)) else {
                return Err(self.refused(format!(
                    "the energy or the gradient of the engine at one geometry on the path changes from call to call. {WRONG_STATE}"
                )));
            };
            if *value != points[at] {
                self.hook
                    .cache
                    .insert(geometry_key(geometry(at)), value.clone());
                points[at] = value.clone();
                // The wrong energy may have hidden smaller ones behind a larger limit.
                largest = limit(points);
                left = 0;
            }
        }
        Ok(())
    }

    /// `H v` from the closure passed to [`Self::set_product`].
    pub fn hvp(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        if x.len() != v.len() {
            return Err(SiError::value("Hessian action length"));
        }
        let Some(product) = self.product.as_mut() else {
            return Err(SiError::runtime("rgpot curvature product was not supplied"));
        };
        self.product_calls += 1;
        let out = product(x, v)?;
        if out.len() != x.len() {
            return Err(SiError::value("Hessian action length"));
        }
        Ok(out)
    }
}

impl<F> Pes for RgpotGate<F>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError>,
{
    fn settled(&mut self, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        RgpotGate::settled(self, x)
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        self.hvp(x, v)
    }

    fn check_orbit(&mut self, at: &dyn Fn(f64) -> Vec<f64>) -> Result<(), SiError> {
        self.orbit_check.as_mut().map_or(Ok(()), |check| check(at))
    }

    fn shorten_a_mixed_step(&mut self) -> Result<bool, SiError> {
        self.mixed_step
            .as_mut()
            .map_or(Ok(false), |shorten| shorten())
    }

    fn independent_product(&mut self, x: &[f64], v: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        if x.len() != v.len() {
            return Err(SiError::value("Hessian action length"));
        }
        let Some(product) = self.independent.as_mut() else {
            return Ok(None);
        };
        self.product_calls += 1;
        let out = product(x, v)?;
        if out.len() != x.len() {
            return Err(SiError::value("Hessian action length"));
        }
        Ok(Some(out))
    }

    fn energies_of_product(&mut self) -> Vec<[f64; 3]> {
        self.energies
            .as_mut()
            .map_or_else(Vec::new, |energies| energies())
    }

    fn expect_products(&mut self, pairs: Pairs) -> bool {
        self.expected
            .as_mut()
            .is_some_and(|expected| expected(false, pairs))
    }

    fn expect_independent_products(&mut self, pairs: Pairs) -> bool {
        self.expected
            .as_mut()
            .is_some_and(|expected| expected(true, pairs))
    }

    /// The matrix from [`Self::set_hessian`].
    fn whole_hessian(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        let Some(hessian) = self.hessian.as_mut() else {
            return Ok(None);
        };
        let whole = hessian(x)?;
        self.hook.hessians += 1;
        Ok(Some(whole))
    }

    fn certified_bernstein_hessian_bound(
        &mut self,
        orbit: &crate::pes::BernsteinOrbit<'_>,
    ) -> Result<f64, SiError> {
        let _ = orbit;
        Err(SiError::uncertified(
            crate::error::Uncertified::MissingBound(crate::error::MissingBound::RgpotBernsteinHvp),
        ))
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }

    fn spatial_dimension(&self) -> Option<usize> {
        self.spatial_dimension
    }

    fn periodic(&self) -> bool {
        self.periodic
    }

    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        let mut points = Vec::with_capacity(n_geom);
        let answered = self.evaluate_together(&xs[..n_geom * n_dof], n_dof);
        for i in 0..n_geom {
            match self.one(&xs[i * n_dof..(i + 1) * n_dof]) {
                Ok(point) => points.push(point),
                Err(error) => {
                    self.failed.get_or_insert(error);
                    points.push((0.0, vec![0.0; n_dof]));
                }
            }
        }
        if self.failed.is_none() {
            if let Err(error) = self.settle_path(xs, &mut points) {
                self.failed = Some(error);
            }
        }
        let energy = points.iter().map(|point| point.0).collect();
        let gradient = points.into_iter().flat_map(|point| point.1).collect();
        self.hook.hits -= answered;
        let hessian = if deriv >= 2 {
            let mut blocks = Vec::with_capacity(n_geom * n_dof * n_dof);
            for i in 0..n_geom {
                if self.failed.is_some() {
                    blocks.extend(std::iter::repeat_n(0.0, n_dof * n_dof));
                    continue;
                }
                let row = &xs[i * n_dof..(i + 1) * n_dof];
                match self.central_hessian(row, crate::cbe::HESS_STEP) {
                    Ok(block) => blocks.extend(block),
                    Err(error) => {
                        self.failed.get_or_insert(error);
                        blocks.extend(std::iter::repeat_n(0.0, n_dof * n_dof));
                    }
                }
            }
            Some(blocks)
        } else {
            None
        };
        PesDeriv {
            energy,
            gradient: if deriv >= 1 { Some(gradient) } else { None },
            hessian,
        }
    }
}

impl<F> RgpotGate<F>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError>,
{
    /// The matrix from [`Self::set_hessian`] when one is installed, and `step`
    /// is then unused. Otherwise the central difference of the gradient at
    /// `step`, the same probe the comparison surface uses. The centre geometry
    /// is not evaluated again.
    pub fn central_hessian(&mut self, x: &[f64], step: f64) -> Result<Vec<f64>, SiError> {
        if let Some(hessian) = self.hessian.as_mut() {
            let hess = hessian(x)?;
            if hess.len() != x.len().saturating_mul(x.len()) {
                return Err(SiError::value("Hessian length"));
            }
            if hess.iter().any(|value| !value.is_finite()) {
                return Err(SiError::NonFinite {
                    quantity: std::borrow::Cow::Borrowed("Hessian"),
                });
            }
            self.hook.hessians += 1;
            return Ok(hess);
        }
        if !step.is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("Hessian step"),
            });
        }
        if !(step > 0.0) {
            return Err(SiError::value("Hessian step is not positive"));
        }
        let d = x.len();
        let mut hess = vec![0.0; d * d];
        for column in 0..d {
            self.difference_column(x, step, column, &mut hess)?;
        }
        self.symmetric_hessian(d, hess)
    }

    /// [`Self::central_hessian`] of an engine whose self-consistent field can settle on
    /// another electronic state at some geometries. One gradient of another state shows as
    /// a column that does not equal its row. Such columns are taken again with other steps,
    /// and a matrix that stays asymmetric is refused.
    pub fn checked_hessian(&mut self, x: &[f64], step: f64) -> Result<Vec<f64>, SiError> {
        if self.hessian.is_some() || !(step.is_finite() && step > 0.0) {
            return self.central_hessian(x, step);
        }
        let d = x.len();
        let mut hess = vec![0.0; d * d];
        for column in 0..d {
            self.difference_column(x, step, column, &mut hess)?;
        }
        for factor in OTHER_STEPS {
            let suspects = asymmetric_columns(&hess, d);
            if suspects.is_empty() {
                break;
            }
            for column in suspects {
                self.difference_column(x, factor * step, column, &mut hess)?;
            }
        }
        if asymmetric_columns(&hess, d).is_empty() {
            return self.symmetric_hessian(d, hess);
        }
        Err(self.refused(format!(
            "the gradients of the engine near one geometry do not belong to one smooth surface: the second derivatives of two coordinates depend on their order by more than {:.0} % of the largest one, with {} different steps. {WRONG_STATE}",
            100.0 * LARGEST_ASYMMETRY,
            1 + OTHER_STEPS.len(),
        )))
    }

    /// Column `column` of the Hessian from the gradients at `x` plus and minus `step`.
    fn difference_column(
        &mut self,
        x: &[f64],
        step: f64,
        column: usize,
        hess: &mut [f64],
    ) -> Result<(), SiError> {
        let d = x.len();
        let mut plus = x.to_vec();
        let mut minus = x.to_vec();
        plus[column] += step;
        minus[column] -= step;
        let (_, gp) = self.one(&plus)?;
        let (_, gm) = self.one(&minus)?;
        for row in 0..d {
            hess[row * d + column] = (gp[row] - gm[row]) / (2.0 * step);
        }
        Ok(())
    }

    /// The mean of `hess` and its transpose, counted as one Hessian.
    fn symmetric_hessian(&mut self, d: usize, mut hess: Vec<f64>) -> Result<Vec<f64>, SiError> {
        for row in 0..d {
            for column in (row + 1)..d {
                let mean = 0.5 * (hess[row * d + column] + hess[column * d + row]);
                hess[row * d + column] = mean;
                hess[column * d + row] = mean;
            }
        }
        if hess.iter().any(|value| !value.is_finite()) {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("Hessian"),
            });
        }
        self.hook.hessians += 1;
        Ok(hess)
    }
}

unsafe extern "C" fn trampoline<F>(
    user_data: *mut c_void,
    input: *const rgpot_force_input_t,
    output: *mut rgpot_force_out_t,
) -> rgpot_status_t
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError>,
{
    let hooked = catch_unwind(AssertUnwindSafe(|| unsafe {
        answer::<F>(user_data, input, output)
    }));
    match hooked {
        Ok(Ok(())) => rgpot_status_t::RGPOT_SUCCESS,
        Ok(Err(error)) => {
            if !user_data.is_null() {
                unsafe { (*(user_data as *mut Hook<F>)).failed = Some(error) };
            }
            rgpot_status_t::RGPOT_INTERNAL_ERROR
        }
        Err(_) => rgpot_status_t::RGPOT_INTERNAL_ERROR,
    }
}

unsafe fn answer<F>(
    user_data: *mut c_void,
    input: *const rgpot_force_input_t,
    output: *mut rgpot_force_out_t,
) -> Result<(), SiError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError>,
{
    if user_data.is_null() || input.is_null() || output.is_null() {
        return Err(SiError::runtime("rgpot callback received a null pointer"));
    }
    let hook = unsafe { &mut *(user_data as *mut Hook<F>) };
    let positions = unsafe { (*input).positions };
    if positions.is_null() {
        return Err(SiError::runtime("rgpot positions are null"));
    }
    let data = unsafe { rgpot_tensor_data(positions) } as *const f64;
    if data.is_null() {
        return Err(SiError::runtime("rgpot positions have no data"));
    }
    let n_dof = hook.n_dof;
    let n_atoms = n_dof.div_ceil(3).max(1);
    let raw = unsafe { std::slice::from_raw_parts(data, n_atoms * 3) };
    let x = raw[..n_dof].to_vec();
    let key = geometry_key(&x);
    let (energy, gradient) = if let Some(cached) = hook.cache.get(&key) {
        hook.hits += 1;
        cached.clone()
    } else {
        hook.calls += 1;
        let got = (hook.eval)(&x)?;
        if got.1.len() != n_dof {
            return Err(SiError::runtime(
                "the surface gradient length does not match the geometry",
            ));
        }
        hook.cache.insert(key, got.clone());
        got
    };
    hook.last = Some((energy, gradient.clone()));
    let mut forces = vec![0.0; n_atoms * 3];
    for (slot, component) in forces.iter_mut().zip(&gradient) {
        *slot = -component;
    }
    unsafe {
        (*output).energy = energy;
        (*output).variance = 0.0;
        (*output).forces = rgpot_tensor_owned_cpu_f64_2d(forces.as_ptr(), n_atoms as i64, 3);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn a_call_that_fails_is_counted() {
        let mut gate = RgpotGate::new(|x: &[f64]| match x[0] {
            x if x > 0.0 => Err(SiError::runtime("the engine did not converge")),
            x => Ok((0.5 * x * x, vec![x])),
        });
        gate.one(&[-1.0]).unwrap();
        gate.one(&[-1.0]).unwrap();
        gate.one(&[1.0]).unwrap_err();
        assert_eq!((gate.calls(), gate.hits()), (2, 1));
    }

    #[test]
    fn a_settled_energy_is_never_that_of_another_state() {
        let surface = |x: &[f64]| (0.3 * x[0] * x[0] - 0.1 * x[1], vec![0.6 * x[0], -0.1]);
        let x = [0.4, -1.3];
        for wrong in 0..8_u32 {
            let mut calls = 0;
            let mut gate = RgpotGate::new(|x: &[f64]| {
                let (energy, gradient) = surface(x);
                let other = wrong >> calls & 1 == 1;
                calls += 1;
                Ok((energy + if other { 0.17 } else { 0.0 }, gradient))
            });
            let found = gate.settled(&x);
            // Two wrong energies side by side look like one surface.
            if wrong & 3 == 3 {
                continue;
            }
            assert!((found.unwrap().0 - surface(&x).0).abs() < 1e-8, "{wrong}");
            assert!((gate.one(&x).unwrap().0 - surface(&x).0).abs() < 1e-8);
        }
        let mut odd = false;
        let mut changing = RgpotGate::new(|x: &[f64]| {
            odd = !odd;
            Ok((surface(x).0 + if odd { 0.17 } else { 0.0 }, surface(x).1))
        });
        let error = changing.settled(&x).unwrap_err().to_string();
        assert!(error.contains("electronic state"), "{error}");
    }

    #[test]
    fn a_point_of_another_state_on_a_path_is_taken_again() {
        let surface = |x: f64| (0.1 * x.cos(), -0.1 * x.sin());
        let run = |spacing: f64, wrong: u64| {
            let path: Vec<f64> = (0..6).map(|i| spacing * f64::from(i)).collect();
            let mut calls = 0;
            let mut gate = RgpotGate::new(|x: &[f64]| {
                let (energy, slope) = surface(x[0]);
                let other = wrong >> calls & 1 == 1;
                calls += 1;
                let (up, turn) = if other { (0.17, 0.05) } else { (0.0, 0.0) };
                Ok((energy + up, vec![slope + turn]))
            });
            let got = gate.evaluate(&path, 6, 1, 1);
            assert!(gate.take_failure().is_none(), "{spacing} {wrong:b}");
            let gradient = got.gradient.unwrap();
            for (i, &x) in path.iter().enumerate() {
                let (energy, slope) = surface(x);
                assert!((got.energy[i] - energy).abs() < 1e-8, "{wrong:b} {i}");
                assert!((gradient[i] - slope).abs() < 1e-8, "{wrong:b} {i}");
                assert_eq!(gate.one(&[x]).unwrap().0, got.energy[i]);
            }
            gate.calls()
        };
        assert_eq!(run(0.3, 0), 6);
        // One point, two side by side, and two apart.
        for wrong in [1, 2, 4, 32, 3, 12, 48, 9, 33] {
            assert!(run(0.3, wrong) <= 6 + 4 * 3, "{wrong:b}");
        }
        // Few points: every pair looks wrong, also when one of the new calls is wrong.
        for wrong in [0, 1 << 6, 1 << 7, 1 << 9, 1 << 12] {
            assert_eq!(run(2.5, wrong), 6 + 6 * 3, "{wrong:b}");
        }
        let mut calls = 0;
        let mut changing = RgpotGate::new(|x: &[f64]| {
            calls += 1;
            Ok((surface(x[0]).0 + 0.17 * f64::from(calls), vec![0.0]))
        });
        changing.evaluate(&[0.0, 0.1], 2, 1, 1);
        let error = changing.take_failure().unwrap().to_string();
        assert!(error.contains("electronic state"), "{error}");
    }

    /// A search that goes astray asks for a path far away from the molecule. The
    /// energies there are so large that their last digit is more than any
    /// change that counts elsewhere.
    #[test]
    fn rounding_of_a_huge_energy_is_no_change_of_the_engine() {
        let run = |change: f64| {
            let mut call = 0;
            let mut gate = RgpotGate::new(|x: &[f64]| {
                call += 1;
                let shift = 1.0 + change * f64::from(call);
                Ok((shift * x[0].powi(4), vec![shift * 4.0 * x[0].powi(3)]))
            });
            gate.evaluate(&[1.0e6, 1.0e7, 1.0e8], 3, 1, 1);
            gate.take_failure()
        };
        assert!(run(0.0).is_none());
        assert!(run(4.0 * f64::EPSILON).is_none());
        let refused = run(1.0e-6).expect("another energy at each call");
        assert!(
            refused.to_string().contains("from call to call"),
            "{refused}"
        );
    }

    /// An engine that changes its answer at an ordinary geometry is refused from
    /// the same change on as before, in the energy and in the gradient alone.
    #[test]
    fn a_change_at_an_ordinary_geometry_is_still_refused() {
        // Energies of a molecule are large next to a barrier.
        let run = |energy: f64, slope: f64| {
            let mut call = 0;
            let mut gate = RgpotGate::new(|x: &[f64]| {
                call += 1;
                let calls = f64::from(call);
                Ok((-100.0 + x[0] + energy * calls, vec![-1.0 + slope * calls]))
            });
            gate.evaluate(&[0.0, 0.1], 2, 1, 1);
            gate.take_failure().map(|refused| refused.to_string())
        };
        let (kept, changed) = (0.4 * LARGEST_ENERGY_JUMP, 1.1 * LARGEST_ENERGY_JUMP);
        assert_eq!(run(kept, 0.0), None);
        assert_eq!(run(0.0, kept), None);
        for refused in [run(changed, 0.0), run(0.0, changed)] {
            let refused = refused.expect("an engine that changes");
            assert!(refused.contains("from call to call"), "{refused}");
        }
    }

    /// Shifts of the energy and of the gradient at some calls of a path.
    #[test]
    fn a_wrong_answer_on_a_path_does_not_hide_another() {
        let surface = |x: f64| (0.1 * x.cos(), -0.1 * x.sin());
        let path: Vec<f64> = (0..6).map(|i| 0.3 * f64::from(i)).collect();
        let cases: [&[(usize, f64, f64)]; 3] = [
            // The range of the energies with the large shift allows the small one.
            &[(1, 0.05, 0.0), (4, 0.9, 0.0)],
            &[(0, 0.05, 0.0), (5, 0.9, 0.0)],
            // The right energy with a wrong gradient.
            &[(3, 0.0, 0.2)],
        ];
        for wrong in cases {
            let mut call = 0;
            let mut gate = RgpotGate::new(|x: &[f64]| {
                let (energy, slope) = surface(x[0]);
                let (up, turn) = wrong
                    .iter()
                    .find(|shift| shift.0 == call)
                    .map_or((0.0, 0.0), |shift| (shift.1, shift.2));
                call += 1;
                Ok((energy + up, vec![slope + turn]))
            });
            let got = gate.evaluate(&path, 6, 1, 1);
            assert!(gate.take_failure().is_none(), "{wrong:?}");
            let gradient = got.gradient.unwrap();
            for (i, &x) in path.iter().enumerate() {
                let (energy, slope) = surface(x);
                assert!((got.energy[i] - energy).abs() < 1e-8, "{wrong:?} {i}");
                assert!((gradient[i] - slope).abs() < 1e-8, "{wrong:?} {i}");
            }
        }
    }

    #[test]
    fn the_gate_has_no_bernstein_hvp_bound() {
        let coeff = [0.1_f64, 0.02];
        let orbit = crate::pes::BernsteinOrbit {
            rho: 1.2,
            coeff: &coeff,
            k_count: 1,
            dim: 2,
            theta_star: 1.0,
            sigma: 1.0,
        };
        let mut gate = RgpotGate::new(|x: &[f64]| Ok((0.0, vec![0.0; x.len()])));
        match gate.certified_bernstein_hessian_bound(&orbit) {
            Err(SiError::Uncertified(crate::error::Uncertified::MissingBound(
                crate::error::MissingBound::RgpotBernsteinHvp,
            ))) => {}
            other => panic!("expected the rgpot Bernstein refusal, got {other:?}"),
        }
    }

    #[test]
    fn batch_errors_are_latched_without_nan_placeholders() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&attempts);
        let mut gate = RgpotGate::new(move |_x: &[f64]| -> Result<(f64, Vec<f64>), SiError> {
            observed.fetch_add(1, Ordering::Relaxed);
            Err(SiError::runtime("typed engine failure"))
        });
        let got = gate.evaluate(&[1.0, 2.0], 1, 2, 2);
        assert_eq!(got.energy, vec![0.0]);
        assert_eq!(got.gradient, Some(vec![0.0, 0.0]));
        assert_eq!(got.hessian, Some(vec![0.0; 4]));
        assert!(got.energy.iter().all(|value| value.is_finite()));
        assert_eq!(attempts.load(Ordering::Relaxed), 1);
        let failure = gate.take_failure().expect("latched failure");
        assert!(matches!(
            failure,
            SiError::Runtime(message) if message.contains("typed engine failure")
        ));
        assert!(gate.take_failure().is_none());
    }

    fn bent_triatomic() -> (Vec<f64>, Vec<f64>) {
        let geometry = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let masses = vec![1.0; geometry.len()];
        (geometry, masses)
    }

    #[test]
    fn the_gate_forwards_a_molecular_layout_to_the_climb() {
        use crate::pes::Pes;
        let (geometry, masses) = bent_triatomic();
        let bare = RgpotGate::new(|x: &[f64]| Ok((0.0, vec![0.0; x.len()])));
        let anchored = bare
            .rigid_symmetry(&geometry, &masses)
            .expect("anchored symmetry");
        assert_eq!(anchored, crate::rigid::RigidSymmetry::ANCHORED);
        let gate =
            RgpotGate::new(|x: &[f64]| Ok((0.0, vec![0.0; x.len()]))).with_layout(Some(3), false);
        let symmetry = gate
            .rigid_symmetry(&geometry, &masses)
            .expect("molecular symmetry");
        assert_eq!(symmetry.translations, 3);
        assert_eq!(symmetry.rotations, 3);
        let (basis, _, _) =
            crate::spectral::eckart_basis(&geometry, &masses).expect("eckart basis");
        assert_eq!(basis.len() / geometry.len(), symmetry.rigid_modes());
    }

    #[test]
    fn the_gate_forwards_a_periodic_layout() {
        use crate::pes::Pes;
        let geometry = vec![0.0, 0.0, 1.0, 0.0];
        let masses = vec![1.0; geometry.len()];
        let gate =
            RgpotGate::new(|x: &[f64]| Ok((0.0, vec![0.0; x.len()]))).with_layout(Some(2), true);
        let symmetry = gate
            .rigid_symmetry(&geometry, &masses)
            .expect("periodic symmetry");
        assert_eq!(symmetry.translations, 2);
        assert_eq!(symmetry.rotations, 0);
        assert!(gate.periodic());
        assert_eq!(gate.spatial_dimension(), Some(2));
    }

    #[test]
    fn an_installed_hessian_failure_keeps_its_variant_in_the_latch() {
        let mut gate = RgpotGate::new(|x: &[f64]| Ok((0.0, vec![0.0; x.len()])));
        gate.set_hessian(|_| Ok(vec![f64::NAN]));
        let got = gate.evaluate(&[1.0], 1, 1, 2);
        assert_eq!(got.energy, vec![0.0]);
        assert_eq!(got.hessian, Some(vec![0.0]));
        assert!(got.energy.iter().all(|value| value.is_finite()));
        assert!(matches!(
            gate.take_failure(),
            Some(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("Hessian")
            })
        ));
    }

    #[test]
    fn a_non_finite_finite_difference_hessian_is_refused() {
        let mut gate = RgpotGate::new(|x: &[f64]| Ok((0.0, vec![f64::NAN; x.len()])));
        let err = gate
            .central_hessian(&[1.0], 1.0e-3)
            .expect_err("NaN Hessian");
        assert!(err.to_string().contains("not finite"));
        assert_eq!(gate.hessians(), 0);
    }

    #[test]
    fn a_zero_or_non_finite_hessian_step_is_refused() {
        let mut gate = RgpotGate::new(|x: &[f64]| Ok((0.0, vec![0.0; x.len()])));
        for step in [0.0, -1.0e-3, f64::NAN, f64::INFINITY] {
            let err = gate
                .central_hessian(&[1.0], step)
                .expect_err("Hessian step");
            assert!(
                err.to_string().contains("Hessian step") || err.to_string().contains("not finite"),
                "{step}: {err}"
            );
        }
    }

    #[test]
    fn an_installed_hessian_is_used_and_makes_no_force_call() {
        let calls = Arc::new(AtomicU64::new(0));
        let seen = Arc::clone(&calls);
        let mut gate = RgpotGate::new(move |x: &[f64]| {
            seen.fetch_add(1, Ordering::Relaxed);
            Ok((0.0, vec![0.0; x.len()]))
        });
        gate.set_hessian(|x| {
            let n = x.len();
            let mut hessian = vec![0.0; n * n];
            for i in 0..n {
                hessian[i * n + i] = 3.0;
            }
            Ok(hessian)
        });
        let hessian = gate
            .central_hessian(&[1.0, 2.0], 1.0e-5)
            .expect("analytic Hessian");
        assert_eq!(hessian, vec![3.0, 0.0, 0.0, 3.0]);
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert_eq!(gate.hessians(), 1);
    }

    #[test]
    fn a_non_finite_installed_hessian_is_refused() {
        let mut gate = RgpotGate::new(|x: &[f64]| Ok((0.0, vec![0.0; x.len()])));
        gate.set_hessian(|_| Ok(vec![f64::NAN]));
        let err = gate
            .central_hessian(&[1.0], 1.0e-5)
            .expect_err("NaN analytic Hessian");
        assert!(matches!(
            err,
            SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("Hessian")
            }
        ));
        assert_eq!(gate.hessians(), 0);
        gate.set_hessian(|_| Ok(vec![1.0, 2.0]));
        let err = gate
            .central_hessian(&[1.0], 1.0e-5)
            .expect_err("short Hessian");
        assert!(err.to_string().contains("Hessian length"));
    }

    #[test]
    fn a_missing_hessian_closure_differences_forces() {
        let calls = Arc::new(AtomicU64::new(0));
        let seen = Arc::clone(&calls);
        let mut gate = RgpotGate::new(move |x: &[f64]| {
            seen.fetch_add(1, Ordering::Relaxed);
            Ok((0.0, vec![0.0; x.len()]))
        });
        let hessian = gate
            .central_hessian(&[1.0], 1.0e-3)
            .expect("finite-difference Hessian");
        assert_eq!(hessian, vec![0.0]);
        assert!(calls.load(Ordering::Relaxed) >= 2);
        assert_eq!(gate.hessians(), 1);
    }

    /// Gradient of a quadratic form that is wrong where `wrong` says so.
    fn jumping(
        wrong: impl Fn(&[f64]) -> bool,
    ) -> impl FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> {
        move |x: &[f64]| {
            let jump = if wrong(x) { 0.2 } else { 0.0 };
            let gradient = vec![
                2.0 * x[0] + 0.5 * x[1] + jump,
                0.5 * x[0] + x[1] - 0.3 * x[2] - 0.7 * jump,
                3.0 * x[2] - 0.3 * x[1] + 0.1 * jump,
            ];
            Ok((0.0, gradient))
        }
    }

    const FORM: [f64; 9] = [2.0, 0.5, 0.0, 0.5, 1.0, -0.3, 0.0, -0.3, 3.0];

    #[test]
    fn a_checked_hessian_survives_one_gradient_of_another_state() {
        let step = 5.0e-3;
        for column in 0..3 {
            let wrong = move |x: &[f64]| x[column] == step;
            let raw = RgpotGate::new(jumping(wrong))
                .central_hessian(&[0.0; 3], step)
                .unwrap();
            assert!(raw.iter().zip(FORM).any(|(a, b)| (a - b).abs() > 1.0));
            let mut gate = RgpotGate::new(jumping(wrong));
            let checked = gate.checked_hessian(&[0.0; 3], step).unwrap();
            assert!(checked.iter().zip(FORM).all(|(a, b)| (a - b).abs() < 1e-10));
            assert_eq!(gate.hessians(), 1);
            assert!(gate.calls() <= 12);
        }
    }

    #[test]
    fn a_checked_hessian_without_a_jump_costs_nothing_more() {
        let mut gate = RgpotGate::new(jumping(|_| false));
        let checked = gate.checked_hessian(&[0.0; 3], 5.0e-3).unwrap();
        let mut plain = RgpotGate::new(jumping(|_| false));
        assert_eq!(checked, plain.central_hessian(&[0.0; 3], 5.0e-3).unwrap());
        assert_eq!(gate.calls(), 6);
        assert_eq!(plain.calls(), 6);
    }

    #[test]
    fn a_checked_hessian_on_a_step_between_two_states_is_refused() {
        let mut gate = RgpotGate::new(jumping(|x| x[0] > 1.0e-3));
        let error = gate.checked_hessian(&[0.0; 3], 5.0e-3).unwrap_err();
        assert!(error.to_string().contains("another electronic state"));
        assert_eq!(gate.hessians(), 0);
    }

    #[test]
    fn clearing_the_geometry_cache_evaluates_the_same_point_again() {
        let calls = Arc::new(AtomicU64::new(0));
        let seen = Arc::clone(&calls);
        let mut gate = RgpotGate::new(move |x: &[f64]| {
            seen.fetch_add(1, Ordering::Relaxed);
            Ok((1.0, vec![0.0; x.len()]))
        });
        let x = [0.2, -0.4, 0.1];
        gate.one(&x).expect("first evaluation");
        gate.one(&x).expect("cached evaluation");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        gate.clear_geometry_cache();
        gate.one(&x).expect("evaluation after the cache is cleared");
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }
}
