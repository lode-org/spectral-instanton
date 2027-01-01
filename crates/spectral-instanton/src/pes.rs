use std::fmt;

use maryada::IntervalOps;

use crate::error::{MissingBound, ShapeContext, ShapeRefusal, SiError, Uncertified};
use crate::forcegate::LARGEST_ASYMMETRY;

/// Chirped cosine orbit on a Bernstein ellipse, as binary64 coefficients.
///
/// Public because the `Pes` certificate methods name this type.
/// Re-exported next to [`crate::Pes`].
#[derive(Clone, Copy, Debug)]
pub struct BernsteinOrbit<'a> {
    /// Sum of the semi-axes. Must exceed 1.
    pub rho: f64,
    /// `dim * k_count` cosine coefficients, with the coordinate index varying
    /// fastest: `coeff[dim * k + axis]` multiplies `cos(k φ)`.
    pub coeff: &'a [f64],
    /// Number of finite cosine modes, including mode zero.
    pub k_count: usize,
    /// Coordinate count.
    pub dim: usize,
    /// Kink centre `θ*` in `(0, π)`.
    pub theta_star: f64,
    /// Positive chirp width in `cos θ`.
    pub sigma: f64,
}

/// Why a surface returns no Taylor jet.
#[derive(Debug, Clone)]
pub enum TaylorRefusal {
    /// The surface has no exact Taylor mode.
    NoJet,
    /// The point, the direction or the order does not fit the surface.
    Shape(&'static str),
    /// The enclosure of a compared value contains the threshold.
    Branch {
        test: &'static str,
        value: maryada::Interval,
    },
    /// The enclosure of an argument reaches the edge of the function's analytic domain.
    Domain {
        function: &'static str,
        value: maryada::Interval,
    },
}

impl fmt::Display for TaylorRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TaylorRefusal::NoJet => f.write_str("the surface has no exact Taylor jet"),
            TaylorRefusal::Shape(what) => write!(f, "Taylor jet shape: {what}"),
            TaylorRefusal::Branch { test, value } => write!(
                f,
                "branch {test}: [{:e}, {:e}] contains the threshold",
                value.inf(),
                value.sup()
            ),
            TaylorRefusal::Domain { function, value } => write!(
                f,
                "{function} at [{:e}, {:e}] is outside its analytic domain",
                value.inf(),
                value.sup()
            ),
        }
    }
}

impl std::error::Error for TaylorRefusal {}

/// One directional jet of the gradient along `v`.
///
/// `value` is `H v`. `cubic` is `D³V(v, v)`. `quartic` is `D⁴V(v, v, v)`.
/// A potential whose Hessian does not depend on position has both of those
/// vectors equal to zero, because those derivatives vanish identically.
/// `roundoff` is `ops * eps * scale`.
#[derive(Debug, Clone)]
pub struct DirectionalProduct {
    pub value: Vec<f64>,
    pub cubic: Vec<f64>,
    pub quartic: Vec<f64>,
    pub ops: u64,
    pub scale: f64,
}

impl DirectionalProduct {
    pub fn roundoff(&self) -> f64 {
        self.ops as f64 * f64::EPSILON * self.scale
    }

    /// Hessian-vector product of a position-independent Hessian.
    ///
    /// The third and fourth directional derivatives of a quadratic potential
    /// are the zero vector.
    pub fn quadratic(value: Vec<f64>, ops: u64, scale: f64) -> Self {
        let cubic = vec![0.0; value.len()];
        let quartic = vec![0.0; value.len()];
        Self {
            value,
            cubic,
            quartic,
            ops,
            scale,
        }
    }
}

/// A nominal Hessian-vector product and a rigorous componentwise enclosure.
#[derive(Debug, Clone)]
pub struct EnclosedProduct {
    pub value: Vec<f64>,
    pub enclosure: Vec<maryada::Interval>,
}

/// Whether a predictive variance may be stored.
///
/// A negative sample is refused, including one that is only a few ulps below
/// zero. Callers do not replace it with zero: a zero variance is a certain
/// prediction. The gpridge surface is the production caller, and the DFT
/// test checks the same predicate.
#[cfg(any(test, feature = "gpridge"))]
pub(crate) fn predictive_variance_is_usable(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

/// Values returned by a surface call.
///
/// `energy` has length `n_geom`. `gradient`, when present, is row-major
/// `(n_geom, n_dof)` and is the derivative of the energy, not the force.
/// `hessian`, when present, is row-major `(n_geom, n_dof, n_dof)`.
#[derive(Debug, Clone)]
pub struct PesDeriv {
    pub energy: Vec<f64>,
    pub gradient: Option<Vec<f64>>,
    pub hessian: Option<Vec<f64>>,
}

/// One of [`Pes::force_differences`].
#[derive(Clone, Debug, PartialEq)]
pub struct ForceDifference {
    /// The product with the Hessian.
    pub product: Vec<f64>,
    /// How far the change of the energy between the two sides is from the integral of their
    /// forces. It grows with the cube of the step where the surface is smooth.
    pub misfit: f64,
}

/// Forces that [`Pes::force_differences`] took for what it `found`, where `asked` were asked
/// for: two for each difference, and none for those that reach too far. After a failure it is
/// the most that it can have taken. `None` where the surface has no such differences.
pub(crate) fn forces_of_differences(
    found: &Result<Option<Vec<ForceDifference>>, SiError>,
    asked: usize,
) -> Option<usize> {
    match found {
        Ok(None) => None,
        Ok(Some(found)) => Some(2 * found.len()),
        Err(_) => Some(2 * asked),
    }
}

/// Python `pes(xs, deriv)` with `xs` of shape `(n_geom, n_dof)` and `deriv` in {0, 1, 2}.
///
/// A thread-local surface plugs in here. An rgpot CPMD evaluator and a gpridge
/// GP mean both speak this batch layout. The hot path never calls Python.
/// One `&mut self` call is the batch a device backend can own later.
pub trait Pes {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv;

    /// Fallible batch. The default is [`Self::evaluate`].
    ///
    /// A callback that can refuse overrides this and returns that refusal.
    /// It does not publish a placeholder energy or gradient.
    fn try_evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<PesDeriv, SiError> {
        Ok(self.evaluate(xs, n_geom, n_dof, deriv))
    }

    /// Energy and gradient of a geometry that a result rests on alone.
    ///
    /// A surface that can answer from another electronic state overrides this
    /// and compares the point with a second one.
    fn settled(&mut self, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let point = self.try_evaluate(x, 1, x.len(), 1)?;
        match (point.energy.first(), point.gradient) {
            (Some(energy), Some(gradient))
                if energy.is_finite() && gradient.iter().all(|value| value.is_finite()) =>
            {
                Ok((*energy, gradient))
            }
            _ => Err(SiError::runtime(
                "the surface returned no finite energy and gradient at one geometry",
            )),
        }
    }

    /// `H(x) v`. The default asks the directional jet for the value.
    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        Ok(self.directional(x, v)?.value)
    }

    /// `H(x) v` from other evaluations than those of [`Self::product`], so that
    /// the two differ by the errors of both. `None` where products have no
    /// error besides rounding, or where the surface knows no second way.
    fn independent_product(&mut self, x: &[f64], v: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        let _ = (x, v);
        Ok(None)
    }

    /// Energies from the evaluations of the last [`Self::product`] or
    /// [`Self::independent_product`]: a distance from `x`, and the energies there
    /// on both sides. Empty from a surface that does not keep them.
    fn energies_of_product(&mut self) -> Vec<[f64; 3]> {
        Vec::new()
    }

    /// Gives the next answers of [`Self::independent_product`] other noise, a
    /// repeatable one for each `draw`. `false` from a surface that takes them
    /// from calls, and from one without noise.
    fn redraw_noise(&mut self, draw: u64) -> bool {
        let _ = draw;
        false
    }

    /// Takes the next answers of [`Self::independent_product`] from evaluations,
    /// also where [`Self::redraw_noise`] made them from known ones. They then
    /// show the error of a difference step, which redrawn noise does not.
    fn measure_again(&mut self) {}

    /// Whether some points of [`Self::expect_hessians`] have Hessians that show more
    /// noise than the others and more than `share` of the mean noise. The next
    /// [`Self::independent_product`] at such a point measures its Hessian again, and
    /// [`Self::redraw_noise`] then draws with what that changed and not with noise of
    /// the mean size. An infinite `share` goes back to the mean size everywhere.
    fn measure_noisy_points(&mut self, share: f64) -> Result<bool, SiError> {
        let _ = share;
        Ok(false)
    }

    /// Refuse an orbit on which the energy or the gradient jumps.
    ///
    /// `at(φ)` is the geometry at the mapped angle `φ` of the orbit, which goes
    /// from one turning point to the other in `[0, π]`. Only a surface whose
    /// products can miss a jump overrides this.
    fn check_orbit(&mut self, at: &dyn Fn(f64) -> Vec<f64>) -> Result<(), SiError> {
        let _ = at;
        Ok(())
    }

    /// Take longer steps for products that are differences of forces, where the
    /// forces beside `x` along `v` carry noise. Whether the products are others
    /// from here on.
    ///
    /// The search for the saddle asks when it comes no closer.
    fn lengthen_steps(&mut self, x: &[f64], v: &[f64]) -> Result<bool, SiError> {
        let _ = (x, v);
        Ok(false)
    }

    /// Products with the Hessian at `x` along `v` from the forces on both sides, one for each
    /// of `widths`: how many times the step of [`Self::product`] both are away from `x`. Their
    /// error is of second order. There are fewer where the next one reaches too far. None is
    /// checked for a jump of the energy, see [`ForceDifference::misfit`].
    ///
    /// `None` where products are not differences of forces with a step that the run chooses.
    fn force_differences(
        &mut self,
        x: &[f64],
        v: &[f64],
        widths: &[f64],
    ) -> Result<Option<Vec<ForceDifference>>, SiError> {
        let _ = (x, v, widths);
        Ok(None)
    }

    /// Makes the products from now on with a shorter step where some of those
    /// before took another step than the rest. They scatter as noise does.
    ///
    /// `true` where it did. The products before and after do not belong to one
    /// rate, so the caller refuses and the row starts again.
    fn shorten_a_mixed_step(&mut self) -> Result<bool, SiError> {
        Ok(false)
    }

    /// Displacement in bohr of the forces that [`Self::product`] is a difference of, as it is
    /// now. `None` where products are exact.
    fn product_step(&self) -> Option<f64> {
        None
    }

    /// The whole Hessian at `x`, row-major, from a surface that makes one for
    /// less than its products along every coordinate. `None` from any other.
    fn whole_hessian(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        let _ = x;
        Ok(None)
    }

    /// Batched Hessian-vector products.
    ///
    /// `points` is `(n_points, n_dof)` and `directions` is
    /// `(n_directions, n_points, n_dof)`, both row-major. The default calls
    /// [`Self::product`] once for each point of each direction. A point, a
    /// direction, or a returned entry that is not finite is refused.
    fn products(
        &mut self,
        points: &[f64],
        directions: &[f64],
        n_points: usize,
        n_dof: usize,
        n_directions: usize,
    ) -> Result<Vec<f64>, SiError> {
        let Some(point_cells) = n_points.checked_mul(n_dof) else {
            return Err(SiError::Shape(ShapeRefusal::Overflow {
                context: ShapeContext::BatchedHvpPoints,
            }));
        };
        let Some(direction_cells) = n_directions.checked_mul(point_cells) else {
            return Err(SiError::Shape(ShapeRefusal::Overflow {
                context: ShapeContext::BatchedHvpDirections,
            }));
        };
        if points.len() != point_cells {
            return Err(SiError::Shape(ShapeRefusal::Mismatch {
                context: ShapeContext::BatchedHvpPoints,
                expected: point_cells,
                found: points.len(),
            }));
        }
        if directions.len() != direction_cells {
            return Err(SiError::Shape(ShapeRefusal::Mismatch {
                context: ShapeContext::BatchedHvpDirections,
                expected: direction_cells,
                found: directions.len(),
            }));
        }
        if points.iter().any(|value| !value.is_finite()) {
            return Err(SiError::Shape(ShapeRefusal::NonFinite {
                context: ShapeContext::BatchedHvpPoints,
            }));
        }
        if directions.iter().any(|value| !value.is_finite()) {
            return Err(SiError::Shape(ShapeRefusal::NonFinite {
                context: ShapeContext::BatchedHvpDirections,
            }));
        }
        self.expect_products(&mut directions.chunks_exact(n_dof.max(1)).enumerate().map(
            |(pair, direction)| {
                let begin = pair % n_points * n_dof;
                (points[begin..begin + n_dof].to_vec(), direction.to_vec())
            },
        ));
        let mut products = vec![0.0; direction_cells];
        for direction in 0..n_directions {
            for point in 0..n_points {
                let point_begin = point * n_dof;
                let direction_begin = direction * point_cells + point_begin;
                let product = self.product(
                    &points[point_begin..point_begin + n_dof],
                    &directions[direction_begin..direction_begin + n_dof],
                )?;
                if product.len() != n_dof {
                    return Err(SiError::Shape(ShapeRefusal::Mismatch {
                        context: ShapeContext::BatchedHvpProduct,
                        expected: n_dof,
                        found: product.len(),
                    }));
                }
                if product.iter().any(|value| !value.is_finite()) {
                    return Err(SiError::Shape(ShapeRefusal::NonFinite {
                        context: ShapeContext::BatchedHvpProduct,
                    }));
                }
                products[direction_begin..direction_begin + n_dof].copy_from_slice(&product);
            }
        }
        Ok(products)
    }

    /// The geometries at which the next [`Self::product`] calls need every
    /// column of the Hessian. A store of Hessians measures them here together.
    /// Each point comes with its time on the orbit, which turns at `0` and at
    /// `half`. The default leaves `points` unread, and the products are asked
    /// for either way.
    fn expect_hessians(
        &mut self,
        points: &mut dyn Iterator<Item = (f64, Result<Vec<f64>, SiError>)>,
        half: f64,
    ) -> Result<(), SiError> {
        let _ = (points, half);
        Ok(())
    }

    /// The geometries and directions of the next [`Self::product`] calls, in
    /// their order. None of them depends on the answer to another.
    ///
    /// A surface that answers many geometries at once can work them out here.
    /// It then returns `true`. The default leaves `pairs` unread. The products
    /// are asked for either way.
    fn expect_products(&mut self, pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>) -> bool {
        let _ = pairs;
        false
    }

    /// The same for the next [`Self::independent_product`] calls.
    fn expect_independent_products(
        &mut self,
        pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>,
    ) -> bool {
        let _ = pairs;
        false
    }

    /// The Hessians along the orbit jump between the two times of each of
    /// `jumps`, or bend where both are one, and are smooth elsewhere. A store of
    /// Hessians needs this to tell their noise from their course.
    fn expect_jumps(&mut self, jumps: &[(f64, f64)]) {
        let _ = jumps;
    }

    /// Whether what [`Self::redraw_noise`] draws may be the course of the
    /// Hessians along the orbit and no noise, because the points of
    /// [`Self::expect_hessians`] are too far apart to tell.
    fn noise_is_open(&self) -> bool {
        false
    }

    /// Whether [`Self::product`] is smooth along the orbit although
    /// [`Self::redraw_noise`] has noise to draw, as in a fit of noisy Hessians.
    /// Noise then never keeps a table of the determinant from converging.
    fn products_are_smooth(&self) -> bool {
        false
    }

    /// Noise of one component of [`Self::product`] along a unit vector, where
    /// the surface has measured it and the saddle spectrum is to be charged with
    /// it.
    fn product_noise(&self) -> Option<f64> {
        None
    }

    /// Takes the part of [`crate::cold::ColdRate::det_bar`] that is charged for
    /// noise in the products of the determinant and the saddle.
    fn charge_noise(&mut self, _noise: f64) {}

    /// Exact `H(x) v` from a forward-mode jet of the force along `v`.
    ///
    /// A surface implements this by evaluating its force on dual numbers.
    /// The default has no jet, so it does not fall back to a difference.
    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        let _ = (x, v);
        Err(SiError::NoDirectional)
    }

    /// Whether orbit-phase Hessian products are answered without a surface
    /// evaluation, as a surrogate's posterior curvature is. The orbit Newton
    /// iteration then rebuilds its Jacobian at every iterate, where the
    /// surrogate has just learnt the new gradients, instead of reusing one
    /// factor per cosine count.
    fn curvature_without_surface_calls(&self) -> bool {
        false
    }

    /// Whether a Hessian product at one geometry changes with [`Self::set_phase`].
    /// The determinant of such a surface reads no Hessian that the search for
    /// the orbit measured.
    fn curvature_depends_on_phase(&self) -> bool {
        false
    }

    /// Whether energies and gradients are answered without a surface evaluation,
    /// as those of a surrogate are in [`Phase::Surrogate`]. A count of the
    /// evaluations leaves them out.
    fn values_without_surface_calls(&self) -> bool {
        false
    }

    /// Rigorously enclosed `H(x) v` for finite-space inertia certification.
    ///
    /// Each entry of `x` and `v` is an outward enclosure, not a nominal
    /// floating-point point. Implementations must propagate both input widths.
    /// The nominal `value` may use interval midpoints but must lie inside the
    /// returned componentwise `enclosure`.
    ///
    /// A force-only product, a finite-difference product, or an operation-count
    /// heuristic is not a certificate. Surfaces without an interval jet refuse.
    fn enclosed_product(
        &mut self,
        x: &[maryada::Interval],
        v: &[maryada::Interval],
    ) -> Result<EnclosedProduct, SiError> {
        let _ = (x, v);
        Err(SiError::morse_index(
            crate::error::MorseIndexRefusal::MissingProductEnclosure,
        ))
    }

    /// Whether saddle vibrations should request the directional jet.
    ///
    /// Existing analytic surfaces provide this operation. A force-only
    /// adapter overrides the capability and supplies [`Self::product`].
    fn has_directional_second_derivative(&self) -> bool {
        true
    }

    /// Enclosures of the Taylor coefficients of `V(x + t v)` in `t`, `0..=order`.
    ///
    /// Coefficient `k` is `D^k V(x)[v, …, v] / k!`, enclosed rigorously.
    /// The default has no Taylor mode and refuses; it does not difference.
    fn taylor_jet(
        &mut self,
        x: &[f64],
        v: &[f64],
        order: usize,
    ) -> Result<Vec<maryada::Interval>, TaylorRefusal> {
        let _ = (x, v, order);
        Err(TaylorRefusal::NoJet)
    }

    /// Which part of the calculation the next calls serve. A surface that
    /// answers Hessians differently for the Newton Jacobian and for the Hill
    /// determinant reads this, and says so in
    /// [`Self::curvature_depends_on_phase`]. The default ignores it.
    fn set_phase(&mut self, _phase: Phase) {}

    /// Token for the curvature this surface currently answers.
    ///
    /// Analytic surfaces stay at 0. A surface that refits its Hessian
    /// advances the token when a new observation joins the fit, before the
    /// next product. A cache of `H(x) v` includes the token in its key, so a
    /// refit cannot serve a product from the previous curvature.
    fn generation(&self) -> u64 {
        0
    }

    /// Whether `product(x, v)` is a linear map in `v` at one generation.
    ///
    /// The sector determinant forms `H(x) y` from stored columns only when
    /// this is true, and only after a mixed direction matches that
    /// combination inside an outward roundoff model. The default is false.
    /// A generation token does not turn the cache on. A true answer that
    /// fails the comparison is [`crate::SiError::InconsistentCurvature`].
    fn linear_product(&self) -> bool {
        false
    }

    /// Spatial dimension of a free Cartesian molecule or a periodic cell.
    ///
    /// `None`, the default, leaves the cold and uniform frames on
    /// [`crate::ColdSystem`]. A free molecule or a periodic cell returns the
    /// length of one atom's coordinate block. The cold rate accepts that
    /// length for a one-dimensional free molecule, a periodic cell, or a
    /// pure translation. Dimension three stays on the system frame, which
    /// already certifies linear rotors and periodic cells.
    fn spatial_dimension(&self) -> Option<usize> {
        None
    }

    /// A periodic cell has translations and no free rotation.
    ///
    /// The default is a free molecule, or an anchored surface when
    /// [`Self::spatial_dimension`] is `None`.
    fn periodic(&self) -> bool {
        false
    }

    /// Translation and rotation symmetry of the geometry `x`.
    ///
    /// An anchored surface has no symmetry. A periodic cell has one
    /// translation per declared axis and no rotation. A free molecule
    /// declares [`Self::spatial_dimension`]; the translation count is that
    /// dimension, and the rotation count follows the centred coordinate
    /// span, including a linear molecule.
    fn rigid_symmetry(
        &self,
        x: &[f64],
        masses: &[f64],
    ) -> Result<crate::rigid::RigidSymmetry, SiError> {
        match self.spatial_dimension() {
            None => {
                let _ = (x, masses);
                Ok(crate::rigid::RigidSymmetry::ANCHORED)
            }
            Some(spatial_dimension) if self.periodic() => {
                crate::rigid::periodic_rigid_symmetry(x, masses, spatial_dimension)
            }
            Some(spatial_dimension) => {
                crate::rigid::cartesian_rigid_symmetry(x, masses, spatial_dimension)
            }
        }
    }

    /// Operator-norm majorant of the Hessian on the Bernstein ellipse.
    ///
    /// The default refuses. A surface with a proved bound overrides this.
    fn certified_bernstein_hessian_bound(
        &mut self,
        orbit: &BernsteinOrbit<'_>,
    ) -> Result<f64, SiError> {
        let _ = orbit;
        Err(SiError::uncertified(Uncertified::MissingBound(
            MissingBound::OrbitEllipseHvpOrHessian,
        )))
    }

    /// Operator-norm bound of the Hessian on the real orbit segment.
    ///
    /// The default refuses. A surface with a proved bound overrides this.
    fn certified_real_hessian_bound(&mut self, orbit: &BernsteinOrbit<'_>) -> Result<f64, SiError> {
        let _ = orbit;
        Err(SiError::uncertified(Uncertified::MissingBound(
            MissingBound::RealSegmentHessian,
        )))
    }

    /// Closed-form CoupledWell energy scale used by the MPFR HVP.
    ///
    /// The default refuses. [`crate::doublewell::CoupledWell`] returns its scale.
    fn coupled_well_mpfr_v0(&self) -> Result<f64, SiError> {
        Err(SiError::uncertified(Uncertified::MissingBound(
            MissingBound::CoupledWellMpfrHvp,
        )))
    }
}

/// A borrowed surface is one too, so a caller can pass any surface to a generic
/// solver without a copy of that solver for its type. Every method goes on: a
/// default in its place would answer for the surface.
#[deny(clippy::missing_trait_methods)]
impl Pes for &mut (dyn Pes + '_) {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        (**self).evaluate(xs, n_geom, n_dof, deriv)
    }

    fn try_evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<PesDeriv, SiError> {
        (**self).try_evaluate(xs, n_geom, n_dof, deriv)
    }

    fn settled(&mut self, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        (**self).settled(x)
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        (**self).product(x, v)
    }

    fn independent_product(&mut self, x: &[f64], v: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        (**self).independent_product(x, v)
    }

    fn energies_of_product(&mut self) -> Vec<[f64; 3]> {
        (**self).energies_of_product()
    }

    fn redraw_noise(&mut self, draw: u64) -> bool {
        (**self).redraw_noise(draw)
    }

    fn measure_again(&mut self) {
        (**self).measure_again()
    }

    fn measure_noisy_points(&mut self, share: f64) -> Result<bool, SiError> {
        (**self).measure_noisy_points(share)
    }

    fn check_orbit(&mut self, at: &dyn Fn(f64) -> Vec<f64>) -> Result<(), SiError> {
        (**self).check_orbit(at)
    }

    fn lengthen_steps(&mut self, x: &[f64], v: &[f64]) -> Result<bool, SiError> {
        (**self).lengthen_steps(x, v)
    }

    fn force_differences(
        &mut self,
        x: &[f64],
        v: &[f64],
        widths: &[f64],
    ) -> Result<Option<Vec<ForceDifference>>, SiError> {
        (**self).force_differences(x, v, widths)
    }

    fn shorten_a_mixed_step(&mut self) -> Result<bool, SiError> {
        (**self).shorten_a_mixed_step()
    }

    fn product_step(&self) -> Option<f64> {
        (**self).product_step()
    }

    fn whole_hessian(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        (**self).whole_hessian(x)
    }

    fn products(
        &mut self,
        points: &[f64],
        directions: &[f64],
        n_points: usize,
        n_dof: usize,
        n_directions: usize,
    ) -> Result<Vec<f64>, SiError> {
        (**self).products(points, directions, n_points, n_dof, n_directions)
    }

    fn expect_hessians(
        &mut self,
        points: &mut dyn Iterator<Item = (f64, Result<Vec<f64>, SiError>)>,
        half: f64,
    ) -> Result<(), SiError> {
        (**self).expect_hessians(points, half)
    }

    fn expect_products(&mut self, pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>) -> bool {
        (**self).expect_products(pairs)
    }

    fn expect_independent_products(
        &mut self,
        pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>,
    ) -> bool {
        (**self).expect_independent_products(pairs)
    }

    fn expect_jumps(&mut self, jumps: &[(f64, f64)]) {
        (**self).expect_jumps(jumps)
    }

    fn noise_is_open(&self) -> bool {
        (**self).noise_is_open()
    }

    fn products_are_smooth(&self) -> bool {
        (**self).products_are_smooth()
    }

    fn product_noise(&self) -> Option<f64> {
        (**self).product_noise()
    }

    fn charge_noise(&mut self, noise: f64) {
        (**self).charge_noise(noise)
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        (**self).directional(x, v)
    }

    fn curvature_without_surface_calls(&self) -> bool {
        (**self).curvature_without_surface_calls()
    }

    fn curvature_depends_on_phase(&self) -> bool {
        (**self).curvature_depends_on_phase()
    }

    fn values_without_surface_calls(&self) -> bool {
        (**self).values_without_surface_calls()
    }

    fn enclosed_product(
        &mut self,
        x: &[maryada::Interval],
        v: &[maryada::Interval],
    ) -> Result<EnclosedProduct, SiError> {
        (**self).enclosed_product(x, v)
    }

    fn has_directional_second_derivative(&self) -> bool {
        (**self).has_directional_second_derivative()
    }

    fn taylor_jet(
        &mut self,
        x: &[f64],
        v: &[f64],
        order: usize,
    ) -> Result<Vec<maryada::Interval>, TaylorRefusal> {
        (**self).taylor_jet(x, v, order)
    }

    fn set_phase(&mut self, phase: Phase) {
        (**self).set_phase(phase)
    }

    fn generation(&self) -> u64 {
        (**self).generation()
    }

    fn linear_product(&self) -> bool {
        (**self).linear_product()
    }

    fn spatial_dimension(&self) -> Option<usize> {
        (**self).spatial_dimension()
    }

    fn periodic(&self) -> bool {
        (**self).periodic()
    }

    fn rigid_symmetry(
        &self,
        x: &[f64],
        masses: &[f64],
    ) -> Result<crate::rigid::RigidSymmetry, SiError> {
        (**self).rigid_symmetry(x, masses)
    }

    fn certified_bernstein_hessian_bound(
        &mut self,
        orbit: &BernsteinOrbit<'_>,
    ) -> Result<f64, SiError> {
        (**self).certified_bernstein_hessian_bound(orbit)
    }

    fn certified_real_hessian_bound(&mut self, orbit: &BernsteinOrbit<'_>) -> Result<f64, SiError> {
        (**self).certified_real_hessian_bound(orbit)
    }

    fn coupled_well_mpfr_v0(&self) -> Result<f64, SiError> {
        (**self).coupled_well_mpfr_v0()
    }
}

pub use crate::rigid::{cartesian_rigid_symmetry, RigidSymmetry};

/// A surface whose coordinates are a free Cartesian molecule or a periodic cell.
///
/// `spatial_dimension` is the length of one atom's coordinate block. A
/// periodic inner surface keeps that periodicity: the translation count is
/// the block length and the rotation count stays zero. A free inner surface
/// takes its translation count and rotation rank from the block length and
/// the geometry.
pub struct FreeCartesian<P> {
    pub surface: P,
    pub spatial_dimension: usize,
}

#[deny(clippy::missing_trait_methods)]
impl<P: Pes> Pes for FreeCartesian<P> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.surface.evaluate(xs, n_geom, n_dof, deriv)
    }

    fn try_evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<PesDeriv, SiError> {
        self.surface.try_evaluate(xs, n_geom, n_dof, deriv)
    }

    fn settled(&mut self, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        self.surface.settled(x)
    }

    fn products(
        &mut self,
        points: &[f64],
        directions: &[f64],
        n_points: usize,
        n_dof: usize,
        n_directions: usize,
    ) -> Result<Vec<f64>, SiError> {
        self.surface
            .products(points, directions, n_points, n_dof, n_directions)
    }

    fn redraw_noise(&mut self, draw: u64) -> bool {
        self.surface.redraw_noise(draw)
    }

    fn measure_again(&mut self) {
        self.surface.measure_again();
    }

    fn measure_noisy_points(&mut self, share: f64) -> Result<bool, SiError> {
        self.surface.measure_noisy_points(share)
    }

    fn expect_hessians(
        &mut self,
        points: &mut dyn Iterator<Item = (f64, Result<Vec<f64>, SiError>)>,
        half: f64,
    ) -> Result<(), SiError> {
        self.surface.expect_hessians(points, half)
    }

    fn expect_jumps(&mut self, jumps: &[(f64, f64)]) {
        self.surface.expect_jumps(jumps);
    }

    fn noise_is_open(&self) -> bool {
        self.surface.noise_is_open()
    }

    fn products_are_smooth(&self) -> bool {
        self.surface.products_are_smooth()
    }

    fn product_noise(&self) -> Option<f64> {
        self.surface.product_noise()
    }

    fn charge_noise(&mut self, noise: f64) {
        self.surface.charge_noise(noise);
    }

    fn check_orbit(&mut self, at: &dyn Fn(f64) -> Vec<f64>) -> Result<(), SiError> {
        self.surface.check_orbit(at)
    }

    fn lengthen_steps(&mut self, x: &[f64], v: &[f64]) -> Result<bool, SiError> {
        self.surface.lengthen_steps(x, v)
    }

    fn force_differences(
        &mut self,
        x: &[f64],
        v: &[f64],
        widths: &[f64],
    ) -> Result<Option<Vec<ForceDifference>>, SiError> {
        self.surface.force_differences(x, v, widths)
    }

    fn shorten_a_mixed_step(&mut self) -> Result<bool, SiError> {
        self.surface.shorten_a_mixed_step()
    }

    fn product_step(&self) -> Option<f64> {
        self.surface.product_step()
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        self.surface.product(x, v)
    }

    fn independent_product(&mut self, x: &[f64], v: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        self.surface.independent_product(x, v)
    }

    fn energies_of_product(&mut self) -> Vec<[f64; 3]> {
        self.surface.energies_of_product()
    }

    fn expect_products(&mut self, pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>) -> bool {
        self.surface.expect_products(pairs)
    }

    fn expect_independent_products(
        &mut self,
        pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>,
    ) -> bool {
        self.surface.expect_independent_products(pairs)
    }

    fn whole_hessian(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        self.surface.whole_hessian(x)
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        self.surface.directional(x, v)
    }

    fn curvature_without_surface_calls(&self) -> bool {
        self.surface.curvature_without_surface_calls()
    }

    fn curvature_depends_on_phase(&self) -> bool {
        self.surface.curvature_depends_on_phase()
    }

    fn values_without_surface_calls(&self) -> bool {
        self.surface.values_without_surface_calls()
    }

    fn enclosed_product(
        &mut self,
        x: &[maryada::Interval],
        v: &[maryada::Interval],
    ) -> Result<EnclosedProduct, SiError> {
        self.surface.enclosed_product(x, v)
    }

    fn has_directional_second_derivative(&self) -> bool {
        self.surface.has_directional_second_derivative()
    }

    fn taylor_jet(
        &mut self,
        x: &[f64],
        v: &[f64],
        order: usize,
    ) -> Result<Vec<maryada::Interval>, TaylorRefusal> {
        self.surface.taylor_jet(x, v, order)
    }

    fn set_phase(&mut self, phase: Phase) {
        self.surface.set_phase(phase)
    }

    fn generation(&self) -> u64 {
        self.surface.generation()
    }

    fn linear_product(&self) -> bool {
        self.surface.linear_product()
    }

    fn spatial_dimension(&self) -> Option<usize> {
        Some(self.spatial_dimension)
    }

    fn periodic(&self) -> bool {
        self.surface.periodic()
    }

    fn rigid_symmetry(
        &self,
        x: &[f64],
        masses: &[f64],
    ) -> Result<crate::rigid::RigidSymmetry, SiError> {
        if self.surface.spatial_dimension() == Some(self.spatial_dimension) {
            return self.surface.rigid_symmetry(x, masses);
        }
        if self.surface.periodic() {
            return crate::rigid::periodic_rigid_symmetry(x, masses, self.spatial_dimension);
        }
        crate::rigid::cartesian_rigid_symmetry(x, masses, self.spatial_dimension)
    }

    fn certified_bernstein_hessian_bound(
        &mut self,
        orbit: &BernsteinOrbit<'_>,
    ) -> Result<f64, SiError> {
        self.surface.certified_bernstein_hessian_bound(orbit)
    }

    fn certified_real_hessian_bound(&mut self, orbit: &BernsteinOrbit<'_>) -> Result<f64, SiError> {
        self.surface.certified_real_hessian_bound(orbit)
    }

    fn coupled_well_mpfr_v0(&self) -> Result<f64, SiError> {
        self.surface.coupled_well_mpfr_v0()
    }
}

/// The calls that a surface receives, also from a calculation that ends in a
/// refusal and returns no counts.
pub(crate) struct CallTally<'a, P: ?Sized> {
    surface: &'a mut P,
    /// Geometries at which an energy was asked for, alone or with derivatives.
    pub geometries: u64,
    /// Geometries at which a gradient was asked for.
    pub gradients: u64,
    /// Hessian-vector products.
    pub products: u64,
}

impl<'a, P: ?Sized> CallTally<'a, P> {
    pub fn new(surface: &'a mut P) -> Self {
        Self {
            surface,
            geometries: 0,
            gradients: 0,
            products: 0,
        }
    }

    fn count(&mut self, n_geom: usize, deriv: u8) {
        self.geometries += n_geom as u64;
        if deriv >= 1 {
            self.gradients += n_geom as u64;
        }
    }
}

#[deny(clippy::missing_trait_methods)]
impl<P: Pes + ?Sized> Pes for CallTally<'_, P> {
    /// Not counted: it is no Hessian-vector product.
    fn whole_hessian(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        self.surface.whole_hessian(x)
    }

    fn redraw_noise(&mut self, draw: u64) -> bool {
        self.surface.redraw_noise(draw)
    }

    fn measure_again(&mut self) {
        self.surface.measure_again();
    }

    fn measure_noisy_points(&mut self, share: f64) -> Result<bool, SiError> {
        self.surface.measure_noisy_points(share)
    }

    fn expect_hessians(
        &mut self,
        points: &mut dyn Iterator<Item = (f64, Result<Vec<f64>, SiError>)>,
        half: f64,
    ) -> Result<(), SiError> {
        self.surface.expect_hessians(points, half)
    }

    fn expect_jumps(&mut self, jumps: &[(f64, f64)]) {
        self.surface.expect_jumps(jumps);
    }

    fn noise_is_open(&self) -> bool {
        self.surface.noise_is_open()
    }

    fn products_are_smooth(&self) -> bool {
        self.surface.products_are_smooth()
    }

    fn product_noise(&self) -> Option<f64> {
        self.surface.product_noise()
    }

    fn charge_noise(&mut self, noise: f64) {
        self.surface.charge_noise(noise);
    }

    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.count(n_geom, deriv);
        self.surface.evaluate(xs, n_geom, n_dof, deriv)
    }

    fn check_orbit(&mut self, at: &dyn Fn(f64) -> Vec<f64>) -> Result<(), SiError> {
        self.surface.check_orbit(at)
    }

    fn lengthen_steps(&mut self, x: &[f64], v: &[f64]) -> Result<bool, SiError> {
        self.surface.lengthen_steps(x, v)
    }

    fn force_differences(
        &mut self,
        x: &[f64],
        v: &[f64],
        widths: &[f64],
    ) -> Result<Option<Vec<ForceDifference>>, SiError> {
        let found = self.surface.force_differences(x, v, widths);
        if let Some(forces) = forces_of_differences(&found, widths.len()) {
            self.count(forces, 1);
        }
        found
    }

    fn shorten_a_mixed_step(&mut self) -> Result<bool, SiError> {
        self.surface.shorten_a_mixed_step()
    }

    fn product_step(&self) -> Option<f64> {
        self.surface.product_step()
    }

    fn try_evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<PesDeriv, SiError> {
        self.count(n_geom, deriv);
        self.surface.try_evaluate(xs, n_geom, n_dof, deriv)
    }

    fn settled(&mut self, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        self.count(1, 1);
        self.surface.settled(x)
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        self.products += 1;
        self.surface.product(x, v)
    }

    fn independent_product(&mut self, x: &[f64], v: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        let product = self.surface.independent_product(x, v);
        if !matches!(product, Ok(None)) {
            self.products += 1;
        }
        product
    }

    fn energies_of_product(&mut self) -> Vec<[f64; 3]> {
        self.surface.energies_of_product()
    }

    fn products(
        &mut self,
        points: &[f64],
        directions: &[f64],
        n_points: usize,
        n_dof: usize,
        n_directions: usize,
    ) -> Result<Vec<f64>, SiError> {
        self.products += (n_points * n_directions) as u64;
        self.surface
            .products(points, directions, n_points, n_dof, n_directions)
    }

    fn expect_products(&mut self, pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>) -> bool {
        self.surface.expect_products(pairs)
    }

    fn expect_independent_products(
        &mut self,
        pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>,
    ) -> bool {
        self.surface.expect_independent_products(pairs)
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        self.products += 1;
        self.surface.directional(x, v)
    }

    fn curvature_without_surface_calls(&self) -> bool {
        self.surface.curvature_without_surface_calls()
    }

    fn curvature_depends_on_phase(&self) -> bool {
        self.surface.curvature_depends_on_phase()
    }

    fn values_without_surface_calls(&self) -> bool {
        self.surface.values_without_surface_calls()
    }

    fn enclosed_product(
        &mut self,
        x: &[maryada::Interval],
        v: &[maryada::Interval],
    ) -> Result<EnclosedProduct, SiError> {
        self.surface.enclosed_product(x, v)
    }

    fn has_directional_second_derivative(&self) -> bool {
        self.surface.has_directional_second_derivative()
    }

    fn taylor_jet(
        &mut self,
        x: &[f64],
        v: &[f64],
        order: usize,
    ) -> Result<Vec<maryada::Interval>, TaylorRefusal> {
        self.surface.taylor_jet(x, v, order)
    }

    fn set_phase(&mut self, phase: Phase) {
        self.surface.set_phase(phase)
    }

    fn generation(&self) -> u64 {
        self.surface.generation()
    }

    fn linear_product(&self) -> bool {
        self.surface.linear_product()
    }

    fn spatial_dimension(&self) -> Option<usize> {
        self.surface.spatial_dimension()
    }

    fn periodic(&self) -> bool {
        self.surface.periodic()
    }

    fn rigid_symmetry(
        &self,
        x: &[f64],
        masses: &[f64],
    ) -> Result<crate::rigid::RigidSymmetry, SiError> {
        self.surface.rigid_symmetry(x, masses)
    }

    fn certified_bernstein_hessian_bound(
        &mut self,
        orbit: &BernsteinOrbit<'_>,
    ) -> Result<f64, SiError> {
        self.surface.certified_bernstein_hessian_bound(orbit)
    }

    fn certified_real_hessian_bound(&mut self, orbit: &BernsteinOrbit<'_>) -> Result<f64, SiError> {
        self.surface.certified_real_hessian_bound(orbit)
    }

    fn coupled_well_mpfr_v0(&self) -> Result<f64, SiError> {
        self.surface.coupled_well_mpfr_v0()
    }
}

/// Caller-set budgets for a projected-column cache.
///
/// [`Self::generation_restarts`] is how many times one column build may
/// restart after [`Pes::generation`] moves during that build. The default,
/// eight, is a handful of refits inside one sweep. Exceeding it is
/// [`crate::BudgetRefusal::GenerationRestarts`].
///
/// [`Self::column_bytes`] is the `f64` payload of stored projected columns,
/// not counting `Vec` headers or the coordinate key. The default is 1 MiB
/// (`1 << 20`). The budget is charged only when the surface claims a linear
/// product, which is when those columns would be stored. A payload that
/// exceeds it, or whose `dim² · size_of::<f64>()` overflows, is
/// [`crate::BudgetRefusal::ColumnPayload`]. A surface that does not claim a
/// linear product is evaluated afresh and is not refused for this budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CurvatureBudget {
    pub generation_restarts: u32,
    pub column_bytes: usize,
}

impl Default for CurvatureBudget {
    fn default() -> Self {
        Self {
            generation_restarts: 8,
            column_bytes: 1 << 20,
        }
    }
}

/// `n ε / (1 − n ε)`, Higham's bound on `n` rounding errors.
///
/// The factor `1 / (1 − n ε)` stays in the bound. Once `n ε ≥ 1` the model
/// does not close and the call is refused.
pub(crate) fn gamma_n(terms: usize) -> Result<f64, SiError> {
    let nu = (terms as f64) * f64::EPSILON;
    if nu.partial_cmp(&1.0) != Some(std::cmp::Ordering::Less) {
        return Err(SiError::runtime(
            "a roundoff model does not close for this dimension",
        ));
    }
    let gamma = nu / (1.0 - nu);
    if gamma.is_finite() {
        Ok(gamma)
    } else {
        Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("roundoff model"),
        })
    }
}

/// The mean of two numbers, as the symmetric part of a pair of entries.
///
/// The sum of two finite values of one sign can overflow where their mean is
/// representable. When the sum is finite the mean is `0.5 * (a + b)`, the
/// expression that gave every earlier result, so a pair that never overflowed
/// keeps its bits (a symmetric pair comes back as it went in). Only when the
/// sum is not finite is each half taken first, `0.5 * a + 0.5 * b`, which is
/// finite for finite `a` and `b`. A mean that is still not finite, which means
/// an input was not, is an error: a quadratic is never built from it.
pub(crate) fn symmetric_mean(a: f64, b: f64) -> Result<f64, SiError> {
    let sum = a + b;
    let mean = if sum.is_finite() {
        0.5 * sum
    } else {
        0.5 * a + 0.5 * b
    };
    if mean.is_finite() {
        Ok(mean)
    } else {
        Err(SiError::value(
            "the symmetric part of a pair of Hessian entries is not finite",
        ))
    }
}

/// The symmetric part of a `d` by `d` Hessian that came from a file or a caller.
///
/// An energy has the symmetric part only, so a matrix with one triangle left at zero loses half
/// of every coupling. That is an error at any size of the couplings. So is a larger asymmetry
/// than differences of gradients leave.
pub(crate) fn symmetric_hessian(hessian: &[f64], d: usize) -> Result<Vec<f64>, SiError> {
    let largest = hessian.iter().fold(0.0_f64, |most, h| most.max(h.abs()));
    let mut mean = hessian.to_vec();
    let (mut apart, mut zero_above, mut zero_below) = (0.0_f64, true, true);
    for row in 0..d {
        for column in 0..row {
            let (below, above) = (hessian[row * d + column], hessian[column * d + row]);
            zero_below &= below == 0.0;
            zero_above &= above == 0.0;
            apart = apart.max((below - above).abs());
            mean[row * d + column] = symmetric_mean(below, above)?;
            mean[column * d + row] = mean[row * d + column];
        }
    }
    if zero_above != zero_below {
        let side = if zero_above { "above" } else { "below" };
        return Err(SiError::value(format!(
            "the Hessian has one triangle only: every entry {side} its diagonal is zero. It needs \
             both triangles"
        )));
    }
    if apart > LARGEST_ASYMMETRY * largest {
        return Err(SiError::value(format!(
            "the Hessian differs from its transpose by {:.0} % of its largest entry, and at most \
             {:.0} % is accepted",
            100.0 * apart / largest,
            100.0 * LARGEST_ASYMMETRY
        )));
    }
    Ok(mean)
}

/// The symmetric dense Hessian at `x`, row-major `x.len()` squared, from
/// `x.len()` products `H(x) e_j` of the surface itself.
///
/// A surface that answers products only (the CBE surface does) still gives
/// the matrix a consumer such as the gpridge saddle quadratic needs. A product
/// of the wrong length, or one holding a non-finite value, is an error.
///
/// A Hessian is symmetric, so entry `(i, j)` from column `j` and entry
/// `(j, i)` from column `i` measure the same number and each carries the
/// rounding bound of the call that made its column. When the surface gives
/// those bounds (it answers [`Pes::directional`], which reports `ops`, `eps`
/// and a scale per call) the bound of every column is kept, and a pair whose
/// two entries differ by more than the sum of its two columns' bounds is the
/// error [`SiError::AsymmetricOperator`]: the surface did not return a
/// Hessian. Otherwise the entries are replaced by their mean, the symmetric
/// part, so that the quadratic `½ dxᵀ H dx` and its gradient `H dx` are
/// derivatives of one another. A surface that only answers [`Pes::product`]
/// (it says so through [`Pes::has_directional_second_derivative`]) has no
/// bound, so its asymmetry is not judged and only the symmetric part is kept.
///
/// Neither the sum of two bounds nor the mean of two entries is allowed to
/// overflow into something that passes. A sum of bounds that is not finite is
/// an error, not an unlimited allowance, and the mean is formed so that two
/// finite entries of one sign have a finite one ([`symmetric_mean`]).
pub fn dense_hessian<P: Pes + ?Sized>(pes: &mut P, x: &[f64]) -> Result<Vec<f64>, SiError> {
    let d = x.len();
    if d == 0 {
        return Err(SiError::value("dense Hessian: empty geometry"));
    }
    let measured = pes.has_directional_second_derivative();
    let mut h = vec![0.0; d * d];
    let mut bounds: Vec<f64> = Vec::with_capacity(d);
    let mut unit = vec![0.0; d];
    if !measured {
        pes.expect_products(&mut unit_directions(x));
    }
    for j in 0..d {
        unit[j] = 1.0;
        let answer = if measured {
            pes.directional(x, &unit).map(|p| {
                let bound = p.roundoff();
                (p.value, Some(bound))
            })
        } else {
            pes.product(x, &unit).map(|value| (value, None))
        };
        unit[j] = 0.0;
        let (column, bound) = answer?;
        if column.len() != d {
            return Err(SiError::value(
                "dense Hessian: product length differs from the geometry",
            ));
        }
        if !column.iter().all(|v| v.is_finite()) {
            return Err(SiError::runtime(format!(
                "dense Hessian: the product along coordinate {j} is not finite"
            )));
        }
        if let Some(bound) = bound {
            if !bound.is_finite() {
                return Err(SiError::runtime(format!(
                    "dense Hessian: the rounding bound of coordinate {j} is not finite"
                )));
            }
            bounds.push(bound);
        }
        for (i, value) in column.iter().enumerate() {
            h[i * d + j] = *value;
        }
    }
    let judged = bounds.len() == d;
    for i in 0..d {
        for j in 0..i {
            let upper = h[j * d + i];
            let lower = h[i * d + j];
            if judged {
                let difference = (upper - lower).abs();
                let bound = bounds[i] + bounds[j];
                if !bound.is_finite() {
                    return Err(SiError::runtime(format!(
                        "dense Hessian: the rounding bounds of coordinates {j} and {i} add to a value that is not finite"
                    )));
                }
                if difference > bound {
                    return Err(SiError::AsymmetricOperator {
                        row: i,
                        column: j,
                        difference,
                        bound,
                    });
                }
            }
            let mean = symmetric_mean(upper, lower)?;
            h[j * d + i] = mean;
            h[i * d + j] = mean;
        }
    }
    Ok(h)
}

/// Each row of `points` with the same row of `directions`.
pub(crate) fn rows<'a>(
    points: &'a [f64],
    directions: &'a [f64],
    d: usize,
) -> impl Iterator<Item = (Vec<f64>, Vec<f64>)> + 'a {
    let pairs = points.chunks_exact(d).zip(directions.chunks_exact(d));
    pairs.map(|(x, v)| (x.to_vec(), v.to_vec()))
}

/// The unit vector of each coordinate in turn at every row of `points`.
pub(crate) fn axes_along(
    points: &[f64],
    d: usize,
) -> impl Iterator<Item = (Vec<f64>, Vec<f64>)> + '_ {
    (0..d).flat_map(move |column| {
        points.chunks_exact(d).map(move |x| {
            let mut unit = vec![0.0; d];
            unit[column] = 1.0;
            (x.to_vec(), unit)
        })
    })
}

/// `x` with the unit vector of each coordinate.
pub(crate) fn unit_directions(x: &[f64]) -> impl Iterator<Item = (Vec<f64>, Vec<f64>)> + '_ {
    (0..x.len()).map(|column| {
        let mut unit = vec![0.0; x.len()];
        unit[column] = 1.0;
        (x.to_vec(), unit)
    })
}

/// The symmetric Hessian at `x` and the number of products it took: none from a
/// surface with a [`Pes::whole_hessian`], and one for each coordinate with
/// [`dense_hessian`].
pub(crate) fn measured_hessian<P: Pes + ?Sized>(
    pes: &mut P,
    x: &[f64],
) -> Result<(Vec<f64>, u64), SiError> {
    match whole_hessian(pes, x)? {
        Some(h) => Ok((h, 0)),
        None => Ok((dense_hessian(pes, x)?, x.len() as u64)),
    }
}

/// [`measured_hessian`] at each of `points`, and the products of all.
pub(crate) fn measured_hessians<P: Pes + ?Sized>(
    pes: &mut P,
    points: &[Vec<f64>],
) -> Result<(Vec<Vec<f64>>, u64), SiError> {
    let mut hessians = Vec::with_capacity(points.len());
    let mut products = 0;
    for (index, x) in points.iter().enumerate() {
        // The first point tells whether the surface has whole Hessians.
        if index == 1 && products > 0 && !pes.has_directional_second_derivative() {
            let left = points[index..].iter();
            pes.expect_products(&mut left.flat_map(|x| unit_directions(x)));
        }
        let (hessian, asked) = measured_hessian(pes, x)?;
        products += asked;
        hessians.push(hessian);
    }
    Ok((hessians, products))
}

/// The checked and symmetrized [`Pes::whole_hessian`].
pub(crate) fn whole_hessian<P: Pes + ?Sized>(
    pes: &mut P,
    x: &[f64],
) -> Result<Option<Vec<f64>>, SiError> {
    let d = x.len();
    let Some(mut h) = pes.whole_hessian(x)? else {
        return Ok(None);
    };
    if h.len() != d * d {
        return Err(SiError::value("whole Hessian: length differs from d²"));
    }
    if !h.iter().all(|value| value.is_finite()) {
        return Err(SiError::runtime("whole Hessian: an entry is not finite"));
    }
    for i in 0..d {
        for j in 0..i {
            let mean = symmetric_mean(h[j * d + i], h[i * d + j])?;
            h[j * d + i] = mean;
            h[i * d + j] = mean;
        }
    }
    Ok(Some(h))
}

/// The stage of the spectral calculation a `Pes` call belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// The saddle point: its energy, gradient and Hessian seed the orbit.
    Saddle,
    /// The cosine Newton solve and the index test.
    Orbit,
    /// The fluctuation Hessians and energies of the Hill determinant.
    Hill,
    /// Every value, gradient and Hessian from the surrogate alone; the true
    /// surface is not called. A learning potential answers from its fit.
    Surrogate,
}

/// Closure surface. Enable `rgpot` or `gpridge` for the named adapters.
pub struct CallbackPes<F> {
    pub eval: F,
    spatial_dimension: Option<usize>,
}

impl<F> CallbackPes<F> {
    pub fn new(eval: F) -> Self {
        Self {
            eval,
            spatial_dimension: None,
        }
    }

    pub fn with_spatial_dimension(mut self, spatial_dimension: usize) -> Self {
        self.spatial_dimension = Some(spatial_dimension);
        self
    }
}

impl<F> Pes for CallbackPes<F>
where
    F: FnMut(&[f64], usize, usize, u8) -> PesDeriv,
{
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        (self.eval)(xs, n_geom, n_dof, deriv)
    }

    fn spatial_dimension(&self) -> Option<usize> {
        self.spatial_dimension
    }
}

/// rgpot-shaped batch. `eval` is the CPMD (or any rgpot) energy, gradient, and Hessian.
#[cfg(feature = "rgpot")]
pub struct RgpotPes<E> {
    pub eval: E,
    spatial_dimension: Option<usize>,
}

#[cfg(feature = "rgpot")]
impl<E> RgpotPes<E> {
    pub fn new(eval: E) -> Self {
        Self {
            eval,
            spatial_dimension: None,
        }
    }

    pub fn with_spatial_dimension(mut self, spatial_dimension: usize) -> Self {
        self.spatial_dimension = Some(spatial_dimension);
        self
    }
}

#[cfg(feature = "rgpot")]
impl<E> Pes for RgpotPes<E>
where
    E: FnMut(&[f64], usize, usize, u8) -> PesDeriv,
{
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        (self.eval)(xs, n_geom, n_dof, deriv)
    }

    fn spatial_dimension(&self) -> Option<usize> {
        self.spatial_dimension
    }

    fn certified_bernstein_hessian_bound(
        &mut self,
        orbit: &BernsteinOrbit<'_>,
    ) -> Result<f64, SiError> {
        let _ = orbit;
        Err(SiError::uncertified(Uncertified::MissingBound(
            MissingBound::RgpotBernsteinHvp,
        )))
    }
}

/// gpridge predictive mean, with derivatives when `deriv` asks for them.
#[cfg(feature = "gpridge")]
pub struct GpMeanPes<E> {
    pub mean: E,
    spatial_dimension: Option<usize>,
}

#[cfg(feature = "gpridge")]
impl<E> GpMeanPes<E> {
    pub fn new(mean: E) -> Self {
        Self {
            mean,
            spatial_dimension: None,
        }
    }

    pub fn with_spatial_dimension(mut self, spatial_dimension: usize) -> Self {
        self.spatial_dimension = Some(spatial_dimension);
        self
    }
}

#[cfg(feature = "gpridge")]
impl<E> Pes for GpMeanPes<E>
where
    E: FnMut(&[f64], usize, usize, u8) -> PesDeriv,
{
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        (self.mean)(xs, n_geom, n_dof, deriv)
    }

    fn spatial_dimension(&self) -> Option<usize> {
        self.spatial_dimension
    }
}

/// The number from which a test surface draws its noise at the coordinate `x`.
///
/// It is the same within about 1e-9. Drawn from the last bits of `x`, the noise
/// would be another one with each mathematics library.
#[cfg(test)]
pub(crate) fn noise_place(x: f64) -> u64 {
    (x * f64::from(1 << 30)).round() as i64 as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn silent() -> impl FnMut(&[f64], usize, usize, u8) -> PesDeriv {
        |_xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8| PesDeriv {
            energy: vec![0.0; n_geom],
            gradient: None,
            hessian: None,
        }
    }

    /// One triangle is an error also where its entries are below the limit of the asymmetry.
    #[test]
    fn a_hessian_with_one_triangle_is_refused_at_any_size_of_its_entries() {
        for coupling in [0.5, 0.01] {
            let full = [1.0, coupling, coupling, 2.0];
            assert_eq!(symmetric_hessian(&full, 2).unwrap(), full);
            for (one, side) in [
                ([1.0, coupling, 0.0, 2.0], "below"),
                ([1.0, 0.0, coupling, 2.0], "above"),
            ] {
                let error = symmetric_hessian(&one, 2).unwrap_err().to_string();
                assert!(error.contains("one triangle only"), "{error}");
                assert!(error.contains(side), "{error}");
            }
        }
        assert_eq!(
            symmetric_hessian(&[1.0, 0.0, 0.0, 2.0], 2).unwrap(),
            [1.0, 0.0, 0.0, 2.0]
        );
        assert_eq!(
            symmetric_hessian(&[1.0, 0.5, 0.52, 2.0], 2).unwrap(),
            [1.0, 0.51, 0.51, 2.0]
        );
        let error = symmetric_hessian(&[1.0, 0.5, 0.7, 2.0], 2)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("differs from its transpose by 10 %"),
            "{error}"
        );
    }

    #[test]
    fn a_callback_forwards_its_spatial_dimension() {
        let pes = CallbackPes::new(silent()).with_spatial_dimension(1);
        assert_eq!(Pes::spatial_dimension(&pes), Some(1));
        let symmetry = pes.rigid_symmetry(&[0.0, 1.0], &[1.0, 1.0]).expect("line");
        assert_eq!(symmetry.translations, 1);
        assert_eq!(symmetry.rotations, 0);
    }

    fn zeros(xs: &[f64], n_geom: usize) -> PesDeriv {
        let _ = xs;
        PesDeriv {
            energy: vec![0.0; n_geom],
            gradient: None,
            hessian: None,
        }
    }

    struct PeriodicCell {
        dimension: Option<usize>,
    }

    impl Pes for PeriodicCell {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            zeros(xs, n_geom)
        }

        fn spatial_dimension(&self) -> Option<usize> {
            self.dimension
        }

        fn periodic(&self) -> bool {
            true
        }
    }

    #[test]
    fn a_wrapped_periodic_surface_stays_periodic() {
        let pair = [0.0, 0.0, 1.0, 0.0];
        let masses = [1.0, 1.0, 1.0, 1.0];
        let declared = FreeCartesian {
            surface: PeriodicCell { dimension: Some(2) },
            spatial_dimension: 2,
        };
        assert!(Pes::periodic(&declared));
        assert_eq!(Pes::spatial_dimension(&declared), Some(2));
        let symmetry = declared
            .rigid_symmetry(&pair, &masses)
            .expect("periodic pair");
        assert_eq!(symmetry.translations, 2);
        assert_eq!(symmetry.rotations, 0);

        let wrapped = FreeCartesian {
            surface: PeriodicCell { dimension: None },
            spatial_dimension: 2,
        };
        assert!(Pes::periodic(&wrapped));
        assert_eq!(Pes::spatial_dimension(&wrapped), Some(2));
        let symmetry = wrapped
            .rigid_symmetry(&pair, &masses)
            .expect("wrapper dimension");
        assert_eq!(symmetry.translations, 2);
        assert_eq!(symmetry.rotations, 0);
    }

    #[test]
    fn a_wrapped_anchored_surface_keeps_the_declared_free_counts() {
        let pes = FreeCartesian {
            surface: CallbackPes::new(silent()),
            spatial_dimension: 1,
        };
        assert!(!Pes::periodic(&pes));
        assert_eq!(Pes::spatial_dimension(&pes), Some(1));
        let symmetry = pes.rigid_symmetry(&[0.0, 1.0], &[1.0, 1.0]).expect("line");
        assert_eq!(symmetry.translations, 1);
        assert_eq!(symmetry.rotations, 0);
    }

    #[test]
    fn a_mean_whose_sum_is_finite_keeps_the_bits_of_the_plain_expression() {
        let subnormal = f64::from_bits(1);
        let pairs = [
            (1.0, 1.0),
            (subnormal, subnormal),
            (subnormal, 3.0 * subnormal),
            (-subnormal, subnormal),
            (f64::MIN_POSITIVE, 0.75 * f64::MIN_POSITIVE),
            (1.0 / 3.0, 2.0 / 3.0),
            (-7.25, 0.125),
            (f64::MAX, -f64::MAX),
            (0.0, -0.0),
        ];
        for (a, b) in pairs {
            let mean = symmetric_mean(a, b).expect("finite pair");
            assert_eq!(mean.to_bits(), (0.5 * (a + b)).to_bits(), "{a:e} {b:e}");
        }
        for a in [subnormal, 1.0, f64::MAX, -f64::MAX, 0.0] {
            assert_eq!(symmetric_mean(a, a).expect("pair").to_bits(), a.to_bits());
        }
    }

    #[test]
    fn two_finite_entries_of_one_sign_have_a_finite_mean_where_their_sum_overflows() {
        for (a, b) in [
            (f64::MAX, f64::MAX),
            (0.9 * f64::MAX, 0.8 * f64::MAX),
            (-f64::MAX, -0.6 * f64::MAX),
        ] {
            assert!((a + b).is_infinite() || a == b);
            let mean = symmetric_mean(a, b).expect("finite mean");
            assert!(mean.is_finite());
            assert_eq!(mean, 0.5 * a + 0.5 * b);
            assert!(mean.abs() <= a.abs().max(b.abs()));
        }
    }

    #[test]
    fn an_entry_that_is_not_finite_has_no_symmetric_part() {
        for (a, b) in [
            (f64::NAN, 1.0),
            (1.0, f64::NAN),
            (f64::INFINITY, 1.0),
            (f64::NEG_INFINITY, 1.0),
            (f64::INFINITY, f64::NEG_INFINITY),
            (f64::INFINITY, f64::INFINITY),
        ] {
            assert!(
                matches!(symmetric_mean(a, b), Err(SiError::Value(_))),
                "{a} {b}"
            );
        }
    }

    struct Quadratic;

    impl Pes for Quadratic {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: Some(vec![0.0; xs.len()]),
                hessian: None,
            }
        }

        fn product(&mut self, _x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            Ok(v.iter()
                .enumerate()
                .map(|(i, value)| (i + 1) as f64 * value)
                .collect())
        }
    }

    #[test]
    fn default_batched_products_are_identical_to_the_serial_order() -> Result<(), SiError> {
        let points = [0.0, 0.0, 1.0, 1.0];
        let directions = [1.0, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0];
        let mut pes = Quadratic;
        let batched = pes.products(&points, &directions, 2, 2, 2)?;
        assert_eq!(batched, [1.0, 4.0, 3.0, 8.0, -1.0, -4.0, -3.0, -8.0]);
        Ok(())
    }

    #[test]
    fn default_batched_products_return_typed_shape_refusals() {
        let refusal = Quadratic.products(&[0.0], &[1.0, 2.0], 1, 2, 1);
        assert!(matches!(
            refusal,
            Err(SiError::Shape(ShapeRefusal::Mismatch {
                context: ShapeContext::BatchedHvpPoints,
                expected: 2,
                found: 1
            }))
        ));
        let refusal = Quadratic.products(&[0.0, 0.0], &[1.0], 1, 2, 1);
        assert!(matches!(
            refusal,
            Err(SiError::Shape(ShapeRefusal::Mismatch {
                context: ShapeContext::BatchedHvpDirections,
                expected: 2,
                found: 1
            }))
        ));
    }

    #[test]
    fn a_non_finite_direction_is_refused() {
        let mut well = crate::doublewell::DoubleWell::new(1.0);
        let refusal = well.products(&[0.0], &[f64::NAN], 1, 1, 1);
        assert!(matches!(
            refusal,
            Err(SiError::Shape(ShapeRefusal::NonFinite {
                context: ShapeContext::BatchedHvpDirections,
            }))
        ));
    }

    #[test]
    fn a_non_finite_point_is_refused() {
        let mut well = crate::doublewell::DoubleWell::new(1.0);
        let refusal = well.products(&[f64::NAN], &[1.0], 1, 1, 1);
        assert!(matches!(
            refusal,
            Err(SiError::Shape(ShapeRefusal::NonFinite {
                context: ShapeContext::BatchedHvpPoints,
            }))
        ));
    }

    #[test]
    fn a_non_finite_point_is_refused_when_the_product_ignores_it() {
        let refusal = Quadratic.products(&[f64::NAN, 0.0], &[1.0, 2.0], 1, 2, 1);
        assert!(matches!(
            refusal,
            Err(SiError::Shape(ShapeRefusal::NonFinite {
                context: ShapeContext::BatchedHvpPoints,
            }))
        ));
    }

    struct NanEngine;

    impl Pes for NanEngine {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: Some(vec![0.0; xs.len()]),
                hessian: None,
            }
        }

        fn product(&mut self, _x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            Ok(vec![f64::NAN; v.len()])
        }
    }

    #[test]
    fn a_non_finite_engine_product_is_refused() {
        let refusal = NanEngine.products(&[0.0], &[1.0], 1, 1, 1);
        assert!(matches!(
            refusal,
            Err(SiError::Shape(ShapeRefusal::NonFinite {
                context: ShapeContext::BatchedHvpProduct,
            }))
        ));
    }

    #[test]
    fn the_column_budget_defaults_to_eight_restarts_and_one_mebibyte() {
        let budget = CurvatureBudget::default();
        assert_eq!(budget.generation_restarts, 8);
        assert_eq!(budget.column_bytes, 1 << 20);
    }

    #[test]
    fn gamma_n_is_the_higham_factor_and_refuses_a_model_that_does_not_close() {
        let gamma = gamma_n(2).expect("two terms");
        let expected = (2.0 * f64::EPSILON) / (1.0 - 2.0 * f64::EPSILON);
        assert_eq!(gamma.to_bits(), expected.to_bits());
        assert_eq!(gamma_n(0).expect("no terms").to_bits(), 0.0_f64.to_bits());
        let terms = (1.0 / f64::EPSILON) as usize;
        match gamma_n(terms) {
            Err(SiError::Runtime(message))
                if message == "a roundoff model does not close for this dimension" => {}
            other => panic!("a closed model was accepted: {other:?}"),
        }
    }

    /// Writes down which of its methods is asked.
    #[derive(Default)]
    struct Listener(std::cell::RefCell<Vec<&'static str>>);

    impl Listener {
        fn hear(&self, name: &'static str) {
            self.0.borrow_mut().push(name);
        }

        fn values(xs: &[f64], n_geom: usize) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: Some(xs.to_vec()),
                hessian: None,
            }
        }
    }

    #[deny(clippy::missing_trait_methods)]
    impl Pes for Listener {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, _: usize, _: u8) -> PesDeriv {
            self.hear("evaluate");
            Self::values(xs, n_geom)
        }

        fn try_evaluate(
            &mut self,
            xs: &[f64],
            n_geom: usize,
            _: usize,
            _: u8,
        ) -> Result<PesDeriv, SiError> {
            self.hear("try_evaluate");
            Ok(Self::values(xs, n_geom))
        }

        fn settled(&mut self, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
            self.hear("settled");
            Ok((0.0, x.to_vec()))
        }

        fn product(&mut self, _: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            self.hear("product");
            Ok(v.to_vec())
        }

        fn independent_product(
            &mut self,
            _: &[f64],
            v: &[f64],
        ) -> Result<Option<Vec<f64>>, SiError> {
            self.hear("independent_product");
            Ok(Some(v.to_vec()))
        }

        fn energies_of_product(&mut self) -> Vec<[f64; 3]> {
            self.hear("energies_of_product");
            Vec::new()
        }

        fn redraw_noise(&mut self, _: u64) -> bool {
            self.hear("redraw_noise");
            true
        }

        fn measure_again(&mut self) {
            self.hear("measure_again");
        }

        fn measure_noisy_points(&mut self, _: f64) -> Result<bool, SiError> {
            self.hear("measure_noisy_points");
            Ok(true)
        }

        fn check_orbit(&mut self, _: &dyn Fn(f64) -> Vec<f64>) -> Result<(), SiError> {
            self.hear("check_orbit");
            Ok(())
        }

        fn whole_hessian(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
            self.hear("whole_hessian");
            Ok(Some(vec![0.0; x.len() * x.len()]))
        }

        fn products(
            &mut self,
            _: &[f64],
            directions: &[f64],
            _: usize,
            _: usize,
            _: usize,
        ) -> Result<Vec<f64>, SiError> {
            self.hear("products");
            Ok(directions.to_vec())
        }

        fn expect_hessians(
            &mut self,
            _: &mut dyn Iterator<Item = (f64, Result<Vec<f64>, SiError>)>,
            _: f64,
        ) -> Result<(), SiError> {
            self.hear("expect_hessians");
            Ok(())
        }

        fn expect_products(&mut self, _: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>) -> bool {
            self.hear("expect_products");
            true
        }

        fn expect_independent_products(
            &mut self,
            _: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>,
        ) -> bool {
            self.hear("expect_independent_products");
            true
        }

        fn expect_jumps(&mut self, _: &[(f64, f64)]) {
            self.hear("expect_jumps");
        }

        fn lengthen_steps(&mut self, _: &[f64], _: &[f64]) -> Result<bool, SiError> {
            self.hear("lengthen_steps");
            Ok(false)
        }

        fn force_differences(
            &mut self,
            _: &[f64],
            _: &[f64],
            _: &[f64],
        ) -> Result<Option<Vec<ForceDifference>>, SiError> {
            self.hear("force_differences");
            Ok(None)
        }

        fn shorten_a_mixed_step(&mut self) -> Result<bool, SiError> {
            self.hear("shorten_a_mixed_step");
            Ok(false)
        }

        fn product_step(&self) -> Option<f64> {
            self.hear("product_step");
            None
        }

        fn noise_is_open(&self) -> bool {
            self.hear("noise_is_open");
            true
        }

        fn products_are_smooth(&self) -> bool {
            self.hear("products_are_smooth");
            true
        }

        fn product_noise(&self) -> Option<f64> {
            self.hear("product_noise");
            Some(1.0)
        }

        fn charge_noise(&mut self, _: f64) {
            self.hear("charge_noise");
        }

        fn directional(&mut self, _: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            self.hear("directional");
            Ok(DirectionalProduct::quadratic(v.to_vec(), 0, 0.0))
        }

        fn curvature_without_surface_calls(&self) -> bool {
            self.hear("curvature_without_surface_calls");
            true
        }

        fn curvature_depends_on_phase(&self) -> bool {
            self.hear("curvature_depends_on_phase");
            true
        }

        fn values_without_surface_calls(&self) -> bool {
            self.hear("values_without_surface_calls");
            true
        }

        fn enclosed_product(
            &mut self,
            _: &[maryada::Interval],
            v: &[maryada::Interval],
        ) -> Result<EnclosedProduct, SiError> {
            self.hear("enclosed_product");
            Ok(EnclosedProduct {
                value: vec![0.0; v.len()],
                enclosure: v.to_vec(),
            })
        }

        fn has_directional_second_derivative(&self) -> bool {
            self.hear("has_directional_second_derivative");
            false
        }

        fn taylor_jet(
            &mut self,
            _: &[f64],
            _: &[f64],
            _: usize,
        ) -> Result<Vec<maryada::Interval>, TaylorRefusal> {
            self.hear("taylor_jet");
            Ok(Vec::new())
        }

        fn set_phase(&mut self, _: Phase) {
            self.hear("set_phase");
        }

        fn generation(&self) -> u64 {
            self.hear("generation");
            0
        }

        fn linear_product(&self) -> bool {
            self.hear("linear_product");
            true
        }

        fn spatial_dimension(&self) -> Option<usize> {
            self.hear("spatial_dimension");
            None
        }

        fn periodic(&self) -> bool {
            self.hear("periodic");
            true
        }

        fn rigid_symmetry(&self, _: &[f64], _: &[f64]) -> Result<RigidSymmetry, SiError> {
            self.hear("rigid_symmetry");
            Ok(RigidSymmetry::ANCHORED)
        }

        fn certified_bernstein_hessian_bound(
            &mut self,
            _: &BernsteinOrbit<'_>,
        ) -> Result<f64, SiError> {
            self.hear("certified_bernstein_hessian_bound");
            Ok(0.0)
        }

        fn certified_real_hessian_bound(&mut self, _: &BernsteinOrbit<'_>) -> Result<f64, SiError> {
            self.hear("certified_real_hessian_bound");
            Ok(0.0)
        }

        fn coupled_well_mpfr_v0(&self) -> Result<f64, SiError> {
            self.hear("coupled_well_mpfr_v0");
            Ok(0.0)
        }
    }

    /// Asks for every method once. The generic solvers see a borrowed surface
    /// like this.
    fn ask_everything<P: Pes>(mut pes: P) {
        let (x, v) = ([0.5], [1.0]);
        let orbit = BernsteinOrbit {
            rho: 2.0,
            coeff: &x,
            k_count: 1,
            dim: 1,
            theta_star: 1.0,
            sigma: 1.0,
        };
        pes.evaluate(&x, 1, 1, 1);
        // Another point than before, for a surface that remembers its values.
        let _ = pes.try_evaluate(&[0.6], 1, 1, 1);
        let _ = pes.settled(&x);
        let _ = pes.product(&x, &v);
        let _ = pes.independent_product(&x, &v);
        pes.energies_of_product();
        pes.redraw_noise(1);
        pes.measure_again();
        let _ = pes.measure_noisy_points(1.0);
        let _ = pes.check_orbit(&|_| x.to_vec());
        let _ = pes.whole_hessian(&x);
        let _ = pes.products(&x, &v, 1, 1, 1);
        let _ = pes.expect_hessians(&mut std::iter::empty(), 1.0);
        pes.expect_products(&mut std::iter::empty());
        pes.expect_independent_products(&mut std::iter::empty());
        pes.expect_jumps(&[]);
        let _ = pes.lengthen_steps(&x, &v);
        let _ = pes.force_differences(&x, &v, &[1.0]);
        let _ = pes.shorten_a_mixed_step();
        pes.product_step();
        pes.noise_is_open();
        pes.products_are_smooth();
        pes.product_noise();
        pes.charge_noise(1.0);
        let _ = pes.directional(&x, &v);
        pes.curvature_without_surface_calls();
        pes.curvature_depends_on_phase();
        pes.values_without_surface_calls();
        let _ = pes.enclosed_product(&[], &[]);
        pes.has_directional_second_derivative();
        let _ = pes.taylor_jet(&x, &v, 2);
        pes.set_phase(Phase::Orbit);
        pes.generation();
        pes.linear_product();
        pes.spatial_dimension();
        pes.periodic();
        let _ = pes.rigid_symmetry(&x, &v);
        let _ = pes.certified_bernstein_hessian_bound(&orbit);
        let _ = pes.certified_real_hessian_bound(&orbit);
        let _ = pes.coupled_well_mpfr_v0();
    }

    #[test]
    fn a_wrapper_asks_the_surface_below_for_every_method() {
        let mut direct = Listener::default();
        ask_everything(&mut direct as &mut dyn Pes);
        let methods = direct.0.into_inner();
        assert_eq!(methods.len(), 40);

        let unheard = |surface: Listener| -> Vec<&'static str> {
            let heard = surface.0.into_inner();
            (methods.iter().copied())
                .filter(|method| !heard.contains(method))
                .collect()
        };
        let mut free = FreeCartesian {
            surface: Listener::default(),
            spatial_dimension: 1,
        };
        ask_everything(&mut free as &mut dyn Pes);
        assert_eq!(unheard(free.surface), ["rigid_symmetry"]);

        let mut below = Listener::default();
        ask_everything(&mut CallTally::new(&mut below) as &mut dyn Pes);
        assert!(unheard(below).is_empty());

        let mut below = Listener::default();
        ask_everything(&mut crate::cold::CountedPes::new(&mut below) as &mut dyn Pes);
        assert!(unheard(below).is_empty());

        #[cfg(feature = "gpridge")]
        {
            let mut below = Listener::default();
            ask_everything(&mut crate::MemoPes::new(&mut below) as &mut dyn Pes);
            assert!(unheard(below).is_empty());
        }

        let mut below = Listener::default();
        let mut nodes = crate::node_hessians::NodeHessians::new(&mut below, false, false);
        ask_everything(&mut nodes as &mut dyn Pes);
        assert_eq!(unheard(below), ["products"]);
    }

    /// [`crate::CoupledWell`] with a known error of its products, which keeps
    /// what the rate charges for it.
    struct Reporting {
        well: crate::CoupledWell,
        noise: Option<f64>,
        charged: f64,
    }

    impl Pes for Reporting {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            self.well.evaluate(xs, n_geom, n_dof, deriv)
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            self.well.directional(x, v)
        }

        fn product_noise(&self) -> Option<f64> {
            self.noise
        }

        fn charge_noise(&mut self, noise: f64) {
            self.charged = noise;
        }
    }

    #[test]
    fn a_noise_that_the_surface_reports_is_in_the_bar_behind_every_wrapper() {
        let masses = crate::coupled_masses();
        let x_ts = [0.0, 0.0];
        let mut well = crate::CoupledWell::new(1.0);
        let system = crate::ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: well.evaluate(&x_ts, 1, 2, 0).energy[0],
            molecule: false,
            periodic: false,
        };
        let beta = 1.0 / (crate::KB_DEFAULT * 150.0);
        let rate = |noise, wrapped: &dyn Fn(&mut Reporting) -> Result<crate::ColdRate, SiError>| {
            let mut surface = Reporting {
                well: crate::CoupledWell::new(1.0),
                noise,
                charged: 0.0,
            };
            let rate = wrapped(&mut surface).expect("a rate");
            (rate, surface.charged)
        };
        fn solve<P: Pes>(
            mut pes: P,
            system: &crate::ColdSystem<'_>,
            beta: f64,
        ) -> Result<crate::ColdRate, SiError> {
            crate::cold_ln_kappa(&mut pes, system, beta)
        }
        let behind: &[&dyn Fn(&mut Reporting) -> Result<crate::ColdRate, SiError>] = &[
            &|surface| solve(surface as &mut dyn Pes, &system, beta),
            &|surface| solve(CallTally::new(surface), &system, beta),
            &|surface| solve(crate::cold::CountedPes::new(surface), &system, beta),
            #[cfg(feature = "gpridge")]
            &|surface| solve(crate::MemoPes::new(surface), &system, beta),
        ];
        let (quiet, nothing) = rate(None, behind[0]);
        assert_eq!(nothing, 0.0);
        for wrapped in behind {
            let (noisy, charged) = rate(Some(1.0e-6), wrapped);
            assert_eq!(noisy.log_kappa.to_bits(), quiet.log_kappa.to_bits());
            assert!(charged > 0.0);
            let more = noisy.det_bar - quiet.det_bar;
            assert!((more - charged).abs() < 1.0e-12, "{more:e} {charged:e}");
        }
    }

    /// Differences up to twice the step. Farther ones are left out.
    struct NearOnly {
        forces: u64,
    }

    impl Pes for NearOnly {
        fn evaluate(&mut self, _: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            unreachable!("only differences are asked for")
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }

        fn force_differences(
            &mut self,
            _: &[f64],
            v: &[f64],
            widths: &[f64],
        ) -> Result<Option<Vec<ForceDifference>>, SiError> {
            let near = widths.iter().take_while(|width| **width <= 2.0).count();
            self.forces += 2 * near as u64;
            let one = ForceDifference {
                product: v.to_vec(),
                misfit: 0.0,
            };
            Ok(Some(vec![one; near]))
        }
    }

    #[test]
    fn a_difference_that_reaches_too_far_counts_no_forces() {
        let mut surface = NearOnly { forces: 0 };
        let mut tally = CallTally::new(&mut surface);
        let mut nodes = crate::node_hessians::NodeHessians::new(&mut tally, false, true);
        let mut counted = crate::cold::CountedPes::new(&mut nodes);
        for (widths, left) in [(&[1.0, 2.0, 4.0][..], 2), (&[8.0], 0), (&[1.0], 1)] {
            let found = counted.force_differences(&[0.0], &[1.0], widths);
            assert_eq!(found.expect("differences").expect("some").len(), left);
        }
        assert_eq!(counted.counter.gradient, 6);
        assert_eq!(nodes.gradients, 6);
        assert_eq!((tally.gradients, tally.geometries), (6, 6));
        assert_eq!(surface.forces, 6);
        let failed = Err(SiError::runtime("no convergence"));
        assert_eq!(forces_of_differences(&failed, 3), Some(6));
        assert_eq!(forces_of_differences(&Ok(None), 3), None);
    }
}
