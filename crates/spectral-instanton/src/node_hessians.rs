//! One Hessian for each geometry that the fluctuation determinant asks about.
//!
//! The sector determinant propagates two blocks of columns over several grids
//! in imaginary time, and multiplies the Hessian by every column at every time.
//! The grids are multiples of one coarse grid and share many of their times,
//! and both blocks visit all of them. [`NodeHessians`] measures the Hessian the
//! first time a geometry is met and answers every later product from it. For a
//! molecule the rigid motions are known from the gradient
//! ([`invariant_hessian`]), so a Hessian takes `d − 6` products and one
//! gradient.
//!
//! Nothing is interpolated: each answer is the surface's own Hessian at that
//! geometry, up to the rounding of the sum.

use rgsafemath_core::dot2;

use crate::carried::{invariant_hessian, rigid_columns, NodalCurvature};
use crate::error::SiError;
use crate::pes::{
    dense_hessian, whole_hessian, BernsteinOrbit, DirectionalProduct, Pes, PesDeriv, Phase,
};
use crate::rigid::RigidSymmetry;

/// Two times that are equal in exact arithmetic give geometries that differ in
/// their last bits. Below this part of the largest coordinate they are one.
///
/// The end of a cold orbit creeps towards the minimum in steps that are not
/// much longer, and the soft eigenvalue of the determinant needs their
/// Hessians apart: with 2^-49 the proton model at 44 K is 6e-6 off.
const SAME_PLACE: f64 = 2.0 * f64::EPSILON;

/// Largest part of the stiffest curvature of the saddle that a rigid motion may
/// have beside what the gradient says, in a molecule that turns freely.
const RIGID_MISFIT: f64 = 1.0e-4;

fn rounding_of(x: &[f64]) -> f64 {
    SAME_PLACE * x.iter().fold(0.0_f64, |most, value| most.max(value.abs()))
}

fn same_place(a: &[f64], b: &[f64], apart: f64) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() <= apart)
}

/// Whether the Hessian at `x` gives a rigid motion what the gradient there says
/// ([`rigid_columns`]). It takes one product. A surface with an outer field,
/// or one that is no molecule at all, fails this. `stiffest` is the largest
/// mass-weighted curvature of the saddle.
pub(crate) fn rigid_motions_are_free<P: Pes>(
    surface: &mut P,
    masses: &[f64],
    x: &[f64],
    gradient: &[f64],
    stiffest: f64,
) -> Result<bool, SiError> {
    let d = x.len();
    let mut motion = vec![0.0; d];
    let mut image = vec![0.0; d];
    let weights = [1.0, -0.8, 0.6, 0.5, 0.7, -0.9];
    for ((column, turned), weight) in rigid_columns(x, gradient)?.iter().zip(weights) {
        for i in 0..d {
            motion[i] += weight * column[i];
            image[i] += weight * turned[i];
        }
    }
    let product = surface.product(x, &motion)?;
    if product.len() != d {
        return Err(SiError::value("directional product length"));
    }
    let (mut misfit, mut length) = (0.0, 0.0);
    for i in 0..d {
        misfit += (product[i] - image[i]).powi(2) / masses[i];
        length += motion[i] * motion[i] * masses[i];
    }
    Ok(misfit.sqrt() <= RIGID_MISFIT * stiffest * length.sqrt())
}

/// Hessians by the geometry that they were measured at.
#[derive(Default)]
struct Known {
    places: Vec<Vec<f64>>,
    hessians: Vec<Vec<f64>>,
    last: usize,
}

impl Known {
    fn find(&self, x: &[f64]) -> Option<usize> {
        let apart = rounding_of(x);
        // Products come column by column, and the next time follows the last.
        [self.last, self.last + 1]
            .into_iter()
            .chain(0..self.places.len())
            .find(|index| {
                (self.places.get(*index)).is_some_and(|place| same_place(place, x, apart))
            })
    }

    fn push(&mut self, place: Vec<f64>, hessian: Vec<f64>) {
        self.places.push(place);
        self.hessians.push(hessian);
    }

    /// `H v` with the Hessian of `index`.
    fn times(&mut self, index: usize, v: &[f64]) -> Vec<f64> {
        self.last = index;
        let rows = self.hessians[index].chunks_exact(v.len());
        rows.map(|row| dot2(row, v)).collect()
    }
}

/// A surface whose products are its independent ones.
struct Independent<'p, P>(&'p mut P);

impl<P: Pes> Pes for Independent<'_, P> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.0.evaluate(xs, n_geom, n_dof, deriv)
    }

    fn try_evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<PesDeriv, SiError> {
        self.0.try_evaluate(xs, n_geom, n_dof, deriv)
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        self.0
            .independent_product(x, v)?
            .ok_or_else(|| SiError::runtime("the surface returned no independent Hessian product"))
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }
}

pub(crate) struct NodeHessians<'p, P> {
    surface: &'p mut P,
    molecule: bool,
    active: bool,
    generation: u64,
    known: Known,
    /// Hessians from [`Pes::independent_product`]. A determinant that is made
    /// from them differs from the first one as two runs with other noise do.
    independent: Known,
    /// Gradients that the measurements took.
    pub(crate) gradients: u64,
    /// Products that the surface answered.
    pub(crate) products: u64,
}

impl<'p, P: Pes> NodeHessians<'p, P> {
    /// With `active` false every call goes to the surface.
    pub(crate) fn new(surface: &'p mut P, molecule: bool, active: bool) -> Self {
        Self {
            generation: surface.generation(),
            surface,
            molecule,
            active,
            known: Known::default(),
            independent: Known::default(),
            gradients: 0,
            products: 0,
        }
    }

    /// Whether the products of `surface` are worth keeping. A surface that
    /// answers them without a call has nothing to save, and one with linear
    /// products has a store in the determinant itself.
    pub(crate) fn pays(surface: &P) -> bool {
        !surface.linear_product() && !surface.curvature_without_surface_calls()
    }

    /// Whether [`invariant_hessian`] is meant for a system on `surface`. That it
    /// holds is for [`rigid_motions_are_free`] to say.
    pub(crate) fn turns_freely(surface: &P, molecule: bool) -> bool {
        molecule && !surface.periodic() && surface.spatial_dimension().is_none_or(|n| n == 3)
    }

    /// Takes over Hessians that were measured at the nodes of the orbit.
    pub(crate) fn know(&mut self, measured: &NodalCurvature, path: &[f64], masses: &[f64]) {
        let d = masses.len();
        if !self.active {
            return;
        }
        for (place, weighted) in path.chunks_exact(d).zip(&measured.hessians) {
            let hessian = weighted
                .iter()
                .enumerate()
                .map(|(ab, value)| value * (masses[ab / d] * masses[ab % d]).sqrt())
                .collect();
            self.known.push(place.to_vec(), hessian);
        }
    }

    fn forget_an_older_surface(&mut self) {
        let generation = self.surface.generation();
        if generation != self.generation {
            self.known = Known::default();
            self.independent = Known::default();
            self.generation = generation;
        }
    }

    /// Measures the Hessian at each of `points`, with one call for all their
    /// gradients.
    fn measure(&mut self, points: Vec<Vec<f64>>) -> Result<(), SiError> {
        let mut left = points.into_iter().peekable();
        // The first point tells whether the surface has whole Hessians.
        while let Some(x) = left.peek() {
            let Some(hessian) = whole_hessian(&mut *self.surface, x)? else {
                break;
            };
            self.known.places.extend(left.next());
            self.known.hessians.push(hessian);
        }
        let left: Vec<Vec<f64>> = left.collect();
        let Some(d) = left.first().map(Vec::len) else {
            return Ok(());
        };
        if !self.molecule {
            for x in left {
                self.products += d as u64;
                let hessian = dense_hessian(&mut *self.surface, &x)?;
                self.known.push(x, hessian);
            }
            return Ok(());
        }
        self.gradients += left.len() as u64;
        let gradients = self
            .surface
            .try_evaluate(&left.concat(), left.len(), d, 1)?
            .gradient
            .filter(|gradients| gradients.len() == left.len() * d)
            .ok_or_else(|| SiError::runtime("the surface returned no gradient"))?;
        for (x, gradient) in left.into_iter().zip(gradients.chunks_exact(d)) {
            let hessian = invariant_hessian(&mut *self.surface, &x, gradient, &mut self.products)?;
            self.known.push(x, hessian);
        }
        Ok(())
    }

    /// The Hessian at `x` from independent products.
    fn measure_again(&mut self, x: &[f64]) -> Result<Vec<f64>, SiError> {
        let mut surface = Independent(&mut *self.surface);
        if !self.molecule {
            self.products += x.len() as u64;
            return dense_hessian(&mut surface, x);
        }
        self.gradients += 1;
        let gradient = surface
            .try_evaluate(x, 1, x.len(), 1)?
            .gradient
            .ok_or_else(|| SiError::runtime("the surface returned no gradient"))?;
        invariant_hessian(&mut surface, x, &gradient, &mut self.products)
    }
}

impl<P: Pes> Pes for NodeHessians<'_, P> {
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

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        if !self.active {
            self.products += 1;
            return self.surface.product(x, v);
        }
        if v.len() != x.len() {
            return Err(SiError::value("directional product length"));
        }
        self.forget_an_older_surface();
        let index = match self.known.find(x) {
            Some(index) => index,
            None => {
                self.measure(vec![x.to_vec()])?;
                self.known.places.len() - 1
            }
        };
        Ok(self.known.times(index, v))
    }

    fn independent_product(&mut self, x: &[f64], v: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        if !self.active {
            self.products += 1;
            return self.surface.independent_product(x, v);
        }
        if v.len() != x.len() {
            return Err(SiError::value("directional product length"));
        }
        self.forget_an_older_surface();
        let index = match self.independent.find(x) {
            Some(index) => index,
            None => {
                if self.independent.places.is_empty() {
                    // Most surfaces have no second way, and saying so costs them nothing.
                    if self.surface.independent_product(x, v)?.is_none() {
                        return Ok(None);
                    }
                    self.products += 1;
                }
                let hessian = self.measure_again(x)?;
                self.independent.push(x.to_vec(), hessian);
                self.independent.places.len() - 1
            }
        };
        Ok(Some(self.independent.times(index, v)))
    }

    fn expect_hessians(
        &mut self,
        points: &mut dyn Iterator<Item = Result<Vec<f64>, SiError>>,
    ) -> Result<(), SiError> {
        if !self.active {
            return Ok(());
        }
        self.forget_an_older_surface();
        let mut unknown: Vec<Vec<f64>> = Vec::new();
        for x in points {
            let x = x?;
            let apart = rounding_of(&x);
            let met = unknown.iter().any(|y| same_place(y, &x, apart));
            if !met && self.known.find(&x).is_none() {
                unknown.push(x);
            }
        }
        self.measure(unknown)
    }

    fn whole_hessian(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        self.surface.whole_hessian(x)
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        self.products += 1;
        self.surface.directional(x, v)
    }

    /// The store has no jet, so the determinant reads [`Self::product`].
    fn has_directional_second_derivative(&self) -> bool {
        !self.active && self.surface.has_directional_second_derivative()
    }

    fn curvature_without_surface_calls(&self) -> bool {
        self.surface.curvature_without_surface_calls()
    }

    fn values_without_surface_calls(&self) -> bool {
        self.surface.values_without_surface_calls()
    }

    fn enclosed_product(
        &mut self,
        x: &[maryada::Interval],
        v: &[maryada::Interval],
    ) -> Result<crate::pes::EnclosedProduct, SiError> {
        self.products += 1;
        self.surface.enclosed_product(x, v)
    }

    fn taylor_jet(
        &mut self,
        x: &[f64],
        v: &[f64],
        order: usize,
    ) -> Result<Vec<maryada::Interval>, crate::pes::TaylorRefusal> {
        self.surface.taylor_jet(x, v, order)
    }

    fn set_phase(&mut self, phase: Phase) {
        self.surface.set_phase(phase);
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

    fn rigid_symmetry(&self, x: &[f64], masses: &[f64]) -> Result<RigidSymmetry, SiError> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pes::CallTally;
    use crate::{coupled_masses, CoupledWell};

    /// Three atoms on springs that prefer a bent geometry.
    struct Springs {
        generation: u64,
        stiffness: f64,
    }

    impl Springs {
        fn gradient(&self, x: &[f64]) -> Vec<f64> {
            let mut gradient = vec![0.0; 9];
            for (a, b, rest) in [(0, 1, 1.0), (1, 2, 1.2), (0, 2, 1.7)] {
                let apart: Vec<f64> = (0..3).map(|c| x[3 * a + c] - x[3 * b + c]).collect();
                let r = apart.iter().map(|c| c * c).sum::<f64>().sqrt();
                for (c, along) in apart.iter().enumerate() {
                    let pull = self.stiffness * (r - rest) * along / r;
                    gradient[3 * a + c] += pull;
                    gradient[3 * b + c] -= pull;
                }
            }
            gradient
        }
    }

    impl Pes for Springs {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0],
                gradient: Some(self.gradient(xs)),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let h = 1e-5;
            let moved = |sign: f64| -> Vec<f64> {
                let at: Vec<f64> = x.iter().zip(v).map(|(x, v)| x + sign * h * v).collect();
                self.gradient(&at)
            };
            Ok(moved(1.0)
                .iter()
                .zip(moved(-1.0))
                .map(|(up, down)| (up - down) / (2.0 * h))
                .collect())
        }

        fn generation(&self) -> u64 {
            self.generation
        }
    }

    const BENT: [f64; 9] = [0.1, 0.9, 0.0, 0.0, 0.0, 0.2, 1.1, -0.1, 0.0];

    #[test]
    fn a_molecule_is_measured_once_with_three_products_and_a_gradient() {
        let mut springs = Springs {
            generation: 0,
            stiffness: 0.3,
        };
        let v: Vec<f64> = (0..9).map(|i| (i as f64 - 3.5) / 7.0).collect();
        let asked = springs.product(&BENT, &v).expect("product");
        let mut tally = CallTally::new(&mut springs);
        let mut nodes = NodeHessians::new(&mut tally, true, true);
        // The second geometry is the first one with other rounding.
        let nudged: Vec<f64> = BENT.iter().map(|x| x * (1.0 + f64::EPSILON)).collect();
        for x in [&BENT[..], &nudged] {
            let read = nodes.product(x, &v).expect("product");
            for (a, b) in read.iter().zip(&asked) {
                assert!((a - b).abs() < 1e-9, "{a} {b}");
            }
        }
        assert_eq!((nodes.products, nodes.gradients), (3, 1));
        let mut elsewhere = BENT;
        elsewhere[0] += 1e-14;
        nodes.product(&elsewhere, &v).expect("product");
        assert_eq!((nodes.products, nodes.gradients), (6, 2));
        assert_eq!((tally.products, tally.gradients), (6, 2));
    }

    /// The noise of a determinant is what the second set of products changes, so
    /// the second set is stored like the first one and never mixed with it.
    #[test]
    fn independent_products_come_from_hessians_of_their_own() {
        struct Twice(Springs, bool);
        impl Pes for Twice {
            fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
                self.0.evaluate(xs, n, d, deriv)
            }
            fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
                self.0.product(x, v)
            }
            fn independent_product(
                &mut self,
                x: &[f64],
                v: &[f64],
            ) -> Result<Option<Vec<f64>>, SiError> {
                let product = self.0.product(x, v)?;
                let other = product.iter().map(|value| 1.5 * value).collect();
                Ok(self.1.then_some(other))
            }
        }
        // A stretch of the first bond has no part of a rigid motion at rest.
        let rest = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.2, 0.0, 0.0];
        let v = [0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0];
        let springs = || Springs {
            generation: 0,
            stiffness: 0.3,
        };
        for molecule in [true, false] {
            let mut surface = Twice(springs(), true);
            let mut nodes = NodeHessians::new(&mut surface, molecule, true);
            let first = nodes.product(&rest, &v).expect("product");
            let once = (nodes.products, nodes.gradients);
            for _ in 0..2 {
                let other = nodes.independent_product(&rest, &v).expect("product");
                assert_ne!(other.expect("a second way"), first);
                // One product more asks whether the surface has a second way.
                let twice = (2 * once.0 + 1, 2 * once.1);
                assert_eq!((nodes.products, nodes.gradients), twice);
                assert_eq!(nodes.product(&rest, &v).expect("product"), first);
            }
        }
        let mut surface = Twice(springs(), false);
        let mut nodes = NodeHessians::new(&mut surface, true, true);
        let other = nodes.independent_product(&rest, &v).expect("no error");
        assert_eq!(other, None);
        assert_eq!((nodes.products, nodes.gradients), (0, 0));
    }

    /// With noisy forces the search may keep a node at the position of an older
    /// path. What is stored goes by the path that the Hessians were measured on.
    #[test]
    fn noisy_nodes_are_known_by_their_path() {
        struct Noisy(CoupledWell);
        impl Pes for Noisy {
            fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
                let mut values = self.0.evaluate(xs, n, d, deriv);
                for value in values.gradient.iter_mut().flatten() {
                    *value = (*value * 1e6).round() / 1e6;
                }
                values
            }
            fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
                self.0.product(x, v)
            }
        }
        let masses = coupled_masses();
        let v = [0.4, -0.7];
        let older = [0.3, 0.1, -0.2, 0.05];
        let path = older.map(|x| x + 1e-9);
        let mut well = Noisy(CoupledWell::new(1.0));
        let mut measured = |path: &[f64]| {
            let gradient = well.evaluate(path, 2, 2, 1).gradient.expect("gradient");
            let mut counter = crate::counter::CallCounter::default();
            NodalCurvature::surface(&mut well, &masses, false, path, &gradient, &mut counter)
                .expect("Hessians")
        };
        let mut kept = measured(&path);
        let stale = measured(&older);
        (kept.q, kept.f) = (stale.q, stale.f);

        let asked = well.product(&path[..2], &v).expect("product");
        let mut nodes = NodeHessians::new(&mut well, false, true);
        nodes.know(&kept, &path, &masses);
        let read = nodes.product(&path[..2], &v).expect("product");
        for (a, b) in read.iter().zip(&asked) {
            assert!((a - b).abs() <= 1e-14 * b.abs(), "{a} {b}");
        }
        assert_eq!(nodes.products, 0);
        nodes.product(&older[..2], &v).expect("product");
        assert_eq!(nodes.products, 2);
    }

    #[test]
    fn an_outer_field_shows_in_the_rigid_motions() {
        /// Springs whose first atom is held to a point by a weak spring.
        struct Held(Springs, f64);
        impl Pes for Held {
            fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
                let mut values = self.0.evaluate(xs, n, d, deriv);
                if let Some(gradient) = &mut values.gradient {
                    for c in 0..3 {
                        gradient[c] += self.1 * xs[c];
                    }
                }
                values
            }
            fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
                let mut product = self.0.product(x, v)?;
                for c in 0..3 {
                    product[c] += self.1 * v[c];
                }
                Ok(product)
            }
        }
        for (hold, free) in [(0.0, true), (1e-2, false)] {
            let springs = Springs {
                generation: 0,
                stiffness: 0.3,
            };
            let mut surface = Held(springs, hold);
            let gradient = surface.evaluate(&BENT, 1, 9, 1).gradient.expect("gradient");
            let found = rigid_motions_are_free(&mut surface, &[1.0; 9], &BENT, &gradient, 0.9);
            assert_eq!(found.expect("a product"), free, "{hold}");
        }
    }

    #[test]
    fn announced_geometries_are_measured_together() {
        /// Counts how often gradients are asked for, whatever their number.
        struct Asked(Springs, usize);
        impl Pes for Asked {
            fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, _: u8) -> PesDeriv {
                self.1 += 1;
                let rows = xs.chunks_exact(d);
                PesDeriv {
                    energy: vec![0.0; n],
                    gradient: Some(rows.flat_map(|x| self.0.gradient(x)).collect()),
                    hessian: None,
                }
            }
            fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
                self.0.product(x, v)
            }
        }
        let springs = Springs {
            generation: 0,
            stiffness: 0.3,
        };
        let mut surface = Asked(springs, 0);
        let mut nodes = NodeHessians::new(&mut surface, true, true);
        let moved = |by: f64| -> Vec<f64> {
            let mut x = BENT.to_vec();
            x[0] += by;
            x
        };
        // The third and the last one are known by then.
        let points = [moved(0.0), moved(0.1), moved(0.0), moved(0.2), moved(0.1)];
        nodes
            .expect_hessians(&mut points.iter().cloned().map(Ok))
            .expect("Hessians");
        assert_eq!((nodes.products, nodes.gradients), (9, 3));
        for x in &points {
            nodes.product(x, &[1.0; 9]).expect("product");
        }
        assert_eq!((nodes.products, nodes.gradients), (9, 3));
        assert_eq!(surface.1, 1);
    }

    #[test]
    fn a_new_generation_of_the_surface_is_measured_again() {
        let mut v = [1.0; 9];
        v[0] = -1.0;
        let mut springs = Springs {
            generation: 0,
            stiffness: 0.3,
        };
        let mut nodes = NodeHessians::new(&mut springs, true, true);
        let before = nodes.product(&BENT, &v).expect("product");
        nodes.surface.generation = 1;
        nodes.surface.stiffness = 0.6;
        let after = nodes.product(&BENT, &v).expect("product");
        for (a, b) in before.iter().zip(&after) {
            assert!((2.0 * a - b).abs() < 1e-9, "{a} {b}");
        }
        assert_eq!(nodes.products, 6);
    }

    #[test]
    fn known_hessians_ask_nothing_and_an_inactive_store_asks_every_time() {
        let masses = coupled_masses();
        let path = [0.3, 0.1, -0.2, 0.05];
        let v = [0.4, -0.7];
        let mut well = CoupledWell::new(1.0);
        let gradient = well.evaluate(&path, 2, 2, 1).gradient.expect("gradient");
        let mut counter = crate::counter::CallCounter::default();
        let measured =
            NodalCurvature::surface(&mut well, &masses, false, &path, &gradient, &mut counter)
                .expect("Hessians");
        let asked = well.product(&path[2..], &v).expect("product");

        let mut nodes = NodeHessians::new(&mut well, false, true);
        nodes.know(&measured, &path, &masses);
        let read = nodes.product(&path[2..], &v).expect("product");
        for (a, b) in read.iter().zip(&asked) {
            assert!((a - b).abs() <= 1e-14 * b.abs(), "{a} {b}");
        }
        assert_eq!(nodes.products, 0);

        let mut plain = NodeHessians::new(&mut well, false, false);
        plain.know(&measured, &path, &masses);
        for _ in 0..2 {
            assert_eq!(plain.product(&path[2..], &v).expect("product"), asked);
        }
        assert_eq!(plain.products, 2);
    }
}
