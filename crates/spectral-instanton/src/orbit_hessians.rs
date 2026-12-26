//! Hessians for the search of the cold orbit, interpolated along the path.
//!
//! Newton's method asks the surface for a Hessian-vector product at every node
//! of the orbit and in every iteration of its linear solver. On
//! [`ColdCurvature::Interpolated`] it reads model Hessians instead. They are
//! measured at a few nodes, next to the Chebyshev–Lobatto points of the
//! mass-weighted length of the path, and interpolated between them. From one
//! Newton step to the next they are updated with the gradients that the
//! residual needs anyway ([`crate::carried`]).
//!
//! The model decides only how fast the search converges. Every residual, every
//! test of a step and the final residual limit read the forces of the surface.
//! A step that does not contract asks for new Hessians. When it fails from the
//! same path again, the points are doubled, until the Hessian is measured at
//! every node, which is the Jacobian of [`ColdCurvature::Surface`].

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::carried::{bofill, NodalCurvature, Provenance};
use crate::chirp::{cosine_coefficients, phi_derivative};
use crate::cold::{CarriedFallback, ColdCurvature, ColdOptions, ColdSystem, CountedPes};
use crate::counter::CallCounter;
use crate::dct::cc_synthesize;
use crate::error::SiError;
use crate::interpolated::{chebyshev_lobatto, lengths_along, HessianTable};
use crate::pes::Pes;

/// Points on the path at the first measurement.
const POINTS: usize = 9;

/// A Newton step on the model has to bring the residual below this part of its
/// value, or the Hessians are measured again.
pub(crate) const CONTRACTION: f64 = 0.25;

/// Relative residual of the linear solves on the model, whose iterations cost
/// no surface call.
pub(crate) const FORCING: f64 = 1e-2;

/// Newton steps over which a measurement has to pay for itself.
const STEPS_SERVED: usize = 2;

/// How the cold rate gets the Hessians that steer the search of its orbit.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum OrbitRoute {
    /// The surface answers every Hessian-vector product.
    Direct,
    /// [`ColdCurvature::Interpolated`].
    Interpolated,
}

impl From<OrbitRoute> for ColdCurvature {
    fn from(route: OrbitRoute) -> Self {
        match route {
            OrbitRoute::Direct => Self::Surface,
            OrbitRoute::Interpolated => Self::Interpolated,
        }
    }
}

/// The Hessians measured on the latest path that needed them.
#[derive(Default)]
pub(crate) struct OrbitHessians {
    path: Vec<f64>,
    /// Mass-weighted Hessians by node.
    measured: BTreeMap<usize, Vec<f64>>,
    points: usize,
}

impl OrbitHessians {
    /// New Hessians at every node of `path`: from [`POINTS`] points, or from
    /// twice as many as before when `path` was measured already.
    ///
    /// `None` when the products would cost more than [`STEPS_SERVED`] Newton
    /// steps of `iterations` linear iterations on the surface. The caller then
    /// takes such a step.
    pub(crate) fn refresh<P: Pes>(
        &mut self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        path: &[f64],
        gradient: &[f64],
        iterations: usize,
        counter: &mut CallCounter,
    ) -> Result<Option<NodalCurvature>, SiError> {
        let d = system.masses.len();
        let nodes = path.len() / d;
        if self.path != path {
            self.path = path.to_vec();
            self.measured.clear();
            self.points = 0;
        }
        let points = if self.points == 0 {
            POINTS
        } else {
            2 * self.points - 1
        };
        let (q, f) = NodalCurvature::weigh(path, gradient, system.masses);
        let places = places_along(&q, d)?;
        let chosen = nearest_nodes(&places, points);
        let missing: Vec<usize> = chosen
            .iter()
            .copied()
            .filter(|node| !self.measured.contains_key(node))
            .collect();
        let products = if system.molecule {
            d.saturating_sub(6)
        } else {
            d
        };
        if missing.len() * products > STEPS_SERVED * nodes * iterations {
            return Ok(None);
        }
        let at_missing = |values: &[f64]| -> Vec<f64> {
            missing
                .iter()
                .flat_map(|node| values[node * d..(node + 1) * d].iter().copied())
                .collect()
        };
        if !missing.is_empty() {
            let surface = NodalCurvature::measured(
                pes,
                system.masses,
                system.molecule,
                &at_missing(path),
                &at_missing(gradient),
                counter,
            )?;
            self.measured
                .extend(missing.into_iter().zip(surface.hessians));
        }
        self.points = points;

        let table = HessianTable::new(
            chosen.iter().map(|&node| places[node]).collect(),
            &chosen
                .iter()
                .map(|node| self.measured[node].as_slice())
                .collect::<Vec<_>>(),
        )?;
        let hessians = places
            .iter()
            .enumerate()
            .map(|(node, &place)| match self.measured.get(&node) {
                Some(hessian) => Ok(hessian.clone()),
                None => table.at(place),
            })
            .collect::<Result<_, _>>()?;
        let mut curvature = NodalCurvature {
            d,
            q,
            f,
            hessians,
            provenance: Provenance::Surface,
        };
        if chosen.len() < nodes {
            curvature.provenance = Provenance::Carried;
            follow_the_gradient(&mut curvature)?;
        }
        Ok(Some(curvature))
    }
}

/// The length of the path at each node, as `[-1, 1]`.
fn places_along(q: &[f64], d: usize) -> Result<Vec<f64>, SiError> {
    let lengths = lengths_along(q.chunks_exact(d).map(<[f64]>::to_vec));
    let total = lengths.last().copied().unwrap_or(0.0);
    if !(total.is_finite() && total > 0.0) {
        return Err(SiError::runtime(
            "the orbit has no finite positive length to interpolate along",
        ));
    }
    Ok(lengths.iter().map(|at| 2.0 * at / total - 1.0).collect())
}

/// The nodes next to `points` Chebyshev–Lobatto points, each once. All nodes
/// when there are not more of them than points.
fn nearest_nodes(places: &[f64], points: usize) -> Vec<usize> {
    if points >= places.len() {
        return (0..places.len()).collect();
    }
    let mut nodes: Vec<usize> = chebyshev_lobatto(points)
        .into_iter()
        .filter_map(|point| {
            (0..places.len()).min_by(|&a, &b| {
                (places[a] - point)
                    .abs()
                    .total_cmp(&(places[b] - point).abs())
            })
        })
        .collect();
    nodes.sort_unstable();
    nodes.dedup();
    nodes
}

/// Updates each Hessian so that it turns the direction of the path into the
/// change of the gradient along it, `W q' = f'`. The nodes give both sides
/// without a surface call. Along this direction the period of the orbit
/// responds, so an error there costs the most Newton steps.
///
/// At a turning point `q' = 0` and the second derivatives obey the same
/// relation.
fn follow_the_gradient(curvature: &mut NodalCurvature) -> Result<(), SiError> {
    let d = curvature.d;
    let panels = curvature.nodes() - 1;
    let derivatives = |values: &[f64]| -> Result<(Vec<f64>, Vec<f64>), SiError> {
        let mut coeff = cosine_coefficients(values, panels, d, panels)?;
        let first = phi_derivative(&coeff, panels, d, panels)?;
        for (k, mode) in coeff.chunks_exact_mut(d).enumerate() {
            mode.iter_mut().for_each(|c| *c *= -((k * k) as f64));
        }
        Ok((first, cc_synthesize(&coeff, panels, d, panels)?))
    };
    let (q1, q2) = derivatives(&curvature.q)?;
    let (f1, f2) = derivatives(&curvature.f)?;
    for (node, hessian) in curvature.hessians.iter_mut().enumerate() {
        let at = node * d..(node + 1) * d;
        let (s, y) = if node == 0 || node == panels {
            (&q2[at.clone()], &f2[at.clone()])
        } else {
            (&q1[at.clone()], &f1[at.clone()])
        };
        let force = curvature.f[at]
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        // A relation that cannot be used leaves the interpolated Hessian.
        let _ = bofill(hessian, s, y, force, force);
    }
    Ok(())
}

/// Runs a rate on [`ColdCurvature::Interpolated`], and again on
/// [`ColdCurvature::Surface`] when it is refused.
///
/// A refusal is then always the one of the surface route. Strict certification
/// does not accept this curvature, and that refusal stands. `run` leaves
/// [`ColdCurvature::Surface`] in the options when it took that route already.
/// The second value is what the abandoned run cost.
pub(crate) fn or_on_the_surface<P: Pes, R>(
    pes: &mut P,
    options: &mut ColdOptions<'_>,
    mut run: impl FnMut(&mut CountedPes<'_, P>, &mut ColdOptions<'_>) -> Result<R, SiError>,
) -> Result<(R, Option<CarriedFallback>), SiError> {
    let mut counted = CountedPes::new(pes);
    match run(&mut counted, options) {
        Ok(rate) => Ok((rate, None)),
        Err(error) if options.curvature == ColdCurvature::Surface || options.certify.strict => {
            Err(error)
        }
        Err(error) => {
            let spent = std::mem::take(&mut counted.counter);
            options.curvature = ColdCurvature::Surface;
            let rate = run(&mut counted, options)?;
            Ok((
                rate,
                Some(CarriedFallback {
                    reason: error.to_string(),
                    forces: spent.gradient,
                    hvps: spent.hessian,
                }),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cold::{cold_ln_kappa_jacobi, cold_ln_kappa_with_options, CertifyOptions, ColdRate};
    use crate::{cold_ln_kappa_interpolated, coupled_masses, CoupledWell, KB_DEFAULT};

    fn proton<R>(kelvin: f64, run: impl FnOnce(&ColdSystem<'_>, f64) -> R) -> R {
        let masses = coupled_masses();
        let x_ts = [0.0, 0.0];
        let e_ts = CoupledWell::new(1.0).evaluate(&x_ts, 1, 2, 0).energy[0];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts,
            molecule: false,
            periodic: false,
        };
        run(&system, 1.0 / (KB_DEFAULT * kelvin))
    }

    fn on(curvature: ColdCurvature) -> ColdOptions<'static> {
        ColdOptions {
            curvature,
            ..ColdOptions::default()
        }
    }

    fn orbit_cost(rate: &ColdRate) -> u64 {
        rate.forces + 2 * rate.orbit_hvps
    }

    #[test]
    fn the_proton_orbit_agrees_with_the_direct_search_for_fewer_calls() {
        for kelvin in [250.0, 150.0, 100.0, 85.0, 60.0, 45.0] {
            proton(kelvin, |system, beta| {
                let mut well = CoupledWell::new(1.0);
                let direct =
                    cold_ln_kappa_with_options(&mut well, system, beta, ColdOptions::default())
                        .expect("direct search");
                let found = cold_ln_kappa_with_options(
                    &mut well,
                    system,
                    beta,
                    on(ColdCurvature::Interpolated),
                )
                .expect("interpolated search");
                let miss = (found.log_kappa - direct.log_kappa).abs();
                assert!(miss <= direct.bar, "{kelvin} K: {miss:.3e}");
                assert_eq!(found.index_one_count, 1);
                assert!(found.carried_fallback.is_none(), "{kelvin} K");
                assert!(
                    2 * orbit_cost(&found) < orbit_cost(&direct),
                    "{kelvin} K: {} beside {}",
                    orbit_cost(&found),
                    orbit_cost(&direct)
                );
            });
        }
    }

    #[test]
    fn the_search_and_the_determinant_interpolate_together() {
        proton(150.0, |system, beta| {
            let mut well = CoupledWell::new(1.0);
            let direct =
                cold_ln_kappa_with_options(&mut well, system, beta, ColdOptions::default())
                    .expect("direct rate");
            let found = cold_ln_kappa_interpolated(
                &mut well,
                system,
                beta,
                on(ColdCurvature::Interpolated),
            )
            .expect("interpolated rate")
            .rate;
            let miss = (found.log_kappa - direct.log_kappa).abs();
            assert!(miss <= found.bar, "{miss:.3e}");
            assert!(found.orbit_hvps < direct.orbit_hvps && found.det_hvps < direct.det_hvps);
        });
    }

    /// The well with an error of up to 5e-9 hartree/bohr in its gradient, as an
    /// SCF leaves it. The error changes from point to point.
    struct Noisy {
        well: CoupledWell,
        gradients: usize,
    }

    impl Pes for Noisy {
        fn evaluate(
            &mut self,
            xs: &[f64],
            n_geom: usize,
            n_dof: usize,
            deriv: u8,
        ) -> crate::pes::PesDeriv {
            self.gradients += n_geom;
            assert!(self.gradients < 20_000, "the search does not end");
            let mut point = self.well.evaluate(xs, n_geom, n_dof, deriv);
            for (value, x) in point.gradient.iter_mut().flatten().zip(xs) {
                let mixed = x.to_bits().wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32;
                *value += 1.0e-8 * (mixed as f64 / f64::from(u32::MAX) - 0.5);
            }
            point
        }

        fn directional(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            self.well.directional(x, v)
        }
    }

    #[test]
    fn the_search_ends_on_a_gradient_with_noise() {
        for shift in 0..4 {
            proton(250.0, |system, beta| {
                let beta = beta * (1.0 + 1.0e-9 * f64::from(shift));
                let rate = |options| {
                    cold_ln_kappa_with_options(&mut CoupledWell::new(1.0), system, beta, options)
                        .expect("clean surface")
                };
                let clean = rate(ColdOptions::default());
                let mut noisy = Noisy {
                    well: CoupledWell::new(1.0),
                    gradients: 0,
                };
                let found = cold_ln_kappa_with_options(
                    &mut noisy,
                    system,
                    beta,
                    on(ColdCurvature::Interpolated),
                )
                .expect("noisy surface");
                let miss = (found.log_kappa - clean.log_kappa).abs();
                assert!(miss <= clean.bar + found.bar, "{shift}: {miss:.3e}");
            });
        }
    }

    #[test]
    fn strict_certification_and_fixed_energies_refuse_the_model() {
        proton(150.0, |system, beta| {
            let strict = || ColdOptions {
                certify: CertifyOptions {
                    strict: true,
                    jacobi_flow: false,
                },
                ..on(ColdCurvature::Interpolated)
            };
            let mut well = CoupledWell::new(1.0);
            assert!(matches!(
                cold_ln_kappa_with_orbit(&mut well, system, beta, strict()),
                Err(SiError::Value(_))
            ));
            assert!(matches!(
                cold_ln_kappa_with_options(&mut well, system, beta, strict()),
                Err(SiError::Value(_))
            ));
            assert!(matches!(
                cold_ln_kappa_jacobi(&mut well, system, beta, on(ColdCurvature::Interpolated)),
                Err(SiError::Value(_))
            ));
        });
    }

    fn cold_ln_kappa_with_orbit(
        well: &mut CoupledWell,
        system: &ColdSystem<'_>,
        beta: f64,
        options: ColdOptions<'_>,
    ) -> Result<ColdRate, SiError> {
        crate::cold::cold_ln_kappa_with_orbit(well, system, beta, options, |_, _, _| Ok(()))
    }

    /// A half period between two turning points with its gradient.
    fn path(nodes: usize) -> (Vec<f64>, Vec<f64>) {
        let path: Vec<f64> = (0..nodes)
            .flat_map(|t| {
                let phi = std::f64::consts::PI * t as f64 / (nodes - 1) as f64;
                [0.3 * phi.cos(), 0.1 * (2.0 * phi).cos()]
            })
            .collect();
        let gradient = CoupledWell::new(1.0)
            .evaluate(&path, nodes, 2, 1)
            .gradient
            .expect("gradient");
        (path, gradient)
    }

    #[test]
    fn a_path_that_fails_again_is_measured_at_twice_the_points_up_to_every_node() {
        proton(150.0, |system, _| {
            let (path, gradient) = path(25);
            let mut well = CoupledWell::new(1.0);
            let mut hessians = OrbitHessians::default();
            let mut counter = CallCounter::default();
            let mut refresh = |path: &[f64], gradient: &[f64], iterations: usize| {
                let found = hessians
                    .refresh(&mut well, system, path, gradient, iterations, &mut counter)
                    .expect("refresh");
                (found, counter.hessian)
            };
            let (first, products) = refresh(&path, &gradient, 20);
            assert_eq!(first.expect("a model").provenance, Provenance::Carried);
            assert_eq!(products, 18);
            let (second, products) = refresh(&path, &gradient, 20);
            assert_eq!(second.expect("a model").provenance, Provenance::Carried);
            assert!(products > 18 && products <= 34, "{products}");
            let (last, products) = refresh(&path, &gradient, 20);
            let last = last.expect("every node");
            assert_eq!(last.provenance, Provenance::Surface);
            assert_eq!(products, 50);
            let surface = NodalCurvature::surface(
                &mut CoupledWell::new(1.0),
                system.masses,
                false,
                &path,
                &gradient,
                &mut CallCounter::default(),
            )
            .expect("surface");
            assert_eq!(last.hessians, surface.hessians);

            let moved: Vec<f64> = path.iter().map(|x| 0.9 * x).collect();
            let (_, products) = refresh(&moved, &gradient, 20);
            assert_eq!(products, 68);
            let (dear, products) = refresh(&path, &gradient, 0);
            assert!(dear.is_none());
            assert_eq!(products, 68);
        });
    }

    #[test]
    fn a_path_of_no_length_is_refused() {
        proton(150.0, |system, _| {
            let refused = OrbitHessians::default().refresh(
                &mut CoupledWell::new(1.0),
                system,
                &[0.1; 50],
                &[0.0; 50],
                20,
                &mut CallCounter::default(),
            );
            assert!(matches!(refused, Err(SiError::Runtime(_))));
        });
    }

    #[test]
    fn a_refused_run_is_repeated_on_the_surface_once() {
        let mut well = CoupledWell::new(1.0);
        let mut routes = Vec::new();
        let mut options = on(ColdCurvature::Interpolated);
        let (value, abandoned) = or_on_the_surface(&mut well, &mut options, |pes, options| {
            pes.evaluate(&[0.1, 0.0], 1, 2, 1);
            routes.push(options.curvature);
            match options.curvature {
                ColdCurvature::Surface => Ok(7),
                _ => Err(SiError::index(1, 3)),
            }
        })
        .expect("the surface route");
        assert_eq!(value, 7);
        assert_eq!(
            routes,
            [ColdCurvature::Interpolated, ColdCurvature::Surface]
        );
        let abandoned = abandoned.expect("the first run");
        assert_eq!((abandoned.forces, abandoned.hvps), (1, 0));
        assert!(abandoned.reason.contains("Morse index 3"));

        let mut runs = 0;
        let mut options = on(ColdCurvature::Interpolated);
        let refused = or_on_the_surface(&mut well, &mut options, |_, options| {
            runs += 1;
            options.curvature = ColdCurvature::Surface;
            Err::<(), _>(SiError::index(1, 5))
        });
        assert!(refused.is_err());
        assert_eq!(runs, 1);
    }
}
