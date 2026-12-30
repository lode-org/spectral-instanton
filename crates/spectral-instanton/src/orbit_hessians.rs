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
//! Every residual, every test of a step and the final residual limit read the
//! forces of the surface. The residual does not show how far the jumps of a
//! cold orbit are shifted against each other, so the surface is also asked for
//! the stiffness of that shift before an orbit is accepted.
//! A step that does not contract asks for new Hessians. When it fails from the
//! same path again, the points are doubled, until the Hessian is measured at
//! every node, which is the Jacobian of [`ColdCurvature::Surface`].

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::carried::{bofill, NodalCurvature, Provenance};
use crate::chirp::{cosine_coefficients, phi_derivative, ChirpMap};
use crate::cold::leave::{may_have_missed, near_orbit, NearOrbit};
use crate::cold::{CarriedFallback, ColdCurvature, ColdOptions, ColdSystem, CountedPes};
use crate::counter::CallCounter;
use crate::dct::cc_synthesize;
use crate::error::{SectorRefusal, SiError};
use crate::hill::LN_KAPPA_CERTIFICATION_BAR;
use crate::interpolated::{chebyshev_lobatto, lengths_along, HessianTable};
use crate::pes::Pes;
use crate::sector_det::PRODUCT_NOISE_LIMIT;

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
pub(crate) fn follow_the_gradient(curvature: &mut NodalCurvature) -> Result<(), SiError> {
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

/// An infinite target is an invalid option, and its refusal has to stand.
fn has_loose_target(options: &ColdOptions<'_>) -> bool {
    options.ln_kappa_target.is_finite() && options.ln_kappa_target > LN_KAPPA_CERTIFICATION_BAR
}

/// The orbit of the last of several runs, which is the only one to hand out: an
/// abandoned run may find one where the run that counts finds none.
#[derive(Default)]
pub(crate) struct LastOrbit(Option<(Vec<f64>, usize, ChirpMap)>);

impl LastOrbit {
    pub(crate) fn forget(&mut self) {
        self.0 = None;
    }

    pub(crate) fn keep(
        &mut self,
        coeff: &[f64],
        k_count: usize,
        map: ChirpMap,
    ) -> Result<(), SiError> {
        self.0 = Some((coeff.to_vec(), k_count, map));
        Ok(())
    }

    pub(crate) fn hand_to(
        self,
        mut observe: impl FnMut(&[f64], usize, ChirpMap) -> Result<(), SiError>,
    ) -> Result<(), SiError> {
        self.0.map_or(Ok(()), |(coeff, k_count, map)| {
            observe(&coeff, k_count, map)
        })
    }
}

/// Runs a rate, and again when it is refused: with the default target in place
/// of a larger one, and then on [`ColdCurvature::Surface`] in place of
/// [`ColdCurvature::Interpolated`].
///
/// A refusal is then the one of the surface route with the default target, or of
/// [`ColdCurvature::Carried`] with that target, whose refusals at the final
/// orbit stand, or that the forces are too noisy for every route. Strict
/// certification does not accept the interpolated curvature, and that refusal
/// stands. `run` leaves [`ColdCurvature::Surface`] in the options
/// when it took that route already.
///
/// A refusal that is left may come from an orbit with further negative modes, or
/// from a search that lost its branch. With [`Missed::Searched`] the rate then
/// runs a last time from a path that [`near_orbit`] finds, which is the third
/// argument of `run`. When that path leads to no orbit of index one either, the
/// refusal before it stands.
///
/// A rate for which `wide` gives its levels and its bar counts as refused for
/// the noise of the products until every other run is, and the one with the
/// smallest bar then stands.
///
/// The second value is the first refusal and what all abandoned runs cost.
pub(crate) fn or_on_the_surface<P: Pes, R>(
    pes: &mut P,
    (system, beta): (&ColdSystem<'_>, f64),
    options: &mut ColdOptions<'_>,
    missed: Missed,
    mut run: impl FnMut(
        &mut CountedPes<'_>,
        &mut ColdOptions<'_>,
        Option<&NearOrbit>,
    ) -> Result<R, SiError>,
    wide: impl Fn(&R) -> Option<(usize, f64)>,
) -> Result<(R, Option<CarriedFallback>), SiError> {
    let mut counted = CountedPes::new(pes);
    let mut abandoned: Option<CarriedFallback> = None;
    let mut start: Option<(NearOrbit, SiError)> = None;
    let mut last_resort: Option<LastResort<R>> = None;
    let refused = loop {
        let near = start.as_ref().map(|(near, _)| near);
        let before = (counted.counter.gradient, counted.counter.hessian);
        let error = match run(&mut counted, options, near) {
            Ok(rate) => match wide(&rate) {
                None => return Ok((rate, abandoned)),
                Some((level, bar)) => {
                    if last_resort.as_ref().is_none_or(|other| bar < other.bar) {
                        last_resort = Some(LastResort {
                            rate,
                            bar,
                            target: options.ln_kappa_target,
                            curvature: options.curvature,
                            forces: counted.counter.gradient - before.0,
                            hvps: counted.counter.hessian - before.1,
                        });
                    }
                    SiError::sector(SectorRefusal::ProductNoise {
                        level,
                        bar,
                        limit: PRODUCT_NOISE_LIMIT,
                    })
                }
            },
            Err(error) => error,
        };
        if matches!(error, SiError::ForceNoise { .. }) {
            break error;
        }
        if let Some((_, before)) = start {
            break if may_have_missed(&error) {
                before
            } else {
                error
            };
        }
        let reason =
            (abandoned.as_ref()).map_or_else(|| error.to_string(), |first| first.reason.clone());
        if !options.certify.strict && has_loose_target(options) {
            options.ln_kappa_target = LN_KAPPA_CERTIFICATION_BAR;
        } else if !options.certify.strict && options.curvature == ColdCurvature::Interpolated {
            options.curvature = ColdCurvature::Surface;
        } else if missed == Missed::Searched && may_have_missed(&error) {
            let Ok(near) = near_orbit(&mut counted, system, beta, options) else {
                break error;
            };
            start = Some((near, error));
        } else {
            break error;
        }
        let spent = &counted.counter;
        abandoned = Some(CarriedFallback {
            reason,
            forces: spent.gradient,
            hvps: spent.hessian,
        });
    };
    let Some(found) = last_resort.filter(|_| refused.is_product_noise()) else {
        return Err(refused);
    };
    options.ln_kappa_target = found.target;
    options.curvature = found.curvature;
    if let Some(abandoned) = &mut abandoned {
        abandoned.forces = counted.counter.gradient - found.forces;
        abandoned.hvps = counted.counter.hessian - found.hvps;
    }
    Ok((found.rate, abandoned))
}

/// A rate that stands where no other search gives one, and what it took.
struct LastResort<R> {
    rate: R,
    bar: f64,
    target: f64,
    curvature: ColdCurvature,
    forces: u64,
    hvps: u64,
}

/// What follows a refusal that leaves open whether an orbit of index one exists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Missed {
    /// The refusal, with the orbit it is about. An integral over the mode that
    /// makes this orbit unstable starts from it.
    Refused,
    /// A search for that orbit.
    Searched,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cold::found_or_on_the_surface;
    use crate::cold::{cold_ln_kappa_jacobi, cold_ln_kappa_with_options, CertifyOptions, ColdRate};
    use crate::interpolated::interpolated_with_orbit;
    use crate::pes::{DirectionalProduct, PesDeriv, Phase};
    use crate::spectral::KB_PRE_CODATA;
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

    /// `(kelvin, ln κ)` of the certified search under each Boltzmann constant.
    /// The eigenvalue of the shift is below `1e-10` at the coldest.
    #[test]
    fn the_jumps_of_a_cold_proton_orbit_are_not_shifted() {
        let under_2018 = [
            (12.0, 25061.498324933),
            (25.0, 11523.579946210),
            (30.0, 9440.753869339),
            (34.0, 8215.544144263),
        ];
        let before_2018 = [(4.0, 77128.601124237), (17.5, 16879.285774882)];
        for (boltzmann, rates) in [
            (KB_DEFAULT, &under_2018[..]),
            (KB_PRE_CODATA, &before_2018[..]),
        ] {
            for &(kelvin, certified) in rates {
                proton(kelvin * boltzmann / KB_DEFAULT, |system, beta| {
                    let found = cold_ln_kappa_interpolated(
                        &mut CoupledWell::new(1.0),
                        system,
                        beta,
                        on(ColdCurvature::Interpolated),
                    )
                    .expect("interpolated rate")
                    .rate;
                    let miss = (found.log_kappa - certified).abs();
                    assert!(miss <= found.bar, "{kelvin} K, k = {boltzmann}: {miss:.3e}");
                    assert!(found.carried_fallback.is_none(), "{kelvin} K");
                    assert!(orbit_cost(&found) < 80_000, "{}", orbit_cost(&found));
                });
            }
        }
    }

    /// Hydrogen in a quartic well, dragging a heavier coordinate along:
    /// `V = b (u² − 1)² + t u³ + ½ k (y − x/2)²` with `u = x/a`. The cubic
    /// term keeps the saddle in place.
    struct Dragged {
        tilt: f64,
        /// How many whole Hessians it made in each phase, those of the
        /// determinant last, or `None` when it makes none.
        whole: Option<[u64; 2]>,
        phase: Phase,
    }

    impl Dragged {
        const HALF_WIDTH: f64 = 0.7;
        const BARRIER: f64 = 0.01;
        const SPRING: f64 = 0.02;
        const MASSES: [f64; 2] = [1836.0, 9180.0];
    }

    impl Pes for Dragged {
        fn evaluate(&mut self, xs: &[f64], _n: usize, _d: usize, _deriv: u8) -> PesDeriv {
            let (mut energy, mut gradient) = (Vec::new(), Vec::new());
            for at in xs.chunks_exact(2) {
                let (u, drag) = (at[0] / Self::HALF_WIDTH, at[1] - 0.5 * at[0]);
                let w = u * u - 1.0;
                energy.push(
                    Self::BARRIER * w * w
                        + self.tilt * u.powi(3)
                        + 0.5 * Self::SPRING * drag * drag,
                );
                gradient.push(
                    (4.0 * Self::BARRIER * u * w + 3.0 * self.tilt * u * u) / Self::HALF_WIDTH
                        - 0.5 * Self::SPRING * drag,
                );
                gradient.push(Self::SPRING * drag);
            }
            PesDeriv {
                energy,
                gradient: Some(gradient),
                hessian: None,
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            Ok(DirectionalProduct {
                value: self.product(x, v)?,
                cubic: Vec::new(),
                quartic: Vec::new(),
                ops: 40,
                scale: 1.0,
            })
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let u = x[0] / Self::HALF_WIDTH;
            let along = (4.0 * Self::BARRIER * (3.0 * u * u - 1.0) + 6.0 * self.tilt * u)
                / Self::HALF_WIDTH.powi(2);
            let drag = Self::SPRING * (v[1] - 0.5 * v[0]);
            Ok(vec![along * v[0] - 0.5 * drag, drag])
        }

        fn whole_hessian(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
            let Some(made) = &mut self.whole else {
                return Ok(None);
            };
            made[usize::from(self.phase == Phase::Hill)] += 1;
            let columns = [self.product(x, &[1.0, 0.0])?, self.product(x, &[0.0, 1.0])?];
            Ok(Some(columns.concat()))
        }

        fn set_phase(&mut self, phase: Phase) {
            self.phase = phase;
        }
    }

    fn dragged(surface: &mut Dragged, kelvin: f64, curvature: ColdCurvature) -> ColdRate {
        let system = ColdSystem {
            masses: &Dragged::MASSES,
            x_ts: &[0.0, 0.0],
            e_ts: Dragged::BARRIER,
            molecule: false,
            periodic: false,
        };
        let beta = 1.0 / (KB_DEFAULT * kelvin);
        cold_ln_kappa_with_options(surface, &system, beta, on(curvature)).expect("cold rate")
    }

    #[test]
    fn the_jumps_are_not_shifted_without_a_reflection_either() {
        // Tilt, kelvin, certified `ln κ`, and whether the search stays on the
        // interpolated Hessians. At 10 K a tilt of 1e-13 leaves the shift
        // without a stiffness that they resolve. No certified rate exists
        // there, and the reference is the symmetric one.
        for (tilt, kelvin, certified, stays) in [
            (0.0, 10.0, 175.503169094, true),
            (1e-13, 10.0, 175.503169094, false),
            (1e-13, 30.0, 56.333755814, true),
            (1e-9, 30.0, 56.333755772, true),
            (1e-4, 20.0, 81.581663780, true),
        ] {
            let mut surface = Dragged {
                tilt,
                whole: None,
                phase: Phase::Saddle,
            };
            let found = dragged(&mut surface, kelvin, ColdCurvature::Interpolated);
            let miss = (found.log_kappa - certified).abs();
            assert!(miss <= found.bar, "{tilt:e}, {kelvin} K: {miss:.3e}");
            assert_eq!(
                found.carried_fallback.is_none(),
                stays,
                "{tilt:e}, {kelvin} K"
            );
            // The corrections that settle the shift are in the record as well.
            let record = found.newton_history();
            assert_eq!(record.len(), found.newton_steps, "{tilt:e}, {kelvin} K");
            let last = record.last().expect("a Newton step").residual_norm;
            // The orbit is evaluated once more, which moves the rounding.
            let apart = (last - found.residual_norm).abs();
            assert!(apart <= 1e-3 * last, "{tilt:e}, {kelvin} K: {apart:e}");
        }
    }

    #[test]
    fn the_check_of_the_shift_asks_for_products_and_not_for_whole_hessians() {
        for (tilt, kelvin, certified) in [(1e-9, 30.0, 56.333755772), (1e-4, 40.0, 40.189366154)] {
            let run = |curvature| {
                let mut surface = Dragged {
                    tilt,
                    whole: Some([0; 2]),
                    phase: Phase::Saddle,
                };
                let rate = dragged(&mut surface, kelvin, curvature);
                // The determinant makes the same ones after either search.
                (rate, surface.whole.expect("whole Hessians")[0])
            };
            let (_, all) = run(ColdCurvature::Surface);
            let (found, few) = run(ColdCurvature::Interpolated);
            let miss = (found.log_kappa - certified).abs();
            assert!(miss <= found.bar, "{tilt:e}: {miss:.3e}");
            assert!(found.carried_fallback.is_none() && found.orbit_hvps > 0);
            assert!(6 * few < all, "{tilt:e}: {few} beside {all}");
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

    /// A barrier without a reflection, `sech² u (1 + 0.3 tanh³ u)`. It keeps the
    /// number of points of each evaluation.
    #[derive(Default)]
    struct Skewed {
        /// Largest error of a force, in units of the height over the width.
        noise: f64,
        /// Jump of the second derivative at `u = 0.6`, in units of the height.
        corner: f64,
        batches: Vec<usize>,
    }

    impl Skewed {
        const HEIGHT: f64 = 0.01;

        /// The first two derivatives in units of the height.
        fn derivatives(&self, u: f64) -> (f64, f64) {
            let t = u.tanh();
            let slope = -2.0 * t
                + 2.0 * t.powi(3)
                + 0.3 * (3.0 * t.powi(2) - 8.0 * t.powi(4) + 5.0 * t.powi(6));
            let second =
                -2.0 + 6.0 * t.powi(2) + 0.3 * (6.0 * t - 32.0 * t.powi(3) + 30.0 * t.powi(5));
            let past = (u - 0.6).max(0.0);
            let bend = if past > 0.0 { self.corner } else { 0.0 } * (-past).exp();
            (
                slope + bend * (past - 0.5 * past.powi(2)),
                second * (1.0 - t * t) + bend * (1.0 - 2.0 * past + 0.5 * past.powi(2)),
            )
        }

        /// The points of the evaluations around the trial of the correction.
        fn around_the_trial(&self) -> [usize; 3] {
            let tried = self.batches.windows(3).filter(|batch| batch[1] == 5);
            tried.last().expect("a trial").try_into().expect("three")
        }

        /// The rate at `share` of the crossover, for a barrier of `opacity`.
        fn rate(&mut self, opacity: f64, share: f64, curvature: ColdCurvature) -> ColdRate {
            let beta = opacity / Self::HEIGHT;
            let frequency = 2.0 * std::f64::consts::PI / beta;
            let system = ColdSystem {
                masses: &[2.0 * Self::HEIGHT / frequency.powi(2)],
                x_ts: &[0.0],
                e_ts: Self::HEIGHT,
                molecule: false,
                periodic: false,
            };
            cold_ln_kappa_with_options(self, &system, beta / share, on(curvature)).expect("a rate")
        }
    }

    impl Pes for Skewed {
        fn evaluate(&mut self, xs: &[f64], n: usize, _: usize, deriv: u8) -> PesDeriv {
            self.batches.push(n);
            let (mut energy, mut gradient) = (Vec::new(), Vec::new());
            for x in xs {
                let (t, past) = (x.tanh(), (x - 0.6).max(0.0));
                let bend = 0.5 * self.corner * past.powi(2) * (-past).exp();
                energy.push(Self::HEIGHT * ((1.0 - t * t) * (1.0 + 0.3 * t.powi(3)) + bend));
                let mixed = x.to_bits().wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32;
                let error = self.noise * (2.0 * mixed as f64 / f64::from(u32::MAX) - 1.0);
                gradient.push(Self::HEIGHT * (self.derivatives(*x).0 + error));
            }
            PesDeriv {
                energy,
                gradient: (deriv > 0).then_some(gradient),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            Ok(vec![Self::HEIGHT * self.derivatives(x[0]).1 * v[0]])
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// The last stage moves this orbit by a small step. The answer of the surface
    /// before that step serves again after it.
    #[test]
    fn the_surface_answers_for_the_shift_once_at_each_number_of_cosines() {
        let rate = Skewed::default().rate(2.7374, 0.58, ColdCurvature::Interpolated);
        let direct = Skewed::default().rate(2.7374, 0.58, ColdCurvature::Surface);
        let miss = (rate.log_kappa - direct.log_kappa).abs();
        assert!(miss <= rate.bar, "{miss:.3e}");
        assert!(rate.carried_fallback.is_none());
        // With 12 cosines on 25 nodes and with 24 cosines on 49.
        assert_eq!((rate.k_count, rate.orbit_hvps), (24, 25 + 49));
    }

    #[test]
    fn noise_and_not_a_corner_ends_the_correction_with_the_missing_cosines() {
        let clean = Skewed::default().rate(2.5, 0.8, ColdCurvature::Surface);
        for (noise, corner, taken) in [(0.0, 0.0, true), (0.0, 1e-3, true), (1e-5, 0.0, false)] {
            let mut surface = Skewed {
                noise,
                corner,
                batches: Vec::new(),
            };
            let rate = surface.rate(2.5, 0.8, ColdCurvature::Interpolated);
            let [whole, _, next] = surface.around_the_trial();
            assert_eq!(next == whole, taken, "{noise:e} {corner:e}: {next}");
            let mut reference = clean.log_kappa;
            if corner > 0.0 {
                reference = surface.rate(2.5, 0.8, ColdCurvature::Surface).log_kappa;
            }
            let miss = (rate.log_kappa - reference).abs();
            assert!(miss <= rate.bar, "{noise:e} {corner:e}: {miss:.3e}");
        }
    }

    /// A jump of the curvature of a ten-thousandth of the barrier height leaves
    /// no trace in the time steps of the table. The rates are the
    /// one-dimensional formula, integrated without the solver.
    #[test]
    fn a_small_jump_of_the_curvature_has_the_exact_rate() {
        for (corner, exact) in [
            (1e-4, 1.75426558),
            (3e-4, 1.75422292),
            (1e-3, 1.75407363),
            (3e-3, 1.75364699),
            (1e-2, 1.75215281),
        ] {
            let mut surface = Skewed {
                corner,
                ..Skewed::default()
            };
            let rate = surface.rate(2.5, 0.8, ColdCurvature::Surface);
            let miss = (rate.log_kappa - exact).abs();
            println!("{corner:e}: {miss:.2e} of {:.2e}", rate.bar);
            assert!(miss <= rate.bar, "{corner:e}: {miss:.3e} {:.3e}", rate.bar);
            assert!(rate.bar < 1.5e-4, "{corner:e}: {:.3e}", rate.bar);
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

    /// Answers no product in the first determinant. After that it answers
    /// nothing, or everything where `recovers`.
    struct Failing {
        well: CoupledWell,
        recovers: bool,
        determinant: bool,
        failed: bool,
    }

    impl Pes for Failing {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
            self.well.evaluate(xs, n, d, deriv)
        }

        fn try_evaluate(
            &mut self,
            xs: &[f64],
            n: usize,
            d: usize,
            deriv: u8,
        ) -> Result<PesDeriv, SiError> {
            if self.failed && !self.recovers {
                return Err(SiError::runtime("no answer"));
            }
            self.well.try_evaluate(xs, n, d, deriv)
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            if self.failed && self.recovers {
                return self.well.product(x, v);
            }
            if self.failed || self.determinant {
                self.failed = true;
                return Err(SiError::runtime("no answer"));
            }
            self.well.product(x, v)
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }

        fn set_phase(&mut self, phase: Phase) {
            self.determinant = phase == Phase::Hill;
        }
    }

    #[test]
    fn only_the_run_that_counts_hands_out_its_orbit() {
        for interpolated in [false, true] {
            for recovers in [false, true] {
                let mut orbits = 0;
                let mut pes = Failing {
                    well: CoupledWell::new(1.0),
                    recovers,
                    determinant: false,
                    failed: false,
                };
                let options = ColdOptions {
                    ln_kappa_target: 1e-2,
                    ..ColdOptions::default()
                };
                let answered = proton(150.0, |system, beta| {
                    let observe = |_: &[f64], _, _| {
                        orbits += 1;
                        Ok(())
                    };
                    let missed = Missed::Searched;
                    if interpolated {
                        interpolated_with_orbit(
                            &mut pes, system, beta, options, missed, None, observe,
                        )
                        .is_ok()
                    } else {
                        found_or_on_the_surface(
                            &mut pes,
                            system,
                            beta,
                            options,
                            Default::default(),
                            missed,
                            observe,
                        )
                        .is_ok()
                    }
                });
                assert!(pes.failed);
                assert_eq!((answered, orbits), (recovers, usize::from(recovers)));
            }
        }
    }

    /// [`or_on_the_surface`] without the search for another orbit.
    fn retried<R>(
        well: &mut CoupledWell,
        options: &mut ColdOptions<'_>,
        mut run: impl FnMut(&mut CountedPes<'_>, &mut ColdOptions<'_>) -> Result<R, SiError>,
    ) -> Result<(R, Option<CarriedFallback>), SiError> {
        proton(150.0, |system, beta| {
            or_on_the_surface(
                well,
                (system, beta),
                options,
                Missed::Refused,
                |pes, options, _| run(pes, options),
                |_| None,
            )
        })
    }

    /// Two runs with these bars, the wide ones above 0.01. `None` is refused for
    /// noise.
    fn with_bars(
        bars: [Option<f64>; 2],
    ) -> (
        Result<(f64, Option<CarriedFallback>), SiError>,
        ColdCurvature,
    ) {
        let mut well = CoupledWell::new(1.0);
        let mut options = on(ColdCurvature::Interpolated);
        let found = proton(150.0, |system, beta| {
            or_on_the_surface(
                &mut well,
                (system, beta),
                &mut options,
                Missed::Searched,
                |pes, options, _| {
                    let second = options.curvature == ColdCurvature::Surface;
                    for _ in 0..=usize::from(second) {
                        pes.evaluate(&[0.1, 0.0], 1, 2, 1);
                    }
                    bars[usize::from(second)].ok_or_else(|| {
                        SiError::sector(SectorRefusal::ProductNoise {
                            level: 4,
                            bar: 0.5,
                            limit: PRODUCT_NOISE_LIMIT,
                        })
                    })
                },
                |bar| (*bar > PRODUCT_NOISE_LIMIT).then_some((3, *bar)),
            )
        });
        (found, options.curvature)
    }

    #[test]
    fn a_wide_bar_stands_only_where_no_other_run_has_a_rate() -> Result<(), SiError> {
        let (surface, points) = (ColdCurvature::Surface, ColdCurvature::Interpolated);
        for (bars, bar, curvature, others) in [
            ([Some(3.0e-3), None], 3.0e-3, points, None),
            ([Some(3.0e-2), Some(5.0e-3)], 5.0e-3, surface, Some(1)),
            ([Some(3.0e-2), Some(2.0e-2)], 2.0e-2, surface, Some(1)),
            ([Some(3.0e-2), Some(4.0e-2)], 3.0e-2, points, Some(2)),
            ([Some(3.0e-2), None], 3.0e-2, points, Some(2)),
            ([None, Some(3.0e-2)], 3.0e-2, surface, Some(1)),
        ] {
            let (found, used) = with_bars(bars);
            let (rate, abandoned) = found?;
            assert_eq!((rate, used), (bar, curvature), "{bars:?}");
            assert_eq!(abandoned.map(|run| run.forces), others, "{bars:?}");
        }
        assert!(with_bars([None, None]).0.is_err());
        Ok(())
    }

    #[test]
    fn a_refused_run_is_repeated_on_the_surface_once() {
        let mut well = CoupledWell::new(1.0);
        let mut routes = Vec::new();
        let mut options = on(ColdCurvature::Interpolated);
        let (value, abandoned) = retried(&mut well, &mut options, |pes, options| {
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
        let refused = retried(&mut well, &mut options, |_, options| {
            runs += 1;
            options.curvature = ColdCurvature::Surface;
            Err::<(), _>(SiError::index(1, 5))
        });
        assert!(refused.is_err());
        assert_eq!(runs, 1);
    }

    #[test]
    fn a_refused_loose_run_is_repeated_with_the_default_target_first() {
        let mut well = CoupledWell::new(1.0);
        let mut runs = Vec::new();
        let mut options = ColdOptions {
            ln_kappa_target: 1e-2,
            ..on(ColdCurvature::Interpolated)
        };
        let (_, abandoned) = retried(&mut well, &mut options, |pes, options| {
            pes.evaluate(&[0.1, 0.0], 1, 2, 1);
            runs.push((options.curvature, options.ln_kappa_target));
            match runs.len() {
                3 => Ok(()),
                n => Err(SiError::index(1, n + 1)),
            }
        })
        .expect("the third run");
        assert_eq!(
            runs,
            [
                (ColdCurvature::Interpolated, 1e-2),
                (ColdCurvature::Interpolated, 1e-4),
                (ColdCurvature::Surface, 1e-4)
            ]
        );
        let abandoned = abandoned.expect("two abandoned runs");
        assert_eq!(abandoned.forces, 2);
        assert!(abandoned.reason.contains("Morse index 2"));
    }

    #[test]
    fn a_refused_loose_run_on_carried_hessians_does_not_move_to_the_surface() {
        let mut well = CoupledWell::new(1.0);
        let mut runs = Vec::new();
        let mut options = ColdOptions {
            ln_kappa_target: 1e-2,
            ..on(ColdCurvature::Carried)
        };
        let refused = retried(&mut well, &mut options, |_, options| {
            runs.push((options.curvature, options.ln_kappa_target));
            Err::<(), _>(SiError::index(1, 3))
        });
        assert!(refused.is_err());
        assert_eq!(
            runs,
            [
                (ColdCurvature::Carried, 1e-2),
                (ColdCurvature::Carried, 1e-4)
            ]
        );
    }

    #[test]
    fn an_infinite_target_is_refused_on_every_curvature() {
        for curvature in [
            ColdCurvature::Surface,
            ColdCurvature::Carried,
            ColdCurvature::Interpolated,
        ] {
            proton(150.0, |system, beta| {
                let options = ColdOptions {
                    ln_kappa_target: f64::INFINITY,
                    ..on(curvature)
                };
                let mut well = CoupledWell::new(1.0);
                assert!(matches!(
                    cold_ln_kappa_with_options(&mut well, system, beta, options),
                    Err(SiError::Value(_))
                ));
            });
        }
    }

    /// Next to the crossover a loose search often ends on the saddle.
    #[test]
    fn a_loose_target_answers_wherever_the_default_does() {
        let mut barrier = crate::quantum_rate::Eckart::from_opacity(3.0, 100.0).expect("barrier");
        let masses = [barrier.mass];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &[0.0],
            e_ts: barrier.barrier,
            molecule: false,
            periodic: false,
        };
        let mut repeated = 0;
        for tenth in (900..1000).step_by(2) {
            let beta = 1.0 / (KB_DEFAULT * 0.1 * f64::from(tenth));
            let mut rate = |target: f64| {
                let options = ColdOptions {
                    ln_kappa_target: target,
                    ..ColdOptions::default()
                };
                cold_ln_kappa_with_options(&mut barrier, &system, beta, options)
            };
            let Ok(default) = rate(1e-4) else { continue };
            for target in [1e-3, 1e-2, 1e-1] {
                let loose = rate(target).expect("a loose rate");
                let miss = (loose.log_kappa - default.log_kappa).abs();
                assert!(loose.bar <= target);
                assert!(
                    miss <= loose.bar + default.bar,
                    "{tenth}: {miss:.3e} at {target}"
                );
                repeated += usize::from(loose.carried_fallback.is_some());
            }
        }
        assert!(repeated > 0);
    }
}
