//! The orbits that rows share, searched for before the rows. Just below the
//! crossover they give the recommended rate, and the plain rate of the row is
//! wrong there and takes the most calls.

use std::time::Instant;

use super::{counted, CrossoverSummary, Neighbours, UniformCalls};
use crate::cold::leave::may_have_another_shape;
use crate::force_jump::saddle_hessian;
use crate::step_error::Orbit;
use crate::uniform_rate::{crossover_beta_of, known_saddle, SolvedOrbit};
use crate::workflow::saddle::Left;
use crate::workflow::{
    effective_temperature, integrates_bend, ProductError, Refusal, SurfaceSnapshot,
    WorkflowCommand, WorkflowConfig,
};
use crate::{ColdOptions, ColdSystem, CrossoverFamily, Pes, SiError, KB_DEFAULT};

/// Largest `1 - T/T_c` of a row that goes without an orbit of its own.
const NEAR: f64 = 1e-2;
/// The kind of the refusal of such a plain rate.
pub(super) const NOT_SEARCHED: &str = "not-searched";

/// What was searched for before the rows.
#[derive(Default)]
pub(in crate::workflow) struct Shared {
    pub(super) family: Option<Result<CrossoverFamily, String>>,
    /// The family closer to the crossover, where the usual one did not do.
    pub(super) closer: Option<Option<CrossoverFamily>>,
    calls: Vec<UniformCalls>,
    seconds: f64,
    /// For each row that goes without an orbit of its own the error of the
    /// products, from the nearest of these orbits.
    left_out: Vec<Option<ProductError>>,
}

impl Shared {
    /// The error of the products of row `at` if it goes without its own orbit.
    pub(in crate::workflow) fn left_out(&mut self, at: usize) -> Option<ProductError> {
        self.left_out.get_mut(at)?.take()
    }

    /// Forgets the orbits where the options or the step of the products changed behind
    /// them, so that they are solved again with the new ones. Their calls still count.
    pub(in crate::workflow) fn forget(&mut self) {
        (self.family, self.closer) = (None, None);
        self.left_out.clear();
    }

    pub(super) fn add_to(&self, summary: &mut CrossoverSummary) {
        for calls in &self.calls {
            summary.count(*calls);
        }
    }

    pub(super) fn seconds(&self) -> f64 {
        self.seconds
    }

    /// Whether the orbits give the uniform rate at `beta`.
    fn gives(&self, beta: f64) -> bool {
        let usual = self.family.as_ref().and_then(|family| family.as_ref().ok());
        let closer = self.closer.as_ref().and_then(Option::as_ref);
        usual.is_some_and(|family| family.uniform(beta).is_ok())
            || read_closer(usual, closer, |family, bounded| {
                rate_of(family, beta, bounded).ok()
            })
            .is_some()
    }
}

/// The first answer of the families where the usual one has no uniform rate.
pub(super) fn read_closer<T>(
    usual: Option<&CrossoverFamily>,
    closer: Option<&CrossoverFamily>,
    read: impl Fn(&CrossoverFamily, bool) -> Option<T>,
) -> Option<T> {
    [(closer, false), (closer, true), (usual, true)]
        .into_iter()
        .find_map(|(family, bounded)| read(family?, bounded))
}

pub(super) fn rate_of(
    family: &CrossoverFamily,
    beta: f64,
    bounded: bool,
) -> Result<crate::CrossoverRate, SiError> {
    if bounded {
        family.bounded(beta)
    } else {
        family.uniform(beta)
    }
}

/// Why the row has no plain rate.
pub(in crate::workflow) fn not_searched() -> Refusal {
    Refusal {
        kind: NOT_SEARCHED.to_string(),
        reason: format!(
            "the orbit at this temperature was not searched for: within {:.0} % below the \
             crossover temperature the plain rate breaks down, and orbits farther below give the \
             uniform one",
            100.0 * NEAR
        ),
    }
}

/// Whether nothing but the plain rate itself needs the orbit of a row. The bar of
/// a rate beside a soft bend has what the integral around that orbit gives.
fn needs_no_orbit(config: &WorkflowConfig, command: WorkflowCommand) -> bool {
    super::is_asked(config)
        && command != WorkflowCommand::Orbit
        && config.route == crate::workflow::RateRoute::Chirped
        && config.orbit_file(command).is_none()
        && config.internal_rotation.is_none()
        && config.rate_constant.is_none()
        && !integrates_bend(config)
        // A surface that learns from its calls would learn from others.
        && config.pes.kind() != "gpridge"
}

/// Searches for the orbits that the rows just below the crossover share, if there
/// is such a row. `products` measures the error of the products along one of them,
/// at its `β`; the flag says whether whole Hessians made its rate.
#[allow(clippy::too_many_arguments)]
pub(in crate::workflow) fn search<P: Pes>(
    config: &WorkflowConfig,
    command: WorkflowCommand,
    pes: &mut P,
    system: &ColdSystem<'_>,
    left: &Left,
    temperatures: &[f64],
    options: impl Fn() -> ColdOptions<'static>,
    saddle: &mut Option<Vec<f64>>,
    monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
    mut products: impl FnMut(f64, &SolvedOrbit, bool) -> Result<ProductError, SiError>,
) -> Shared {
    let mut shared = Shared::default();
    if !needs_no_orbit(config, command) {
        return shared;
    }
    let started = Instant::now();
    // The rows share this Hessian, whoever measures it, so that no digit of a rate
    // depends on whether a row has an orbit of its own.
    let (modes, calls) = counted(pes, monitor, |pes| {
        if saddle.is_none() && !pes.curvature_without_surface_calls() {
            *saddle = Some(saddle_hessian(pes, system)?);
        }
        known_saddle(pes, system, saddle)
    });
    shared.calls.push(calls);
    if modes.is_err() {
        // A failed engine call answers with zeros.
        *saddle = None;
    }
    let beta_of = |kelvin: f64| 1.0 / (KB_DEFAULT * effective_temperature(config, kelvin));
    let found = modes.and_then(|modes| Ok((crossover_beta_of(&modes)?, modes)));
    if let Ok((beta_c, modes)) = found {
        let near = |beta: f64| beta > beta_c && beta_c >= (1.0 - NEAR) * beta;
        let betas: Vec<f64> = temperatures.iter().map(|&kelvin| beta_of(kelvin)).collect();
        if betas.iter().any(|&beta| near(beta)) {
            let mut solve = |known: Option<&[crate::OwnOrbit]>| {
                let (family, calls) = counted(pes, monitor, |pes| {
                    CrossoverFamily::of_saddle(pes, system, &modes, &options, known)
                });
                shared.calls.push(calls);
                (family, calls.hessians.is_some_and(|hessians| hessians > 0))
            };
            let (family, mut whole) = solve(None);
            let refused = |beta: &f64| {
                near(*beta) && !(family.as_ref()).is_ok_and(|family| family.uniform(*beta).is_ok())
            };
            if betas.iter().any(refused) {
                let known = family.as_ref().map_or(&[][..], |family| &family.orbits);
                let (closer, more) = solve(Some(known));
                shared.closer = Some(closer.ok());
                whole |= more;
            }
            shared.family = Some(family.map_err(|error| error.to_string()));

            let mut neighbours = Neighbours::default();
            let usual = shared
                .family
                .as_ref()
                .and_then(|family| family.as_ref().ok());
            let closer = shared.closer.as_ref().and_then(Option::as_ref);
            for family in usual.into_iter().chain(closer) {
                neighbours.add(family);
            }
            let mut measured: Vec<Option<Result<ProductError, String>>> =
                neighbours.orbits.iter().map(|_| None).collect();
            let mut spent = Vec::new();
            shared.left_out = betas
                .iter()
                .map(|&beta| {
                    if !near(beta) || !shared.gives(beta) {
                        return None;
                    }
                    let mut error = ProductError::Estimate(None);
                    for at in neighbours.around(beta / beta_c) {
                        let (solved, _) = &neighbours.orbits[at];
                        let Orbit {
                            coeff,
                            k_count,
                            map,
                        } = &solved.orbit;
                        let at_beta = beta_c * solved.ratio;
                        // The integral that a bent orbit beside a straight saddle asks
                        // for starts from the row's own.
                        if may_have_another_shape(pes, system, at_beta, coeff, *k_count, *map)
                            .unwrap_or(true)
                        {
                            return None;
                        }
                        let along = measured[at].get_or_insert_with(|| {
                            let (error, calls) =
                                counted(pes, monitor, |_| products(at_beta, solved, whole));
                            spent.push(calls);
                            error.map_err(|error| error.to_string())
                        });
                        // No rate holds where they find a fault of the surface. The
                        // search for the row's own orbit says so.
                        error = error.larger(along.clone().ok()?);
                    }
                    Some(error.with_saddle(left.error(beta).ok()?))
                })
                .collect();
            shared.calls.extend(spent);
        }
    }
    shared.seconds = started.elapsed().as_secs_f64();
    shared
}
