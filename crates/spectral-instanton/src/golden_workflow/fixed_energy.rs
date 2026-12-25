//! Rows of the `golden-rule` command at a fixed energy.

use std::f64::consts::PI;
use std::time::Instant;

use rgsafemath_core::{exp_certified, ln_certified};
use serde::Serialize;

use super::{better, instanton_options, long_panels, Model, ELEMENTS, FINE_ENOUGH, KCAL_MOL};
use crate::dft::AU_TIME_S;
use crate::error::SiError;
use crate::laplace_inversion::{inverse_laplace_at, AtEnergy, ThermalLog};
use crate::nonadiabatic_lobatto::{LobattoGoldenOptions, LobattoGoldenRate, ReactantCheck};
use crate::spin_boson::{SpinBoson, APPROXIMATE_RETURN};
use crate::units::KB_HARTREE;
use crate::workflow::{optional, refusal_kind, Refusal};

/// Next order of steepest descent above which a rate is approximate.
const APPROXIMATE_DESCENT: f64 = 0.05;

/// One energy. The numbers of the instanton are absent from a refused row, and those of the
/// exact result stay.
#[derive(Clone, Debug, Serialize)]
pub struct EnergyRecord {
    pub energy_kcal_mol: f64,
    /// `ok`, `approximate` or `refused`.
    pub status: &'static str,
    /// `N(E)` of the instanton to second order in the coupling, the sum of the reaction
    /// probabilities of all states of the reactant at this energy.
    pub cumulative_probability: Option<f64>,
    pub exact_cumulative_probability: Option<f64>,
    /// `k(E) = N(E) / (2 pi hbar rho(E))`, where the reactant has a density of states.
    pub rate_per_s: Option<f64>,
    pub exact_rate_per_s: Option<f64>,
    /// `rho(E)` of the reactant.
    pub reactant_states_per_kcal_mol: Option<f64>,
    pub ln_cumulative_probability: Option<f64>,
    /// Estimated error of `ln N(E)` as a solution of the equations, with that of the density
    /// of states. The distance of the instanton from the exact result is not part of it.
    pub ln_error: Option<f64>,
    /// Next order of steepest descent of `N(E)`, as a part of it. It is not applied.
    pub next_order: Option<f64>,
    /// The same for the density of states.
    pub reactant_next_order: Option<f64>,
    /// Temperature at which the thermal instanton has this energy.
    pub stationary_temperature_k: Option<f64>,
    /// [`SpinBoson::correlation_return`] at that temperature.
    pub correlation_return: Option<f64>,
    /// `S / hbar` of the thermal path at that temperature.
    pub action: Option<f64>,
    pub product_time_fraction: Option<f64>,
    /// Thermal instantons that the row needed.
    pub thermal_paths: usize,
    pub gradients: usize,
    pub hessians: usize,
    pub refusal: Option<Refusal>,
    pub exact_refusal: Option<Refusal>,
    pub wall_seconds: f64,
}

/// Why a row has no result, with the kind of the report.
struct NoResult {
    kind: &'static str,
    reason: String,
}

impl NoResult {
    fn new(kind: &'static str, reason: impl Into<String>) -> Self {
        let reason = reason.into();
        Self { kind, reason }
    }

    fn refusal(&self) -> Refusal {
        Refusal {
            kind: self.kind.to_string(),
            reason: self.reason.clone(),
        }
    }
}

impl From<SiError> for NoResult {
    fn from(error: SiError) -> Self {
        Self::new(refusal_kind(&error), error.to_string())
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Cost {
    paths: usize,
    gradients: usize,
    hessians: usize,
}

/// `N(E) / (2 pi hbar)`, and the thermal path at its stationary temperature.
struct Flux {
    at: AtEnergy,
    path: LobattoGoldenRate,
}

/// Density of states of the reactant.
struct Density {
    log: f64,
    error: f64,
    next_order: Option<f64>,
}

impl SpinBoson {
    /// The smooth density of states of the reactant at `energy` above its lowest level.
    fn density(&self, energy: f64) -> Result<AtEnergy, SiError> {
        let start = self.modes() as f64 / energy;
        inverse_laplace_at(energy, start, &mut |beta| {
            Ok(ThermalLog {
                log: self.log_reactant_partition(beta),
                error: 0.0,
            })
        })
    }
}

impl Model {
    /// What the energies of the configuration count from.
    pub(super) fn energy_reference(&self) -> &'static str {
        match self {
            Self::SpinBoson(_) => "lowest vibrational level of the reactant",
            Self::CrossedLines { .. } => "crossing of the two lines",
        }
    }

    /// Whether the method holds at this energy.
    fn require_energy(&self, energy: f64) -> Result<(), NoResult> {
        match self {
            Self::SpinBoson(_) if energy <= 0.0 => Err(NoResult::new(
                "no-rate",
                "the reactant has no state at this energy: it has to be above the lowest vibrational level",
            )),
            Self::CrossedLines { .. } if energy > 0.0 => Err(NoResult::new(
                "above-crossing",
                "above the crossing two paths in real time interfere, and one instanton does not contain this",
            )),
            _ => Ok(()),
        }
    }

    /// Density of states of the reactant, where there is a bound one.
    fn reactant_density(&self, energy: f64) -> Result<Option<Density>, SiError> {
        match self {
            Self::SpinBoson(model) => model.density(energy).map(|found| {
                Some(Density {
                    log: found.log,
                    error: found.error,
                    next_order: Some(found.next_order),
                })
            }),
            // The levels of a vibration are one quantum apart.
            Self::CrossedLines { attempt, .. } => Ok(attempt.map(|quantum| Density {
                log: -ln_certified(quantum),
                error: 0.0,
                next_order: None,
            })),
        }
    }

    /// `energy` on the scale of the surfaces.
    fn surface_energy(&self, energy: f64) -> f64 {
        match self {
            Self::SpinBoson(model) => energy + model.zero_point_energy(),
            Self::CrossedLines { .. } => energy,
        }
    }

    fn start(&self, energy: f64) -> Result<f64, SiError> {
        match self {
            // The bath of the reactant alone is colder when it also has to reach the barrier.
            Self::SpinBoson(model) => Ok(model.density(energy)?.beta),
            Self::CrossedLines { lines, .. } => Ok(lines.leading_beta(energy)),
        }
    }

    /// `N(E)` from paths on a mesh that is the same at all temperatures, since a mesh that
    /// changes would leave a step in `ln(k Z)`. The first mesh with an error below
    /// [`FINE_ENOUGH`] counts, or else the one with the smallest error.
    fn flux(&self, energy: f64, coupling: f64, cost: &mut Cost) -> Result<Flux, SiError> {
        let mut beta = self.start(energy)?;
        let mut tau = self.seed(beta).tau;
        let mut best: Option<Result<Flux, SiError>> = None;
        for elements in ELEMENTS {
            let options = LobattoGoldenOptions {
                reactant_check: ReactantCheck::NoReactant,
                ..instanton_options(self, elements, long_panels(tau, beta))
            };
            let mut path = |beta: f64| -> Result<LobattoGoldenRate, SiError> {
                let found = self.path(beta, coupling, &options)?;
                cost.paths += 1;
                cost.gradients += found.calls.gradients;
                cost.hessians += found.calls.hessians;
                Ok(found)
            };
            let found = inverse_laplace_at(self.surface_energy(energy), beta, &mut |beta| {
                let found = path(beta)?;
                Ok(ThermalLog {
                    log: found.log_rate,
                    error: found.error.total().unwrap_or(f64::INFINITY),
                })
            })
            .and_then(|at| {
                Ok(Flux {
                    at,
                    path: path(at.beta)?,
                })
            });
            if let Ok(flux) = &found {
                if flux.at.error <= FINE_ENOUGH {
                    return found;
                }
                (beta, tau) = (flux.at.beta, flux.path.orbit.tau());
            }
            if better(&best, &found, |flux| flux.at.error) {
                best = Some(found);
            }
        }
        best.unwrap_or_else(|| Err(SiError::value("the instanton path has no elements")))
    }

    fn exact(&self, energy: f64, coupling: f64) -> Result<f64, NoResult> {
        match self {
            Self::SpinBoson(_) => Err(NoResult::new(
                "no-exact-result",
                "a finite bath has separate levels, so its exact rate at one energy is no smooth function",
            )),
            Self::CrossedLines { lines, .. } => {
                Ok(lines.log_exact_probability(energy, coupling)?.log)
            }
        }
    }
}

pub(super) fn row(model: &Model, energy_kcal_mol: f64, coupling: f64) -> EnergyRecord {
    let started = Instant::now();
    let energy = energy_kcal_mol * KCAL_MOL;
    let mut cost = Cost::default();
    let mut returned = None;
    let mut solve = || -> Result<(Flux, Option<Density>), NoResult> {
        model.require_energy(energy)?;
        let density = model.reactant_density(energy)?;
        let flux = model.flux(energy, coupling, &mut cost)?;
        if let Model::SpinBoson(bath) = model {
            returned = bath.correlation_return(flux.at.beta).ok();
            if let Err(error) = bath.require_rate(flux.at.beta) {
                return Err(NoResult::new("no-rate", error.to_string()));
            }
        }
        Ok((flux, density))
    };
    let solved = solve();
    let exact = model.exact(energy, coupling);
    let found = solved.as_ref().ok();
    let flux = found.map(|(flux, _)| flux);
    let density = found.and_then(|(_, density)| density.as_ref());
    let exact_density = model.reactant_density(energy).ok().flatten();

    let log_circle = ln_certified(2.0 * PI);
    // k = N / (2 pi hbar rho).
    let rate = |log_probability: f64, density: &Density| {
        exp_certified(log_probability - log_circle - density.log - ln_certified(AU_TIME_S))
    };
    let log_probability = flux.map(|flux| flux.at.log + log_circle);
    let descent = |next: Option<f64>| next.is_none_or(|next| next.abs() < APPROXIMATE_DESCENT);
    let next_order = flux.map(|flux| flux.at.next_order);
    let reactant_next_order = density.and_then(|density| density.next_order);
    let damped = returned.is_none_or(|share| share < APPROXIMATE_RETURN);
    EnergyRecord {
        energy_kcal_mol,
        status: match found {
            None => "refused",
            Some(_) if damped && descent(next_order) && descent(reactant_next_order) => "ok",
            Some(_) => "approximate",
        },
        cumulative_probability: log_probability.map(exp_certified),
        exact_cumulative_probability: exact.as_ref().ok().copied().map(exp_certified),
        rate_per_s: log_probability
            .zip(density)
            .map(|(log, density)| rate(log, density)),
        exact_rate_per_s: exact
            .as_ref()
            .ok()
            .zip(exact_density.as_ref())
            .map(|(log, density)| rate(*log, density)),
        reactant_states_per_kcal_mol: density.map(|density| exp_certified(density.log) * KCAL_MOL),
        ln_cumulative_probability: log_probability,
        ln_error: flux
            .map(|flux| flux.at.error + density.map_or(0.0, |density| density.error))
            .filter(|error| error.is_finite()),
        next_order,
        reactant_next_order,
        stationary_temperature_k: flux.map(|flux| 1.0 / (KB_HARTREE * flux.at.beta)),
        correlation_return: returned,
        action: flux.map(|flux| flux.path.orbit.action()),
        product_time_fraction: flux.map(|flux| 1.0 - flux.path.orbit.tau() / flux.at.beta),
        thermal_paths: cost.paths,
        gradients: cost.gradients,
        hessians: cost.hessians,
        refusal: solved.as_ref().err().map(NoResult::refusal),
        exact_refusal: exact.as_ref().err().map(NoResult::refusal),
        wall_seconds: started.elapsed().as_secs_f64(),
    }
}

pub(super) const CSV_COLUMNS: [&str; 21] = [
    "energy_kcal_mol",
    "status",
    "cumulative_probability",
    "exact_cumulative_probability",
    "rate_per_s",
    "exact_rate_per_s",
    "reactant_states_per_kcal_mol",
    "ln_cumulative_probability",
    "ln_error",
    "next_order",
    "reactant_next_order",
    "stationary_temperature_k",
    "correlation_return",
    "action",
    "product_time_fraction",
    "thermal_paths",
    "gradients",
    "hessians",
    "refusal_kind",
    "refusal_reason",
    "exact_refusal_reason",
];

pub(super) fn csv_cells(row: &EnergyRecord) -> Vec<String> {
    let refusal = row.refusal.as_ref();
    let exact = row.exact_refusal.as_ref();
    let cells: [String; CSV_COLUMNS.len()] = [
        row.energy_kcal_mol.to_string(),
        row.status.to_string(),
        optional(row.cumulative_probability),
        optional(row.exact_cumulative_probability),
        optional(row.rate_per_s),
        optional(row.exact_rate_per_s),
        optional(row.reactant_states_per_kcal_mol),
        optional(row.ln_cumulative_probability),
        optional(row.ln_error),
        optional(row.next_order),
        optional(row.reactant_next_order),
        optional(row.stationary_temperature_k),
        optional(row.correlation_return),
        optional(row.action),
        optional(row.product_time_fraction),
        row.thermal_paths.to_string(),
        row.gradients.to_string(),
        row.hessians.to_string(),
        refusal.map(|item| item.kind.clone()).unwrap_or_default(),
        refusal.map(|item| item.reason.clone()).unwrap_or_default(),
        exact.map(|item| item.reason.clone()).unwrap_or_default(),
    ];
    cells.into()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The exact thermal rate of the bath has the same descent as the instanton, so only the
    /// error of the thermal instanton is between the two.
    #[test]
    fn the_bath_follows_its_exact_thermal_rate() {
        let coupling = 5e-5;
        let bath = SpinBoson::debye(12, 40.0 * KCAL_MOL, 2.278e-3, 10.0 * KCAL_MOL).unwrap();
        let model = Model::SpinBoson(bath.clone());
        for (energy, largest) in [(3.0, 0.01), (10.0, 0.02), (25.0, 0.03)] {
            let row = row(&model, energy, coupling);
            assert_eq!(row.status, "ok", "{row:?}");
            let start = 1.0 / (KB_HARTREE * row.stationary_temperature_k.unwrap());
            let exact = inverse_laplace_at(energy * KCAL_MOL, start, &mut |beta| {
                let rate = bath.exact_rate(beta, coupling)?;
                Ok(ThermalLog {
                    log: rate.log_rate + bath.log_reactant_partition(beta),
                    error: rate.error,
                })
            })
            .unwrap();
            let expected = exact.log + ln_certified(2.0 * PI);
            let distance = row.ln_cumulative_probability.unwrap() - expected;
            assert!(distance.abs() < largest, "{energy}: {distance}");
            assert!(row.ln_error.unwrap() < FINE_ENOUGH);
            assert!(row.exact_refusal.is_some());
        }
    }
}
