//! The report of a run.

use std::error::Error;

use generic_pes_rate::{GenericPesError, RatePoint, RateSweep};
use serde::Serialize;

use crate::input::{Format, Input, Potential, SCHEMA_VERSION};
use crate::surface::Surface;

/// Atomic units, except for the temperatures.
#[derive(Serialize)]
pub struct Report<'a> {
    schema_version: u32,
    crate_version: &'static str,
    system: &'a str,
    pes: &'a Potential,
    saddle: Saddle,
    evaluations: Evaluations,
    results: Vec<Row>,
}

#[derive(Serialize)]
struct Saddle {
    unstable_frequency: f64,
    stable_frequencies: Vec<f64>,
    barrier: f64,
    crossover_temperature_k: f64,
}

/// What the surface was asked for, each time with both derivatives.
#[derive(Serialize)]
struct Evaluations {
    calls: usize,
    geometries: usize,
}

#[derive(Serialize)]
struct Row {
    temperature_k: f64,
    beta: f64,
    regime: &'static str,
    status: &'static str,
    ln_kappa: Option<f64>,
    uncertainty: Option<f64>,
    certified: bool,
    cosines: Option<usize>,
    refusal: Option<Refusal>,
}

#[derive(Serialize)]
struct Refusal {
    kind: &'static str,
    reason: String,
}

/// [`Row`] without nesting.
#[derive(Serialize)]
struct Cells<'a> {
    system: &'a str,
    temperature_k: f64,
    beta: f64,
    regime: &'a str,
    status: &'a str,
    ln_kappa: Option<f64>,
    uncertainty: Option<f64>,
    certified: bool,
    cosines: Option<usize>,
    refusal_kind: Option<&'a str>,
    refusal_reason: Option<&'a str>,
}

impl<'a> Report<'a> {
    pub fn new(input: &'a Input, sweep: RateSweep, surface: &Surface) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            crate_version: env!("CARGO_PKG_VERSION"),
            system: &input.system.name,
            pes: &input.pes,
            saddle: Saddle {
                unstable_frequency: sweep.omega,
                stable_frequencies: sweep.stable,
                barrier: sweep.barrier,
                crossover_temperature_k: sweep.crossover_k,
            },
            evaluations: Evaluations {
                calls: surface.calls,
                geometries: surface.geometries,
            },
            results: sweep
                .points
                .into_iter()
                .map(|point| Row::new(point, surface))
                .collect(),
        }
    }

    pub fn has_rate(&self) -> bool {
        self.results.iter().any(|row| row.refusal.is_none())
    }

    pub fn render(&self, format: Format) -> Result<String, Box<dyn Error>> {
        match format {
            Format::Json => Ok(serde_json::to_string_pretty(self)? + "\n"),
            Format::Csv => {
                let mut table = csv::Writer::from_writer(Vec::new());
                for row in &self.results {
                    table.serialize(row.cells(self.system))?;
                }
                Ok(String::from_utf8(table.into_inner()?)?)
            }
        }
    }
}

impl Row {
    fn new(point: RatePoint, surface: &Surface) -> Self {
        let refusal = point.error.map(|error| {
            let error = surface.explain(error);
            Refusal {
                kind: kind(&error),
                reason: error.to_string(),
            }
        });
        Self {
            temperature_k: point.temperature_k,
            beta: point.beta,
            regime: point.regime,
            status: if refusal.is_none() { "ok" } else { "refused" },
            ln_kappa: point.log_kappa,
            uncertainty: point.uncertainty,
            certified: point.certified,
            cosines: Some(point.cosines).filter(|&cosines| cosines > 0),
            refusal,
        }
    }

    fn cells<'a>(&'a self, system: &'a str) -> Cells<'a> {
        let refusal = self.refusal.as_ref();
        Cells {
            system,
            temperature_k: self.temperature_k,
            beta: self.beta,
            regime: self.regime,
            status: self.status,
            ln_kappa: self.ln_kappa,
            uncertainty: self.uncertainty,
            certified: self.certified,
            cosines: self.cosines,
            refusal_kind: refusal.map(|refusal| refusal.kind),
            refusal_reason: refusal.map(|refusal| refusal.reason.as_str()),
        }
    }
}

/// The names are those of the `spectral-instanton` command, with `surface`
/// added.
fn kind(error: &GenericPesError) -> &'static str {
    match error {
        GenericPesError::InvalidInput(_) => "invalid-input",
        GenericPesError::Surface(_) => "surface",
        GenericPesError::Index { .. } => "morse-index",
        GenericPesError::Solver(_) => "non-convergence",
        _ => "numerical-refusal",
    }
}
