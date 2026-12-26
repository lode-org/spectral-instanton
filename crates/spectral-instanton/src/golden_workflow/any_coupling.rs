//! The `any-coupling` command for models with many coordinates.
//!
//! The rate joins two limits with the interpolation formula of Lawrence, Fletcher, Lindoy and
//! Manolopoulos, J. Chem. Phys. 151, 114119 (2019),
//! [`10.1063/1.5116800`](https://doi.org/10.1063/1.5116800):
//!
//! `k(D) = k_GR(D) k_BO(D) / (k_GR(D) + k_BO(0))`
//!
//! `k_GR` is the golden-rule rate and `k_BO` the rate on the lower adiabatic surface, see
//! [`crate::lower_adiabatic`]. `k_BO(0)` is its limit for a vanishing coupling. The path is then
//! that of the golden rule, and the fluctuations at the cusp of the surface give
//! `k_BO(0) = k_GR(D) hbar |dG/dtau| / (2 pi D^2)` with the gap `G = V1 - V0` along the path at
//! the hop. It is corrected for an orbit close to the cusp. The docs page
//! `any-coupling-command` has the comparison with exact rates.

use std::f64::consts::LN_10;
use std::fs;
use std::path::Path;
use std::time::Instant;

use rgsafemath_core::{blue_norm2, exact_dot_f64, exp_certified, ln_certified};
use serde::{Deserialize, Serialize};

use super::diabatic::{Crossing, Diabatic, StatesSummary};
use super::{
    instanton, refused, schema_version, GoldenSystem, Model, ModelConfig, INVERSE_CM, KCAL_MOL,
};
use crate::dft::AU_TIME_S;
use crate::error::SiError;
use crate::lower_adiabatic::{CuspOrbit, Local, LowerRate, LowerSurface, TwoStates};
use crate::mean_field::{MeanField, MeanFieldRate, Start};
use crate::nonadiabatic_lobatto::LobattoGoldenRate;
use crate::spectral::PI;
use crate::spin_boson::{HarmonicWell, SpinBoson};
use crate::units::KB_HARTREE;
use crate::workflow::{
    optional, provenance, resolve_path, write_text, OutputConfig, OutputFormat, Provenance, Refusal,
};

/// Statement of the range of the method that every report carries.
const VALIDITY: &str = "a barrier left on the lower adiabatic surface and no inverted regime; \
    the formula that joins the two limits was up to 30 % wrong for the baths where the exact \
    rate is known, and the error of each row is an estimate that has this in it";

/// Largest error of the formula itself against exact rates in the paper.
const LARGEST_THEORY_ERROR: f64 = 0.3;
/// Weight of the adiabatic limit from which the formula has its largest error. The error is of
/// first order in this weight.
const FULL_ERROR_FROM: f64 = 0.25;
/// Relative error of a golden-rule rate that is an instanton without an exact rate beside it.
const GOLDEN_ERROR: f64 = 0.1;

fn one() -> Vec<f64> {
    vec![1.0]
}

/// Configuration of the command for a model with many coordinates. Its `[model]` table is that
/// of the `golden-rule` command.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JoinedConfig {
    #[serde(default = "schema_version")]
    pub schema_version: u32,
    pub system: GoldenSystem,
    pub model: ModelConfig,
    pub temperatures: Vec<f64>,
    /// Factors of the coupling of the model. The report has one row for each with each of the
    /// temperatures.
    #[serde(default = "one")]
    pub coupling_factors: Vec<f64>,
    #[serde(default)]
    pub output: Option<OutputConfig>,
}

/// Only the kind of the model.
#[derive(Deserialize)]
struct Kind {
    model: Option<KindOfModel>,
}

#[derive(Deserialize)]
struct KindOfModel {
    kind: Option<String>,
}

const KINDS: [&str; 4] = ["spin-boson", "crossing-lines", "molecule", "diabatic"];

impl JoinedConfig {
    /// Whether the file has a model of the `golden-rule` command.
    pub fn is_in(path: &Path) -> Result<bool, SiError> {
        let text = read(path)?;
        let kind = toml::from_str::<Kind>(&text).ok();
        let kind = kind.and_then(|found| found.model?.kind);
        Ok(kind.is_some_and(|kind| KINDS.contains(&kind.as_str())))
    }

    pub fn from_path(path: &Path) -> Result<Self, SiError> {
        let mut config: Self = toml::from_str(&read(path)?)
            .map_err(|error| SiError::value(format!("TOML {}: {error}", path.display())))?;
        if config.schema_version != 1 {
            return Err(SiError::value(format!(
                "unsupported config schema {}; expected 1",
                config.schema_version
            )));
        }
        let positive =
            |values: &[f64]| !values.is_empty() && values.iter().all(|v| v.is_finite() && *v > 0.0);
        if !positive(&config.temperatures) {
            return Err(SiError::value(
                "temperatures must contain positive finite kelvin values",
            ));
        }
        if !positive(&config.coupling_factors) {
            return Err(SiError::value(
                "coupling_factors must contain positive finite numbers",
            ));
        }
        let base = path.parent().unwrap_or_else(|| Path::new("."));
        match &mut config.model {
            ModelConfig::Diabatic { states, .. } => states.resolve(base),
            model @ ModelConfig::SpinBoson { .. } => {
                model.build()?;
            }
            model => {
                return Err(SiError::value(format!(
                    "any-coupling has no rate for the model {}; spin-boson and diabatic are the \
                     ones with many coordinates",
                    model.kind()
                )))
            }
        }
        let output = config.output.as_mut();
        if let Some(path) = output.and_then(|output| output.path.as_mut()) {
            if path != Path::new("-") {
                resolve_path(base, path);
            }
        }
        Ok(config)
    }
}

fn read(path: &Path) -> Result<String, SiError> {
    fs::read_to_string(path)
        .map_err(|error| SiError::runtime(format!("read {}: {error}", path.display())))
}

#[derive(Clone, Debug, Serialize)]
pub struct JoinedReport {
    pub schema_version: u32,
    pub command: &'static str,
    pub validity: &'static str,
    pub system: String,
    pub model: &'static str,
    pub modes: usize,
    pub provenance: Provenance,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub states: Option<StatesSummary>,
    pub results: Vec<JoinedRecord>,
}

/// One temperature with one coupling. A limit that is known stays in a refused row.
#[derive(Clone, Debug, Default, Serialize)]
pub struct JoinedRecord {
    pub temperature_k: f64,
    pub coupling_factor: f64,
    pub status: &'static str,
    /// The coupling where the golden-rule path changes the state.
    pub coupling_cm1: Option<f64>,
    /// The same over `k_B T`.
    pub coupling_over_kt: Option<f64>,
    pub rate_per_s: Option<f64>,
    /// `log10(k beta hbar)`.
    pub log10_reduced_rate: Option<f64>,
    /// Estimated error of `log10_reduced_rate`, with that of the theory.
    pub log10_error: Option<f64>,
    /// `log10(k beta hbar)` of the golden rule.
    pub log10_golden_rule: Option<f64>,
    /// `exact` or `instanton`.
    pub golden_rule_method: Option<&'static str>,
    /// `log10(k beta hbar)` on the lower adiabatic surface.
    pub log10_lower_surface: Option<f64>,
    pub lower_surface_method: Option<&'static str>,
    /// `log10(k beta hbar)` on the lower adiabatic surface for a vanishing coupling.
    pub log10_lower_surface_limit: Option<f64>,
    /// `k_GR / (k_GR + k_BO(0))`: zero for the golden rule and one for the adiabatic limit.
    pub adiabatic_weight: Option<f64>,
    /// Parts of `log10_error`, which add up in squares.
    pub errors: Option<JoinedErrors>,
    /// Barrier on the lower adiabatic surface.
    pub barrier_kcal_mol: Option<f64>,
    /// Crossover temperature of that barrier over the temperature.
    pub crossover_ratio: Option<f64>,
    /// `log10(k beta hbar)` of the mean-field theory, see [`crate::mean_field`]. The reactant
    /// has no coupling, as in the paper.
    pub log10_mean_field: Option<f64>,
    /// The same with the reactant of the lower adiabatic surface.
    pub log10_mean_field_coupled_reactant: Option<f64>,
    /// Error of `log10_mean_field` by the number of beads, without that of the theory.
    pub mean_field_error: Option<f64>,
    /// Crossover temperature of the mean-field theory over the temperature. It has a rate from
    /// one on.
    pub mean_field_crossover_ratio: Option<f64>,
    /// Why there is no mean-field rate.
    pub mean_field_refusal: Option<String>,
    pub refusal: Option<Refusal>,
    pub wall_seconds: f64,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct JoinedErrors {
    /// The formula that joins the limits.
    pub formula: f64,
    pub golden_rule: f64,
    pub lower_surface: f64,
    pub lower_surface_limit: f64,
    /// Anharmonicity of the reactant on the lower surface.
    pub reactant: f64,
}

impl JoinedErrors {
    fn total(&self) -> f64 {
        blue_norm2(&[
            self.formula,
            self.golden_rule,
            self.lower_surface,
            self.lower_surface_limit,
            self.reactant,
        ])
    }

    fn scaled(self, factor: f64) -> Self {
        Self {
            formula: factor * self.formula,
            golden_rule: factor * self.golden_rule,
            lower_surface: factor * self.lower_surface,
            lower_surface_limit: factor * self.lower_surface_limit,
            reactant: factor * self.reactant,
        }
    }
}

/// The bath with its two wells as surfaces.
struct Bath<'a> {
    bath: &'a SpinBoson,
    wells: [HarmonicWell; 2],
    masses: Vec<f64>,
}

impl<'a> Bath<'a> {
    fn new(bath: &'a SpinBoson) -> Result<Self, SiError> {
        let pair = bath.pair(1.0, 1.0)?;
        Ok(Self {
            bath,
            wells: [pair.reactant, pair.product],
            masses: vec![1.0; bath.modes()],
        })
    }
}

impl TwoStates for Bath<'_> {
    fn masses(&self) -> &[f64] {
        &self.masses
    }

    fn state(&self, which: usize, x: &[f64]) -> Local {
        self.wells[which].local(x)
    }

    fn coupling(&self, x: &[f64]) -> Local {
        Local {
            energy: 1.0,
            gradient: vec![0.0; x.len()],
            hessian: vec![0.0; x.len() * x.len()],
        }
    }
}

impl TwoStates for Diabatic {
    fn masses(&self) -> &[f64] {
        &self.masses
    }

    fn state(&self, which: usize, x: &[f64]) -> Local {
        self.states[which].local(x)
    }

    fn coupling(&self, x: &[f64]) -> Local {
        self.coupling.local(x)
    }
}

/// The golden rule of a model at one temperature, for its own coupling.
struct Golden {
    /// `ln k` in atomic units.
    log_rate: f64,
    /// Estimated error of `log_rate` as a golden-rule rate.
    error: f64,
    method: &'static str,
    /// `ln k` of the instanton, from which the limit of the lower surface follows.
    instanton: f64,
    path: LobattoGoldenRate,
}

/// A model at one temperature with what its rows for all couplings have in common.
struct Reaction<'a, S> {
    states: &'a S,
    beta: f64,
    /// The coupling of the model over that of `states`. Its sign changes no rate.
    unit: f64,
    minimum: Vec<f64>,
    crossing: Vec<f64>,
    frequencies: Vec<f64>,
    golden: Result<Golden, SiError>,
}

fn golden_of(
    path: LobattoGoldenRate,
    instanton: f64,
    exact: Option<(f64, f64)>,
) -> Result<Golden, SiError> {
    let numerical = path.error.total().unwrap_or(GOLDEN_ERROR);
    Ok(match exact {
        Some((log_rate, error)) => Golden {
            log_rate,
            error: (log_rate - instanton).hypot(error).hypot(numerical),
            method: "exact",
            instanton,
            path,
        },
        None => Golden {
            log_rate: instanton,
            error: GOLDEN_ERROR.hypot(numerical),
            method: "instanton",
            instanton,
            path,
        },
    })
}

impl<'a> Reaction<'a, Bath<'a>> {
    fn new(states: &'a Bath<'a>, beta: f64, coupling: f64) -> Self {
        let bath = states.bath;
        let seed = bath.crossing_seed(beta);
        let golden = bath.require_rate(beta).and_then(|_| {
            let path = instanton(bath, beta, coupling)?;
            let exact = bath.exact_rate(beta, coupling).ok();
            let log_rate = path.log_rate;
            golden_of(
                path,
                log_rate,
                exact.map(|rate| (rate.log_rate, rate.error)),
            )
        });
        Self {
            states,
            beta,
            unit: coupling.abs(),
            minimum: seed.reactant,
            crossing: seed.hop,
            frequencies: bath.frequencies().to_vec(),
            golden,
        }
    }
}

impl<'a> Reaction<'a, Diabatic> {
    fn new(states: &'a Diabatic, beta: f64) -> Result<Self, SiError> {
        let [crossing] = states.crossings.as_slice() else {
            return Err(SiError::value(format!(
                "the two states have {} crossings, and any-coupling joins the limits of one",
                states.crossings.len()
            )));
        };
        let golden = || {
            let path = instanton(&Crossing::new(states, crossing), beta, 1.0)?;
            states.require_even_coupling(path.orbit.hop(), beta)?;
            let log_rate = path.log_rate_times_zr - states.log_partition(beta)?;
            let exact = states.exact(beta).ok();
            golden_of(path, log_rate, exact.map(|rate| (rate.log_rate, 0.0)))
        };
        Ok(Self {
            states,
            beta,
            unit: 1.0,
            minimum: states.minimum.clone(),
            crossing: crossing.clone(),
            frequencies: states.frequencies.clone(),
            golden: golden(),
        })
    }
}

impl<S: TwoStates> Reaction<'_, S> {
    /// `ln` of `hbar |dG/dtau| / (2 pi D^2)` for the coupling of the model.
    fn ln_limit_over_golden(&self, path: &LobattoGoldenRate) -> Result<f64, SiError> {
        let hop = path.orbit.hop();
        let [a, b] = [0, 1].map(|which| self.states.state(which, hop).gradient);
        let gap: Vec<f64> = b.iter().zip(&a).map(|(b, a)| b - a).collect();
        let speeds = path.orbit.hop_velocities()?;
        let speeds = speeds.map(|velocity| exact_dot_f64(&gap, &velocity).abs());
        let speed = (speeds[0] * speeds[1]).sqrt();
        let tau = path.orbit.tau();
        if !(tau > 0.0 && tau < self.beta && speed > 0.0 && speed.is_finite()) {
            return Err(SiError::value(
                "the reaction is in the inverted regime: the golden-rule path has no real hop \
                 over the lower adiabatic surface, so there is no adiabatic limit to join",
            ));
        }
        let coupling = self.unit * self.states.coupling(hop).energy.abs();
        Ok(ln_certified(speed) - ln_certified(2.0 * PI) - 2.0 * ln_certified(coupling))
    }

    fn row(&self, temperature: f64, factor: f64) -> JoinedRecord {
        let started = Instant::now();
        let mut row = JoinedRecord {
            temperature_k: temperature,
            coupling_factor: factor,
            status: "refused",
            ..JoinedRecord::default()
        };
        if let Err(error) = self.fill(&mut row, factor) {
            row.refusal = Some(refused(&error));
        } else {
            row.status = "ok";
        }
        row.wall_seconds = started.elapsed().as_secs_f64();
        row
    }

    fn fill(&self, row: &mut JoinedRecord, factor: f64) -> Result<(), SiError> {
        let beta = self.beta;
        let reduced = |ln_rate: f64| (ln_rate + ln_certified(beta)) / LN_10;
        let golden = self.golden.as_ref().map_err(SiError::clone)?;
        let hop = golden.path.orbit.hop();
        let coupling = factor * self.unit * self.states.coupling(hop).energy.abs();
        let ln_golden = golden.log_rate + 2.0 * ln_certified(factor);
        row.coupling_cm1 = Some(coupling / INVERSE_CM);
        row.coupling_over_kt = Some(beta * coupling);
        row.log10_golden_rule = Some(reduced(ln_golden));
        row.golden_rule_method = Some(golden.method);

        let cusp = CuspOrbit {
            ln_rate: golden.instanton + self.ln_limit_over_golden(&golden.path)?,
            action: golden.path.orbit.action(),
            sides: [0, 1].map(|state| golden.path.orbit.path(state)),
        };
        match self.mean_field(row, factor, hop, &cusp) {
            Ok(rate) => {
                row.log10_mean_field = Some(reduced(rate.ln_rate));
                row.mean_field_error = Some(rate.error / LN_10);
            }
            Err(error) => row.mean_field_refusal = Some(refused(&error).reason),
        }
        let mut surface = LowerSurface {
            states: self.states,
            factor: factor * self.unit,
        };
        let lower = surface.rate(
            &self.minimum,
            &self.crossing,
            &self.frequencies,
            beta,
            &cusp,
        )?;
        row.log10_lower_surface_limit = Some(reduced(lower.limit));
        row.log10_mean_field_coupled_reactant =
            row.log10_mean_field.map(|rate| rate - lower.deeper / LN_10);
        row.log10_lower_surface = Some(reduced(lower.ln_rate));
        row.lower_surface_method = Some(lower.method.name());
        row.barrier_kcal_mol = Some(lower.barrier / beta / KCAL_MOL);
        row.crossover_ratio = Some(lower.crossover_ratio);

        let (ln_rate, weight, errors) = join(ln_golden, golden.error, &lower);
        row.adiabatic_weight = Some(weight);
        row.rate_per_s = Some(exp_certified(ln_rate - ln_certified(AU_TIME_S)));
        row.log10_reduced_rate = Some(reduced(ln_rate));
        row.log10_error = Some(errors.total() / LN_10);
        row.errors = Some(errors.scaled(1.0 / LN_10));
        Ok(())
    }
}

impl<S: TwoStates> Reaction<'_, S> {
    fn mean_field(
        &self,
        row: &mut JoinedRecord,
        factor: f64,
        hop: &[f64],
        cusp: &CuspOrbit,
    ) -> Result<MeanFieldRate, SiError> {
        let theory = MeanField {
            states: self.states,
            factor: factor * self.unit,
        };
        let ratio = theory.crossover_ratio(&self.crossing, self.beta)?;
        row.mean_field_crossover_ratio = Some(ratio);
        if !(ratio > 1.0) {
            return Err(SiError::value(
                "the temperature is above the crossover of the mean-field theory",
            ));
        }
        let sides = &cusp.sides;
        theory.rate(&Start { hop, sides }, &self.frequencies, self.beta)
    }
}

/// `ln k`, the weight of the adiabatic limit, and the parts of the error of `ln k`.
fn join(ln_golden: f64, golden_error: f64, lower: &LowerRate) -> (f64, f64, JoinedErrors) {
    let golden_weight = 1.0 / (1.0 + exp_certified(ln_golden - lower.limit));
    let weight = 1.0 / (1.0 + exp_certified(lower.limit - ln_golden));
    let formula = ln_certified(1.0 + LARGEST_THEORY_ERROR);
    let errors = JoinedErrors {
        formula: formula * (weight / FULL_ERROR_FROM).min(1.0),
        golden_rule: golden_weight * golden_error,
        lower_surface: lower.error,
        lower_surface_limit: weight * lower.limit_error,
        reactant: lower.reactant,
    };
    (lower.ln_rate + ln_certified(weight), weight, errors)
}

fn rows<S: TwoStates>(
    reaction: &Reaction<'_, S>,
    config: &JoinedConfig,
    temperature: f64,
) -> Vec<JoinedRecord> {
    let factors = config.coupling_factors.iter();
    factors
        .map(|factor| reaction.row(temperature, *factor))
        .collect()
}

pub fn execute(config: &JoinedConfig) -> Result<JoinedReport, SiError> {
    let (model, coupling) = config.model.build()?;
    let mut results = Vec::new();
    for &temperature in &config.temperatures {
        let beta = 1.0 / (KB_HARTREE * temperature);
        results.extend(match &model {
            Model::SpinBoson(bath) => {
                let states = Bath::new(bath)?;
                rows(
                    &Reaction::<Bath>::new(&states, beta, coupling),
                    config,
                    temperature,
                )
            }
            Model::Diabatic(states) => rows(
                &Reaction::<Diabatic>::new(states, beta)?,
                config,
                temperature,
            ),
            _ => {
                return Err(SiError::value(
                    "any-coupling takes the models spin-boson and diabatic",
                ))
            }
        });
    }
    Ok(JoinedReport {
        schema_version: 1,
        command: "any-coupling",
        validity: VALIDITY,
        system: config.system.name.clone(),
        model: config.model.kind(),
        modes: model.modes(),
        provenance: provenance(),
        states: match &model {
            Model::Diabatic(states) => Some(states.summary()),
            _ => None,
        },
        results,
    })
}

const CSV_COLUMNS: [&str; 33] = [
    "system",
    "command",
    "model",
    "modes",
    "temperature_k",
    "coupling_factor",
    "status",
    "coupling_cm1",
    "coupling_over_kt",
    "rate_per_s",
    "log10_reduced_rate",
    "log10_error",
    "log10_golden_rule",
    "golden_rule_method",
    "log10_lower_surface",
    "lower_surface_method",
    "log10_lower_surface_limit",
    "adiabatic_weight",
    "error_formula",
    "error_golden_rule",
    "error_lower_surface",
    "error_lower_surface_limit",
    "error_reactant",
    "barrier_kcal_mol",
    "crossover_ratio",
    "log10_mean_field",
    "log10_mean_field_coupled_reactant",
    "mean_field_error",
    "mean_field_crossover_ratio",
    "mean_field_refusal",
    "refusal_kind",
    "refusal_reason",
    "git_sha",
];

fn render_csv(report: &JoinedReport) -> Result<String, SiError> {
    let failed = |error: csv::Error| SiError::runtime(format!("serialize CSV: {error}"));
    let mut writer = csv::Writer::from_writer(Vec::new());
    writer.write_record(CSV_COLUMNS).map_err(failed)?;
    for row in &report.results {
        let part = |of: fn(&JoinedErrors) -> f64| optional(row.errors.as_ref().map(of));
        let refusal = row.refusal.as_ref();
        let cells: [String; CSV_COLUMNS.len()] = [
            report.system.clone(),
            report.command.to_string(),
            report.model.to_string(),
            report.modes.to_string(),
            row.temperature_k.to_string(),
            row.coupling_factor.to_string(),
            row.status.to_string(),
            optional(row.coupling_cm1),
            optional(row.coupling_over_kt),
            optional(row.rate_per_s),
            optional(row.log10_reduced_rate),
            optional(row.log10_error),
            optional(row.log10_golden_rule),
            row.golden_rule_method.unwrap_or_default().to_string(),
            optional(row.log10_lower_surface),
            row.lower_surface_method.unwrap_or_default().to_string(),
            optional(row.log10_lower_surface_limit),
            optional(row.adiabatic_weight),
            part(|errors| errors.formula),
            part(|errors| errors.golden_rule),
            part(|errors| errors.lower_surface),
            part(|errors| errors.lower_surface_limit),
            part(|errors| errors.reactant),
            optional(row.barrier_kcal_mol),
            optional(row.crossover_ratio),
            optional(row.log10_mean_field),
            optional(row.log10_mean_field_coupled_reactant),
            optional(row.mean_field_error),
            optional(row.mean_field_crossover_ratio),
            row.mean_field_refusal.clone().unwrap_or_default(),
            refusal.map(|item| item.kind.clone()).unwrap_or_default(),
            refusal.map(|item| item.reason.clone()).unwrap_or_default(),
            report.provenance.git_sha.clone(),
        ];
        writer.write_record(&cells).map_err(failed)?;
    }
    let bytes = writer
        .into_inner()
        .map_err(|error| SiError::runtime(format!("finish CSV: {error}")))?;
    String::from_utf8(bytes).map_err(|error| SiError::runtime(format!("CSV UTF-8: {error}")))
}

/// Write the report to `path`, or to standard output without one.
pub fn write_or_print(
    report: &JoinedReport,
    format: OutputFormat,
    path: Option<&Path>,
) -> Result<(), SiError> {
    let text = match format.without_text()? {
        OutputFormat::Json => serde_json::to_string_pretty(report)
            .map(|text| text + "\n")
            .map_err(|error| SiError::runtime(format!("serialize JSON: {error}")))?,
        OutputFormat::Csv | OutputFormat::Text => render_csv(report)?,
    };
    write_text(&text, path)
}
