//! The rate that holds through the crossover temperature, beside the plain one.

use std::time::Instant;

use serde::Serialize;

use super::{
    effective_temperature, optional, row_is_refused, RateRecord, Refusal, SurfaceSnapshot,
    WorkflowCommand, WorkflowConfig, WorkflowReport,
};
use crate::cold::CountedPes;
use crate::counter::CallCounter;
use crate::uniform_rate::crossover_beta_of;
use crate::{
    cold_ln_kappa_with_options, ColdOptions, ColdRate, ColdSystem, CrossoverFamily, CrossoverRate,
    OwnOrbit, Pes, SiError, KB_DEFAULT,
};

/// Part of the bar below which the plain and the uniform rate count as one.
const SAME_RATE: f64 = 0.1;
/// Distance in `ln κ` between a plain rate next to the crossover and the one
/// its neighbours give that marks the plain one as wrong.
const NEIGHBOUR_TOLERANCE: f64 = 0.1;

/// Where the plain rate ends, and the orbits that carry the uniform one there.
#[derive(Clone, Debug, Default, Serialize)]
pub struct CrossoverSummary {
    pub temperature_k: Option<f64>,
    /// `β/β_c` of the orbits solved below the crossover for the rows that
    /// need them. Empty when every row had an orbit of its own.
    pub orbits_at: Vec<f64>,
    pub failed_orbits: Vec<FailedOrbit>,
    /// Surface calls for the saddle and these orbits. The rows leave them out.
    pub evaluations: UniformCalls,
    /// Time for every uniform value of the report.
    pub wall_seconds: f64,
    /// Why the orbits gave no uniform rate.
    pub refusal: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct FailedOrbit {
    pub at: f64,
    pub reason: String,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct UniformCalls {
    pub forces: u64,
    pub hvps: u64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct UniformSummary {
    pub ln_kappa: Option<f64>,
    pub bar: UniformBar,
    /// Temperature over the crossover temperature.
    pub temperature_ratio: f64,
    /// Surface calls of this row beyond `evaluations` and `crossover`.
    pub evaluations: UniformCalls,
    pub refusal: Option<String>,
}

/// An estimate, not a bound. The anharmonicity of the modes across the path
/// is in none of its parts.
#[derive(Clone, Debug, Default, Serialize)]
pub struct UniformBar {
    pub total: Option<f64>,
    pub next_order: Option<f64>,
    pub continuation: Option<f64>,
    pub orbits: Option<f64>,
    pub numerical: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Formula {
    Uniform,
    Plain,
}

impl Formula {
    fn name(self) -> &'static str {
        match self {
            Self::Uniform => "uniform",
            Self::Plain => "plain",
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Recommendation {
    pub formula: Formula,
    pub ln_kappa: f64,
    /// Estimated error of the approximation, not a bound. `None` when the
    /// uniform rate is missing, because nothing measures the plain one then.
    pub bar: Option<f64>,
    pub reason: String,
}

const CSV_COLUMNS: [&str; 14] = [
    "recommended",
    "recommended_ln_kappa",
    "recommended_bar",
    "recommended_reason",
    "uniform_ln_kappa",
    "uniform_bar",
    "uniform_bar_next_order",
    "uniform_bar_continuation",
    "uniform_bar_orbits",
    "uniform_bar_numerical",
    "uniform_refusal",
    "temperature_ratio",
    "plain_refusal_kind",
    "plain_refusal_reason",
];

/// The CSV header with the columns of this module after the `plain` ones.
pub(super) fn header(plain: impl IntoIterator<Item = &'static str>) -> Vec<&'static str> {
    plain.into_iter().chain(CSV_COLUMNS).collect()
}

/// The cells of one row, in the order of [`header`].
pub(super) fn cells(row: &RateRecord, plain: impl IntoIterator<Item = String>) -> Vec<String> {
    let best = row.recommended.as_ref();
    let uniform = row.uniform.as_ref();
    let bar = uniform.map(|u| u.bar.clone()).unwrap_or_default();
    let refusal = row.plain_refusal.as_ref();
    let own: [String; CSV_COLUMNS.len()] = [
        best.map(|b| b.formula.name().to_string())
            .unwrap_or_default(),
        optional(best.map(|b| b.ln_kappa)),
        optional(best.and_then(|b| b.bar)),
        best.map(|b| b.reason.clone()).unwrap_or_default(),
        optional(uniform.and_then(|u| u.ln_kappa)),
        optional(bar.total),
        optional(bar.next_order),
        optional(bar.continuation),
        optional(bar.orbits),
        optional(bar.numerical),
        uniform.and_then(|u| u.refusal.clone()).unwrap_or_default(),
        optional(uniform.map(|u| u.temperature_ratio)),
        refusal.map(|r| r.kind.clone()).unwrap_or_default(),
        refusal.map(|r| r.reason.clone()).unwrap_or_default(),
    ];
    plain.into_iter().chain(own).collect()
}

/// Run `work` and return its calls beside its result. A surface with its own
/// force counter reports that one, and a failure of the surface wins.
fn counted<P: Pes, T>(
    pes: &mut P,
    monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
    work: impl FnOnce(&mut CountedPes<'_, P>) -> Result<T, SiError>,
) -> (Result<T, SiError>, UniformCalls) {
    let before = monitor(pes);
    let mut surface = CountedPes {
        inner: pes,
        counter: CallCounter::default(),
    };
    let mut result = work(&mut surface);
    let calls = surface.counter;
    let after = monitor(pes);
    if let Some(reason) = after.failure {
        result = Err(SiError::runtime(reason));
    }
    let forces = match (before.force_calls, after.force_calls) {
        (Some(before), Some(after)) => after - before,
        _ => calls.gradient,
    };
    (
        result,
        UniformCalls {
            forces,
            hvps: calls.hessian,
        },
    )
}

/// Put the uniform rate and the recommendation in every row. The plain rows
/// are finished before the first call here, so their values do not depend on
/// it, also on a surface that learns from its calls.
pub(super) fn add_uniform<P: Pes>(
    config: &WorkflowConfig,
    pes: &mut P,
    system: &ColdSystem<'_>,
    options: impl Fn() -> ColdOptions<'static>,
    mut orbits: Vec<Option<ColdRate>>,
    report: &mut WorkflowReport,
    monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
) {
    if !config.uniform || report.command == WorkflowCommand::Orbit {
        return;
    }
    let started = Instant::now();
    let mut summary = CrossoverSummary::default();
    let (beta_c, calls) = counted(pes, monitor, |pes| crossover_beta_of(pes, system));
    summary.evaluations = calls;
    let beta_c = match beta_c {
        Ok(beta_c) => beta_c,
        Err(error) => {
            let reason = error.to_string();
            for row in &mut report.results {
                row.recommended = plain_alone(row, &reason);
            }
            summary.refusal = Some(reason);
            summary.wall_seconds = started.elapsed().as_secs_f64();
            report.crossover = Some(summary);
            return;
        }
    };
    orbits.resize(report.results.len(), None);
    let beta_of =
        |row: &RateRecord| 1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
    let family = report
        .results
        .iter()
        .any(|row| {
            let ratio = beta_of(row) / beta_c;
            ratio < CrossoverFamily::OWN_ORBIT_FROM
                || (row.ln_kappa.is_none() && ratio <= CrossoverFamily::COLDEST)
        })
        .then(|| {
            let (family, calls) = counted(pes, monitor, |pes| {
                CrossoverFamily::new(pes, system, beta_c, &options)
            });
            summary.evaluations.forces += calls.forces;
            summary.evaluations.hvps += calls.hvps;
            family.map_err(|error| error.to_string())
        });
    match &family {
        Some(Ok(family)) => {
            summary.orbits_at = family.orbits.iter().map(|orbit| orbit.ratio).collect();
            summary.failed_orbits = family
                .refused
                .iter()
                .map(|(at, reason)| FailedOrbit {
                    at: *at,
                    reason: reason.clone(),
                })
                .collect();
        }
        Some(Err(reason)) => summary.refusal = Some(reason.clone()),
        None => {}
    }
    for (row, orbit) in report.results.iter_mut().zip(orbits) {
        let beta = beta_of(row);
        let ratio = beta / beta_c;
        summary.temperature_k = Some(row.temperature_k * ratio);
        let mut calls = UniformCalls::default();
        let rate = if ratio >= CrossoverFamily::OWN_ORBIT_FROM && row.ln_kappa.is_some() {
            let (rate, spent) = counted(pes, monitor, |pes| {
                let orbit = match orbit {
                    Some(orbit) => orbit,
                    None => cold_ln_kappa_with_options(pes, system, beta, options())?,
                };
                OwnOrbit::new(pes, system, beta, beta_c, &orbit)?.uniform()
            });
            calls = spent;
            rate.map_err(|error| error.to_string())
        } else {
            match &family {
                Some(Ok(family)) => family.uniform(beta).map_err(|error| error.to_string()),
                Some(Err(reason)) => Err(reason.clone()),
                None => Err(format!(
                    "there is no plain orbit at this temperature, and T/Tc = {:.3} is too far \
                     below the crossover to take it from its neighbours",
                    1.0 / ratio
                )),
            }
        };
        apply(row, rate, ratio, calls);
    }
    summary.wall_seconds = started.elapsed().as_secs_f64();
    report.crossover = Some(summary);
}

fn apply(
    row: &mut RateRecord,
    rate: Result<CrossoverRate, String>,
    ratio: f64,
    calls: UniformCalls,
) {
    let mut summary = UniformSummary {
        temperature_ratio: 1.0 / ratio,
        evaluations: calls,
        ..UniformSummary::default()
    };
    match rate {
        Ok(rate) => {
            summary.ln_kappa = Some(rate.ln_kappa);
            summary.bar = UniformBar {
                total: Some(rate.bar.total()),
                next_order: Some(rate.bar.next_order),
                continuation: Some(rate.bar.continuation),
                orbits: Some(rate.bar.orbits),
                numerical: Some(rate.bar.numerical),
            };
            row.recommended = Some(recommend(row, &rate, ratio));
            if row_is_refused(row.status, row.refusal.is_some()) {
                row.status = "ok";
                row.plain_refusal = row.refusal.take();
            }
        }
        Err(reason) => {
            row.recommended = plain_alone(row, &reason);
            summary.refusal = Some(reason);
        }
    }
    row.uniform = Some(summary);
}

/// The plain rate of a row whose uniform rate was refused for `reason`.
fn plain_alone(row: &RateRecord, reason: &str) -> Option<Recommendation> {
    row.ln_kappa.map(|ln_kappa| Recommendation {
        formula: Formula::Plain,
        ln_kappa,
        bar: None,
        reason: format!(
            "the uniform rate was refused, and nothing here measures the error of the plain one: \
             {reason}"
        ),
    })
}

fn recommend(row: &RateRecord, rate: &CrossoverRate, ratio: f64) -> Recommendation {
    let bar = rate.bar.total();
    let uniform = |reason: String| Recommendation {
        formula: Formula::Uniform,
        ln_kappa: rate.ln_kappa,
        bar: Some(bar),
        reason,
    };
    let Some(plain) = row.ln_kappa else {
        return uniform(if ratio <= 1.0 {
            "the plain rate needs a tunnelling orbit, and there is none at or above the crossover \
             temperature"
                .to_string()
        } else {
            let why = row
                .refusal
                .as_ref()
                .map_or("", |Refusal { reason, .. }| reason);
            format!("the plain rate was refused at this temperature: {why}")
        });
    };
    let gap = (plain - rate.ln_kappa).abs();
    if let Some(expected) = rate.neighbours_plain {
        if !((plain - expected).abs() <= NEIGHBOUR_TOLERANCE) {
            return uniform(format!(
                "the plain rate is wrong here: the orbits next to it give ln kappa = \
                 {expected:.3} for it"
            ));
        }
    }
    if gap > bar {
        return uniform(format!(
            "the plain rate breaks down towards the crossover temperature: it lies {gap:.2} from \
             the uniform one, more than the bar"
        ));
    }
    if gap > SAME_RATE * bar {
        return uniform(format!(
            "it is one formula on both sides of the crossover temperature. The plain rate lies \
             {gap:.2} from it, within the bar"
        ));
    }
    Recommendation {
        formula: Formula::Plain,
        ln_kappa: plain,
        bar: Some(bar + gap),
        reason: format!(
            "far below the crossover temperature the two are the same rate: they differ by \
             {gap:.1e}, less than a tenth of the bar"
        ),
    }
}
