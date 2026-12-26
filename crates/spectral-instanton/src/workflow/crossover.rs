//! The rate that holds through the crossover temperature, beside the plain one.

use std::fmt::Write;
use std::time::Instant;

use serde::Serialize;

use super::saddle::Left;
use super::{
    effective_temperature, integrates_bend, optional, row_is_refused, surface_takes_bend,
    BendEstimate, RateFormula, RateRecord, RateRoute, Refusal, SurfaceSnapshot, WorkflowCommand,
    WorkflowConfig, WorkflowReport, REFUSED_TOO,
};
use crate::bend::NEAR_SPLIT;
use crate::cold::CountedPes;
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
/// Error that the estimate of the bend may have, as a factor, before a rate that
/// needs the integral goes without it. On H + CH4 it was off by less than a tenth
/// from 300 to 120 K.
const ESTIMATE_MARGIN: f64 = 1.5;
/// Largest estimate that is trusted. It grows too slowly for a softer bend: on
/// H + CH4 at 100 K it is 0.40, and the integral gives 0.59.
const ESTIMATE_LIMIT: f64 = 0.3;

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
    /// Whole Hessians of the rgpot engine, which are not among `hvps`.
    pub hessians: Option<u64>,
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
    BendIntegrated,
    RotationIntegrated,
}

impl Formula {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Uniform => "uniform",
            Self::Plain => "plain",
            Self::BendIntegrated => "bend-integrated",
            Self::RotationIntegrated => "rotation-integrated",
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

const CSV_COLUMNS: [&str; 21] = [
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
    "bend_estimate_shift",
    "bend_estimate_refusal",
    "total_forces",
    "total_hvps",
    "total_hessians",
    "total_gradient_equivalents",
    "warning",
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
    let bend = row.bend_estimate.as_ref();
    let calls = row.total_evaluations.as_ref();
    let count = |value: Option<u64>| value.map(|n| n.to_string()).unwrap_or_default();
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
        optional(bend.and_then(|bend| bend.shift)),
        bend.and_then(|bend| bend.refusal.clone())
            .unwrap_or_default(),
        count(calls.map(|calls| calls.forces)),
        count(calls.map(|calls| calls.hvps)),
        count(calls.and_then(|calls| calls.hessians)),
        count(calls.and_then(|calls| calls.gradient_equivalents)),
        row.warning.clone().unwrap_or_default(),
    ];
    plain.into_iter().chain(own).collect()
}

/// Run `work` and return its calls beside its result. A surface with its own
/// force counter reports that one, and a failure of the surface wins.
pub(super) fn counted<P: Pes, T>(
    pes: &mut P,
    monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
    work: impl FnOnce(&mut CountedPes<'_, P>) -> Result<T, SiError>,
) -> (Result<T, SiError>, UniformCalls) {
    let before = monitor(pes);
    let mut surface = CountedPes::new(pes);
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
            hessians: (before.hessians.zip(after.hessians)).map(|(before, after)| after - before),
        },
    )
}

/// The uniform route returns no orbit that this rate could use, so each row
/// would solve the chirped one as well.
fn is_asked(config: &WorkflowConfig) -> bool {
    config
        .uniform
        .unwrap_or(config.route == RateRoute::Chirped && config.surrogate.is_none())
}

/// The formula of a row whose `ln_kappa` is integrated over a soft mode. The
/// uniform one is Gaussian in every mode across the path and does not hold
/// there.
fn integrated_formula(row: &RateRecord) -> Option<Formula> {
    match row.formula? {
        RateFormula::Gaussian => None,
        RateFormula::BendIntegrated => Some(Formula::BendIntegrated),
        RateFormula::RotationIntegrated => Some(Formula::RotationIntegrated),
    }
}

/// `ln κ` integrated over the soft mode of the row, with its formula and bar.
fn over_soft_mode(row: &RateRecord) -> Option<(Formula, f64, f64)> {
    let bend = row.bend.as_ref().map(|bend| {
        let rate = &bend.integrated;
        (Formula::BendIntegrated, rate.ln_kappa, rate.bar.total)
    });
    let turn = row.internal_rotation.as_ref().map(|turn| {
        let rate = &turn.integrated;
        (Formula::RotationIntegrated, rate.ln_kappa, rate.bar.total)
    });
    let (formula, ln_kappa, bar) = bend.or(turn)?;
    Some((formula, ln_kappa?, bar?))
}

/// One `ln κ` of a row with its two errors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Estimate {
    pub ln_kappa: f64,
    /// Estimated error of the approximation and of the calculation. `None`
    /// where nothing measures the approximation.
    pub bar: Option<f64>,
    /// Error of the calculation alone.
    pub numerical: Option<f64>,
}

/// `ln κ` of the row to use. Without a recommendation it is the returned one.
pub(super) fn best(row: &RateRecord) -> Option<Estimate> {
    if row_is_refused(row.status, row.refusal.is_some()) {
        return None;
    }
    let formula = row.recommended.as_ref().map(|best| best.formula);
    let (ln_kappa, numerical) = match (formula, &row.uniform, over_soft_mode(row)) {
        (Some(Formula::Uniform), Some(uniform), _) => (uniform.ln_kappa?, uniform.bar.numerical),
        (Some(formula), _, Some((integrated, ln_kappa, bar))) if formula == integrated => {
            (ln_kappa, Some(bar))
        }
        _ => (row.ln_kappa?, row.stopping_bar.total),
    };
    Some(Estimate {
        ln_kappa,
        bar: row.recommended.as_ref().and_then(|best| best.bar),
        numerical,
    })
}

/// [`best`] where the row recommends it, or where an integrated rate is the
/// only one that holds.
pub(super) fn recommended(row: &RateRecord) -> Option<Estimate> {
    best(row).filter(|_| row.recommended.is_some() || integrated_formula(row).is_some())
}

/// The rate of the single orbit, whatever the row recommends. Its error is its
/// distance from the recommended rate and the error of that one.
pub(super) fn plain(row: &RateRecord) -> Option<Estimate> {
    if row_is_refused(row.status, row.refusal.is_some()) || integrated_formula(row).is_some() {
        return None;
    }
    let ln_kappa = row.ln_kappa?;
    let best = row.recommended.as_ref();
    Some(Estimate {
        ln_kappa,
        bar: best.and_then(|best| Some((ln_kappa - best.ln_kappa).abs() + best.bar?)),
        numerical: row.stopping_bar.total,
    })
}

/// Put the uniform rate and the recommendation in every row, without the rate
/// integrated over a soft mode, which [`settle`] adds. The plain rows are
/// finished before the first call here, so their values do not depend on it,
/// also on a surface that learns from its calls.
#[allow(clippy::too_many_arguments)]
pub(super) fn add_uniform<P: Pes>(
    config: &WorkflowConfig,
    pes: &mut P,
    system: &ColdSystem<'_>,
    left: &Left,
    options: impl Fn() -> ColdOptions<'static>,
    mut orbits: Vec<Option<ColdRate>>,
    report: &mut WorkflowReport,
    monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
) {
    if !is_asked(config) || report.command == WorkflowCommand::Orbit {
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
        .filter(|row| integrated_formula(row).is_none())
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
            let hessians = summary.evaluations.hessians.zip(calls.hessians);
            summary.evaluations.hessians = hessians.map(|(before, more)| before + more);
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
        let mut calls = UniformCalls {
            hessians: summary.evaluations.hessians.map(|_| 0),
            ..UniformCalls::default()
        };
        let rate = if integrated_formula(row).is_some() {
            Err(
                "the plain orbit is unstable against the integrated mode at this temperature"
                    .to_string(),
            )
        } else if ratio >= CrossoverFamily::OWN_ORBIT_FROM && row.ln_kappa.is_some() {
            let products = row.stopping_bar.products.unwrap_or(0.0);
            let (rate, spent) = counted(pes, monitor, |pes| {
                let orbit = match orbit {
                    Some(mut orbit) => {
                        orbit.bar += products;
                        orbit
                    }
                    None => cold_ln_kappa_with_options(pes, system, beta, options())?,
                };
                OwnOrbit::new(pes, system, beta, beta_c, &orbit)?.uniform()
            });
            calls = spent;
            rate.map_err(|error| error.to_string())
        } else {
            match &family {
                Some(Ok(family)) => family
                    .uniform(beta)
                    .and_then(|mut rate| {
                        rate.bar.numerical += left.error(beta)?;
                        Ok(rate)
                    })
                    .map_err(|error| error.to_string()),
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

/// Largest distance of the plain rate from the one over a soft mode at which the
/// row still recommends the plain one.
fn allowed(best: Option<&Recommendation>) -> f64 {
    best.and_then(|best| best.bar)
        .unwrap_or(NEIGHBOUR_TOLERANCE)
}

/// Whether the recommendation can change with the rate integrated over the bend.
/// Only a plain rate is replaced by that one. An estimate that was refused
/// counts as a soft bend.
pub(super) fn needs_bend(row: &RateRecord) -> bool {
    let best = row.recommended.as_ref();
    let plain = best.is_some_and(|best| best.formula == Formula::Plain);
    let estimate = row.bend_estimate.as_ref();
    plain && estimate.is_some_and(|bend| !stays_within(bend, allowed(best) / ESTIMATE_MARGIN))
}

/// Whether the bend moves the rate by no more than `allowed`, by its estimate.
fn stays_within(bend: &BendEstimate, allowed: f64) -> bool {
    bend.shift
        .is_some_and(|shift| shift.abs() <= allowed.min(ESTIMATE_LIMIT))
}

/// Finish the recommendation of a row whose integrals are done, and its warning.
pub(super) fn settle(config: &WorkflowConfig, row: &mut RateRecord) {
    if let Some(best) = row.recommended.take() {
        let mut best = or_integrated(row, best);
        let skipped = row.bend_estimate.as_ref().filter(|_| row.bend.is_none());
        let shift = skipped.and_then(|bend| bend.shift);
        if let (Formula::Plain, Some(shift)) = (best.formula, shift) {
            let _ = write!(
                best.reason,
                ". The bend is not integrated, because that changes ln kappa by only about \
                 {shift:.2} here; bend_integral = true gives that rate"
            );
        }
        row.recommended = Some(best);
    }
    row.warning = soft_mode_warning(config, row);
}

/// Both the plain and the uniform rate diverge where a mode across the orbit
/// softens to zero. The rate integrated over that mode replaces a plain one
/// that lies further from it than its bar, or than [`NEIGHBOUR_TOLERANCE`] where
/// the plain one has no bar.
fn or_integrated(row: &RateRecord, best: Recommendation) -> Recommendation {
    let (Formula::Plain, Some((formula, ln_kappa, own))) = (best.formula, over_soft_mode(row))
    else {
        return best;
    };
    let gap = (ln_kappa - best.ln_kappa).abs();
    if gap <= allowed(Some(&best)) {
        return best;
    }
    Recommendation {
        formula,
        ln_kappa,
        bar: best.bar.map(|bar| bar + own),
        reason: format!(
            "a mode across the orbit is soft here: the plain rate lies {gap:.2} from the one \
             integrated over that mode{}",
            match best.bar {
                Some(_) => ", more than the bar".to_string(),
                None => format!(". Nothing measures the rest of the error: {}", best.reason),
            }
        ),
    }
}

/// What can make the rate of the row wrong by more than its bar. The plain and
/// the uniform rate diverge at a soft mode across the orbit, and without a rate
/// integrated over that mode nothing shows whether they do. At and above the
/// crossover there is no orbit with such a mode.
fn soft_mode_warning(config: &WorkflowConfig, row: &RateRecord) -> Option<String> {
    let colder = |uniform: &UniformSummary| uniform.temperature_ratio < 1.0;
    let below = row.ln_kappa.is_some() || row.uniform.as_ref().is_some_and(colder);
    if !below || !config.system.molecule || over_soft_mode(row).is_some() {
        return None;
    }
    best(row)?;
    if let Some(bend) = row.bend_estimate.as_ref().filter(|_| row.bend.is_none()) {
        return left_out(bend, allowed(row.recommended.as_ref()));
    }
    let (mode, wanted, refusal) = if config.internal_rotation.is_some() {
        let turn = row.internal_rotation.as_ref();
        let refusal = turn.and_then(|turn| turn.refusal.as_deref());
        ("internal rotation", true, refusal)
    } else {
        let bend = row.bend.as_ref();
        let refusal = bend.and_then(|bend| bend.refusal.as_deref());
        ("bend of the orbit", integrates_bend(config), refusal)
    };
    // The refusal of an integral in place of the plain rate stands behind that
    // of the plain rate.
    let refusal = refusal.or_else(|| {
        let (_, reason) = row.plain_refusal.as_ref()?.reason.split_once(REFUSED_TOO)?;
        Some(reason)
    });
    if let Some(reason) = refusal.filter(|reason| reason.contains(NEAR_SPLIT)) {
        let colder = if config.internal_rotation.is_some() && config.route == RateRoute::Uniform {
            ". Below that temperature use route = \"chirped\", which integrates over the rotation there"
        } else {
            ""
        };
        return Some(format!(
            "this rate is too high: it diverges where the orbit splits, and this temperature is \
             close to that. The rate integrated over the {mode} was refused: {reason}. The bar \
             does not contain this error. Use a temperature further away{colder}"
        ));
    }
    let missing = match refusal {
        Some(reason) => format!("was refused: {reason}"),
        None if wanted => "needs the plain orbit, which was refused".to_string(),
        None if config.surrogate.is_some() => {
            "is not computed with [surrogate] (bend_integral = true gives it without that table)"
                .to_string()
        }
        None if surface_takes_bend(&config.pes) => {
            "is not computed (bend_integral = true gives it for a free nonlinear molecule whose \
             straight orbit has a threefold axis)"
                .to_string()
        }
        None => "is not available on this surface".to_string(),
    };
    Some(format!(
        "a soft {mode} would not show: the rate integrated over it {missing}. Where it is soft \
         this rate is too high, without limit towards the temperature where the orbit splits, and \
         the bar does not contain that"
    ))
}

/// The warning of a row whose bend was not integrated because the recommended
/// rate would not change.
fn left_out(bend: &BendEstimate, allowed: f64) -> Option<String> {
    if stays_within(bend, allowed) {
        return None;
    }
    let what = match (bend.shift, &bend.refusal) {
        (Some(shift), _) => format!(
            "is soft and is not integrated. That would {} ln kappa by about {:.2} or more",
            if shift < 0.0 { "lower" } else { "raise" },
            shift.abs()
        ),
        (None, refusal) => format!(
            "may be soft and is not integrated, and the estimate of what that would change was \
             refused: {}",
            refusal.as_deref().unwrap_or("")
        ),
    };
    Some(format!(
        "the bend of the orbit {what}. The bar does not contain this. bend_integral = true gives \
         the rate integrated over the bend"
    ))
}

/// The rate of a row whose uniform rate was refused for `reason`.
fn plain_alone(row: &RateRecord, reason: &str) -> Option<Recommendation> {
    if let Some(formula) = integrated_formula(row) {
        return row.ln_kappa.map(|ln_kappa| Recommendation {
            formula,
            ln_kappa,
            bar: None,
            reason: "the plain orbit is unstable against a soft mode, so only the rate integrated \
                     over that mode is left. Nothing here measures the rest of its error"
                .to_string(),
        });
    }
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

#[cfg(test)]
mod tests {
    use super::super::{refused, BendSummary, RotationSummary};
    use super::*;

    fn row(plain: f64, integrated: f64) -> RateRecord {
        let mut row = refused(60.0, SiError::runtime("none"), Instant::now());
        row.status = "ok";
        row.refusal = None;
        row.formula = Some(RateFormula::Gaussian);
        row.ln_kappa = Some(plain);
        let mut bend = BendSummary::default();
        bend.integrated.ln_kappa = Some(integrated);
        bend.integrated.bar.total = Some(0.01);
        row.bend = Some(bend);
        row
    }

    fn best(formula: Formula, ln_kappa: f64) -> Recommendation {
        Recommendation {
            formula,
            ln_kappa,
            bar: Some(0.1),
            reason: String::new(),
        }
    }

    #[test]
    fn a_soft_bend_replaces_the_plain_rate_it_leaves_behind() {
        let near = or_integrated(&row(80.0, 79.95), best(Formula::Plain, 80.0));
        assert_eq!((near.formula, near.ln_kappa), (Formula::Plain, 80.0));
        let soft = or_integrated(&row(80.0, 78.0), best(Formula::Plain, 80.0));
        assert_eq!(
            (soft.formula, soft.ln_kappa),
            (Formula::BendIntegrated, 78.0)
        );
        assert!((soft.bar.expect("bar") - 0.11).abs() < 1.0e-15);
        let alone = |integrated| {
            let row = row(80.0, integrated);
            or_integrated(&row, plain_alone(&row, "why").expect("rate"))
        };
        assert_eq!(alone(79.95).formula, Formula::Plain);
        let soft = alone(78.0);
        assert_eq!((soft.formula, soft.bar), (Formula::BendIntegrated, None));
        assert!(soft.reason.contains("why"), "{}", soft.reason);
        // The integral corrects the bend, not the crossover.
        let hot = or_integrated(&row(2.0, 1.0), best(Formula::Uniform, 1.5));
        assert_eq!((hot.formula, hot.ln_kappa), (Formula::Uniform, 1.5));
    }

    #[test]
    fn the_bend_is_integrated_only_where_the_estimate_says_it_matters() {
        let config: WorkflowConfig = toml::from_str(
            r#"
                temperatures = [60.0]
                [system]
                name = "bend"
                molecule = true
                [pes]
                kind = "cbe"
                library = "libcbe.so"
            "#,
        )
        .expect("config");
        let estimated = |shift: Option<f64>, formula, bar| {
            let mut row = row(80.0, 78.0);
            row.bend = None;
            row.bend_estimate = Some(BendEstimate {
                shift,
                refusal: shift.is_none().then(|| "lost".to_string()),
                ..BendEstimate::default()
            });
            row.uniform = Some(UniformSummary {
                ln_kappa: Some(80.0),
                temperature_ratio: 0.5,
                ..UniformSummary::default()
            });
            row.recommended = Some(Recommendation {
                bar,
                ..best(formula, 80.0)
            });
            row
        };
        let plain = |shift, bar| needs_bend(&estimated(shift, Formula::Plain, bar));
        assert!(!plain(Some(-0.19), Some(0.3)));
        assert!(plain(Some(-0.21), Some(0.3)));
        assert!(plain(Some(0.21), Some(0.3)));
        assert!(plain(None, Some(0.3)));
        // The estimate is not trusted there, whatever the bar.
        assert!(plain(Some(-0.31), Some(9.0)));
        // Without a bar the plain rate may be off by the tolerance.
        assert!(!plain(Some(-0.06), None) && plain(Some(-0.07), None));
        // The integral never replaces a uniform rate.
        assert!(!needs_bend(&estimated(None, Formula::Uniform, Some(0.3))));

        let settled = |shift, formula| {
            let mut row = estimated(shift, formula, Some(0.3));
            settle(&config, &mut row);
            (row.recommended.expect("rate").reason, row.warning)
        };
        let (reason, warning) = settled(Some(-0.1), Formula::Plain);
        assert!(reason.contains("bend_integral = true"), "{reason}");
        assert!(warning.is_none());
        let (reason, warning) = settled(Some(-0.1), Formula::Uniform);
        assert!(reason.is_empty() && warning.is_none(), "{reason}");
        for shift in [Some(-0.31), None] {
            let warning = settled(shift, Formula::Uniform).1.expect("a soft bend");
            assert!(warning.contains("not integrated"), "{warning}");
            assert!(warning.contains("bend_integral = true gives"), "{warning}");
        }
    }

    #[test]
    fn a_missing_integral_is_named_beside_the_rate() {
        let config = |settings: &str| -> WorkflowConfig {
            toml::from_str(&format!(
                r#"
                    temperatures = [60.0]
                    {settings}
                    [system]
                    name = "bend"
                    molecule = true
                    [pes]
                    kind = "cbe"
                    library = "libcbe.so"
                "#
            ))
            .expect("config")
        };
        let with = |bend: Option<BendSummary>, turn: Option<RotationSummary>| {
            let mut row = row(80.0, 78.0);
            row.bend = bend;
            row.internal_rotation = turn;
            row
        };
        let warning = |settings: &str, row: &RateRecord| soft_mode_warning(&config(settings), row);
        for off in ["bend_integral = false", "route = \"uniform\""] {
            let text = warning(off, &with(None, None)).expect("off");
            assert!(
                text.contains("bend_integral = true gives it for a free nonlinear molecule"),
                "{text}"
            );
        }
        let process = "[surrogate]\nlibrary = \"libgpridge.so\"";
        let text = warning(process, &with(None, None)).expect("off");
        assert!(text.contains("is not computed with [surrogate]"), "{text}");
        let refused = with(Some(BendSummary::refused("no path".to_string())), None);
        let text = warning("", &refused).expect("refused");
        assert!(text.contains("was refused: no path"), "{text}");
        assert!(warning("", &row(80.0, 78.0)).is_none());

        // No plain orbit: the uniform rate tells the side of the crossover.
        let mut lost = with(None, None);
        lost.ln_kappa = None;
        let ratio = |temperature_ratio| UniformSummary {
            ln_kappa: Some(1.0),
            temperature_ratio,
            ..UniformSummary::default()
        };
        lost.recommended = Some(best(Formula::Uniform, 1.0));
        lost.uniform = Some(ratio(0.9));
        let text = warning("", &lost).expect("no orbit");
        assert!(text.contains("needs the plain orbit"), "{text}");
        lost.uniform = Some(ratio(1.1));
        assert!(warning("", &lost).is_none());

        // The integral of a row that the uniform rate rescued was refused too.
        lost.uniform = Some(ratio(0.9));
        lost.plain_refusal = Some(Refusal {
            kind: "morse-index".to_string(),
            reason: format!("index 3; the rate{REFUSED_TOO}{NEAR_SPLIT} the split"),
        });
        let text = warning("", &lost).expect("a refused integral");
        assert!(text.contains("diverges"), "{text}");
        assert!(!text.contains("index 3"), "{text}");

        let turn = |route: &str| {
            format!(
                "route = \"{route}\"\nbend_integral = false\n[internal_rotation]\n\
                 axis = [0, 1]\nrotor = [2]\nframe = [3]\n"
            )
        };
        let refused = with(None, Some(RotationSummary::refused("no turn")));
        let text = warning(&turn("uniform"), &refused).expect("refused");
        assert!(text.contains("soft internal rotation"), "{text}");
        assert!(!text.contains("chirped"), "{text}");
        let split = format!("{NEAR_SPLIT} the split");
        let split = with(None, Some(RotationSummary::refused(split)));
        let text = warning(&turn("uniform"), &split).expect("near the split");
        assert!(text.contains("diverges"), "{text}");
        assert!(text.contains("use route = \"chirped\""), "{text}");
        let text = warning(&turn("chirped"), &split).expect("near the split");
        assert!(
            text.contains("diverges") && !text.contains("chirped"),
            "{text}"
        );
        let mut integrated = RotationSummary::default();
        integrated.integrated.ln_kappa = Some(78.0);
        integrated.integrated.bar.total = Some(0.02);
        assert!(warning(&turn("uniform"), &with(None, Some(integrated))).is_none());
    }

    #[test]
    fn a_bend_integrated_row_is_recommended_under_its_own_name() {
        let mut row = row(88.0, 88.0);
        row.formula = Some(RateFormula::BendIntegrated);
        row.stopping_bar.total = Some(0.01);
        let best = plain_alone(&row, "unused").expect("rate");
        assert_eq!(best.formula, Formula::BendIntegrated);
        assert_eq!((best.ln_kappa, best.bar), (88.0, None));
        assert!(best.reason.contains("Nothing here measures"));
        for recommendation in [Some(best), None] {
            row.recommended = recommendation;
            let integral = Estimate {
                ln_kappa: 88.0,
                bar: None,
                numerical: Some(0.01),
            };
            assert_eq!(recommended(&row), Some(integral));
            assert_eq!(plain(&row), None);
        }
    }

    #[test]
    fn the_plain_rate_carries_its_distance_from_the_recommended_one() {
        let mut row = row(2.0, 2.0);
        row.stopping_bar.total = Some(1.0e-5);
        let bar = |row: &RateRecord| {
            let plain = plain(row).expect("a plain rate");
            assert_eq!((plain.ln_kappa, plain.numerical), (2.0, Some(1.0e-5)));
            plain.bar
        };
        assert_eq!(bar(&row), None);
        assert_eq!(recommended(&row), None);
        row.recommended = Some(best(Formula::Uniform, 1.5));
        assert!((bar(&row).expect("bar") - 0.6).abs() < 1.0e-15);
        row.recommended = Some(best(Formula::Plain, 2.0));
        assert_eq!(bar(&row), Some(0.1));
        assert_eq!(recommended(&row), plain(&row));
        row.recommended.as_mut().expect("plain").bar = None;
        assert_eq!(bar(&row), None);
        row.ln_kappa = None;
        assert_eq!(plain(&row), None);
    }

    #[test]
    fn a_soft_rotation_is_read_from_its_own_integral() {
        let mut row = row(80.0, 80.0);
        row.bend = None;
        let mut turn = RotationSummary::default();
        turn.integrated.ln_kappa = Some(78.0);
        turn.integrated.bar.total = Some(0.02);
        row.internal_rotation = Some(turn);
        row.stopping_bar.total = Some(1.0e-5);
        row.recommended = Some(or_integrated(&row, best(Formula::Plain, 80.0)));
        let formula = row.recommended.as_ref().map(|best| best.formula);
        assert_eq!(formula, Some(Formula::RotationIntegrated));
        let read = super::best(&row).expect("a rate");
        assert_eq!((read.ln_kappa, read.numerical), (78.0, Some(0.02)));
        assert!((read.bar.expect("bar") - 0.12).abs() < 1.0e-15);
        let left = plain(&row).and_then(|plain| plain.bar).expect("bar");
        assert!((left - 2.12).abs() < 1.0e-12);

        row.recommended = Some(best(Formula::Plain, 80.0));
        let read = super::best(&row).expect("a rate");
        assert_eq!((read.ln_kappa, read.numerical), (80.0, Some(1.0e-5)));
    }
}
