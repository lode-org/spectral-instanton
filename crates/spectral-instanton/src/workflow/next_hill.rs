//! The orbit over the next hill in a row whose own orbit ends in a dip too shallow for a
//! level.

use super::crossover::{counted, UniformCalls};
use super::{cold_options, NextHillSummary, RateRecord, SurfaceSnapshot, WorkflowConfig};
use crate::next_hill::{below_from, ends_in_a_dip, look as look_behind, Behind, LEAST_BAR, MOST_BAR};
use crate::step_error::Orbit;
use crate::{ColdRate, ColdSystem, Pes};

/// What lies behind the dip on either side of the saddle. It is the same for all rows.
#[derive(Default)]
pub(super) struct Seen {
    sides: Vec<(Vec<f64>, Result<Behind, String>)>,
}

impl Seen {
    fn known(&self, tip: &[f64], x_ts: &[f64]) -> Option<&Result<Behind, String>> {
        let same = |other: &[f64]| {
            let part = (tip.iter().zip(other).zip(x_ts)).map(|((a, b), x)| (a - x) * (b - x));
            part.sum::<f64>() > 0.0
        };
        (self.sides.iter()).find_map(|(tip, behind)| same(tip).then_some(behind))
    }
}

/// The integral over a soft mode starts from the orbit that ends in the dip.
pub(super) const NO_INTEGRAL: &str =
    "the run integrates over a soft mode, and that integral is known only for the orbit that ends \
     in the dip";

/// `None` where the orbit of the row stands: it ends in no dip, or in a real well.
/// Otherwise the row has the orbit over both hills, or is uncertain. `rate` has the action
/// and `ln κ` of the orbit, where it has a rate. With a reason in `stays` the path is not
/// crossed.
#[allow(clippy::too_many_arguments)]
pub(super) fn look<P: Pes>(
    config: &WorkflowConfig,
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    (small, rate): (&Orbit, Option<(f64, f64)>),
    stays: Option<&str>,
    seen: &mut Seen,
    monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
) -> Option<(NextHillSummary, Option<(ColdRate, Orbit)>)> {
    let (ends, asked) = match rate {
        Some((action, _)) => {
            let below = |_: &[f64]| below_from(small, system.masses, beta, action);
            let ends = ends_in_a_dip(small, system.masses, beta, below);
            (ends, UniformCalls::default())
        }
        None => counted(pes, monitor, |pes| {
            ends_in_a_dip(small, system.masses, beta, |end| {
                let at = pes.try_evaluate(end, 1, end.len(), 0)?;
                let energy = at.energy.first().copied().unwrap_or(f64::NAN);
                Ok(system.e_ts - energy)
            })
        }),
    };
    let ends = ends.ok()??;
    let mut summary = NextHillSummary {
        ln_kappa_to_the_dip: rate.map(|(_, ln_kappa)| ln_kappa),
        evaluations: asked,
        ..NextHillSummary::default()
    };
    let sum = |a: UniformCalls, b: UniformCalls| UniformCalls {
        forces: a.forces + b.forces,
        hvps: a.hvps + b.hvps,
        hessians: a
            .hessians
            .zip(b.hessians)
            .map(|(a, b)| a + b)
            .or(b.hessians),
    };
    if seen.known(&ends.tip, system.x_ts).is_none() {
        let (behind, calls) = counted(pes, monitor, |pes| look_behind(pes, system, &ends));
        summary.evaluations = sum(asked, calls);
        let behind = behind.map_err(|error| error.to_string());
        seen.sides.push((ends.tip.clone(), behind));
    }
    let hills = match seen.known(&ends.tip, system.x_ts)? {
        Ok(Behind::Well) => return None,
        Ok(Behind::Resonance { depth, level }) => {
            summary.dip_depth = Some(*depth);
            summary.dip_level = Some(*level);
            summary.refusal = Some(
                "the lowest level of the dip lies close to the top of the saddle, so that it is \
                 neither a well nor nothing"
                    .to_string(),
            );
            return Some((summary, None));
        }
        Ok(Behind::Hills(hills)) => hills,
        Err(reason) => {
            summary.refusal = Some(reason.clone());
            return Some((summary, None));
        }
    };
    summary.dip_depth = Some(hills.dip_depth);
    summary.dip_level = Some(hills.level);
    summary.height = Some(hills.next_hill);
    if let Some(reason) = stays {
        summary.refusal = Some(reason.to_string());
        return Some((summary, None));
    }
    let mut over = None;
    let (crossed, calls) = counted(pes, monitor, |pes| {
        hills.rate(
            pes,
            system,
            beta,
            cold_options(config),
            |coeff, k_count, map| {
                over = Some(Orbit::new(coeff, k_count, map));
                Ok(())
            },
        )
    });
    let looked = summary.evaluations;
    summary.evaluations = sum(looked, calls);
    let (crossed, over) = match (crossed, over) {
        (Ok(crossed), Some(over)) => (crossed, over),
        (Err(error), _) => {
            summary.refusal = Some(error.to_string());
            return Some((summary, None));
        }
        (Ok(_), None) => return Some((summary, None)),
    };
    summary.wave = Some(crossed.wave);
    if rate.is_some_and(|(action, _)| crossed.rate.action >= action) {
        summary.refusal = Some(
            "the orbit over both hills has a higher action than the one that ends in the dip"
                .to_string(),
        );
        return Some((summary, None));
    }
    let bar = LEAST_BAR + crossed.wave.abs();
    if !(bar + crossed.rate.bar <= MOST_BAR) {
        summary.refusal = Some(format!(
            "the bar of the orbit over both hills is {:.2}",
            bar + crossed.rate.bar
        ));
        return Some((summary, None));
    }
    // The row counts what its own rate takes.
    summary.evaluations = looked;
    summary.crossed = true;
    summary.bar = Some(bar);
    Some((summary, Some((crossed.rate, over))))
}

/// The bar of a row with the orbit over both hills, for what that orbit leaves out.
pub(super) fn bar(row: &RateRecord) -> Option<f64> {
    row.next_hill.as_ref().filter(|hill| hill.crossed)?.bar
}

/// Why the rate of a row whose orbit ends in the dip is wrong by an unknown amount.
pub(super) fn missing(row: &RateRecord) -> Option<String> {
    let hill = row.next_hill.as_ref().filter(|hill| !hill.crossed)?;
    let reason = hill.refusal.as_deref().unwrap_or("it was not found");
    Some(format!(
        "it can be far too low, because the orbit ends in a shallow dip beside the saddle. The \
         path rises again behind it, and the atoms tunnel through both hills at once. There is no \
         rate for that: {reason}"
    ))
}
