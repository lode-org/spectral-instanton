//! The energies behind the rates of the rows with a bend, where one temperature does
//! not show them.

use serde::Serialize;

use super::crossover::{counted, Formula, UniformCalls, ESTIMATE_LIMIT, SAME_RATE_WITHIN};
use super::{BendBarSummary, RateRecord, SurfaceSnapshot, UNCERTAIN};
use crate::bend::{Family, Size, Spectrum};
use crate::step_error::Orbit;
use crate::{ColdSystem, Pes, SiError, KB_DEFAULT};

/// The rate as an integral over the energies at each bend, in place of a Gaussian of
/// energies about those of the orbit.
#[derive(Clone, Debug, Default, Serialize)]
pub struct EnergyIntegral {
    /// Change of the plain `ln κ` by the energies of the straight orbits alone. It
    /// decides whether the energies are integrated.
    pub size: Option<f64>,
    /// Change of `bend.integrated.ln_kappa` by the energies at each bend.
    pub shift: Option<f64>,
    /// Part of `bend.integrated.bar` for it. It has the largest change when one
    /// temperature is left out, and what lies beyond the energies and the bends.
    pub bar: Option<f64>,
    /// Temperatures of the orbits behind `shift`.
    pub temperatures_k: Vec<f64>,
    /// Beyond `evaluations` of the row and those of `bend`. Later rows use the same
    /// orbits.
    pub evaluations: UniformCalls,
    /// Why there is no `size` or no `shift`.
    pub refusal: Option<String>,
    #[serde(skip)]
    pub(crate) spectrum: Option<Spectrum>,
}

pub(super) const CSV_COLUMNS: [&str; 6] = [
    "energy_integral_size",
    "energy_integral_shift",
    "energy_integral_bar",
    "energy_integral_refusal",
    "bend_bar_energy_integral",
    "bend_bar_fold",
];

pub(super) fn cells(row: &RateRecord) -> [String; CSV_COLUMNS.len()] {
    let found = row.energy_integral.as_ref();
    let of = |read: fn(&EnergyIntegral) -> Option<f64>| super::optional(found.and_then(read));
    let part = |read: fn(&BendBarSummary) -> Option<f64>| {
        super::optional((row.bend.as_ref()).and_then(|bend| read(&bend.integrated.bar)))
    };
    [
        of(|found| found.size),
        of(|found| found.shift),
        of(|found| found.bar),
        (found.and_then(|found| found.refusal.clone())).unwrap_or_default(),
        part(|bar| bar.energy_integral),
        part(|bar| bar.fold),
    ]
}

/// The orbits of the other temperatures, for all rows of a run.
#[derive(Default)]
pub(super) struct Families(Vec<Family>);

impl Families {
    fn of<P: Pes>(
        &mut self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
    ) -> Result<&mut Family, SiError> {
        let found = match self.0.iter().position(|family| family.holds(beta)) {
            Some(found) => found,
            None => {
                self.0.push(Family::new(pes, system, beta)?);
                self.0.len() - 1
            }
        };
        Ok(&mut self.0[found])
    }

    /// Compare the Gaussian of energies behind the plain rate of `row` with those of the
    /// straight orbits. Returns what an integral over the energies needs, where it is worth
    /// it. It replaces the plain rate only.
    pub(super) fn look<P: Pes>(
        &mut self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        orbit: &Orbit,
        kelvin: f64,
        row: &mut RateRecord,
        monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
    ) -> Option<Size> {
        let (plain, ln_kappa) = plain_rate(row)?;
        // The rings behind the size are those of the bend.
        crate::bend::require_molecule(system).ok()?;
        let beta = 1.0 / (KB_DEFAULT * kelvin);
        let (size, evaluations) = counted(pes, monitor, |pes| {
            let family = self.of(pes, system, beta)?;
            family.size(pes, system, beta, orbit, ln_kappa)
        });
        let mut found = EnergyIntegral {
            evaluations,
            ..EnergyIntegral::default()
        };
        match &size {
            Ok(size) => found.size = Some(size.shift),
            Err(error) => found.refusal = Some(error.to_string()),
        }
        row.energy_integral = Some(found);
        size.ok()
            .filter(|size| plain && size.shift.abs() > ESTIMATE_LIMIT)
    }

    /// Put the integral over the energies at each bend into the integrated rate of `row`.
    pub(super) fn integrate<P: Pes>(
        &mut self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        kelvin: f64,
        size: Size,
        row: &mut RateRecord,
        monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
    ) {
        let (Some(bend), Some(found)) = (&mut row.bend, &mut row.energy_integral) else {
            return;
        };
        let (Some(ln_kappa), Some(pair)) = (bend.integrated.ln_kappa, &bend.pair) else {
            found.refusal = bend.refusal.clone();
            return;
        };
        let beta = 1.0 / (KB_DEFAULT * kelvin);
        let (integral, calls) = counted(pes, monitor, |pes| {
            let family = self.of(pes, system, beta)?;
            family.integrate(pes, system, beta, pair, size.zero)
        });
        found.evaluations.add(calls);
        let integral = match integral {
            Ok(integral) => integral,
            Err(error) => {
                found.refusal = Some(error.to_string());
                return;
            }
        };
        let new = integral.log_kappa + bend.beads_shift;
        found.shift = Some(new - ln_kappa);
        found.bar = Some(integral.bar);
        found.temperatures_k = (integral.betas.iter())
            .map(|beta| 1.0 / (KB_DEFAULT * beta))
            .collect();
        found.spectrum = Some(integral.spectrum);
        bend.integrated.ln_kappa = Some(new);
        bend.integrated.bar.energy_integral = found.bar;
        if let Some(total) = &mut bend.integrated.bar.total {
            *total += integral.bar;
        }
    }
}

/// Say in `row` that its energies were not looked at, where [`Families::look`] would have.
pub(super) fn leave_out(row: &mut RateRecord) {
    if plain_rate(row).is_some() {
        row.energy_integral = Some(EnergyIntegral {
            refusal: Some(format!(
                "{}, so the orbits of other temperatures were not looked for",
                crate::bend::NO_PAIR
            )),
            ..EnergyIntegral::default()
        });
    }
}

/// The plain `ln κ` of `row` where the recommended rate rests on it, or is the uniform
/// one and as good as the same. The first says which.
fn plain_rate(row: &RateRecord) -> Option<(bool, f64)> {
    let (best, ln_kappa) = (row.recommended.as_ref()?, row.ln_kappa?);
    let plain = best.formula == Formula::Plain;
    let same =
        best.formula == Formula::Uniform && (best.ln_kappa - ln_kappa).abs() <= SAME_RATE_WITHIN;
    (plain || same).then_some((plain, ln_kappa))
}

/// Say what the energies did to the recommended rate of each row. Where they are not
/// integrated the bar takes what the straight orbits show, and a row whose orbits do
/// not show it is not `ok`.
pub(super) fn charge(rows: &mut [RateRecord]) {
    for row in rows {
        charge_fold(row);
        let Some(found) = &row.energy_integral else {
            continue;
        };
        let level = row.reactant_level.as_ref().and_then(|level| level.shift);
        let Some(best) = &mut row.recommended else {
            continue;
        };
        if let Some(shift) = found.shift {
            let bent = matches!(
                best.formula,
                Formula::BendIntegrated | Formula::BendIntegratedFromReactantLevel
            );
            if bent {
                best.reason.push_str(&format!(
                    ". The energies at which it reacts are integrated at each bend, which moves \
                     ln kappa by {shift:.2}"
                ));
            }
            continue;
        }
        // That integral over the energies stands in the rate already.
        if level.is_some_and(|shift| shift != 0.0) {
            continue;
        }
        let Some(size) = found.size else {
            let why = found.refusal.clone().unwrap_or_default();
            if row.status == "ok" {
                row.status = UNCERTAIN;
            }
            row.warn(&format!(
                "the rate has a normal distribution of energies about that of the orbit, and \
                 nothing measures what that leaves out, so the bar does not contain it: {why}"
            ));
            continue;
        };
        if let Some(bar) = &mut best.bar {
            *bar += size.abs();
            best.reason.push_str(&format!(
                ". The bar contains what the energies of the orbits at other temperatures would \
                 change ln kappa by, {size:.2}"
            ));
        }
        if size.abs() > ESTIMATE_LIMIT {
            let why = match &found.refusal {
                Some(why) => format!("They could not be integrated at each bend: {why}"),
                None => "They are integrated at each bend only for the plain rate".to_string(),
            };
            row.warn(&format!(
                "the energies at which this rate reacts are no normal distribution about that of \
                 the orbit. The straight orbits of other temperatures move ln kappa by {size:.2} \
                 for that. {why}"
            ));
        }
    }
}

/// Before a fold two rings have the same bend, and the integral has one of them. Their
/// orbits are the ones whose energies are compared, so a bar with a part for the energies
/// holds this already. Any other one gets how far the second ring would move the rate.
fn charge_fold(row: &mut RateRecord) {
    let level = (row.reactant_level.as_ref())
        .and_then(|level| level.shift)
        .is_some_and(|shift| shift != 0.0);
    let held = (row.energy_integral.as_ref())
        .is_some_and(|found| found.shift.is_some() || (found.size.is_some() && !level));
    let Some(bend) = row.bend.as_mut().filter(|bend| bend.fold > 0.0 && !held) else {
        return;
    };
    let fold = bend.fold;
    bend.integrated.bar.fold = Some(fold);
    if let Some(total) = &mut bend.integrated.bar.total {
        *total += fold;
    }
    if let Some(best) = &mut row.recommended {
        if let Some(bar) = &mut best.bar {
            *bar += fold;
            best.reason.push_str(&format!(
                ". Two orbits have the same bend in a part of the integral over the bend. The bar \
                 contains how far the other one would move ln kappa, {fold:.2}"
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::crossover::tests::row;
    use super::super::reactant_level::LevelSummary;
    use super::super::{BendSummary, Recommendation};
    use super::*;

    fn charged(formula: Formula, found: EnergyIntegral) -> RateRecord {
        let mut row = row(10.0, 10.0);
        row.recommended = Some(Recommendation {
            formula,
            ln_kappa: 10.0,
            bar: Some(0.4),
            reason: "why".to_string(),
            zero_point_push: 0.0,
            numerical: 0.0,
        });
        row.energy_integral = Some(found);
        charge(std::slice::from_mut(&mut row));
        row
    }

    fn refused(size: Option<f64>) -> EnergyIntegral {
        EnergyIntegral {
            size,
            refusal: Some("an end is open".to_string()),
            ..EnergyIntegral::default()
        }
    }

    #[test]
    fn energies_that_are_not_integrated_widen_the_bar() {
        for (formula, size, bar) in [
            (Formula::BendIntegrated, -0.5, 0.9),
            (Formula::Plain, 0.2, 0.6),
        ] {
            let row = charged(formula, refused(Some(size)));
            let best = row.recommended.expect("a rate");
            assert_eq!((best.ln_kappa, row.status), (10.0, "ok"));
            assert!((best.bar.expect("a bar") - bar).abs() < 1e-12);
            assert!(best.reason.contains(&format!("{size:.2}")));
            let warned = row
                .warning
                .is_some_and(|text| text.contains("an end is open"));
            assert_eq!(warned, size.abs() > ESTIMATE_LIMIT);
        }
    }

    #[test]
    fn a_uniform_rate_is_looked_at_where_the_plain_one_is_the_same() {
        for (formula, ln_kappa, expected) in [
            (Formula::Plain, 9.0, Some((true, 10.0))),
            (Formula::Uniform, 9.96, Some((false, 10.0))),
            (Formula::Uniform, 10.04, Some((false, 10.0))),
            (Formula::Uniform, 9.94, None),
            (Formula::UniformBendIntegrated, 10.0, None),
        ] {
            let mut row = charged(formula, refused(Some(0.2)));
            row.ln_kappa = Some(10.0);
            row.recommended.as_mut().expect("a rate").ln_kappa = ln_kappa;
            assert_eq!(plain_rate(&row), expected, "{formula:?} {ln_kappa}");
        }
        let unasked = EnergyIntegral {
            size: Some(0.4),
            ..EnergyIntegral::default()
        };
        let row = charged(Formula::Uniform, unasked);
        assert_eq!(row.recommended.and_then(|best| best.bar), Some(0.8));
        assert!(row
            .warning
            .expect("a warning")
            .contains("only for the plain rate"));
    }

    #[test]
    fn the_other_ring_before_a_fold_is_in_a_bar_without_the_energies() {
        let of = |size, shift| {
            Some(EnergyIntegral {
                size,
                shift,
                ..EnergyIntegral::default()
            })
        };
        // The energies, the shift of the lowest level, and the bar beside 0.4.
        for (found, level, bar) in [
            (None, None, 0.6),
            (of(None, None), None, 0.6),
            (of(Some(0.1), None), None, 0.5),
            (of(Some(0.1), None), Some(0.0), 0.5),
            (of(Some(0.1), None), Some(-0.3), 0.6),
            (of(Some(0.5), Some(0.4)), Some(-0.3), 0.4),
        ] {
            let mut row = charged(Formula::BendIntegrated, EnergyIntegral::default());
            row.recommended.as_mut().expect("a rate").bar = Some(0.4);
            row.energy_integral = found;
            row.reactant_level = level.map(|shift| LevelSummary {
                shift: Some(shift),
                ..LevelSummary::default()
            });
            let mut bend = BendSummary::default();
            (bend.fold, bend.integrated.bar.total) = (0.2, Some(0.1));
            row.bend = Some(bend);
            charge(std::slice::from_mut(&mut row));
            let best = row.recommended.expect("a rate");
            assert!((best.bar.expect("a bar") - bar).abs() < 1e-12, "{best:?}");
            let part = row.bend.expect("a bend").integrated.bar;
            let own = bar > 0.55;
            assert_eq!(part.fold, own.then_some(0.2));
            assert_eq!(part.total, Some(if own { 0.1 + 0.2 } else { 0.1 }));
            assert_eq!(best.reason.contains("the other one"), own);
        }
    }

    #[test]
    fn a_row_without_a_size_is_not_ok() {
        let row = charged(Formula::Plain, refused(None));
        assert_eq!(row.status, UNCERTAIN);
        assert_eq!(row.recommended.and_then(|best| best.bar), Some(0.4));
        assert!(row.warning.expect("a warning").contains("an end is open"));
    }

    #[test]
    fn integrated_energies_are_named_and_not_charged() {
        let integrated = || EnergyIntegral {
            size: Some(0.6),
            shift: Some(0.42),
            bar: Some(0.03),
            ..EnergyIntegral::default()
        };
        for (formula, named) in [(Formula::BendIntegrated, true), (Formula::Plain, false)] {
            let row = charged(formula, integrated());
            let best = row.recommended.expect("a rate");
            assert_eq!(best.bar, Some(0.4));
            assert_eq!(best.reason.contains("ln kappa by 0.42"), named);
            assert_eq!(row.warning, None);
        }
    }
}
