//! The report as text for a reader: one line per temperature, and below it
//! what the rate constants rest on.

use std::fmt::Write;

use super::anharmonic::AnharmonicSummary;
use super::coupling;
use super::rate_constant::{RateConstant, RowRateConstants, SpeciesSummary};
use super::remedy::Remedies;
use super::{
    above_target, crossover, further_hill, Formula, RateFormula, RateRecord, WorkflowCommand,
    WorkflowReport, BEND_UNFINISHED, NOISE_LIMITED, UNCERTAIN,
};

const ERRORS: &str = "± and the range in brackets: the estimated error of the formula and of the \
                      calculation, not a bound. Where they are missing, nothing here estimates \
                      the error of the formula.";

/// The orbit command recommends no rate, so none of its rows has an error of the formula.
const ERROR_OF_AN_ORBIT: &str = "The numerical error is that of the calculation only, not the \
                                 distance to the exact rate. The rate command gives the error of \
                                 the formula.";

type Constant = fn(&RowRateConstants) -> Option<&RateConstant>;

const CONSTANTS: [(&str, Constant); 3] = [
    ("recommended", |k| k.recommended.as_ref()),
    ("plain instanton", |k| k.plain_instanton.as_ref()),
    ("harmonic TST", |k| Some(&k.harmonic_tst)),
];

pub(super) fn render(report: &WorkflowReport) -> String {
    let mut out = String::new();
    let command = format!("{:?}", report.command).to_lowercase();
    line(&mut out, &report.system);
    line(
        &mut out,
        &format!("{command} on the {} surface", report.pes),
    );
    line(&mut out, "");

    let constants = report.rate_constant.as_ref();
    let unit = constants.map_or("", |constants| match constants.unit {
        "cm3/s" => "cm³/s",
        unit => unit,
    });
    let mut table = vec![["T (K)", "ln kappa", "numerical error"]
        .map(str::to_string)
        .to_vec()];
    let columns: Vec<_> = CONSTANTS
        .into_iter()
        .filter(|(_, of)| {
            (report.results.iter())
                .filter_map(|row| row.rate_constant.as_ref())
                .any(|k| of(k).is_some())
        })
        .collect();
    for (name, _) in &columns {
        table[0].push(format!("{name} k ({unit})"));
    }
    // The rates of two formulas do not belong on one curve.
    let formulas = (report.results.iter())
        .filter_map(formula)
        .any(|name| name != RateFormula::Gaussian.name());
    if formulas {
        table[0].push("formula".to_string());
    }
    let mut notes = Vec::new();
    // The same text at several temperatures is one note.
    let mut warnings: Vec<(String, String)> = Vec::new();
    let remedies = Remedies::of_forces(report.hvp);
    for row in &report.results {
        let mut cells = vec![row.temperature_k.to_string()];
        match crossover::best(row) {
            Some(best) => {
                let error = best.bar.map(|bar| format!(" ± {bar:.2}"));
                let error = error.unwrap_or_default();
                let carried = (row.resonance.as_ref()).is_some_and(|check| check.approximate);
                let mark = match row.status {
                    UNCERTAIN => " (uncertain)",
                    BEND_UNFINISHED => " (bend-unfinished)",
                    further_hill::UNDECIDED => " (hill-undecided)",
                    _ if carried => " (approximate)",
                    _ => "",
                };
                cells.push(format!("{:.6}{error}{mark}", best.ln_kappa));
                let above = best
                    .numerical
                    .and_then(|bar| missed_target(row, report.target, bar))
                    .map(|text| remedies.added_to(text));
                let mark = match &above {
                    Some(_) if row.status == NOISE_LIMITED => " (noise-limited)",
                    Some(_) => " (above the target)",
                    None => "",
                };
                let numerical = best.numerical.map(|bar| format!("{bar:.1e}{mark}"));
                notes.extend(above.map(|text| format!("{} K: {text}", row.temperature_k)));
                cells.push(numerical.unwrap_or("-".to_string()));
            }
            None => {
                cells.extend(["refused", "-"].map(str::to_string));
                let reason = row.refusal.as_ref().map_or("", |item| &item.reason);
                notes.push(format!("{} K refused: {reason}", row.temperature_k));
            }
        }
        let warning = (row.warning.as_ref()).map(|warning| format!("warning: {warning}"));
        let unchecked = (row.resonance.as_ref())
            .and_then(|check| check.refusal.as_ref())
            .map(|reason| format!("not checked for a resonance of the bend: {reason}"));
        for text in warning.into_iter().chain(unchecked) {
            match warnings.iter_mut().find(|(_, same)| *same == text) {
                Some((kelvin, _)) => *kelvin += &format!(", {}", row.temperature_k),
                None => warnings.push((row.temperature_k.to_string(), text)),
            }
        }
        if let Some(hill) = (row.further_hill.as_ref()).filter(|hill| hill.is_into_well()) {
            notes.push(format!("{} K: {}", row.temperature_k, hill.note));
        }
        let k = row.rate_constant.as_ref();
        let [best, plain] = [
            k.and_then(|k| k.recommended_orbits),
            k.and_then(|k| k.plain_orbits),
        ];
        let counts = if best == plain {
            vec![("the recommended and the plain instanton k count", best)]
        } else {
            vec![
                ("the recommended k counts", best),
                ("the plain instanton k counts", plain),
            ]
        };
        for (what, orbits) in counts {
            if let Some(orbits) = orbits.filter(|orbits| *orbits != 1.0) {
                notes.push(format!(
                    "{} K: {what} {orbits} orbits for each saddle, from their symmetry",
                    row.temperature_k
                ));
            }
        }
        if let Some(note) = row.path_coupling.as_ref().and_then(coupling::cost) {
            notes.push(format!("{} K: {note}", row.temperature_k));
        }
        if let Some(excess) = k.and_then(|k| k.soft_mirror_mode) {
            notes.push(format!(
                "{} K: the mode from the orbit to its mirror image is soft. By estimate that makes \
                 the plain instanton k {} by a factor of {:.2}, which its error holds. The table \
                 [internal_rotation] integrates over a turn about a bond",
                row.temperature_k,
                if excess > 0.0 { "too large" } else { "too small" },
                rgsafemath_core::exp_certified(excess.abs())
            ));
        }
        if let Some(odd) = k.and_then(|k| k.odd_level).filter(|odd| *odd >= 0.01) {
            notes.push(format!(
                "{} K: the molecules with odd J have their lowest level above that of the \
                 reactants. By estimate that makes the recommended k too large by a factor of \
                 {:.2}, which the lower end of its range holds",
                row.temperature_k,
                odd.exp()
            ));
        }
        for (_, of) in &columns {
            let k = row.rate_constant.as_ref().and_then(of);
            cells.push(k.map_or("-".to_string(), constant));
        }
        if formulas {
            cells.push(formula(row).unwrap_or("-").to_string());
        }
        table.push(cells);
    }
    aligned(&mut out, &table);
    let warned = warnings
        .into_iter()
        .map(|(kelvin, text)| format!("{kelvin} K {text}"));
    for note in notes.into_iter().chain(warned) {
        line(&mut out, &note);
    }
    if report
        .results
        .iter()
        .any(|row| crossover::best(row).is_some())
    {
        line(
            &mut out,
            match report.command {
                WorkflowCommand::Orbit => ERROR_OF_AN_ORBIT,
                WorkflowCommand::Rate | WorkflowCommand::Scan => ERRORS,
            },
        );
    }
    if let Some(left_out) = report.bar_leaves_out {
        line(&mut out, &format!("This error leaves out {left_out}."));
    }
    let search = (report.crossover.as_ref()).and_then(|known| known.further_hill.as_ref());
    if let Some(reason) = search.and_then(|search| search.refusal.as_ref()) {
        line(&mut out, &format!("Hills behind the wells: {reason}."));
    }
    let corrections: Vec<_> = (report.results.iter())
        .filter_map(|row| Some((row.temperature_k, row.anharmonic.as_ref()?)))
        .collect();
    first_order(&mut out, &corrections);

    if let Some(saddle) = &report.saddle {
        line(&mut out, "");
        line(
            &mut out,
            &format!(
                "The saddle is {:.1e} angstrom from the geometry of the file",
                saddle.moved_angstrom
            ),
        );
    }

    let Some(constants) = constants else {
        return out;
    };
    line(&mut out, "");
    if let Some(reason) = &constants.refusal {
        line(&mut out, &format!("No rate constant: {reason}"));
    }
    let Some(reaction) = &constants.reaction else {
        return out;
    };
    line(
        &mut out,
        &format!(
            "Barrier {:.3} kcal/mol, symmetry factor {}, electronic factor {}",
            reaction.barrier_kcal_mol, reaction.symmetry_factor, reaction.electronic_factor
        ),
    );
    let [given, found] = [reaction.symmetry_factor, reaction.geometric_symmetry_factor];
    if (given / found - 1.0).abs() > 1.0e-6 {
        line(
            &mut out,
            &format!(
                "The geometries have the symmetry factor {found}, and the rate constants above \
                 were made with {given}"
            ),
        );
        let uncounted = (report.results.iter())
            .filter_map(|row| row.rate_constant.as_ref())
            .any(|k| k.plain_instanton.is_some() && k.plain_orbits.is_none());
        if uncounted {
            line(
                &mut out,
                "The rate constants count one orbit for each saddle: the saddle has another \
                 symmetry number than its geometry, or it is straight and the orbit is not",
            );
        }
    }
    for one in std::iter::once(&reaction.saddle).chain(&reaction.reactants) {
        line(&mut out, &species(one));
    }
    let rotation: Vec<String> = (report.results.iter())
        .filter_map(|row| {
            Some((
                row.temperature_k,
                row.rate_constant.as_ref()?.quantum_rotation,
            ))
        })
        .filter(|(_, change)| *change != 0.0)
        .map(|(kelvin, change)| format!("{change:+.4} at {kelvin} K"))
        .collect();
    if !rotation.is_empty() {
        line(
            &mut out,
            &format!(
                "Quantum rotation changes ln k against classical rotors by {}",
                rotation.join(", ")
            ),
        );
    }
    list(&mut out, "Assumed, not given", &reaction.assumed);
    list(&mut out, "Left out", &reaction.left_out);
    out
}

/// The column behind the first order in the table of the corrected `ln κ`.
const AFTER_CORRECTION: usize = 5;

/// The terms of the corrected `ln κ`, and why a row has none.
fn first_order(out: &mut String, rows: &[(f64, &AnharmonicSummary)]) {
    if rows.is_empty() {
        return;
    }
    let stiff = rows.iter().any(|(_, own)| own.stiff_vibrations.is_some());
    line(out, "");
    line(
        out,
        "First-order anharmonic correction of ln kappa, which no rate above contains:",
    );
    let mut heads = vec![
        "T (K)",
        "formula",
        "ln kappa of it",
        "mode integrated",
        "correction",
        "numerical error",
        "estimate of the next order",
        "corrected ln kappa",
    ];
    if stiff {
        heads.insert(AFTER_CORRECTION, "stiff vibrations");
    }
    let mut table = vec![heads.into_iter().map(str::to_string).collect::<Vec<_>>()];
    let mut parts = vec![[
        "T (K)",
        "path",
        "integrated mode",
        "reactants",
        "rotation in k_TST",
        "crossover",
    ]
    .map(str::to_string)
    .to_vec()];
    let mut notes = Vec::new();
    let signed = |value: Option<f64>| value.map_or("-".to_string(), |value| format!("{value:+.4}"));
    let size = |value: Option<f64>| value.map_or("-".to_string(), |value| format!("{value:.4}"));
    for (temperature, own) in rows {
        if let Some(reason) = own.refusal.as_ref().or(own.warning.as_ref()) {
            notes.push(format!("{temperature} K: {reason}"));
        }
        if own.correction.is_none() {
            continue;
        }
        let mut cells = vec![
            temperature.to_string(),
            own.formula.unwrap_or("-").to_string(),
            signed(own.formula_ln_kappa),
            own.integrates.map_or("-".to_string(), |mode| {
                format!("{} ({mode})", signed(own.integrated_mode))
            }),
            signed(own.correction),
            size(own.bar.numerical),
            size(own.bar.next_order),
            signed(own.ln_kappa),
        ];
        if stiff {
            cells.insert(AFTER_CORRECTION, signed(own.stiff_vibrations));
        }
        table.push(cells);
        let apart: f64 = own.reactants.iter().map(|term| term.value).sum();
        parts.push(vec![
            temperature.to_string(),
            signed(own.path),
            signed(own.path_of_integrated_mode.map(|value| -value)),
            signed(Some(-apart)),
            signed(own.rotation_in_rate_constant.map(|value| -value)),
            signed(own.saddle.and(own.correction).map(|all| {
                let mode = own.path_of_integrated_mode.unwrap_or(0.0);
                let rotation = own.rotation_in_rate_constant.unwrap_or(0.0);
                all - (own.path.unwrap_or(0.0) - mode - apart - rotation)
            })),
        ]);
    }
    if table.len() > 1 {
        aligned(out, &table);
        line(
            out,
            "The estimate of the next order is the size of the largest part of the first one, and on \
             a curved path what the orbit can miss of its corners on top. It is not a bound. The \
             numerical error is that of the calculation only and says nothing about the higher orders.",
        );
        line(out, "The correction is the sum of:");
        aligned(out, &parts);
    }
    for note in &notes {
        line(out, note);
    }
}

fn aligned(out: &mut String, table: &[Vec<String>]) {
    let widths: Vec<usize> = (0..table[0].len())
        .map(|column| {
            (table.iter().map(|cells| cells[column].chars().count()))
                .max()
                .unwrap_or(0)
        })
        .collect();
    for cells in table {
        let padded: Vec<String> = cells
            .iter()
            .zip(&widths)
            .map(|(cell, width)| format!("{cell:<width$}"))
            .collect();
        line(out, padded.join("   ").trim_end());
    }
}

fn line(out: &mut String, text: &str) {
    let _ = writeln!(out, "{text}");
}

fn list(out: &mut String, title: &str, items: &[String]) {
    if items.is_empty() {
        return;
    }
    line(out, &format!("{title}:"));
    for item in items {
        line(out, &format!("  - {item}"));
    }
}

/// Formula of the rate in the table.
fn formula(row: &RateRecord) -> Option<&'static str> {
    crossover::best(row)?;
    match &row.recommended {
        Some(best) if best.formula != Formula::Plain => Some(best.formula.name()),
        _ => row.formula.map(RateFormula::name),
    }
}

/// Why `bar`, that of the rate in the table, is above the target.
fn missed_target(row: &RateRecord, target: f64, bar: f64) -> Option<String> {
    if row.status == NOISE_LIMITED {
        return row.stopping_bar.above_target.clone();
    }
    let formula = match further_hill::formula(row) {
        Some(Formula::Uniform | Formula::FromReactantLevel | Formula::OverFurtherHill) => None,
        Some(
            Formula::BendIntegrated
            | Formula::UniformBendIntegrated
            | Formula::BendIntegratedFromReactantLevel
            | Formula::DirectionIntegrated
            | Formula::UniformDirectionIntegrated,
        ) => Some(RateFormula::BendIntegrated),
        Some(Formula::RotationIntegrated | Formula::UniformRotationIntegrated) => {
            Some(RateFormula::RotationIntegrated)
        }
        Some(Formula::Plain) | None => row.formula,
    };
    above_target(target, bar, formula, &row.stopping_bar, row.status)
}

/// A bar of `ln k` is not small, so the range is given and not a `±`.
fn constant(k: &RateConstant) -> String {
    let range = k.lower.zip(k.upper);
    if k.value < f64::MIN_POSITIVE
        || !k.value.is_finite()
        || range.is_some_and(|(_, upper)| !upper.is_finite())
    {
        let bar = k.bar.map(|bar| format!(" ± {bar:.2}"));
        return format!("exp({:.4}{})", k.ln_value, bar.unwrap_or_default());
    }
    let range = range.map(|(lower, upper)| format!(" ({lower:.2e} to {upper:.2e})"));
    format!("{:.4e}{}", k.value, range.unwrap_or_default())
}

fn species(species: &SpeciesSummary) -> String {
    let mut frequencies: Vec<String> = species
        .imaginary_frequency_cm1
        .iter()
        .map(|value| format!("{value:.0}i"))
        .collect();
    frequencies.extend(
        species
            .frequencies_cm1
            .iter()
            .map(|value| format!("{value:.0}")),
    );
    let mut text = format!(
        "{}: symmetry number {}, electronic degeneracy {}",
        species.name, species.symmetry_number, species.electronic_degeneracy
    );
    if let Some(rotation) = species.rotation() {
        let _ = write!(text, ", rotation {rotation}");
    }
    if !frequencies.is_empty() {
        let _ = write!(text, ", vibrations {} cm⁻¹", frequencies.join(" "));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_terms_of_a_corrected_rate_add_up_in_the_text() {
        let own = |stiff_vibrations, ln_kappa| {
            let mut own = AnharmonicSummary::default();
            own.formula_ln_kappa = Some(12.4);
            own.correction = Some(0.25);
            own.stiff_vibrations = stiff_vibrations;
            own.ln_kappa = Some(ln_kappa);
            own
        };
        let table = |rows: &[&AnharmonicSummary]| {
            let rows: Vec<_> = rows.iter().map(|own| (150.0, *own)).collect();
            let mut out = String::new();
            first_order(&mut out, &rows);
            let lines: Vec<Vec<String>> = (out.lines().skip(2).take(1 + rows.len()))
                .map(|line| {
                    (line.split("   ").map(str::trim))
                        .filter(|cell| !cell.is_empty())
                        .map(str::to_string)
                        .collect()
                })
                .collect();
            lines
        };
        let (moved, quiet) = (own(Some(0.3), 12.95), own(None, 12.65));
        let with = table(&[&moved, &quiet]);
        assert_eq!(with[0][4..6], ["correction", "stiff vibrations"]);
        assert_eq!(with[1][4..6], ["+0.2500", "+0.3000"]);
        assert_eq!(with[1].last().expect("a cell"), "+12.9500");
        assert_eq!(with[2][4..6], ["+0.2500", "-"]);
        let without = table(&[&quiet]);
        assert_eq!(without[0].len(), with[0].len() - 1);
        assert!(!without[0].contains(&"stiff vibrations".to_string()));
    }
}
