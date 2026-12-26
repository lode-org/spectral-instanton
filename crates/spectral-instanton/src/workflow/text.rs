//! The report as text for a reader: one line per temperature, and below it
//! what the rate constants rest on.

use std::fmt::Write;

use super::rate_constant::{RateConstant, SpeciesSummary};
use super::{crossover, Formula, RateFormula, RateRecord, WorkflowReport};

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
    let mut table = vec![vec!["T (K)".to_string(), "ln kappa".to_string()]];
    if constants.is_some() {
        table[0].push(format!("harmonic TST k ({unit})"));
        table[0].push(format!("instanton k ({unit})"));
    }
    // The rates of two formulas do not belong on one curve.
    let formulas = (report.results.iter())
        .filter_map(formula)
        .any(|name| name != RateFormula::Gaussian.name());
    if formulas {
        table[0].push("formula".to_string());
    }
    let estimates = report.results.iter().any(|row| estimate(row).is_some());
    if estimates {
        table[0].push("error of the formula".to_string());
    }
    let mut notes = Vec::new();
    for row in &report.results {
        let mut cells = vec![row.temperature_k.to_string()];
        match crossover::best(row) {
            Some((ln_kappa, bar)) => {
                let bar = bar.unwrap_or(f64::NAN);
                cells.push(format!("{ln_kappa:.6} ± {bar:.1e}"));
            }
            None => {
                cells.push("refused".to_string());
                let reason = row.refusal.as_ref().map_or("", |item| &item.reason);
                notes.push(format!("{} K refused: {reason}", row.temperature_k));
            }
        }
        if let Some(warning) = &row.warning {
            notes.push(format!("{} K warning: {warning}", row.temperature_k));
        }
        if constants.is_some() {
            let k = row.rate_constant.as_ref();
            cells.push(k.map_or("-".to_string(), |k| constant(&k.harmonic_tst)));
            cells.push(k.map_or("-".to_string(), |k| constant(&k.instanton)));
        }
        if formulas {
            cells.push(formula(row).unwrap_or("-").to_string());
        }
        if estimates {
            cells.push(estimate(row).map_or("-".to_string(), |bar| format!("{bar:.2}")));
        }
        table.push(cells);
    }
    let widths: Vec<usize> = (0..table[0].len())
        .map(|column| {
            (table.iter().map(|cells| cells[column].chars().count()))
                .max()
                .unwrap_or(0)
        })
        .collect();
    for cells in &table {
        let padded: Vec<String> = cells
            .iter()
            .zip(&widths)
            .map(|(cell, width)| format!("{cell:<width$}"))
            .collect();
        line(&mut out, padded.join("   ").trim_end());
    }
    for note in &notes {
        line(&mut out, note);
    }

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
    for one in std::iter::once(&reaction.saddle).chain(&reaction.reactants) {
        line(&mut out, &species(one));
    }
    list(&mut out, "Assumed, not given", &reaction.assumed);
    list(&mut out, "Left out", &reaction.left_out);
    out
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

/// Estimated error of the approximation behind the rate in the table.
fn estimate(row: &RateRecord) -> Option<f64> {
    row.recommended.as_ref()?.bar
}

fn constant(k: &RateConstant) -> String {
    if k.value < f64::MIN_POSITIVE || !k.upper.is_finite() {
        return format!("exp({:.4} ± {:.1e})", k.ln_value, k.bar);
    }
    format!("{:.4e} ± {:.1e}", k.value, k.value * k.bar.exp_m1())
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
    if !frequencies.is_empty() {
        let _ = write!(text, ", vibrations {} cm⁻¹", frequencies.join(" "));
    }
    text
}
