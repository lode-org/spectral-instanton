//! Whether an end of the path that is a complex of two molecules stands for the complex
//! or for the two separate molecules.

use serde::Serialize;

use super::{LevelSummary, Level};
use crate::bend_channels::PathEnd;
use crate::workflow::rate_constant::apart::FreeLevel;
use crate::workflow::rate_constant::HARTREE_TO_WAVENUMBER;
use crate::SiError;

/// Least error of the level of two separate molecules, in hartree.
const LEAST_BAR: f64 = 1.0 / HARTREE_TO_WAVENUMBER;

pub(in crate::workflow) const REACTANTS: &str = "separate reactants";
pub(in crate::workflow) const PRODUCTS: &str = "separate products";
pub(in crate::workflow) const COMPLEX: &str = "complex";
pub(in crate::workflow) const UNDECIDED: &str = "undecided";

const GIVE: &str = "Give the reactants in [rate_constant] or their level as reactant_level_hartree";

/// What an end of the path was taken for that can be two separate molecules or a complex
/// of them. Energies in hartree on the scale of the surface.
#[derive(Clone, Debug, Serialize)]
pub struct Choice {
    /// `separate reactants`, `separate products`, `complex` or `undecided`.
    pub taken: &'static str,
    pub separate_level_hartree: f64,
    pub separate_level_bar_hartree: f64,
    pub complex_level_hartree: f64,
    /// What that means, and how to choose the other one.
    pub text: String,
}

pub(in crate::workflow) const CSV_COLUMNS: [&str; 3] = [
    "reactant_level_taken",
    "reactant_level_separate_hartree",
    "reactant_level_complex_hartree",
];

pub(in crate::workflow) fn cells(level: Option<&LevelSummary>) -> [String; CSV_COLUMNS.len()] {
    match level.and_then(|level| level.choice.as_ref()) {
        Some(choice) => [
            choice.taken.to_string(),
            choice.separate_level_hartree.to_string(),
            choice.complex_level_hartree.to_string(),
        ],
        None => Default::default(),
    }
}

/// The barrier that a complex is compared with.
#[derive(Clone, Copy, Debug)]
pub(in crate::workflow) struct Top {
    /// Level of the saddle with half the frequencies across the path.
    pub energy: f64,
    /// Number of its rotations.
    pub rotations: f64,
}

/// Why the end of a path where one molecule is unstable along a bend gives no level.
pub(in crate::workflow) fn of_ridge(reactants_known: bool) -> String {
    let advice = if reactants_known {
        String::new()
    } else {
        format!(". {GIVE}")
    };
    format!(
        "the path over the barrier ends on a ridge, where a bend of the molecule is unstable. Its \
         minimum lies lower by an amount that is not known{advice}"
    )
}

/// The level of an end that is a complex of two molecules, which lie at `free` far apart.
/// Two that lie below the top of the barrier can come together and react, and the
/// complex is only on their way. Two that lie above it leave the complex more slowly
/// than it reacts.
pub(in crate::workflow) fn of_complex(
    end: &PathEnd,
    free: Result<FreeLevel, SiError>,
    top: Top,
    of_products: bool,
) -> Level {
    let complex = Level::of_end(end);
    let free = match free {
        Ok(free) => free,
        Err(error) => {
            let doubt = if of_products {
                format!(
                    "the path ends in a complex of the products, and the level of the separate \
                     products is not known: {error}"
                )
            } else {
                format!(
                    "the path over the barrier ends in a complex of two molecules, and the level \
                     of the two far apart is not known: {error}. {GIVE}"
                )
            };
            return Level {
                bar: None,
                of_products,
                doubt: Some(doubt),
                ..complex
            };
        }
    };
    let bar = free.bar.max(LEAST_BAR);
    let above_top = free.energy - top.energy;
    let taken = if above_top.abs() <= bar {
        UNDECIDED
    } else if above_top > 0.0 {
        COMPLEX
    } else if of_products {
        PRODUCTS
    } else {
        REACTANTS
    };
    let cm = |energy: f64| energy * HARTREE_TO_WAVENUMBER;
    let species = if of_products { "products" } else { "reactants" };
    let gap = free.energy - complex.energy;
    let lies = format!(
        "{:.0} cm^-1 {}",
        cm(gap.abs()),
        if gap < 0.0 { "above" } else { "below" }
    );
    let text = match taken {
        UNDECIDED => format!(
            "whether the separate {species} or their complex count hangs on the error of the \
             level: the separate {species} lie at {:.8} hartree, within {:.1} cm^-1 of the top \
             of the barrier, and the complex at {:.8} hartree{}",
            free.energy,
            cm(bar),
            complex.energy,
            if of_products {
                String::new()
            } else {
                ". Give two reactants or the complex as the only one in [rate_constant]".to_string()
            }
        ),
        COMPLEX => format!(
            "the complex at the end of the path over the barrier counts as the {}. The two \
             separate {species} lie {:.0} cm^-1 above it and {:.0} cm^-1 above the top of the \
             barrier{}",
            if of_products { "product" } else { "reactant" },
            cm(gap),
            cm(above_top),
            if of_products {
                ""
            } else {
                ". To take these, give both in [rate_constant]"
            }
        ),
        _ => format!(
            "the two separate {species} count, and not their complex at the end of the path over \
             the barrier, which lies {lies} them{}",
            if of_products {
                ""
            } else {
                ". To take the complex, give it as the only reactant in [rate_constant]"
            }
        ),
    };
    let choice = Some(Choice {
        taken,
        separate_level_hartree: free.energy,
        separate_level_bar_hartree: bar,
        complex_level_hartree: complex.energy,
        text: text.clone(),
    });
    match taken {
        UNDECIDED => Level {
            bar: None,
            of_products,
            doubt: Some(text),
            choice,
            ..complex
        },
        COMPLEX => Level {
            of_products,
            doubt: (complex.bar.is_none()).then(|| {
                format!(
                    "the path ends on a ridge of a complex, above the lowest level of that by an \
                     amount that is not known, and {text}"
                )
            }),
            choice,
            ..complex
        },
        _ => Level {
            energy: free.energy,
            bar: Some(bar),
            free_rotations: Some(top.rotations),
            bound: false,
            of_products,
            choice,
            ..complex
        },
    }
}

#[cfg(test)]
mod tests;
