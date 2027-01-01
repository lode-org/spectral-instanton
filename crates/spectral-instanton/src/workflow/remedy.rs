//! What a user can change where a surface limits a rate.
//!
//! The solver and the checks say what is wrong. They do not know which engine
//! gives the forces, and a configuration refuses a setting that its surface does
//! not have. So the advice is added here, by the surface of the run: only an
//! rgpot engine has settings for the noise of its forces.

use super::{HvpSource, PesConfig, RateRecord, WorkflowConfig, WorkflowReport};
use crate::cold::ACROSS_THE_LINE;
use crate::error::{DETERMINANT_STALLED, PRODUCT_NOISE};
use crate::forcegate::WRONG_STATE;
use crate::SiError;

/// Forces whose error changes from one geometry to the next.
pub(super) const JUMPING_ERROR: &str = "that jumps from one geometry to the next";

/// The determinant asks for a smaller error of that kind.
pub(super) const THE_DETERMINANT_NEEDS: &str = "The determinant needs";

/// Forces that hide a stationary point or the shape of a molecule.
pub(super) const TOO_NOISY: &str = "the forces of this surface are too noisy";

/// Displacements that a smooth surface does not allow.
pub(super) const STEP_TOO_LONG: &str = "in a differenced Hessian-vector product are too long";

/// Follows [`WRONG_STATE`] for an rgpot engine.
pub(super) const START_AGAIN: &str = ". If the engine solves a self-consistent field, another \
                                      convergence tolerance or another start of it can help";

const CONVERGE: &str =
    ". If the engine solves a self-consistent field, a tighter convergence of it can help";
const CONVERGE_BY: &str = ". If the engine solves a self-consistent field, make its limit \
                           smaller by that factor, in NWChem to thresh 1e-7";
const CONVERGE_FOR_THE_BAR: &str = ". If the engine solves a self-consistent field, a lower \
                                    limit of it gives a smaller bar, but may still not reach \
                                    the accuracy that was asked for";
const FINER_GRID: &str = ". If it integrates on a grid, as density functionals do, a finer grid \
                          can help";
const LARGER_STEP: &str = ". A larger hvp_step_bohr divides the noise by the step";
const SHORTER_STEP: &str = ". Set a shorter hvp_step_bohr";

/// Which settings the surface of a run has.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Remedies {
    /// The forces come from an rgpot engine.
    engine: bool,
    /// The products are differences, and `hvp_step_bohr` sets their step.
    step: bool,
}

impl Remedies {
    /// `products` is `None` where the surface has no rgpot engine.
    pub(super) fn of(config: &WorkflowConfig, products: Option<HvpSource>) -> Self {
        // The other products of a surrogate come from its fit.
        let own_products = match config.pes {
            PesConfig::Gpridge { hill_true, .. } => hill_true,
            _ => true,
        };
        let differenced = products.is_some_and(|products| products.step_bohr.is_some());
        Self {
            step: own_products && differenced,
            ..Self::of_forces(products)
        }
    }

    /// Those for the forces alone.
    pub(super) fn of_forces(products: Option<HvpSource>) -> Self {
        Self {
            engine: products.is_some(),
            ..Self::default()
        }
    }

    /// `text` with what can help against what it says. A second call adds nothing.
    pub(crate) fn added_to(self, mut text: String) -> String {
        let of = |causes: &[&str]| causes.iter().any(|cause| text.contains(cause));
        let determinant = of(&[DETERMINANT_STALLED, PRODUCT_NOISE]);
        let jumps = of(&[JUMPING_ERROR]);
        let bar_only = of(&[THE_DETERMINANT_NEEDS]);
        let advice = [
            (
                self.engine && (determinant || of(&[TOO_NOISY, ACROSS_THE_LINE])),
                CONVERGE,
            ),
            (self.engine && of(&[ACROSS_THE_LINE]), FINER_GRID),
            (self.engine && jumps && !bar_only, CONVERGE_BY),
            (self.engine && jumps && bar_only, CONVERGE_FOR_THE_BAR),
            (self.engine && of(&[WRONG_STATE]), START_AGAIN),
            (self.step && determinant, LARGER_STEP),
            (self.step && of(&[STEP_TOO_LONG]), SHORTER_STEP),
        ];
        for (_, advice) in advice.into_iter().filter(|(holds, _)| *holds) {
            if !text.contains(advice) {
                text += advice;
            }
        }
        text
    }

    /// The same for an error that ends the run.
    pub(crate) fn added_to_error(self, error: SiError) -> SiError {
        match error {
            SiError::Runtime(text) => SiError::Runtime(self.added_to(text)),
            other => other,
        }
    }

    pub(super) fn add_to_report(self, report: &mut WorkflowReport) {
        let mut texts: Vec<&mut String> = Vec::new();
        if let Some(crossover) = &mut report.crossover {
            texts.extend(&mut crossover.refusal);
            texts.extend(crossover.path.iter_mut().flat_map(|path| &mut path.refusal));
            texts.extend(
                crossover
                    .failed_orbits
                    .iter_mut()
                    .map(|orbit| &mut orbit.reason),
            );
        }
        if let Some(constants) = &mut report.rate_constant {
            texts.extend(&mut constants.refusal);
        }
        for text in texts {
            *text = self.added_to(std::mem::take(text));
        }
        for row in &mut report.results {
            self.add_to_row(row);
        }
    }

    fn add_to_row(self, row: &mut RateRecord) {
        let bar = &mut row.stopping_bar;
        let reasons = (row.refusal.iter_mut())
            .chain(&mut row.plain_refusal)
            .map(|refusal| &mut refusal.reason);
        let texts = reasons
            .chain(&mut row.warning)
            .chain(&mut bar.above_target)
            .chain(&mut bar.products_failure)
            .chain(&mut bar.force_jump_refusal)
            .chain(&mut bar.force_error_refusal)
            .chain(row.uniform.iter_mut().flat_map(|part| &mut part.refusal))
            .chain(row.bend.iter_mut().flat_map(|part| &mut part.refusal))
            .chain((row.bend_estimate.iter_mut()).flat_map(|part| &mut part.refusal))
            .chain((row.soft_direction.iter_mut()).flat_map(|part| &mut part.refusal))
            .chain((row.straightening.iter_mut()).flat_map(|part| &mut part.refusal))
            .chain((row.internal_rotation.iter_mut()).flat_map(|part| &mut part.refusal))
            .chain((row.anharmonic.iter_mut()).flat_map(|part| &mut part.refusal))
            .chain((row.path_coupling.iter_mut()).flat_map(|part| &mut part.refusal))
            .chain((row.reactant_level.iter_mut()).flat_map(|part| &mut part.refusal));
        for text in texts {
            *text = self.added_to(std::mem::take(text));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NONE: Remedies = Remedies {
        engine: false,
        step: false,
    };
    const ENGINE: Remedies = Remedies {
        engine: true,
        ..NONE
    };
    const BOTH: Remedies = Remedies {
        step: true,
        ..ENGINE
    };

    #[test]
    fn advice_names_only_the_settings_of_the_surface() {
        let noisy = format!("{PRODUCT_NOISE}level=4");
        let stalled = format!("{DETERMINANT_STALLED}level=4");
        let hidden = format!("{TOO_NOISY} to find the saddle");
        let bent = format!("an error {ACROSS_THE_LINE} leaves open how far");
        let accuracy = format!("an error {JUMPING_ERROR}. The accuracy needs less");
        let determinant = format!("an error {JUMPING_ERROR}. {THE_DETERMINANT_NEEDS} less");
        let step = format!("the displacements {STEP_TOO_LONG}");
        let cases: [(&str, &[&str], &[&str]); 9] = [
            (&noisy, &[CONVERGE], &[CONVERGE, LARGER_STEP]),
            (&stalled, &[CONVERGE], &[CONVERGE, LARGER_STEP]),
            (&hidden, &[CONVERGE], &[CONVERGE]),
            (&bent, &[CONVERGE, FINER_GRID], &[CONVERGE, FINER_GRID]),
            (&accuracy, &[CONVERGE_BY], &[CONVERGE_BY]),
            (
                &determinant,
                &[CONVERGE_FOR_THE_BAR],
                &[CONVERGE_FOR_THE_BAR],
            ),
            (WRONG_STATE, &[START_AGAIN], &[START_AGAIN]),
            (&step, &[], &[SHORTER_STEP]),
            ("the orbit was not found", &[], &[]),
        ];
        for (text, engine, both) in cases {
            for (surface, advice) in [(NONE, &[][..]), (ENGINE, engine), (BOTH, both)] {
                let once = surface.added_to(text.to_string());
                assert_eq!(once, format!("{text}{}", advice.concat()));
                assert_eq!(surface.added_to(once.clone()), once);
            }
        }
    }
}
