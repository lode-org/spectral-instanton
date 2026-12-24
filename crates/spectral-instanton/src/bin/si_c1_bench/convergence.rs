//! Accuracy and cost of three discretizations of the same path.

use serde_json::{json, Value};

use spectral_instanton::{
    golden_rule_rate_single_rung, lobatto_golden_rule_rate, rpi_golden_rule_rate, DiabaticPair,
    GoldenOptions, GoldenRefusal, GoldenSeed, LobattoGoldenOptions, LobattoGoldenRate,
    LobattoGoldenSeed, Pes, SegmentBasis, SiError,
};

use crate::surfaces::{model_surface, Count, Jet};

/// A model with `hbar = 1` and the start of its path.
pub struct Problem<R, P> {
    pub reactant: R,
    pub product: P,
    pub coupling: f64,
    pub masses: Vec<f64>,
    pub beta: f64,
    pub seed: LobattoGoldenSeed,
}

/// Sizes of the discretizations.
pub struct Sizes<'a> {
    /// Elements of the reactant and the product panel, and their degree.
    pub lobatto: &'a [[usize; 3]],
    /// Sine functions of each panel.
    pub modes: &'a [usize],
    /// Beads of each panel.
    pub beads: &'a [usize],
    /// Tolerance of the Newton iterations of the panels and of the beads.
    pub tolerance: f64,
}

/// Adds the calls of a size to its description, and its action, `tau` and rate with
/// their errors. A size that is too coarse for an estimate of its error has the
/// refusal instead. A Hessian comes with the energy and the gradient of its geometry,
/// which are not counted again.
fn row(
    mut size: Value,
    count: &Count,
    found: Result<[f64; 3], SiError>,
    reference: &LobattoGoldenRate,
) -> Result<Value, SiError> {
    let calls = count.read();
    size["energy_grad_evals"] = json!(calls.gradients);
    size["hessian_evals"] = json!(calls.hessians);
    match found {
        Ok([action, tau, rate]) => {
            size["action"] = json!(action);
            size["tau"] = json!(tau);
            size["rate"] = json!(rate);
            size["action_rel_err"] = json!((action / reference.orbit.action() - 1.0).abs());
            size["rate_rel_err"] = json!((rate / reference.rate - 1.0).abs());
        }
        Err(error @ SiError::Golden(GoldenRefusal::CoarsePath { .. })) => {
            size["refused"] = json!(error.to_string());
        }
        Err(error) => return Err(error),
    }
    Ok(size)
}

impl<R, P> Problem<R, P>
where
    R: Fn(&[f64]) -> Jet + Clone + Send,
    P: Fn(&[f64]) -> Jet + Clone + Send,
{
    fn pair(
        &self,
        count: &Count,
    ) -> Result<DiabaticPair<impl Pes + Send, impl Pes + Send>, SiError> {
        DiabaticPair::new(
            model_surface(self.reactant.clone(), count.clone()),
            model_surface(self.product.clone(), count.clone()),
            self.coupling,
            1.0,
            self.masses.clone(),
            self.beta,
        )
    }

    /// Path and rate on two panels.
    pub fn solve(&self, options: &LobattoGoldenOptions) -> Result<LobattoGoldenRate, SiError> {
        lobatto_golden_rule_rate(&mut self.pair(&Count::default())?, &self.seed, options)
    }

    fn lobatto(
        &self,
        reference: &LobattoGoldenRate,
        [reactant, product, degree]: [usize; 3],
        tolerance: f64,
    ) -> Result<Value, SiError> {
        let count = Count::default();
        let options = LobattoGoldenOptions {
            elements_reactant: reactant,
            elements_product: product,
            degree,
            newton_tolerance: tolerance,
            dtn_degree: Some(degree),
            ..LobattoGoldenOptions::default()
        };
        let found = lobatto_golden_rule_rate(&mut self.pair(&count)?, &self.seed, &options)
            .map(|found| [found.orbit.action(), found.orbit.tau(), found.rate]);
        let size = json!({
            "elements_reactant": reactant,
            "elements_product": product,
            "degree": degree,
            "total_dofs": self.masses.len() * (1 + (reactant + product) * degree),
        });
        row(size, &count, found, reference)
    }

    fn cosine(&self, reference: &LobattoGoldenRate, modes: usize) -> Result<Value, SiError> {
        let count = Count::default();
        let mut options = GoldenOptions::new(modes, SegmentBasis::Cosine)?;
        options.max_iterations = 40;
        options.quadrature = (2 * modes + 4).max(16);
        let seed = &self.seed;
        // The first mode takes a panel from the hop to its turning point.
        let panel = |turning: &Option<Vec<f64>>| -> Vec<f64> {
            let turning = turning.as_ref().unwrap_or(&seed.hop);
            let mut coefficients: Vec<f64> =
                turning.iter().zip(&seed.hop).map(|(t, x)| t - x).collect();
            coefficients.resize(modes * seed.hop.len(), 0.0);
            coefficients
        };
        let start = GoldenSeed {
            hop: seed.hop.clone(),
            tau: seed.tau,
            coefficients: [panel(&seed.turning_reactant), panel(&seed.turning_product)],
            reactant: seed.reactant.clone(),
        };
        let found = golden_rule_rate_single_rung(&mut self.pair(&count)?, &start, &options)
            .map(|found| [found.action, found.tau, found.rate]);
        let size = json!({
            "modes": modes,
            "total_dofs": seed.hop.len() * (1 + 2 * modes),
        });
        row(size, &count, found, reference)
    }

    fn ring(
        &self,
        reference: &LobattoGoldenRate,
        beads: usize,
        tolerance: f64,
    ) -> Result<Value, SiError> {
        let count = Count::default();
        let options = LobattoGoldenOptions {
            newton_tolerance: tolerance,
            ..LobattoGoldenOptions::default()
        };
        let mut pair = self.pair(&count)?;
        let found = rpi_golden_rule_rate(&mut pair, &self.seed, [beads; 2], &options)
            .map(|found| [found.action, found.tau, found.rate]);
        let size = json!({
            "n_beads_total": 2 * beads,
            "n_beads_reactant": beads,
            "n_beads_product": beads,
        });
        row(size, &count, found, reference)
    }

    /// Solves the path at all sizes from the same start and compares it with
    /// `reference`.
    pub fn compare(
        &self,
        reference: &LobattoGoldenRate,
        sizes: &Sizes<'_>,
    ) -> Result<Value, SiError> {
        let lobatto = sizes.lobatto.iter();
        let modes = sizes.modes.iter();
        let beads = sizes.beads.iter();
        let lobatto = lobatto.map(|&mesh| self.lobatto(reference, mesh, sizes.tolerance));
        let cosine = modes.map(|&modes| self.cosine(reference, modes));
        let ring = beads.map(|&beads| self.ring(reference, beads, sizes.tolerance));
        Ok(json!({
            "lobatto_dtn": lobatto.collect::<Result<Vec<_>, _>>()?,
            "half_range_cosine": cosine.collect::<Result<Vec<_>, _>>()?,
            "primitive_rpi": ring.collect::<Result<Vec<_>, _>>()?,
        }))
    }
}
