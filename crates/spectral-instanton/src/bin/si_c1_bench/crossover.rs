//! From weak to strong coupling on the symmetric model of Zarotiadis, Lawrence and
//! Richardson, J. Chem. Phys. 163, 044114 (2025), doi:10.1063/5.0279454.

use std::path::Path;

use rayon::prelude::*;
use serde_json::{json, Value};

use spectral_instanton::{
    bo_instanton_1d_rate_zr, exact_two_channel_scattering_rate, eyring_tst_rate_zr,
    golden_rule_analytic_rate_zr, lobatto_generalized_na_rate, marcus_rate_zr,
    ExactScatteringOptions, GeneralizedLobattoOptions, SiError, ZarotiadisDoubleHarmonic,
};

use crate::output::write_record;
use crate::BenchError;

const COUPLINGS: [f64; 17] = [
    1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 5e-2, 0.1, 0.18, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0,
];
/// Couplings of Table I of the reference.
const TABLE: [f64; 8] = [1e-4, 1e-3, 1e-2, 0.1, 0.25, 0.5, 1.5, 3.0];
/// Beads of the ring polymer, divided between its four panels.
const BEADS: usize = 300;

fn rates(
    model: &ZarotiadisDoubleHarmonic,
    coupling: f64,
    panels: &GeneralizedLobattoOptions,
) -> Result<Value, SiError> {
    let beads = GeneralizedLobattoOptions {
        elems_per_panel: BEADS / 4,
        degree: 1,
        grad_tol: 1e-9,
        ..panels.clone()
    };
    let scattering = ExactScatteringOptions::default();
    let exact = exact_two_channel_scattering_rate(model, coupling, &scattering)?;
    let lobatto = lobatto_generalized_na_rate(model, model.beta, coupling, panels)?;
    let ring = lobatto_generalized_na_rate(model, model.beta, coupling, &beads)?;
    Ok(json!({
        "delta": coupling,
        "in_table_1": TABLE.contains(&coupling),
        "qm_k_zr": exact,
        "lobatto_k_zr": lobatto.rate_zr,
        "rpi_k_zr": ring.rate_zr,
        "bo_k_zr": bo_instanton_1d_rate_zr(model, coupling),
        "gr_k_zr": golden_rule_analytic_rate_zr(model, coupling),
        "marcus_k_zr": marcus_rate_zr(model, coupling),
        "eyring_k_zr": eyring_tst_rate_zr(model, coupling),
        "x_alpha_star": lobatto.x_alpha_star,
        "frac_nn": lobatto.frac_nn,
        "frac_ne_en": lobatto.frac_ne_en,
        "frac_ee": lobatto.frac_ee,
        "lobatto_pot_evals": lobatto.pot_evals,
        "lobatto_hess_evals": lobatto.hess_evals,
        "lobatto_quad_nodes_per_instanton": lobatto.quad_nodes_per_instanton,
        "rpi_pot_evals": ring.pot_evals,
        "rpi_hess_evals": ring.hess_evals,
    }))
}

/// Writes `b2_zarotiadis_sweep.json`.
pub fn run(out_dir: &Path) -> Result<(), BenchError> {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let panels = GeneralizedLobattoOptions::default();
    let sweep: Vec<Value> = COUPLINGS
        .par_iter()
        .map(|&coupling| {
            rates(&model, coupling, &panels)
                .map_err(|error| format!("coupling {coupling}: {error}"))
        })
        .collect::<Result<_, _>>()?;
    let record = json!({
        "metadata": {
            "model": "Symmetric double harmonic oscillator with constant coupling",
            "hbar": model.hbar,
            "mass": model.mass,
            "omega": model.omega,
            "x0": model.x0,
            "beta": model.beta,
            "lobatto_panels": 4,
            "lobatto_degree": panels.degree,
            "lobatto_elems_per_panel": panels.elems_per_panel,
            "rpi_beads": BEADS,
        },
        "sweep": sweep,
    });
    write_record(&out_dir.join("b2_zarotiadis_sweep.json"), &record)
}
