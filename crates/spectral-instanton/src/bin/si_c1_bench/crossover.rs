//! From weak to strong coupling on the symmetric model of Zarotiadis, Lawrence and
//! Richardson, J. Chem. Phys. 163, 044114 (2025), doi:10.1063/5.0279454.

use std::path::Path;

use rayon::prelude::*;
use serde_json::{json, Value};

use spectral_instanton::nonadiabatic_generalized::{
    LARGEST_GAP, LARGEST_MESH_ERROR, LEAST_DEPTH, REFINEMENT_DEGREE, SURFACE_COST,
    SURFACE_POSITIONS,
};
use spectral_instanton::{
    bo_instanton_1d_rate_zr, exact_two_channel_flux_side_rate, exact_two_channel_scattering_rate,
    eyring_tst_rate_zr, golden_rule_analytic_rate_zr, lobatto_generalized_na_rate, marcus_rate_zr,
    ExactFluxSideOptions, ExactScatteringOptions, GeneralizedLobattoOptions, GeneralizedNaRate,
    SiError, ZarotiadisDoubleHarmonic,
};

use crate::output::write_record;
use crate::published;
use crate::BenchError;

const COUPLINGS: [f64; 17] = [
    1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 5e-2, 0.1, 0.18, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0,
];
/// Beads of the ring polymer, divided between its four panels.
const BEADS: usize = 300;
/// Coupling at which `c(0)` is scanned over the position of the dividing surface.
const SCAN_COUPLING: f64 = 1e-4;
/// The scan goes from 0 to 1.5 in steps of 0.05.
const SCAN_STEPS: usize = 30;

/// Four panels of Lobatto elements and the ring polymer, with the prefixes of their keys.
/// They have the same tolerances and look for the dividing surface in the same way.
fn discretizations() -> [(&'static str, GeneralizedLobattoOptions); 2] {
    let panels = GeneralizedLobattoOptions::default();
    let beads = GeneralizedLobattoOptions {
        elems_per_panel: BEADS / 4,
        degree: 1,
        ..panels.clone()
    };
    [("lobatto", panels), ("rpi", beads)]
}

fn columns(found: &GeneralizedNaRate) -> [(&'static str, Value); 16] {
    [
        ("k_zr", json!(found.rate_zr)),
        ("c0_zr", json!(found.c0_total)),
        ("x_alpha_star", json!(found.x_alpha_star)),
        ("frac_nn", json!(found.frac_nn)),
        ("frac_ne_en", json!(found.frac_ne_en)),
        ("frac_ee", json!(found.frac_ee)),
        ("neglected_fraction", json!(found.neglected_fraction)),
        ("unknown_fraction", json!(found.unknown_fraction)),
        ("action_margin", json!(found.action_margin)),
        ("expansion_change", json!(found.expansion_change)),
        ("residual", json!(found.residual)),
        ("mesh_error", json!(found.mesh_error)),
        ("elems_per_panel", json!(found.elems_per_panel)),
        (
            "quad_nodes_per_instanton",
            json!(found.quad_nodes_per_instanton),
        ),
        ("pot_evals", json!(found.pot_evals)),
        ("hess_evals", json!(found.hess_evals)),
    ]
}

fn rates(model: &ZarotiadisDoubleHarmonic, coupling: f64) -> Result<Value, SiError> {
    let scattering = ExactScatteringOptions::default();
    let all_energies = ExactFluxSideOptions::default();
    let all_energies = exact_two_channel_flux_side_rate(model, coupling, &all_energies);
    let resolved = all_energies.as_ref().ok();
    let mut row = json!({
        "delta": coupling,
        "in_table_1": published::TABLE.iter().any(|entry| entry.delta == coupling),
        // The energies above the asymptotes.
        "qm_k_zr": exact_two_channel_scattering_rate(model, coupling, &scattering)?,
        // Refused at weak coupling, where `qm_k_zr` is the exact rate.
        "qm_all_energies_k_zr": resolved.map(|rate| rate.rate_zr),
        "qm_all_energies_error": resolved.map(|rate| rate.plateau_error),
        "qm_all_energies_rounding_error": resolved.map(|rate| rate.rounding_error),
        "qm_all_energies_refusal": all_energies.as_ref().err().map(ToString::to_string),
        "bo_k_zr": bo_instanton_1d_rate_zr(model, coupling),
        "gr_k_zr": golden_rule_analytic_rate_zr(model, coupling),
        "marcus_k_zr": marcus_rate_zr(model, coupling),
        "eyring_k_zr": eyring_tst_rate_zr(model, coupling),
    });
    for (name, opts) in discretizations() {
        let found = lobatto_generalized_na_rate(model, model.beta, coupling, &opts)?;
        for (key, value) in columns(&found) {
            row[format!("{name}_{key}")] = value;
        }
    }
    // These values of the panels also have a short name.
    for key in ["x_alpha_star", "frac_nn", "frac_ne_en", "frac_ee"] {
        row[key] = row[format!("lobatto_{key}")].clone();
    }
    Ok(row)
}

/// Both discretizations at one position of the dividing surface.
fn surface(model: &ZarotiadisDoubleHarmonic, x_alpha: f64) -> Result<Value, SiError> {
    let mut row = json!({ "x_alpha": x_alpha });
    for (name, opts) in discretizations() {
        let opts = GeneralizedLobattoOptions {
            xa_grid: vec![x_alpha],
            refine_xa: false,
            ..opts
        };
        let found = lobatto_generalized_na_rate(model, model.beta, SCAN_COUPLING, &opts)?;
        for (key, value) in columns(&found) {
            if ["k_zr", "c0_zr", "neglected_fraction"].contains(&key) {
                row[format!("{name}_{key}")] = value;
            }
        }
    }
    Ok(row)
}

/// Writes `b2_zarotiadis_sweep.json`.
pub fn run(out_dir: &Path) -> Result<(), BenchError> {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let sweep: Vec<Value> = COUPLINGS
        .par_iter()
        .map(|&coupling| {
            rates(&model, coupling).map_err(|error| format!("coupling {coupling}: {error}"))
        })
        .collect::<Result<_, _>>()?;
    let scan: Vec<Value> = (0..=SCAN_STEPS)
        .into_par_iter()
        .map(|i| {
            let x_alpha = i as f64 / 20.0;
            surface(&model, x_alpha).map_err(|error| format!("x_alpha = {x_alpha}: {error}"))
        })
        .collect::<Result<_, _>>()?;
    let table: Vec<Value> = published::TABLE
        .par_iter()
        .map(|entry| published::row(&model, entry))
        .collect::<Result<_, _>>()?;
    let [(_, panels), _] = discretizations();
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
            "lobatto_first_elems_per_panel": panels.elems_per_panel,
            "rpi_beads": BEADS,
            "settings": {
                "surface_positions": SURFACE_POSITIONS,
                "surface_cost": SURFACE_COST,
                "refinement_degree": REFINEMENT_DEGREE,
                "largest_mesh_error": LARGEST_MESH_ERROR,
                "largest_gap": LARGEST_GAP,
                "least_depth": LEAST_DEPTH,
            },
        },
        "sweep": sweep,
        "surface_scan": { "delta": SCAN_COUPLING, "positions": scan },
        // Table I of the reference in its own evaluation, and the steps to the solver.
        "published_evaluation": table,
    });
    write_record(&out_dir.join("b2_zarotiadis_sweep.json"), &record)
}
