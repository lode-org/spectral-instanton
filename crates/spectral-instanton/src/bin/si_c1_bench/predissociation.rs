//! Predissociation model of Richardson and Thoss, J. Chem. Phys. 141, 074106
//! (2014), doi:10.1063/1.4892865: a harmonic reactant and a repulsive product.

use std::path::Path;

use serde_json::{json, Value};

use spectral_instanton::{LobattoGoldenOptions, LobattoGoldenSeed, SiError};

use crate::convergence::{Problem, Sizes};
use crate::output::write_record;
use crate::surfaces::{wall, Jet};
use crate::BenchError;

const BETA: f64 = 3.0;
const COUPLING: f64 = 0.01;

fn reactant(x: &[f64]) -> Jet {
    (0.5 * x[0] * x[0], vec![x[0]], vec![1.0])
}

/// Paths and rates when the product lies `bias` lower. They start from a hop at
/// `hop` and from `tau` on the reactant.
fn regime(bias: f64, hop: f64, tau: f64) -> Result<Value, SiError> {
    let problem = Problem {
        reactant,
        product: move |x: &[f64]| {
            let [energy, slope, curvature] = wall(x[0]);
            (energy - bias, vec![slope], vec![curvature])
        },
        coupling: COUPLING,
        masses: vec![1.0],
        beta: BETA,
        seed: LobattoGoldenSeed {
            hop: vec![hop],
            tau,
            reactant: vec![0.0],
            reactant_energy_override: Some(0.0),
            turning_reactant: Some(vec![0.0]),
            turning_product: Some(vec![hop]),
        },
    };
    let (elements, degree) = (4, 16);
    let reference = problem.solve(&LobattoGoldenOptions {
        elements_reactant: elements,
        elements_product: elements,
        degree,
        extra_quad_nodes: 4,
        newton_tolerance: 1e-13,
        ..LobattoGoldenOptions::default()
    })?;
    let sizes = Sizes {
        lobatto: &[
            [1, 1, 2],
            [1, 1, 3],
            [1, 1, 4],
            [1, 1, 5],
            [1, 1, 6],
            [1, 1, 8],
            [1, 1, 10],
            [1, 1, 12],
            [2, 2, 10],
        ],
        modes: &[2, 4, 6, 8, 12, 16, 24, 32],
        beads: &[4, 8, 16, 32, 64, 128],
        tolerance: 1e-12,
    };
    let mut record = problem.compare(&reference, &sizes)?;
    record["epsilon"] = json!(bias);
    record["semiclassical_ref"] = json!({
        "elements": elements,
        "degree": degree,
        "action": reference.orbit.action(),
        "tau": reference.orbit.tau(),
        "tau_curvature": reference.tau_curvature,
        "hop": reference.orbit.hop()[0],
        "rate": reference.rate,
        "log_rate": reference.log_rate,
    });
    Ok(record)
}

/// Writes `b1a_whittaker.json`.
pub fn run(out_dir: &Path) -> Result<(), BenchError> {
    let record = json!({
        "metadata": {
            "model": "Predissociation, harmonic reactant and exponential product",
            "beta": BETA,
            "hbar": 1.0,
            "mass": 1.0,
            "delta": COUPLING,
        },
        "regimes": {
            "normal": regime(0.0, 2.3, 1.2)?,
            "inverted": regime(20.0, -1.5, 4.2)?,
        },
    });
    write_record(&out_dir.join("b1a_whittaker.json"), &record)
}
