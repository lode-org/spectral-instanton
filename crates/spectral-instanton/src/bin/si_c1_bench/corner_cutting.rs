//! Low temperature and corner cutting.
//!
//! The first part compares the scaled and the plain recursion of the prefactor on
//! a harmonic model with a known result. The second part is a model in two
//! dimensions whose path crosses the seam away from its point of lowest energy.

use std::path::Path;

use serde_json::{json, Value};

use spectral_instanton::{
    dense_solve, dtn_scaling_stability_probe, na_tst_and_wc_rate, CrossingPoint,
    LobattoGoldenOptions, LobattoGoldenSeed, ReactantWell, SiError,
};

use crate::convergence::{Problem, Sizes};
use crate::output::write_record;
use crate::surfaces::{wall, Jet};
use crate::BenchError;
use rgsafemath_core::hypot_certified;

const COUPLING: f64 = 0.01;
const MASSES: [f64; 2] = [1.0, 1.0];
const REACTANT: [f64; 2] = [0.0, 0.0];
/// Force constant across the valleys.
const STIFFNESS: f64 = 1.44;
/// Inverse temperature at which the discretizations are compared.
const BETA: f64 = 4.0;

/// A valley along `y = offset + slope x`. `along` holds the value, the slope and
/// the curvature of the energy on its floor as a function of `x`.
fn valley(x: &[f64], along: [f64; 3], offset: f64, slope: f64) -> Jet {
    let across = x[1] - offset - slope * x[0];
    let mixed = -STIFFNESS * slope;
    (
        along[0] + 0.5 * STIFFNESS * across * across,
        vec![along[1] + mixed * across, STIFFNESS * across],
        vec![along[2] - mixed * slope, mixed, mixed, STIFFNESS],
    )
}

fn reactant(x: &[f64]) -> Jet {
    valley(x, [0.5 * x[0] * x[0], x[0], 1.0], 0.0, 0.35)
}

fn product(x: &[f64]) -> Jet {
    valley(x, wall(x[0]), 2.325, -0.35)
}

/// Point of lowest energy on the crossing seam.
fn lowest_crossing() -> Result<[f64; 2], SiError> {
    let (mut x, mut weight) = ([2.0, 1.0], 0.5);
    for _ in 0..80 {
        let ((e0, g0, h0), (e1, g1, h1)) = (reactant(&x), product(&x));
        let mean = |a: f64, b: f64| (1.0 - weight) * a + weight * b;
        let residual = [mean(g0[0], g1[0]), mean(g0[1], g1[1]), e0 - e1];
        if residual.iter().all(|r| r.abs() < 1e-13) {
            return Ok(x);
        }
        let step = dense_solve(
            &[
                mean(h0[0], h1[0]),
                mean(h0[1], h1[1]),
                g1[0] - g0[0],
                mean(h0[2], h1[2]),
                mean(h0[3], h1[3]),
                g1[1] - g0[1],
                g0[0] - g1[0],
                g0[1] - g1[1],
                0.0,
            ],
            3,
            &residual,
        )?;
        x = [x[0] - step[0], x[1] - step[1]];
        weight -= step[2];
    }
    Err(SiError::value("the lowest crossing point did not converge"))
}

/// Points of the crossing seam.
fn seam() -> Result<Vec<[f64; 2]>, SiError> {
    let mut x = 2.0;
    (0..80)
        .map(|k| {
            let y = -0.2 + 2.5 * f64::from(k) / 79.0;
            for _ in 0..40 {
                let ((e0, g0, _), (e1, g1, _)) = (reactant(&[x, y]), product(&[x, y]));
                if (e0 - e1).abs() < 1e-12 {
                    return Ok([x, y]);
                }
                x -= ((e0 - e1) / (g0[0] - g1[0])).clamp(-0.5, 0.5);
            }
            Err(SiError::value(
                "a point of the crossing seam did not converge",
            ))
        })
        .collect()
}

/// Steepest descent from `start`.
fn descent(surface: fn(&[f64]) -> Jet, start: [f64; 2], steps: usize) -> Vec<[f64; 2]> {
    let mut points = vec![start];
    let mut x = start;
    for _ in 0..steps {
        let (_, gradient, _) = surface(&x);
        let size = hypot_certified(gradient[0], gradient[1]);
        if size < 1e-4 {
            break;
        }
        let step = (0.025 / size).min(0.5);
        x = [x[0] - step * gradient[0], x[1] - step * gradient[1]];
        points.push(x);
    }
    points
}

type ModelSurface = fn(&[f64]) -> Jet;

/// The model at one temperature. A path starts from its hop, from the fraction
/// `split` of its time on the reactant and from its turning points.
fn problem(
    beta: f64,
    hop: Vec<f64>,
    split: f64,
    [turning_reactant, turning_product]: [Vec<f64>; 2],
) -> Problem<ModelSurface, ModelSurface> {
    Problem {
        reactant,
        product,
        coupling: COUPLING,
        masses: MASSES.to_vec(),
        beta,
        seed: LobattoGoldenSeed {
            hop,
            tau: split * beta,
            reactant: REACTANT.to_vec(),
            reactant_energy_override: Some(0.0),
            turning_reactant: Some(turning_reactant),
            turning_product: Some(turning_product),
        },
    }
}

/// Rates from high to low temperature. Every path starts from the one before.
fn sweep(crossing: [f64; 2]) -> Result<Vec<Value>, SiError> {
    let ((energy, g0, h0), (_, g1, h1)) = (reactant(&crossing), product(&crossing));
    let (floor, _, curvature) = reactant(&REACTANT);
    let point = CrossingPoint {
        coordinates: &crossing,
        energy,
        gradients: [&g0, &g1],
        hessians: [&h0, &h1],
        coupling: COUPLING,
    };
    let well = ReactantWell {
        coordinates: &REACTANT,
        energy: floor,
        hessian: &curvature,
        spin_degeneracy: 1.0,
    };
    let options = LobattoGoldenOptions {
        degree: 10,
        ..LobattoGoldenOptions::default()
    };
    let mut hop = crossing.to_vec();
    let mut split = 0.52;
    let mut turning = [
        crossing.map(|x| 0.4 * x).to_vec(),
        crossing.map(|x| x + 0.05).to_vec(),
    ];
    let mut rows = Vec::new();
    for beta in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0] {
        let limits = na_tst_and_wc_rate(&point, &well, &MASSES, beta, 1.0, false)?;
        let found = problem(beta, hop, split, turning).solve(&options)?;
        let orbit = &found.orbit;
        rows.push(json!({
            "beta": beta,
            "lobatto_rate": found.rate,
            "lobatto_action": orbit.action(),
            "na_tst_rate": limits.na_tst_rate,
            "wc_rate": limits.wc_rate,
            "kappa_inst": found.rate / limits.na_tst_rate,
            "kappa_wc": limits.kappa_wc,
            "corner_cutting_distance":
                hypot_certified(orbit.hop()[0] - crossing[0], orbit.hop()[1] - crossing[1]),
        }));
        (hop, split) = (orbit.hop().to_vec(), orbit.tau() / beta);
        turning = [orbit.turning_reactant(), orbit.turning_product()].map(<[f64]>::to_vec);
    }
    Ok(rows)
}

fn corner_cutting() -> Result<Value, SiError> {
    let crossing = lowest_crossing()?;
    let turning = [vec![0.1, 0.05], crossing.map(|x| x + 0.15).to_vec()];
    let problem = problem(BETA, crossing.to_vec(), 0.55, turning);
    let reference = problem.solve(&LobattoGoldenOptions {
        elements_reactant: 4,
        elements_product: 4,
        degree: 14,
        extra_quad_nodes: 4,
        newton_tolerance: 1e-12,
        ..LobattoGoldenOptions::default()
    })?;
    let sizes = Sizes {
        lobatto: &[2, 3, 4, 5, 6, 8, 10, 12].map(|degree| [1, 1, degree]),
        modes: &[4, 6, 8, 12, 16, 24],
        beads: &[4, 8, 16, 32, 64],
        tolerance: 1e-12,
    };
    let orbit = &reference.orbit;
    let path = |surface| -> Vec<[f64; 3]> {
        let points = orbit.path(surface).into_iter();
        points.map(|(time, x)| [time, x[0], x[1]]).collect()
    };
    let mut lowest_path = descent(reactant, crossing, 180);
    lowest_path.reverse();
    lowest_path.extend(&descent(product, crossing, 60)[1..]);
    Ok(json!({
        "model": "Harmonic reactant and exponential product in two dimensions with tilted valleys",
        "featured_beta": BETA,
        "masses": MASSES,
        "reference": {
            "beta": BETA,
            "action": orbit.action(),
            "tau": orbit.tau(),
            "rate": reference.rate,
            "log_rate": reference.log_rate,
            "hop": orbit.hop(),
        },
        "convergence": problem.compare(&reference, &sizes)?,
        "beta_sweep": sweep(crossing)?,
        "featured_orbit": {
            "path_reactant": path(0),
            "path_product": path(1),
            "seam_contour": seam()?,
            "mep_path": lowest_path,
            "hop": orbit.hop(),
            "mecp": crossing,
            "reactant_min": REACTANT,
        },
    }))
}

fn stability() -> Result<Value, SiError> {
    let degree = 8;
    let periods = [
        1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 1400.0, 1500.0, 2000.0,
        3000.0, 5000.0, 10000.0,
    ];
    let rows: Vec<Value> = dtn_scaling_stability_probe(&periods, degree)?
        .iter()
        .map(|row| {
            json!({
                "beta_omega": row.beta_omega,
                "exact_log_prefactor": row.exact_log_prefactor,
                "scaled_log_prefactor": row.scaled_log_prefactor,
                "scaled_rel_err": row.scaled_rel_err,
                "raw_log_prefactor": row.raw_log_prefactor,
                "raw_rel_err": row.raw_rel_err,
                "delta_log_scale": row.delta_log_scale,
            })
        })
        .collect();
    Ok(json!({
        "degree": degree,
        "model": "Symmetric 1D harmonic spin-boson (omega = 1)",
        "rows": rows,
    }))
}

/// Writes `b1b_2d_stability.json`.
pub fn run(out_dir: &Path) -> Result<(), BenchError> {
    let record = json!({
        "dtn_stability": stability()?,
        "two_d_corner_cutting": corner_cutting()?,
    });
    write_record(&out_dir.join("b1b_2d_stability.json"), &record)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jets_are_consistent() {
        let (x, step) = ([1.3, 0.4], 1e-5);
        for surface in [reactant, product] {
            let (_, gradient, hessian) = surface(&x);
            for i in 0..2 {
                let at = |sign: f64| {
                    let mut moved = x;
                    moved[i] += sign * step;
                    surface(&moved)
                };
                let ((e1, g1, _), (e0, g0, _)) = (at(1.0), at(-1.0));
                assert!((gradient[i] - (e1 - e0) / (2.0 * step)).abs() < 1e-8);
                for j in 0..2 {
                    let slope = (g1[j] - g0[j]) / (2.0 * step);
                    assert!((hessian[2 * i + j] - slope).abs() < 1e-8);
                }
            }
        }
    }

    #[test]
    fn the_seam_is_lowest_at_the_crossing_point() {
        let crossing = lowest_crossing().unwrap();
        let (energy, ..) = reactant(&crossing);
        assert!((energy - product(&crossing).0).abs() < 1e-12);
        let seam = seam().unwrap();
        assert!(seam.iter().all(|x| reactant(x).0 >= energy));
        assert!(seam.iter().any(|x| reactant(x).0 < energy + 1e-3));
    }
}
