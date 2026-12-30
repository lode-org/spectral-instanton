//! The cold-secant note says the proton secant rows were recorded with the
//! opt-in FEAST Hill window. A fresh one-thread run has to print those rows.

use spectral_instanton::{
    cold_ln_kappa_with_curvature, coupled_masses, pre_codata_kelvin, ColdCurvature, ColdOptions,
    ColdSystem, CoupledWell, Pes, KB_DEFAULT, NodalUpdate,
};

const PINS: [(f64, f64); 2] = [(150.0, 1114.397094521986), (100.0, 2150.6218435445658)];

fn beta_at_pre_codata(temperature: f64) -> f64 {
    1.0 / (KB_DEFAULT * pre_codata_kelvin(temperature))
}

#[test]
fn the_feast_proton_rows_match_cold_secant_md() {
    let note = include_str!("../../../docs/measurements/cold-secant.md");
    let masses = coupled_masses();
    let x_ts = vec![0.0, 0.0];
    let mut pes = CoupledWell::new(1.0);
    let e_ts = pes.evaluate(&x_ts, 1, 2, 0).energy[0];
    let system = ColdSystem {
        masses: &masses,
        x_ts: &x_ts,
        e_ts,
        molecule: false,
        periodic: false,
    };
    let mut missing = Vec::new();
    for update in [NodalUpdate::Powell, NodalUpdate::Bofill] {
        let name = match update {
            NodalUpdate::Powell => "Powell",
            NodalUpdate::Bofill => "Bofill",
            _ => unreachable!("the proton rows name Powell and Bofill"),
        };
        for (temperature, pin) in PINS {
            let mut options = ColdOptions::default();
            options.certify.feast_hill = true;
            let secant = cold_ln_kappa_with_curvature(
                &mut CoupledWell::new(1.0),
                &system,
                beta_at_pre_codata(temperature),
                options,
                ColdCurvature::Secant(update),
            )
            .unwrap_or_else(|err| {
                panic!(
                    "cold-secant.md proton row does not match the fresh FEAST secant run: {name} {temperature} K refused {err}"
                )
            });
            let rate = &secant.rate;
            let distance = (rate.log_kappa - pin).abs();
            let row = format!(
                "| {temperature:.0} | {name} | `{:.10}` | `{:.2e}` | `{:.2e}` | {} | {} | rate |",
                rate.log_kappa, rate.bar, distance, rate.forces, rate.hvps
            );
            if !note.contains(&row) {
                missing.push(row);
            }
        }
    }
    if !missing.is_empty() {
        panic!(
            "cold-secant.md proton row does not match the fresh FEAST secant run: {}",
            missing.join(" || ")
        );
    }
}
